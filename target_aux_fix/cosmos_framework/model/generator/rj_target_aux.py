# rj 11-30 (user: the attention map finds the arm but not the target between rgb and render -> "target 의 point 좌표를
# 예측하는 loss", reference DexWM arXiv 2512.13644; answers: head on the render tokens, target 3D box 8 corners, 4 new
# runs, sim episodes only): an auxiliary heatmap head on the backbone's last hidden states of the render item.
#
# The robot render shows the robot only; the labels (rj/target_aux/project_targets.py) are where the target's 3D box
# corners WOULD be in the render image (256 x 192 letterboxed render, the frame the VAE encodes), per video frame.
# Head (per render latent frame): its 6 x 8 tokens -> LayerNorm + Linear(hidden -> 256) + learned position ->
# 2 pre-norm transformer layers (8 heads) -> Linear(256 -> 8 x 8 x 8) -> pixel shuffle -> 8 heatmaps of 48 x 64 (1/4
# of 192 x 256). Loss as DexWM: Gaussian targets (sigma OA_TARGET_SIGMA cells, default 1 = 4 px), heatmap MSE averaged
# over corners and pixels (only visible corners of sim frames), weight OA_TARGET_AUX_W (default 100, the paper's lambda).
# Latent frame t of the render item <-> subsampled video frame 0 (t = 0) or 4 t (the causal VAE's last frame of group t).
#
# rj 12-03 (user "mask 랑 8꼭짓점 중심점 1개 다 돌려보자"): OA_TARGET_MODE picks the label of the same head --
#   corners (default, as 11-30): 8 heatmaps of the target box corners, Gaussian MSE
#   centre: 1 heatmap of the target centre (labels ep<i>_ctr / _cvis; old label files: mean of the visible corners)
#   mask:   1 logit map of the target silhouette (labels ep<i>_hull / _hn = convex outline of the object's surface
#           points, rasterised on the 48 x 64 cells), BCE + soft dice; px_err slot = IoU (p > 0.5) instead
import functools
import os

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

MODE = os.environ.get("OA_TARGET_MODE", "corners")
assert MODE in ("corners", "centre", "mask"), MODE
K = {"corners": 8, "centre": 1, "mask": 1}[MODE]
UP = 8                 # pixel shuffle: 6 x 8 tokens -> 48 x 64
STRIDE = 4             # heatmap cell = 4 px of the 256 x 192 frame
HH, HW = 48, 64        # heatmap / mask grid
# rj 12-06 (user "head를 rgb 토큰 위로 ... 정답을 rgb 카메라 좌표로"): OA_TARGET_ITEM = render (default, odd payloads) | rgb
# (the rgb item: payload 0 of each sample; runs without the render item have one payload per sample). Labels then come
# from rgb-camera files (rj/target_aux/project_targets_rgb.py) and get the train rgb crop (target_labels(crop=...)).
ITEM = os.environ.get("OA_TARGET_ITEM", "render")
_PER = 1 if os.environ.get("RJ_VARIANT", "") == "norender" else 2
IMG_W, IMG_H = 256, 192


def _is_target_payload(p: int) -> bool:
    return (p % _PER == 0) if ITEM == "rgb" else (p % 2 == 1)


def _crop_px(a, crop):
    """px of the 256 x 192 frame -> px after the rgb train aug's resized crop (window i, j, h, w -> 256 x 192)."""
    a = np.asarray(a, np.float32).copy()
    if crop is None:
        return a
    i, j, h, w = (float(crop[k]) for k in ("i", "j", "h", "w"))
    a[..., 0] = (a[..., 0] - j) * (IMG_W / w)
    a[..., 1] = (a[..., 1] - i) * (IMG_H / h)
    return a


class RjTargetHead(nn.Module):
    def __init__(self, hidden: int, d: int = 256, layers: int = 2, heads: int = 8, max_tokens: int = 64):
        super().__init__()
        self.norm = nn.LayerNorm(hidden)
        self.inp = nn.Linear(hidden, d)
        self.pos = nn.Parameter(torch.zeros(1, max_tokens, d))
        self.tf = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True),
            layers, enable_nested_tensor=False)
        self.out = nn.Linear(d, K * UP * UP)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for m in self.modules():   # rj 12-06: nn.MultiheadAttention only has _reset_parameters (in_proj_weight/bias) --
            if m is self:          # missed before, so after the meta build + to_empty() it kept whatever memory held
                continue           # (finite garbage on Slurm, NaN on MLXP)
            if hasattr(m, "reset_parameters"):
                m.reset_parameters()
            elif hasattr(m, "_reset_parameters"):
                m._reset_parameters()
        with torch.no_grad():
            nn.init.trunc_normal_(self.pos, std=0.02)
            nn.init.zeros_(self.out.bias)
            if MODE == "mask":   # prior: the object covers a few % of the cells -> start near p = 0.02
                nn.init.constant_(self.out.bias, -4.0)
            nn.init.normal_(self.out.weight, std=1e-3)

    def forward(self, x: torch.Tensor, gh: int, gw: int) -> torch.Tensor:
        """x [F, gh*gw, hidden] -> heatmaps [F, 8, gh*UP, gw*UP]"""
        if not getattr(self, "_rj_init_checked", False):   # rj 12-06: an MLXP run started with NaN head weights (never
            self._rj_init_checked = True                    # initialised after the meta build) -> check once, re-init
            with torch.no_grad():
                bad = torch.zeros((), device=x.device)
                for q in self.parameters():
                    loc = q.to_local() if hasattr(q, "to_local") else q
                    if loc.numel():
                        bad = bad + (~torch.isfinite(loc.float())).any().float()
                if torch.distributed.is_available() and torch.distributed.is_initialized():
                    torch.distributed.all_reduce(bad)
                if float(bad) > 0:
                    print("[rj-target] head weights not finite at the first forward -> reset_parameters()", flush=True)
                    self.reset_parameters()
        f = x.shape[0]
        dt = self.inp.weight.dtype
        z = self.inp(self.norm(x.to(dt))) + self.pos[:, : gh * gw].to(dt)
        z = self.tf(z)
        y = self.out(z).view(f, gh, gw, K, UP, UP)
        return y.permute(0, 3, 1, 4, 2, 5).reshape(f, K, gh * UP, gw * UP)


def render_items(net, packed_seq):
    """[(sample, token indexes into the backbone pack, (T, H, W))] of every render item (odd payloads)."""
    seq = packed_seq
    if seq.action is not None and getattr(seq.action, "tokens", None) is not None:
        from cosmos_framework.model.generator.action_expert.packing import strip_action_tokens
        seq = strip_action_tokens(seq)
    vis = seq.vision
    host = getattr(vis, "host_sequence_indexes", None)
    host = host if host is not None else vis.sequence_indexes.cpu()
    per, off = {}, 0
    for span in vis.spans:
        if _is_target_payload(span.payload_index):
            per.setdefault(span.payload_index, []).append(host[off: off + span.sequence_len])
        off += span.sequence_len
    out = []
    for p in sorted(per):
        idx = torch.cat(per[p]).to(torch.long)
        shp = tuple(int(v) for v in vis.token_shapes[p])
        assert idx.numel() == shp[0] * shp[1] * shp[2], (p, idx.numel(), shp)
        out.append((p // _PER, idx.to(vis.sequence_indexes.device, non_blocking=True), shp))
    return out


def target_head_forward(net, packed_seq, last_hidden_state: torch.Tensor):
    """list (sample order) of heatmaps [T, 8, 48, 64] of each render item."""
    heats = []
    for _, idx, (t, h, w) in render_items(net, packed_seq):
        x = last_hidden_state[idx].view(t, h * w, -1)
        heats.append(net.rj_target_head(x, h, w))
    return heats


def _frame_of_latent(t: int, n_frames: int) -> int:
    return 0 if t == 0 else min(4 * t, n_frames - 1)


def _per_sample(x, n):
    if x is None:
        return [None] * n
    if isinstance(x, (list, tuple)):
        out = []
        for v in x:
            while isinstance(v, (list, tuple)) and len(v) == 1:
                v = v[0]
            out.append(v)
        return out
    return [x[i] for i in range(x.shape[0])]


def _strip_lead(x: torch.Tensor, ndim: int) -> torch.Tensor:
    """drop leading size-1 dims down to ndim ([1, F, K, 2] -> [F, K, 2]); the 12-03 runs never reached this code."""
    while x.dim() > ndim:
        assert x.shape[0] == 1, tuple(x.shape)
        x = x[0]
    return x


def mask_loss(heats, masks, valid):
    """BCE + soft dice on the frames with a label; returns (loss, mean IoU at p > 0.5, #frames)."""
    ms, vs = _per_sample(masks, len(heats)), _per_sample(valid, len(heats))
    tot, n, iou_sum = None, 0, 0.0
    for hm, m, v in zip(heats, ms, vs):
        if m is None or v is None:
            continue
        T = hm.shape[0]
        m = torch.as_tensor(m, device=hm.device, dtype=torch.float32)
        v = torch.as_tensor(v, device=hm.device).bool()
        m, v = _strip_lead(m, 3), _strip_lead(v, 2)   # rj 12-05: the packed batch gives [1, F, ...] per sample
        v = v.reshape(m.shape[0], -1)[:, 0]
        fi = [_frame_of_latent(t, m.shape[0]) for t in range(T)]
        mm, vv = m[fi], v[fi]                                         # [T,48,64], [T]
        if not bool(vv.any()):
            continue
        lg = hm[:, 0].float()
        bce = F.binary_cross_entropy_with_logits(lg, mm, reduction="none").mean((-1, -2))
        p = torch.sigmoid(lg)
        dice = 1 - (2 * (p * mm).sum((-1, -2)) + 1) / (p.sum((-1, -2)) + mm.sum((-1, -2)) + 1)
        s = ((bce + dice) * vv).sum()
        tot = s if tot is None else tot + s
        n += int(vv.sum())
        with torch.no_grad():
            pb = p > 0.5
            mb = mm > 0.5
            inter = (pb & mb).sum((-1, -2)).float()
            uni = (pb | mb).sum((-1, -2)).float().clamp(min=1)
            iou_sum += float(((inter / uni) * vv).sum())
    if tot is None:
        z = sum(h.sum() for h in heats) * 0.0
        return z, torch.zeros((), device=z.device), 0
    loss = tot / n
    return loss, torch.tensor(iou_sum / n, device=loss.device), n


def target_loss(heats, kp, vis):
    """DexWM heatmap MSE on visible corners; returns (loss, mean px error of the argmax, #visible).
    OA_TARGET_MODE=mask: kp = masks [F,48,64], vis = [F,1] -> mask_loss."""
    if MODE == "mask":
        return mask_loss(heats, kp, vis)
    sigma = float(os.environ.get("OA_TARGET_SIGMA", "1.0"))
    kps, viss = _per_sample(kp, len(heats)), _per_sample(vis, len(heats))
    se_sum, n_vis, err_sum = None, 0, 0.0
    for hm, k, v in zip(heats, kps, viss):
        if k is None or v is None:
            continue
        T, _, Hh, Wh = hm.shape
        k = torch.as_tensor(k, device=hm.device, dtype=torch.float32)
        v = torch.as_tensor(v, device=hm.device).bool()
        k, v = _strip_lead(k, 3), _strip_lead(v, 2)   # rj 12-05: the packed batch gives [1, F, K, 2] per sample
        fi = [_frame_of_latent(t, k.shape[0]) for t in range(T)]
        kk, vv = k[fi], v[fi]                                         # [T,K,2] px, [T,K]
        if not bool(vv.any()):
            continue
        c = (kk + 0.5) / STRIDE - 0.5                                 # heatmap cell coords
        ys = torch.arange(Hh, device=hm.device, dtype=torch.float32).view(1, 1, Hh, 1)
        xs = torch.arange(Wh, device=hm.device, dtype=torch.float32).view(1, 1, 1, Wh)
        g = torch.exp(-((xs - c[..., 0, None, None]) ** 2 + (ys - c[..., 1, None, None]) ** 2) / (2 * sigma ** 2))
        se = ((hm.float() - g) ** 2).mean((-1, -2))                   # [T,8]
        s = (se * vv).sum()
        se_sum = s if se_sum is None else se_sum + s
        n_vis += int(vv.sum())
        with torch.no_grad():
            am = hm.float().flatten(-2).argmax(-1)                    # [T,8]
            px = torch.stack([(am % Wh).float(), (am // Wh).float()], -1)
            px = (px + 0.5) * STRIDE - 0.5
            err_sum += float((torch.linalg.norm(px - kk, dim=-1) * vv).sum())
    if se_sum is None:
        z = sum(h.sum() for h in heats) * 0.0
        return z, torch.zeros((), device=z.device), 0
    loss = se_sum / n_vis
    return loss, torch.tensor(err_sum / n_vis, device=loss.device), n_vis


@functools.lru_cache(maxsize=256)
def _npz(path: str):
    return np.load(path) if os.path.exists(path) else None


def target_labels(root: str, lerobot_root: str, episode_index: int, frames: list[int], crop=None):
    """(kp float32 [F,8,2] px of the 256 x 192 letterboxed render, vis bool [F,8]) at the clip's frames; zeros /
    False when the set has no labels (teleop v3)."""
    f = None
    for r in (os.path.abspath(lerobot_root), os.path.realpath(lerobot_root)):
        cand = os.path.join(root, r.strip("/").replace("/", "__"), "targets.npz")
        if os.path.exists(cand):
            f = cand
            break
    n = len(frames)
    z = _npz(f) if f else None
    e = f"ep{episode_index}"
    if MODE == "mask":
        masks, ok = torch.zeros(n, HH, HW), torch.zeros(n, 1, dtype=torch.bool)
        if z is None or f"{e}_hull" not in z.files:
            return masks, ok
        import cv2
        hull, hn = z[f"{e}_hull"], z[f"{e}_hn"]
        fr = np.clip(np.asarray(frames), 0, len(hull) - 1)
        out = np.zeros((n, HH, HW), np.uint8)
        for i, t in enumerate(fr):
            k = int(hn[t])
            if k >= 3:   # outline px -> cells (centre convention as the heatmaps), filled
                c = (_crop_px(hull[t, :k], crop) + 0.5) / STRIDE - 0.5
                cv2.fillConvexPoly(out[i], np.round(c).astype(np.int32), 1)
            ok[i, 0] = True   # a sim frame with a label: an empty mask (target outside the view) is a label too
        return torch.from_numpy(out.astype(np.float32)), ok
    kp, vis = torch.zeros(n, K, 2), torch.zeros(n, K, dtype=torch.bool)
    if z is None or f"{e}_kp" not in z.files:
        return kp, vis
    if MODE == "centre":
        if f"{e}_ctr" in z.files:
            a, b = z[f"{e}_ctr"], z[f"{e}_cvis"]
        else:   # 11-30 label files: mean of the 8 corners, visible when all corners are
            a, b = z[f"{e}_kp"].astype(np.float32).mean(1, keepdims=True), z[f"{e}_vis"].all(1, keepdims=True)
    else:
        a, b = z[f"{e}_kp"], z[f"{e}_vis"]
    fr = np.clip(np.asarray(frames), 0, len(a) - 1)
    if crop is not None:   # rj 12-06: rgb labels follow the train crop; points pushed out of the frame are not visible
        aa = _crop_px(a[fr], crop)
        inside = (aa[..., 0] >= 0) & (aa[..., 0] <= IMG_W - 1) & (aa[..., 1] >= 0) & (aa[..., 1] <= IMG_H - 1)
        return torch.from_numpy(aa), torch.from_numpy(b[fr].astype(bool) & inside)
    return torch.from_numpy(a[fr].astype(np.float32)), torch.from_numpy(b[fr].astype(bool))
