"""rj 12-04 (user "target loss 건 애들만 srun에서 예측 한 영상까지해서 사이트에보여줘"): for a target-aux run, the server-style
generation (rj/policy_server_openarm.py live sample: current rgb + render frame + state) on N held-out sim windows, with
the predicted clips decoded (RJ_RETURN_ALL_VISION) and the target head's heatmap of the predicted render tokens
(forward hook; mean of the two calls of the last denoising step = cond / uncond) laid over the predicted render frames,
next to the ground-truth rgb and render clips with the target label.
Saves <out>/<run>_<iter>/clip.npz: frames [N, F, 192, 768, 3] uint8 BGR = [gt rgb | gt render + label (green) |
predicted render + head heat (red) + peaks], plus meta.json (per sample: set, episode, frame, error px / IoU).
    OA_TARGET_AUX=1 OA_TARGET_MODE=<m> OA_TARGET_ROOT=<labels> python rj/target_aux/check_tgt_video.py <run dir> <iter> <out> [n=4]
"""
import os

os.environ.setdefault("RJ_RETURN_ALL_VISION", "1")

from cosmos_framework.inference.common.init import init_script  # noqa: I001,E402

init_script()

import copy  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from cosmos_framework.data.generator.action.datasets import openarm_render_dataset as oard  # noqa: E402
from cosmos_framework.data.generator.action.image_aug import apply_cosmos_image_aug_eval  # noqa: E402
from cosmos_framework.data.generator.joint_dataloader import PackingDataLoader, custom_collate_fn  # noqa: E402
from cosmos_framework.inference.args import OmniSetupOverrides  # noqa: E402
from cosmos_framework.inference.common.init import init_output_dir  # noqa: E402
from cosmos_framework.inference.inference import OmniInference  # noqa: E402
from cosmos_framework.model.generator import rj_target_aux as rta  # noqa: E402
from cosmos_framework.scripts.action_policy_server_utils import (  # noqa: E402
    disable_runtime_ema_for_frozen_config,
    maybe_init_distributed,
)
from cosmos_framework.utils.lazy_config import instantiate  # noqa: E402

run_dir, it, out_root = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])
N = int(sys.argv[4]) if len(sys.argv) > 4 else 4
assert os.environ.get("OA_TARGET_AUX") == "1"
MODE, ROOT = rta.MODE, os.environ["OA_TARGET_ROOT"]
ckpt = run_dir / "checkpoints" / f"iter_{it:09d}"
out = out_root / f"{run_dir.name}_{it}"
out.mkdir(parents=True, exist_ok=True)

maybe_init_distributed()
ov = OmniSetupOverrides.model_validate({"checkpoint_path": str(ckpt), "config_file": str(run_dir / "config.yaml")})
ov.output_dir = Path(f"/tmp/minyoung_tgtvideo_{run_dir.name}_{it}")
ov.guardrails = False
setup = disable_runtime_ema_for_frozen_config(ov.build_setup())
init_output_dir(setup.output_dir)
t0 = time.time()
model = OmniInference.create(setup).model.eval()
print(f"[tgt-video] loaded {ckpt} in {time.time() - t0:.0f}s mode={MODE}", flush=True)
_rf = model.config.rectified_flow_training_config
_sh = _rf.get("shift") if hasattr(_rf, "get") else getattr(_rf, "shift", None)
SHIFT = float(_sh["256"] if hasattr(_sh, "keys") else _sh)
head = next(m.rj_target_head for m in model.modules() if getattr(m, "rj_target_head", None) is not None)
CAP = []
head.register_forward_hook(lambda mod, inp, outp: CAP.append(outp.detach().float().cpu()))

cfg = OmegaConf.load(run_dir / "config.yaml")
dsc = copy.deepcopy(cfg.dataloader_train.dataloader.datasets.openarm.dataset)
dsc.split, dsc.cfg_dropout_rate, dsc.iterable_shuffle = "test", 0.0, False
sft = instantiate(dsc)
base, transform, resolution = sft._dataset, sft._transform, sft._resolution
T_CLIP = base._chunk_length // base._ratio + 1


def pack(items):
    batch = custom_collate_fn(items)
    o = {}
    for i in range(len(items)):
        s = {}
        for k, v in batch.items():
            if isinstance(v, list) and k in PackingDataLoader._MULTI_ITEM_KEYS:
                s[k] = v[i] if isinstance(v[i], list) else v[i: i + 1]
            elif isinstance(v, list):
                s[k] = v[i]
            elif torch.is_tensor(v):
                s[k] = v[i: i + 1]
            else:
                s[k] = v
        s["dataset_name"] = "action_openarm"
        for k, v in s.items():
            if k in PackingDataLoader._FLATTEN_LIST_KEYS and isinstance(v, list):
                o.setdefault(k, []).extend(v)
            else:
                o.setdefault(k, []).append(v)
    return o


def live_sample(rgb_u8, render_u8, state, caption):
    rgb = apply_cosmos_image_aug_eval(rgb_u8, do_crop=True)
    H, W = rgb.shape[-2:]
    s = {"ai_caption": caption,
         "video": rgb.expand(T_CLIP, -1, -1, -1).permute(1, 0, 2, 3).contiguous(),
         "action": torch.zeros(base._chunk_length, 28),
         "conditioning_fps": torch.tensor(base._fps / base._ratio, dtype=torch.float32),
         "conditioning_fps_action": torch.tensor(base._fps, dtype=torch.float32),
         "video_freq_ratio": torch.tensor(base._ratio, dtype=torch.long),
         "num_history_video_latents": torch.tensor(0, dtype=torch.long),
         "strict_history_video_latents": torch.tensor(0, dtype=torch.long),
         "mode": base._mode, "domain_id": torch.tensor(base._domain_id, dtype=torch.long), "viewpoint": "ego_view",
         "idle_frames": torch.tensor(0, dtype=torch.long), "additional_view_description": oard._VIEW_DESCRIPTION}
    r = oard.letterbox(render_u8.float() / 255.0, H, W)
    s["render_video"] = (r * 255.0).clamp(0, 255).to(torch.uint8).expand(T_CLIP, -1, -1, -1).permute(1, 0, 2, 3).contiguous()
    if base._state_prefix:
        s["history_action"] = oard.quantile_normalize(torch.as_tensor(state, dtype=torch.float32)[None], *base._state_q)
    return s


def to_bgr(x):   # [C,H,W] float 0-1 -> 192x256 BGR uint8
    a = (x.clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)[:, :, ::-1]
    return cv2.resize(np.ascontiguousarray(a), (256, 192), interpolation=cv2.INTER_AREA)


def peaks(h):   # [K,48,64] -> list of px (x, y)
    out_ = []
    for k in range(h.shape[0]):
        r_, c_ = divmod(int(torch.argmax(h[k])), h.shape[-1])
        out_.append(((c_ + 0.5) * rta.STRIDE - 0.5, (r_ + 0.5) * rta.STRIDE - 0.5))
    return out_


cands = []
for ep_i, ep in enumerate(base._episodes):
    rp, _, _ = base._paths(ep)
    kp, vis = rta.target_labels(ROOT, str(Path(rp).parents[3]), int(ep["episode_index"]), [int(ep.get("start", 0))])
    if bool(vis.any()):
        cands.append(ep_i)
pick = [cands[int(i)] for i in np.linspace(0, len(cands) - 1, min(N, len(cands)))]
clips, meta = [], []
for j, ep_i in enumerate(pick):
    ep = base._episodes[ep_i]
    rgb_path, render_path, _ = base._paths(ep)
    state, _ = base._arrays(ep_i)
    st0 = int(ep.get("start", 0))
    t = st0 + max(0, (len(state) - st0) // 3)
    frames = [min(f, len(state) - 1) for f in range(t, t + base._chunk_length + 1, base._ratio)]
    gt_rgb, gt_ren = base._decode(rgb_path, frames), base._decode(render_path, frames)      # [F,C,H,W]
    rgb_u8 = (gt_rgb[:1] * 255).clamp(0, 255).to(torch.uint8)
    ren_u8 = (gt_ren[:1] * 255).clamp(0, 255).to(torch.uint8)
    lab_kp, lab_vis = rta.target_labels(ROOT, str(Path(rgb_path).parents[3]), int(ep["episode_index"]), frames)
    CAP.clear()
    with torch.inference_mode():
        smp = model.generate_samples_from_batch(pack([transform(live_sample(rgb_u8, ren_u8, state[t], ep["caption"]), resolution)]),
                                                guidance=3.0, seed=[j], num_steps=4, shift=SHIFT, has_negative_prompt=False)
        lats = smp["vision_all"][0]
        dec = []
        for lat in lats:
            v = model.decode(lat[None] if lat.dim() == 4 else lat).squeeze(0).float().cpu()          # [C,T,H,W]
            v = (v.clamp(-1, 1) + 1) / 2 if v.min() < -0.01 else v.clamp(0, 1)
            dec.append(v.permute(1, 0, 2, 3))                                                       # [T,C,H,W]
    heat = torch.stack(CAP[-2:]).mean(0)[:, :, :, :] if len(CAP) >= 2 else CAP[-1]                  # [Tl,K,48,64]
    pred_ren = dec[-1]                                                                              # render item = last
    gt_ren_lb = oard.letterbox(gt_ren, 192, 256)
    F_ = min(len(frames), pred_ren.shape[0])
    row_frames, errs = [], []
    for f in range(F_):
        tl = 0 if f == 0 else min((f + 3) // 4, heat.shape[0] - 1)
        h = heat[tl]
        a = to_bgr(gt_rgb[f])
        b = to_bgr(gt_ren_lb[f]).copy()
        c = to_bgr(pred_ren[f]).copy()
        hm = torch.sigmoid(h).max(0).values if MODE == "mask" else h.max(0).values
        hm = cv2.resize(((hm - hm.min()) / (hm.max() - hm.min() + 1e-6)).numpy(), (256, 192))
        c[:, :, 2] = np.clip(c[:, :, 2] * 0.55 + hm * 255 * 0.75, 0, 255).astype(np.uint8)
        if MODE == "mask":
            lm = (lab_kp[f].numpy() > 0.5).astype(np.uint8)
            cnts, _ = cv2.findContours(cv2.resize(lm, (256, 192), interpolation=cv2.INTER_NEAREST), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(b, cnts, -1, (0, 255, 0), 1)
            cv2.drawContours(c, cnts, -1, (0, 255, 0), 1)
            pm = (torch.sigmoid(h[0]) > 0.5).numpy()
            u = (pm | (lab_kp[f].numpy() > 0.5)).sum()
            if u:
                errs.append(float((pm & (lab_kp[f].numpy() > 0.5)).sum() / u))
        else:
            for k, (x, y) in enumerate(peaks(h)):
                cv2.circle(c, (int(x), int(y)), 3, (0, 0, 255), -1)
                if bool(lab_vis[f, k]):
                    lp = lab_kp[f, k].numpy()
                    cv2.circle(b, (int(lp[0]), int(lp[1])), 3, (0, 255, 0), -1)
                    cv2.circle(c, (int(lp[0]), int(lp[1])), 4, (0, 255, 0), 1)
                    errs.append(float(np.hypot(x - lp[0], y - lp[1])))
        row_frames.append(np.concatenate([a, b, c], 1))
    clips.append(np.stack(row_frames))
    m = {"set": Path(rgb_path).parents[3].name, "episode": int(ep["episode_index"]), "frame": t, "caption": ep["caption"],
         "head_calls": len(CAP), ("iou_mean" if MODE == "mask" else "err_px_mean"): float(np.mean(errs)) if errs else None}
    meta.append(m)
    print(f"[tgt-video] {j}: {json.dumps(m)}", flush=True)
L = min(c.shape[0] for c in clips)
np.savez_compressed(out / "clip.npz", frames=np.stack([c[:L] for c in clips]))
json.dump({"run": run_dir.name, "iter": it, "mode": MODE, "samples": meta}, open(out / "meta.json", "w"), indent=1)
print(f"TGT_VIDEO_DONE {out}", flush=True)
