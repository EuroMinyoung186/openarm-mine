# rj 11-27 (user "reasoner 부분에 rgb 현재 장면 이미지 + rgb 위 물체 박스 텍스트"): give the reasoner (Qwen3-VL und tower)
# the current rgb frame as image tokens, the way Qwen3-VL itself takes an image.
# rj 11-30 (user "더 맞는 세팅으로"): the three simplifications of the 11-27 version are gone --
#   positions  the image pads get Qwen3-VL's (t, h, w) mRoPE grid (get_rope_index: st + (0, row, col), the text after
#              them restarts at max + 1) instead of text positions             -> qwen_image_positions (packer)
#   deepstack  the ViT's deepstack features (layers 8 / 16 / 24) are added to the und hidden states at the image rows
#              after decoder layers 0 / 1 / 2, as Qwen3VLTextModel does          -> set_deepstack / apply_deepstack
#   CFG        only the task text is dropped: the image and the object boxes are observations (the ActionDiT arms serve
#              "text-only drop, vision kept"), so the empty-caption prompt keeps both, in training and inference
# and, for correctness under this recipe:
#   * the ViT runs inside the network forward (FSDP2 root: its weights are gathered there), not in the model step;
#   * the und K/V cache (throughput patch Y1, keyed by token ids) is off while images are in the prompt -- the
#     image pad ids are the same for every image, so a cached prompt would hand back another frame's K/V.
# Flow:
#   data worker : patchify the frame, insert <|vision_start|> <|image_pad|> x N <|vision_end|> after "<|im_start|>user\n"
#   model       : stash_image_inputs -> net._rj_pv / net._rj_grid (no compute)
#   network     : _encode_text runs the frozen ViT (no grad) and scatters its features into the <|image_pad|> rows;
#                 after packing, set_deepstack marks the image rows of the und stream for the layer loop
# The ViT weights are not in the Cosmos3-Nano checkpoint: load_visual_weights() reads the model.visual.* tensors of
# Qwen/Qwen3-VL-8B-Instruct from the HF cache (HF_HOME), FSDP-sharded (DTensor) parameters included.
import json
import os

import numpy as np
import torch

IMAGE_PAD_ID = 151655      # Qwen3-VL-8B-Instruct.json image_token_id
VISION_START_ID = 151652
VISION_END_ID = 151653
IM_START_ID = 151644
USER_ID = 872              # "user"
NL_ID = 198                # "\n"
PATCH, TEMPORAL, MERGE = 16, 2, 2
MEAN = STD = 0.5
HF_REPO = os.environ.get("RJ_REASONER_HF", "Qwen/Qwen3-VL-8B-Instruct")


def patchify(img_chw_u8: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """uint8 [3,H,W] -> (pixel_values [N, 3*2*16*16] float32, grid_thw [1,3] long), HF Qwen2-VL image layout.
    H, W are snapped to multiples of 32 (192 x 256 already is)."""
    x = img_chw_u8.float() / 255.0
    c, h, w = x.shape
    f = PATCH * MERGE
    nh, nw = max(f, round(h / f) * f), max(f, round(w / f) * f)
    if (nh, nw) != (h, w):
        x = torch.nn.functional.interpolate(x[None], size=(nh, nw), mode="bicubic", align_corners=False)[0]
    x = ((x - MEAN) / STD).numpy()
    x = np.stack([x] * TEMPORAL)                                         # [2,3,H,W]  (one image = 2 equal frames)
    gt, gh, gw = 1, nh // PATCH, nw // PATCH
    p = x.reshape(gt, TEMPORAL, c, gh // MERGE, MERGE, PATCH, gw // MERGE, MERGE, PATCH)
    p = p.transpose(0, 3, 6, 4, 7, 2, 1, 5, 8).reshape(gt * gh * gw, c * TEMPORAL * PATCH * PATCH)
    return torch.from_numpy(np.ascontiguousarray(p)).float(), torch.tensor([[gt, gh, gw]], dtype=torch.long)


def n_image_tokens(grid_thw: torch.Tensor) -> int:
    t, h, w = (int(v) for v in grid_thw.reshape(-1, 3)[0])
    return t * h * w // (MERGE * MERGE)


def insert_image_tokens(ids: list[int], n: int) -> list[int]:
    """put <|vision_start|> <|image_pad|> x n <|vision_end|> right after the first "<|im_start|>user\\n" (else at 0)."""
    pos = 0
    for j in range(len(ids) - 2):
        if ids[j] == IM_START_ID and ids[j + 1] == USER_ID and ids[j + 2] == NL_ID:
            pos = j + 3
            break
    return ids[:pos] + [VISION_START_ID] + [IMAGE_PAD_ID] * n + [VISION_END_ID] + ids[pos:]


def image_grid_hw(n: int) -> tuple[int, int]:
    """merged (rows, cols) of an n-token image: RJ_REASONER_GRID="h,w" or the 3:4 frame (192 x 256 -> 6 x 8)."""
    g = os.environ.get("RJ_REASONER_GRID")
    if g:
        gh, gw = (int(v) for v in g.split(","))
    else:
        gh = max(1, int(round((n * 0.75) ** 0.5)))
        gw = n // gh
    assert gh * gw == n, f"[rj-reasoner] {n} image tokens do not form a {gh} x {gw} grid (set RJ_REASONER_GRID)"
    return gh, gw


def qwen_image_positions(span_ids: list[int], pos: torch.Tensor, next_offset):
    """Qwen3-VL mRoPE for the image pad runs of one packed text span (get_rope_index): a run starting where text would
    have position st gets (st, st + row, st + col) on the (t, h, w) axes; the tokens after it restart at
    st + max(rows, cols). pos: [3, L] text positions of the span (all axes equal); returns (pos, next_offset)."""
    if IMAGE_PAD_ID not in span_ids:
        return pos, next_offset
    pos = pos.clone()
    j, L = 0, len(span_ids)
    while j < L:
        if span_ids[j] != IMAGE_PAD_ID:
            j += 1
            continue
        k = j
        while k < L and span_ids[k] == IMAGE_PAD_ID:
            k += 1
        n = k - j
        gh, gw = image_grid_hw(n)
        st = pos[0, j].clone()
        r = torch.arange(n) // gw
        c = torch.arange(n) % gw
        pos[0, j:k] = st
        pos[1, j:k] = st + r.to(pos.dtype)
        pos[2, j:k] = st + c.to(pos.dtype)
        delta = max(gh, gw) - n                          # text after the run: st + max(gh, gw) instead of st + n
        pos[:, k:] += delta
        next_offset = next_offset + delta
        j = k
    return pos, next_offset


def boxes_text(objs: list[dict], where: str = "current image") -> str:
    """[{label, bbox_2d (0..1000 ints, x1 y1 x2 y2)}] -> one sentence appended to the task caption."""
    if not objs:
        return ""
    return f" Objects in the {where} (x1, y1, x2, y2 on a 0-1000 grid): " + "; ".join(
        f"{o['label']} [{', '.join(str(int(v)) for v in o['bbox_2d'])}]" for o in objs) + "."


def crop_boxes(objs: list[dict], prm: dict | None, height: int, width: int) -> list[dict]:
    """the rgb train aug's resized crop (image_aug: window i, j, h, w of the H x W frame -> H x W) applied to 0-1000
    boxes, clipped; a box that leaves the window is dropped. prm None = no crop."""
    if not prm or not objs:
        return objs
    i, j, h, w = (float(prm[k]) for k in ("i", "j", "h", "w"))
    out = []
    for o in objs:
        x1, y1, x2, y2 = (float(v) for v in o["bbox_2d"])
        X = [((x / 1000.0 * width) - j) / w * 1000.0 for x in (x1, x2)]
        Y = [((y / 1000.0 * height) - i) / h * 1000.0 for y in (y1, y2)]
        X = [min(1000.0, max(0.0, v)) for v in X]
        Y = [min(1000.0, max(0.0, v)) for v in Y]
        if X[1] - X[0] < 1.0 or Y[1] - Y[0] < 1.0:
            continue
        out.append({**o, "bbox_2d": [int(round(X[0])), int(round(Y[0])), int(round(X[1])), int(round(Y[1]))]})
    return out


def _box_key(path: str) -> str:
    return path.strip("/").replace("/", "__")


def boxes_for(boxes_root: str, lerobot_root: str, episode_index: int, frame: int) -> list[dict]:
    """boxes file = <boxes_root>/<lerobot root with / -> __>/episode_XXXXXX.json, the root as the index names it (the
    Slurm path; MLXP pods recreate it with links) or its realpath. {"stride": s, "frames": [[{label, bbox_2d}], ...]}
    (list entry i = video frame i * stride)."""
    f = None
    for root in (os.path.abspath(lerobot_root), os.path.realpath(lerobot_root)):
        cand = os.path.join(boxes_root, _box_key(root), f"episode_{episode_index:06d}.json")
        if os.path.exists(cand):
            f = cand
            break
    if f is None:
        return []
    d = json.load(open(f))
    s = int(d.get("stride", 1))
    fr = d.get("frames", [])
    return fr[min(frame // s, len(fr) - 1)] if fr else []


def load_visual_weights(causal_lm, repo: str = HF_REPO) -> int:
    """copy model.visual.* of the HF Qwen3-VL checkpoint into causal_lm.visual (plain or FSDP2 DTensor params);
    freeze it. Returns #tensors."""
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    assert hasattr(causal_lm, "visual"), "build the reasoner with include_visual=True (OA_REASONER_RGB=1)"
    idx = json.load(open(hf_hub_download(repo, "model.safetensors.index.json")))["weight_map"]
    shards = sorted({v for k, v in idx.items() if k.startswith("model.visual.")})
    sd = {}
    for s in shards:
        part = load_file(hf_hub_download(repo, s))
        sd.update({k[len("model.visual."):]: t for k, t in part.items() if k.startswith("model.visual.")})
    vis = causal_lm.visual
    own = dict(vis.state_dict())
    missing = sorted(set(own) - set(sd))
    unexpected = sorted(set(sd) - set(own))
    assert not unexpected, f"unexpected visual keys: {unexpected[:5]}"
    assert not missing, f"missing visual keys: {missing[:5]}"
    try:
        from torch.distributed.tensor import DTensor
    except ImportError:  # pragma: no cover
        DTensor = ()
    if any(isinstance(v, DTensor) for v in own.values()):
        from torch.distributed.checkpoint.state_dict import StateDictOptions, set_model_state_dict
        set_model_state_dict(vis, sd, options=StateDictOptions(full_state_dict=True, strict=True))
    else:
        vis.load_state_dict(sd, strict=True)
    for p in vis.parameters():
        p.requires_grad_(False)
    vis.eval()
    return len(sd)


def stash_image_inputs(net, data_batch: dict) -> None:
    """model side: hand this batch's reasoner patches to the network (computed in its forward)."""
    pv = data_batch.get("reasoner_pixel_values")
    if pv is None:
        net._rj_pv = net._rj_grid = None
        return
    net._rj_pv = [x.reshape(-1, x.shape[-1]) for x in (pv if isinstance(pv, (list, tuple)) else [pv[i] for i in range(len(pv))])]
    g = data_batch["reasoner_image_grid_thw"]
    net._rj_grid = [x.reshape(-1, 3) for x in (g if isinstance(g, (list, tuple)) else [g[i] for i in range(len(g))])]


@torch.no_grad()
def _image_features(net):
    from cosmos_framework.model.generator.reasoner.qwen3_vl.utils import get_image_features
    lm = net.language_model
    if not getattr(lm, "_rj_visual_loaded", False):
        n = load_visual_weights(lm)
        lm._rj_visual_loaded = True
        print(f"[rj-reasoner] loaded {n} Qwen3-VL visual tensors from {HF_REPO}", flush=True)
    p0 = next(lm.visual.parameters())
    dev, dt = p0.device, (p0.to_local().dtype if hasattr(p0, "to_local") else p0.dtype)
    embeds, deepstack = get_image_features(lm, torch.cat(net._rj_pv).to(dev, dt), torch.cat(net._rj_grid).to(dev))
    return torch.cat(list(embeds), 0), list(deepstack)                     # [sum N_tokens, hidden], 3 x same


def scatter_image_features(net, text_ids: torch.Tensor, text_emb: torch.Tensor) -> torch.Tensor:
    """inside the network forward: rows of <|image_pad|> in the packed text ids <- ViT features (the same images packed
    rep times when cond + uncond share a pack); keeps the pad mask + deepstack features for set_deepstack."""
    net._rj_pad_mask = net._rj_ds_feats = None
    if getattr(net, "_rj_pv", None) is None:
        return text_emb
    mask = text_ids == IMAGE_PAD_ID
    n = int(mask.sum())
    if n == 0:
        return text_emb
    feats, ds = _image_features(net)
    if n % feats.shape[0] != 0:
        raise RuntimeError(f"[rj-reasoner] {n} <|image_pad|> rows vs {feats.shape[0]} image features")
    rep = n // feats.shape[0]
    out = text_emb.clone()
    out[mask] = feats.repeat(rep, 1).to(out.dtype)
    net._rj_pad_mask = mask
    net._rj_ds_feats = [d.repeat(rep, 1).to(out.dtype) for d in ds]
    return out


def set_deepstack(net, packed_seq, input_pack: dict) -> None:
    """after packing: the image rows of the und (causal) stream + the deepstack features, for the layer loop."""
    tm = net.language_model.model
    tm._rj_ds = None
    mask = getattr(net, "_rj_pad_mask", None)
    if mask is None or not getattr(net, "_rj_ds_feats", None):
        return
    if input_pack.get("is_sharded", False):
        raise RuntimeError("[rj-reasoner] deepstack under a sequence-sharded pack is not supported")
    ci = input_pack["_causal_indices"]
    full = torch.zeros(int(packed_seq.sequence_length), dtype=torch.bool, device=mask.device)
    full[packed_seq.text_indexes[mask]] = True
    und_rows = input_pack["causal_seq"].shape[0]
    und_mask = torch.zeros(und_rows, dtype=torch.bool, device=mask.device)
    und_mask[: ci.shape[0]] = full[ci]
    if int(und_mask.sum()) != int(mask.sum()):
        raise RuntimeError(f"[rj-reasoner] {int(und_mask.sum())} image rows in the und stream vs {int(mask.sum())} pads")
    tm._rj_ds = (und_mask, net._rj_ds_feats)


def apply_deepstack(text_model, hidden_states: dict, layer_idx: int, und_kv_mode) -> None:
    """layer loop: und hidden states at the image rows += deepstack[layer_idx] (layers 0..len-1), as Qwen3VLTextModel."""
    ds = getattr(text_model, "_rj_ds", None)
    if ds is None or layer_idx >= len(ds[1]) or und_kv_mode == "cached":
        return
    from cosmos_framework.data.generator.sequence_packing.runtime import get_und_seq, set_und_seq
    u = get_und_seq(hidden_states).clone()
    u[ds[0]] = u[ds[0]] + ds[1][layer_idx].to(u.dtype)
    set_und_seq(hidden_states, u)
