# rj 11-27 (user "reasoner 부분에 rgb 현재 장면 이미지 + rgb 위 물체 박스 텍스트"): give the reasoner (Qwen3-VL und tower)
# the current rgb frame as image tokens, the way Qwen3-VL itself takes an image:
#   data worker  : patchify the frame (Qwen2/3-VL layout), insert <|vision_start|> <|image_pad|> x N <|vision_end|> into the
#                  tokenized prompt right after "<|im_start|>user\n"            -> reasoner_pixel_values / _grid_thw
#   model        : run the (frozen) Qwen3-VL ViT on those patches once per step  -> stash on the network
#   network      : _encode_text scatters the ViT features into the rows of the <|image_pad|> ids
# Position ids stay the text ones (the unified 3D mRoPE gives und tokens t = h = w = index) and the ViT's deepstack
# features are not injected -- both are simplifications against stock Qwen3-VL, listed in rj/reasoner/README.md.
# The ViT weights are not in the Cosmos3-Nano checkpoint: load_visual_weights() reads the model.visual.* tensors of
# Qwen/Qwen3-VL-8B-Instruct from the HF hub (only the shards that hold them).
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


def boxes_text(objs: list[dict]) -> str:
    """[{label, bbox_2d (0..1000 ints, x1 y1 x2 y2)}] -> one sentence appended to the task caption."""
    if not objs:
        return ""
    return " Objects in the current image (x1, y1, x2, y2 on a 0-1000 grid): " + "; ".join(
        f"{o['label']} [{', '.join(str(int(v)) for v in o['bbox_2d'])}]" for o in objs) + "."


def boxes_for(boxes_root: str, lerobot_root: str, episode_index: int, frame: int) -> list[dict]:
    """boxes file = <boxes_root>/<realpath(lerobot root) with / -> __>/episode_XXXXXX.json
    {"stride": s, "frames": [[{label, bbox_2d}, ...], ...]} (frame i of the list = video frame i * stride)."""
    key = os.path.realpath(lerobot_root).strip("/").replace("/", "__")
    f = os.path.join(boxes_root, key, f"episode_{episode_index:06d}.json")
    if not os.path.exists(f):
        return []
    d = json.load(open(f))
    s = int(d.get("stride", 1))
    fr = d.get("frames", [])
    return fr[min(frame // s, len(fr) - 1)] if fr else []


def load_visual_weights(causal_lm, repo: str = HF_REPO) -> int:
    """copy model.visual.* of the HF Qwen3-VL checkpoint into causal_lm.visual; freeze it. Returns #tensors."""
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    assert hasattr(causal_lm, "visual"), "build the reasoner with include_visual=True (OA_REASONER_RGB=1)"
    idx = json.load(open(hf_hub_download(repo, "model.safetensors.index.json")))["weight_map"]
    shards = sorted({v for k, v in idx.items() if k.startswith("model.visual.")})
    sd = {}
    for s in shards:
        part = load_file(hf_hub_download(repo, s))
        sd.update({k[len("model.visual."):]: t for k, t in part.items() if k.startswith("model.visual.")})
    missing, unexpected = causal_lm.visual.load_state_dict(sd, strict=False)
    assert not unexpected, f"unexpected visual keys: {unexpected[:5]}"
    assert not missing, f"missing visual keys: {missing[:5]}"
    for p in causal_lm.visual.parameters():
        p.requires_grad_(False)
    causal_lm.visual.eval()
    return len(sd)


@torch.no_grad()
def stash_image_features(net, data_batch: dict) -> None:
    """ViT features of this batch's reasoner images, in sample order, onto net._rj_und_image_feats (or None)."""
    pv = data_batch.get("reasoner_pixel_values")
    if pv is None:
        net._rj_und_image_feats = None
        return
    from cosmos_framework.model.generator.reasoner.qwen3_vl.utils import get_image_features
    lm = net.language_model
    if not getattr(lm, "_rj_visual_loaded", False):
        n = load_visual_weights(lm)
        lm._rj_visual_loaded = True
        print(f"[rj-reasoner] loaded {n} Qwen3-VL visual tensors from {HF_REPO}", flush=True)
    pvs = [x.reshape(-1, x.shape[-1]) for x in (pv if isinstance(pv, (list, tuple)) else [pv[i] for i in range(len(pv))])]
    g = data_batch["reasoner_image_grid_thw"]
    gs = [x.reshape(-1, 3) for x in (g if isinstance(g, (list, tuple)) else [g[i] for i in range(len(g))])]
    dev = next(lm.visual.parameters()).device
    dt = next(lm.visual.parameters()).dtype
    embeds, _deepstack = get_image_features(lm, torch.cat(pvs).to(dev, dt), torch.cat(gs).to(dev))
    net._rj_und_image_feats = torch.cat(list(embeds), 0)                # [sum N_tokens, hidden]


def scatter_image_features(net, text_ids: torch.Tensor, text_emb: torch.Tensor) -> torch.Tensor:
    """rows of <|image_pad|> in the packed text ids <- the stashed ViT features (CFG: cond rows only carry pads)."""
    feats = getattr(net, "_rj_und_image_feats", None)
    if feats is None:
        return text_emb
    mask = text_ids == IMAGE_PAD_ID
    n = int(mask.sum())
    if n == 0:
        return text_emb
    if n % feats.shape[0] != 0:
        raise RuntimeError(f"[rj-reasoner] {n} <|image_pad|> rows vs {feats.shape[0]} image features")
    rep = n // feats.shape[0]                                               # the same images packed rep times
    out = text_emb.clone()
    out[mask] = feats.repeat(rep, 1).to(out.dtype)
    return out
