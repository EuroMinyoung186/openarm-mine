"""rj 12-03 (user "instruction 에서 snack box 에 해당하는 애 ... text 랑 영상이랑 attention map", "rgb only 랑 render 버전에서
render 와의 attention map 그리고 rgb 와의 attention map", "시작 화면으로 attention map"): where the vision tokens of one
RLDX-2 OpenArm checkpoint look in the INSTRUCTION, per text token.

attention.two_way_attention is wrapped as in rj/attn_rgb_render.py (vwam_rj): for every layer of every denoise step the
gen (vision) queries' softmax over all keys is recomputed (RoPE already in q/k), heads averaged, and the gen -> und block
[Ng, N_und] is kept (the und keys are the reasoner's text tokens). The text tokens are decoded with the model's own
vlm_tokenizer from batch["text_token_ids"], so the "snack" / "box" positions are found by text, not guessed.
Two input modes, both built exactly like training / the policy server:
  data:  the run's own dataloader (split test, no dropout), windows whose caption contains MATCH (default "snack box"),
         one window per episode, N windows; rgb (+ render) clips from the data.
  live:  PNG frames (e.g. the real-robot start frames, 256x192 RGB) + a caption, served like rj/policy_server_openarm.py
         live_sample (centre 0.9 crop, the frame repeated over the clip); the state prefix is the one of the first
         data window with the same caption (the real robot's state is not in the videos).
Per input: <out>/<tag>_<k>.npz = und_attn [S, L, Ng, N_und] fp16, tokens (decoded), token_ids, ng, n_rgb, n_render,
rgb / render uint8 [T,H,W,3], caption.
    python rj/attn_text.py <run dir> <iter> <out dir> data [N=6] [MATCH="snack box"]
    python rj/attn_text.py <run dir> <iter> <out dir> live <png list file> "<caption>"
"""
import os  # noqa: I001

os.environ["RJ_RETURN_ALL_VISION"] = "1"
from cosmos_framework.inference.common.init import init_script  # noqa: E402

init_script()

import copy  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch._dynamo  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

torch._dynamo.config.disable = True

from cosmos_framework.data.generator.action.datasets import openarm_render_dataset as oard  # noqa: E402
from cosmos_framework.data.generator.action.image_aug import apply_cosmos_image_aug_eval  # noqa: E402
from cosmos_framework.data.generator.joint_dataloader import PackingDataLoader, custom_collate_fn  # noqa: E402
from cosmos_framework.inference.args import OmniSetupOverrides  # noqa: E402
from cosmos_framework.inference.common.init import init_output_dir  # noqa: E402
from cosmos_framework.inference.inference import OmniInference  # noqa: E402
from cosmos_framework.model.generator.mot import attention as ATT  # noqa: E402
from cosmos_framework.scripts.action_policy_server_utils import (  # noqa: E402
    disable_runtime_ema_for_frozen_config,
    maybe_init_distributed,
)
from cosmos_framework.utils.lazy_config import instantiate  # noqa: E402

run_dir, it, out_dir, MODE = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
STEPS = 4
out_dir.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------------------------------------ attention capture
CAP = {"on": False, "calls": []}
_orig = ATT.two_way_attention


def _wrapped(pq, pk, pv, packed_key_states_normalized=None):
    out = _orig(pq, pk, pv, packed_key_states_normalized=packed_key_states_normalized)
    if CAP["on"]:
        with torch.no_grad():
            kn = packed_key_states_normalized if packed_key_states_normalized is not None else pk
            fq, _ = ATT.get_full_only_seq(pq)                        # [Ng, H, D]  gen queries
            ka = ATT.get_all_seq(kn)                                 # [Na, H, D]  every key of the sample
            ng, na = fq.shape[0], ka.shape[0]
            hq, hk = fq.shape[1], ka.shape[1]
            k = ka.repeat_interleave(hq // hk, dim=1) if hk != hq else ka
            lg = torch.einsum("qhd,khd->hqk", fq.float(), k.float()) * (fq.shape[-1] ** -0.5)
            a = torch.softmax(lg, dim=-1).mean(0)                    # [Ng, Na]
            CAP["calls"].append({"und": a[:, :na - ng].half().cpu(), "ng": ng, "na": na})
    return out


ATT.two_way_attention = _wrapped

# ------------------------------------------------------------------------------------------------ model
ckpt = run_dir / "checkpoints" / f"iter_{it:09d}"
maybe_init_distributed()
ov = OmniSetupOverrides.model_validate({"checkpoint_path": str(ckpt), "config_file": str(run_dir / "config.yaml")})
ov.output_dir = Path(f"/tmp/minyoung_attn_text_{run_dir.name}_{it}")
ov.guardrails = False
setup = disable_runtime_ema_for_frozen_config(ov.build_setup())
init_output_dir(setup.output_dir)
model = OmniInference.create(setup).model.eval()
_rf = model.config.rectified_flow_training_config
_sh = _rf.get("shift") if hasattr(_rf, "get") else getattr(_rf, "shift", None)
SHIFT = float(_sh["256"] if hasattr(_sh, "keys") else _sh)
TOK = model.vlm_tokenizer
print(f"[attn-text] loaded {ckpt} shift={SHIFT}", flush=True)

cfg = OmegaConf.load(run_dir / "config.yaml")


def clip_u8(x):
    while isinstance(x, (list, tuple)):
        x = x[0]
    x = x if x.dim() == 4 else x.squeeze(0)                         # [C,T,H,W] uint8 on the bucket canvas
    return x[:, :, :192, :256].permute(1, 2, 3, 0).cpu().numpy().astype(np.uint8)


def text_ids(batch):
    t = batch["text_token_ids"]
    while isinstance(t, (list, tuple)):
        t = t[0]
    return [int(v) for v in t.reshape(-1).tolist()]


def caption_of(batch):
    c = batch.get("ai_caption")
    while isinstance(c, (list, tuple)) and c:
        c = c[0]
    return str(c)


def run_one(batch, tag, k):
    rgb = clip_u8(batch["video"][0])
    ren = clip_u8(batch["render_video"][0]) if batch.get("render_video") is not None else None
    ids = text_ids(batch)
    CAP["calls"].clear()
    CAP["on"] = True
    with torch.inference_mode():
        model.generate_samples_from_batch(batch, guidance=1.0, seed=[k], num_steps=STEPS, shift=SHIFT,
                                          has_negative_prompt=False)
    CAP["on"] = False
    calls = CAP["calls"]
    L = len(calls) // STEPS
    und = torch.stack([torch.stack([c["und"] for c in calls[s * L:(s + 1) * L]]) for s in range(STEPS)])  # [S,L,Ng,Nu]
    nu, ng = und.shape[-1], calls[-1]["ng"]
    lat = lambda T: (T - 1) // 4 + 1   # noqa: E731
    n_rgb = lat(rgb.shape[0]) * 48
    n_ren = (lat(ren.shape[0]) * 48) if ren is not None else 0
    toks = TOK.convert_ids_to_tokens(ids)
    if k == 0:
        print(f"[attn-text]{tag} layers {L}, Ng {ng} (rgb {n_rgb} + render {n_ren}), und keys {nu}, text tokens {len(ids)}",
              flush=True)
        print(f"[attn-text]{tag} tokens: {toks}", flush=True)
    np.savez_compressed(out_dir / f"{tag}_{k}.npz", und_attn=und.numpy(), tokens=np.array(toks), token_ids=np.array(ids),
                        ng=ng, n_rgb=n_rgb, n_render=n_ren, rgb=rgb, render=(ren if ren is not None else np.zeros(0)),
                        caption=caption_of(batch))
    print(f"[attn-text]{tag} {k} saved ({caption_of(batch)})", flush=True)


def data_loader():
    dl = copy.deepcopy(cfg.dataloader_train)
    ds = dl.dataloader.datasets.openarm.dataset
    ds.split, ds.cfg_dropout_rate, ds.iterable_shuffle = "test", 0.0, True
    dl.dataloader.num_workers, dl.dataloader.prefetch_factor, dl.dataloader.persistent_workers = 2, 2, False
    dl.max_samples_per_batch = 1
    return instantiate(dl)


def data_windows(n, match):
    seen = set()
    for batch in data_loader():
        cap = caption_of(batch)
        if match not in cap:
            continue
        key = (cap, int(batch["video"][0][0].float().mean().item() * 1000))   # one window per clip look (~episode)
        if key in seen:
            continue
        seen.add(key)
        yield batch
        if len(seen) >= n:
            return


if MODE == "data":
    N = int(sys.argv[5]) if len(sys.argv) > 5 else 6
    MATCH = sys.argv[6] if len(sys.argv) > 6 else "snack box"
    for k, b in enumerate(data_windows(N, MATCH)):
        run_one(b, "data", k)
elif MODE == "live":
    pngs = [p.strip() for p in open(sys.argv[5]) if p.strip()]
    CAPTION = sys.argv[6]
    dsc = copy.deepcopy(cfg.dataloader_train.dataloader.datasets.openarm.dataset)
    dsc.split, dsc.cfg_dropout_rate, dsc.iterable_shuffle = "test", 0.0, False
    sft = instantiate(dsc)
    base, transform, resolution = sft._dataset, sft._transform, sft._resolution
    T_CLIP = base._chunk_length // base._ratio + 1
    state = None
    if base._state_prefix:   # the state prefix of the first data window with this caption (normalised already)
        for b in data_windows(1, CAPTION.rstrip(".")):
            st = b.get("history_action")
            while isinstance(st, (list, tuple)):
                st = st[0]
            state = st.reshape(1, -1)[:, :28].float().cpu() if st is not None else None
        print(f"[attn-text] live state prefix from data: {None if state is None else state.shape}", flush=True)
    for k, p in enumerate(pngs):
        img = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
        rgb = apply_cosmos_image_aug_eval(torch.from_numpy(img).permute(2, 0, 1)[None], do_crop=True)
        s = {"ai_caption": CAPTION,
             "video": rgb.expand(T_CLIP, -1, -1, -1).permute(1, 0, 2, 3).contiguous(),
             "action": torch.zeros(base._chunk_length, 28),
             "conditioning_fps": torch.tensor(base._fps / base._ratio, dtype=torch.float32),
             "conditioning_fps_action": torch.tensor(base._fps, dtype=torch.float32),
             "video_freq_ratio": torch.tensor(base._ratio, dtype=torch.long),
             "num_history_video_latents": torch.tensor(0, dtype=torch.long),
             "strict_history_video_latents": torch.tensor(0, dtype=torch.long),
             "mode": base._mode, "domain_id": torch.tensor(base._domain_id, dtype=torch.long),
             "viewpoint": "ego_view", "idle_frames": torch.tensor(0, dtype=torch.long),
             "additional_view_description": oard._VIEW_DESCRIPTION}
        assert not base._use_render, "live mode: rgb-only runs (no robot render for the real frames)"
        if base._state_prefix and state is not None:
            s["history_action"] = state
        items = [transform(s, resolution)]
        batch = custom_collate_fn(items)
        out = {}
        for kk, v in batch.items():
            if isinstance(v, list) and kk in PackingDataLoader._MULTI_ITEM_KEYS:
                vv = v[0] if isinstance(v[0], list) else v[0:1]
            elif isinstance(v, list):
                vv = v[0]
            elif torch.is_tensor(v):
                vv = v[0:1]
            else:
                vv = v
            if kk in PackingDataLoader._FLATTEN_LIST_KEYS and isinstance(vv, list):
                out.setdefault(kk, []).extend(vv)
            else:
                out.setdefault(kk, []).append(vv)
        out.setdefault("dataset_name", []).append("action_openarm")
        run_one(out, "live", k)
print("ATTN_TEXT_DONE", flush=True)
