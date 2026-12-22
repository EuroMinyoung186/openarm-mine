"""rj 12-13 (user "attention map 로봇 잘 잡아내나 볼래? real에서도?"): where do the ACTION tokens look in the image?
For one sim-only run: server-style generation (current rgb, centre 0.9 crop, + current robot render, state prefix) on
N sim test windows and N real v3 frames; the action expert's cross attention onto the backbone gen tokens is captured
(action_dit.action_joint_attention wrapped; softmax over the gen keys, heads and action tokens averaged) for every
call of the LAST denoising step, plus the share of the action query mass that goes to gen keys (vs action self / und).
Real frames also get a robot mask in the rgb camera from render_fit1 (MuJoCo render fitted to the ZED view, black
background), sent through the same centre crop as the rgb.
    python rj/attn_robot_1213.py <run dir> <iter> <out> [n=8]
Out: <out>/<run>/{sim,real}_w<j>.npz (attn [C, N_gen] fp16, frac_gen [C], rgb_in, ren_in, mask (real), meta).
"""
import os

from cosmos_framework.inference.common.init import init_script  # noqa: I001,E402

init_script()

import copy  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

import torch._dynamo  # noqa: E402

torch._dynamo.config.disable = True

from cosmos_framework.data.generator.action.datasets import openarm_render_dataset as oard  # noqa: E402
from cosmos_framework.data.generator.action.image_aug import apply_cosmos_image_aug_eval  # noqa: E402
from cosmos_framework.data.generator.joint_dataloader import PackingDataLoader, custom_collate_fn  # noqa: E402
from cosmos_framework.inference.args import OmniSetupOverrides  # noqa: E402
from cosmos_framework.inference.common.init import init_output_dir  # noqa: E402
from cosmos_framework.inference.inference import OmniInference  # noqa: E402
from cosmos_framework.model.generator.action_expert import action_dit as AD  # noqa: E402
from cosmos_framework.scripts.action_policy_server_utils import (  # noqa: E402
    disable_runtime_ema_for_frozen_config,
    maybe_init_distributed,
)
from cosmos_framework.utils.lazy_config import instantiate  # noqa: E402

run_dir, it, out_root = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])
N = int(sys.argv[4]) if len(sys.argv) > 4 else 8
V3_INDEX = "/rlwrld-unified-checkpoints/minyoung/vwam/openarm_index/oa_v5sq20_v3.json"
FIT1 = "/sjw_alinlab/home/minyoung/openarm_real_data/openarm_wam_v1/render_fit1/openarm_teleop_v3"

CAP = {"on": False, "calls": []}
_orig = AD.action_joint_attention


def _lse(q, k, cu_q, cu_k, i):   # q [Nq,H,D] k [Nk,Hkv,D] for sample i -> logits [H, nq, nk]
    qs, ks = q[cu_q[i]:cu_q[i + 1]].float(), k[cu_k[i]:cu_k[i + 1]].float()
    hq, hk = qs.shape[1], ks.shape[1]
    ks = ks.repeat_interleave(hq // hk, dim=1) if hk != hq else ks
    return torch.einsum("qhd,khd->hqk", qs, ks) * (qs.shape[-1] ** -0.5)


def _wrapped(q_act, k_act, v_act, gen_k, gen_v, und_k, und_v, **kw):
    out = _orig(q_act, k_act, v_act, gen_k, gen_v, und_k, und_v, **kw)
    if CAP["on"] and kw.get("include_cross", True):
        with torch.no_grad():
            cu_a, cu_g = kw["cu_seqlens_act"].tolist(), kw["cu_seqlens_gen"].tolist()
            cu_u = kw["cu_seqlens_und"].tolist() if kw.get("cu_seqlens_und") is not None else None
            per = []
            for i in range(len(cu_a) - 1):
                lg = _lse(q_act[0], gen_k[0], cu_a, cu_g, i)                    # [H, nq, ng]
                p = torch.softmax(lg, -1).mean((0, 1))                          # [ng]
                parts = [torch.logsumexp(lg, -1)]                               # [H, nq]
                if kw.get("include_self", True) and k_act is not None:
                    parts.append(torch.logsumexp(_lse(q_act[0], k_act[0], cu_a, cu_a, i), -1))
                if und_k is not None and cu_u is not None:
                    parts.append(torch.logsumexp(_lse(q_act[0], und_k[0], cu_a, cu_u, i), -1))
                tot = torch.logsumexp(torch.stack(parts), 0)
                frac = torch.exp(parts[0] - tot).mean()
                per.append((p.half().cpu(), float(frac)))
            CAP["calls"].append(per)
    return out


AD.action_joint_attention = _wrapped

ckpt = run_dir / "checkpoints" / f"iter_{it:09d}"
out = out_root / run_dir.name
out.mkdir(parents=True, exist_ok=True)
maybe_init_distributed()
ov = OmniSetupOverrides.model_validate({"checkpoint_path": str(ckpt), "config_file": str(run_dir / "config.yaml")})
ov.output_dir = Path(f"/tmp/minyoung_attnrobot_{run_dir.name}_{it}")
ov.guardrails = False
setup = disable_runtime_ema_for_frozen_config(ov.build_setup())
init_output_dir(setup.output_dir)
model = OmniInference.create(setup).model.eval()
_rf = model.config.rectified_flow_training_config
_sh = _rf.get("shift") if hasattr(_rf, "get") else getattr(_rf, "shift", None)
SHIFT = float(_sh["256"] if hasattr(_sh, "keys") else _sh)
print(f"[attn-robot] loaded {ckpt}", flush=True)

cfg = OmegaConf.load(run_dir / "config.yaml")
dsc = copy.deepcopy(cfg.dataloader_train.dataloader.datasets.openarm.dataset)
dsc.split, dsc.cfg_dropout_rate, dsc.iterable_shuffle = "test", 0.0, False
dsc.task_balance = None   # rj13 12-14: the eval sets have no "roll" tasks; the training balance asserts on them
sft = instantiate(dsc)
base, transform, resolution = sft._dataset, sft._transform, sft._resolution
T_CLIP = base._chunk_length // base._ratio + 1
rcfg = copy.deepcopy(cfg.dataloader_train.dataloader.datasets.openarm.dataset)       # real v3 episodes: paths only
rcfg.split, rcfg.cfg_dropout_rate, rcfg.iterable_shuffle = "train", 0.0, False
rcfg.task_balance = None   # rj13 12-14: the eval sets have no "roll" tasks; the training balance asserts on them
rcfg.index_path = V3_INDEX
rbase = instantiate(rcfg)._dataset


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


def live_sample(rgb, render_u8, state, caption):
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
    if base._state_prefix:   # the sim run's own state statistics, also for the real frames (as the policy server does)
        s["history_action"] = oard.quantile_normalize(torch.as_tensor(state, dtype=torch.float32)[None], *base._state_q)
    return s, r


def u8(x):
    x = x.float()
    x = x / 255.0 if x.max() > 1.5 else x
    return (x.clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)


def one(tag, j, ds, ep_i, t):
    ep = ds._episodes[ep_i]
    rgb_path, render_path, _ = ds._paths(ep)
    state, _ = ds._arrays(ep_i)
    t = min(t, len(state) - 1)
    rgb_u8 = (ds._decode(rgb_path, [t])[:1] * 255).clamp(0, 255).to(torch.uint8)
    ren_u8 = (ds._decode(render_path, [t])[:1] * 255).clamp(0, 255).to(torch.uint8)
    rgb_in = apply_cosmos_image_aug_eval(rgb_u8, do_crop=True)
    mask = np.zeros(0)
    if tag == "real":
        sub = Path(str(rgb_path)).parts[-5]
        mp = Path(FIT1) / sub / "videos" / "chunk-000" / "observation.images.render_ego_left" / Path(rgb_path).name
        if mp.exists():
            m_u8 = (ds._decode(mp, [t])[:1] * 255).clamp(0, 255).to(torch.uint8)
            m_in = apply_cosmos_image_aug_eval(m_u8, do_crop=True)
            mask = (u8(m_in.reshape(-1, *m_in.shape[-3:])[0]).max(-1) > 20).astype(np.uint8)
    smp, ren_lb = live_sample(rgb_in, ren_u8, state[t], ep["caption"])
    CAP["calls"].clear()
    CAP["on"] = True
    with torch.inference_mode():
        model.generate_samples_from_batch(pack([transform(smp, resolution)]), guidance=3.0, seed=[j], num_steps=4,
                                          shift=SHIFT, has_negative_prompt=False)
    CAP["on"] = False
    C = len(CAP["calls"]) // 4
    last = CAP["calls"][-C:]
    attn = np.stack([np.stack([p.numpy() for p, _ in c]).mean(0) for c in last])   # [C, N_gen] (samples averaged)
    frac = np.array([np.mean([f for _, f in c]) for c in last])
    np.savez_compressed(out / f"{tag}_w{j}.npz", attn=attn.astype(np.float16), frac_gen=frac,
                        rgb_in=u8(rgb_in.reshape(-1, *rgb_in.shape[-3:])[0]), ren_in=u8(ren_lb.reshape(-1, *ren_lb.shape[-3:])[0]),
                        mask=mask, caption=ep["caption"], path=str(rgb_path), t=t, ncalls=len(CAP["calls"]),
                        nsamp=len(last[0]))
    print(f"[attn-robot] {tag} {j}: calls {len(CAP['calls'])} last-step {C} x samples {len(last[0])} N_gen {attn.shape[-1]} "
          f"frac_gen {frac.mean():.3f} mask {int(mask.sum()) if mask.size else -1} | {ep['caption']}", flush=True)


sim = [i for i, ep in enumerate(base._episodes) if "teleop_v3" not in str(base._paths(ep)[0])]
for j, ep_i in enumerate([sim[int(i)] for i in np.linspace(0, len(sim) - 1, min(N, len(sim)))]):
    one("sim", j, base, ep_i, int(base._episodes[ep_i].get("start", 0)))
real = [i for i, ep in enumerate(rbase._episodes) if "teleop_v3" in str(rbase._paths(ep)[0])]
for j, ep_i in enumerate([real[int(i)] for i in np.linspace(0, len(real) - 1, min(N, len(real)))]):
    n = len(rbase._arrays(ep_i)[0])
    one("real", j, rbase, ep_i, n // 3)
print(f"ATTN_ROBOT_DONE {out}", flush=True)
