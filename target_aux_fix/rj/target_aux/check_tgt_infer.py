"""rj 12-04 (user "srun 하나 잡혀있으니깐 거기다가 target loss 모델 올려서 확인해볼래"): load a target-aux run exactly as
rj/policy_server_openarm.py does (OA_TARGET_AUX=1 so the head exists, OA_TARGET_MODE from the run name), run the server's
generation on N held-out sim windows (the server's live sample built from the episode's rgb frame, render frame and
state), capture the target head's output on the render tokens (forward hook, last call = last denoising step, latent
frame 0) and compare it with the label of that frame (rj_target_aux.target_labels, 256 x 192 letterboxed render px).
  corners / centre: peak cell of each channel -> px, error vs the visible label points
  mask: sigmoid > 0.5 vs the label mask, IoU
Writes <out>/<run>_<iter>/summary.json and overlay_<i>.jpg (render | rgb; label green, prediction red, heat in red tint).
    OA_TARGET_AUX=1 OA_TARGET_MODE=<m> OA_TARGET_ROOT=<labels> python rj/target_aux/check_tgt_infer.py <run dir> <iter> <out> [n=16]
"""
from cosmos_framework.inference.common.init import init_script  # noqa: I001

init_script()

import copy  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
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
N = int(sys.argv[4]) if len(sys.argv) > 4 else 16
assert os.environ.get("OA_TARGET_AUX") == "1", "set OA_TARGET_AUX=1 (the head is built only then)"
MODE, ROOT = rta.MODE, os.environ["OA_TARGET_ROOT"]
ckpt = run_dir / "checkpoints" / f"iter_{it:09d}"
out = out_root / f"{run_dir.name}_{it}"
out.mkdir(parents=True, exist_ok=True)

maybe_init_distributed()
ov = OmniSetupOverrides.model_validate({"checkpoint_path": str(ckpt), "config_file": str(run_dir / "config.yaml")})
ov.output_dir = Path(f"/tmp/minyoung_tgtcheck_{run_dir.name}_{it}")
ov.guardrails = False
setup = disable_runtime_ema_for_frozen_config(ov.build_setup())
init_output_dir(setup.output_dir)
t0 = time.time()
model = OmniInference.create(setup).model.eval()
print(f"[tgt-check] loaded {ckpt} in {time.time() - t0:.0f}s mode={MODE}", flush=True)
_rf = model.config.rectified_flow_training_config
_sh = _rf.get("shift") if hasattr(_rf, "get") else getattr(_rf, "shift", None)
SHIFT = float(_sh["256"] if hasattr(_sh, "keys") else _sh)

heads = [m.rj_target_head for m in model.modules() if getattr(m, "rj_target_head", None) is not None]
assert heads, "no rj_target_head in the loaded model"
CAP = []
heads[0].register_forward_hook(lambda mod, inp, outp: CAP.append(outp.detach().float().cpu()))
nparam = sum(p.numel() for p in heads[0].parameters())
wnorm = float(sum(p.detach().float().norm() ** 2 for p in heads[0].parameters()) ** 0.5)
print(f"[tgt-check] head params {nparam}, weight norm {wnorm:.2f}", flush=True)

cfg = OmegaConf.load(run_dir / "config.yaml")
dsc = copy.deepcopy(cfg.dataloader_train.dataloader.datasets.openarm.dataset)
dsc.split, dsc.cfg_dropout_rate, dsc.iterable_shuffle = "test", 0.0, False
sft = instantiate(dsc)
base, transform, resolution = sft._dataset, sft._transform, sft._resolution
T_CLIP = base._chunk_length // base._ratio + 1


def pack(items):   # as the server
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


def live_sample(rgb_u8, render_u8, state, caption):   # the server's live_sample, from tensors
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
    return s, r


# held-out sim episodes that have labels, spread over the list; frame = 1/3 into the episode (target on the desk)
cands = []
for ep_i, ep in enumerate(base._episodes):
    rgb_path, render_path, _ = base._paths(ep)
    lr = str(Path(rgb_path).parents[3])
    st0 = int(ep.get("start", 0))
    kp, vis = rta.target_labels(ROOT, lr, int(ep["episode_index"]), [st0])
    has = bool(vis.any()) if MODE != "mask" else bool(vis.any())
    if has:
        cands.append(ep_i)
print(f"[tgt-check] test episodes {len(base._episodes)}, with labels {len(cands)}", flush=True)
pick = [cands[int(i)] for i in np.linspace(0, len(cands) - 1, min(N, len(cands)))]
rows = []
for j, ep_i in enumerate(pick):
    ep = base._episodes[ep_i]
    rgb_path, render_path, _ = base._paths(ep)
    state, _ = base._arrays(ep_i)
    n_fr = len(state)
    t = int(ep.get("start", 0)) + max(0, (n_fr - int(ep.get("start", 0))) // 3)
    rgb = base._decode(rgb_path, [t])                       # [1,C,H,W] float 0-1
    ren = base._decode(render_path, [t])
    rgb_u8 = (rgb * 255).clamp(0, 255).to(torch.uint8)
    ren_u8 = (ren * 255).clamp(0, 255).to(torch.uint8)
    smp, ren_lb = live_sample(rgb_u8, ren_u8, state[t], ep["caption"])
    lab_kp, lab_vis = rta.target_labels(ROOT, str(Path(rgb_path).parents[3]), int(ep["episode_index"]), [t])
    CAP.clear()
    batch = pack([transform(smp, resolution)])
    with torch.inference_mode():
        model.generate_samples_from_batch(batch, guidance=3.0, seed=[j], num_steps=4, shift=SHIFT, has_negative_prompt=False)
    if not CAP:
        print("[tgt-check] the head was not called during generation", flush=True)
        rows.append({"ep": ep_i, "called": False})
        continue
    heat = CAP[-1][0]                                        # [K,48,64] latent frame 0, last denoising step
    img = (ren_lb[0].permute(1, 2, 0).numpy() * 255).astype(np.uint8)[:, :, ::-1].copy()      # 192 x 256 BGR
    rgb_img = cv2.resize(rgb_u8[0].permute(1, 2, 0).numpy()[:, :, ::-1], (img.shape[1], img.shape[0]))
    row = {"ep": ep_i, "frame": t, "set": Path(rgb_path).parents[3].name, "called": True, "n_head_calls": len(CAP)}
    hm = torch.sigmoid(heat).max(0).values if MODE == "mask" else heat.max(0).values
    hm = cv2.resize(((hm - hm.min()) / (hm.max() - hm.min() + 1e-6)).numpy(), (img.shape[1], img.shape[0]))
    vis_img = img.copy()
    vis_img[:, :, 2] = np.clip(vis_img[:, :, 2] * 0.6 + hm * 255 * 0.8, 0, 255).astype(np.uint8)
    if MODE == "mask":
        pm = (torch.sigmoid(heat[0]) > 0.5).numpy()
        lm = lab_kp[0].numpy() > 0.5
        inter, uni = (pm & lm).sum(), (pm | lm).sum()
        row["iou"] = float(inter / uni) if uni else None
        row["pred_cells"], row["label_cells"] = int(pm.sum()), int(lm.sum())
    else:
        errs = []
        for k in range(heat.shape[0]):
            r_, c_ = divmod(int(torch.argmax(heat[k])), heat.shape[-1])
            px = np.array([(c_ + 0.5) * rta.STRIDE - 0.5, (r_ + 0.5) * rta.STRIDE - 0.5])
            cv2.circle(vis_img, (int(px[0]), int(px[1])), 3, (0, 0, 255), -1)
            if bool(lab_vis[0, k]):
                lp = lab_kp[0, k].numpy()
                cv2.circle(vis_img, (int(lp[0]), int(lp[1])), 3, (0, 255, 0), 1)
                errs.append(float(np.linalg.norm(px - lp)))
        row["err_px"] = errs
        row["err_px_mean"] = float(np.mean(errs)) if errs else None
    cv2.imwrite(str(out / f"overlay_{j:02d}.jpg"), np.concatenate([vis_img, rgb_img], 1))
    rows.append(row)
    print(f"[tgt-check] {j}: {json.dumps(row)}", flush=True)
done = [r for r in rows if r.get("called")]
summ = {"run": run_dir.name, "iter": it, "mode": MODE, "n": len(rows), "head_called": len(done),
        "head_params": nparam, "head_weight_norm": wnorm}
if MODE == "mask":
    v = [r["iou"] for r in done if r.get("iou") is not None]
    summ["iou_mean"] = float(np.mean(v)) if v else None
else:
    v = [e for r in done for e in r.get("err_px", [])]
    summ["err_px_mean"], summ["err_px_median"] = (float(np.mean(v)), float(np.median(v))) if v else (None, None)
summ["rows"] = rows
json.dump(summ, open(out / "summary.json", "w"), indent=1)
print(f"TGT_CHECK_DONE {json.dumps({k: v for k, v in summ.items() if k != 'rows'})}", flush=True)
