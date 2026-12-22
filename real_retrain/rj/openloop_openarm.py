"""rj 11-23 (user "10k 로 sim 재고 open-loop 도 재 줘"): open-loop action error of one RLDX-2 OpenArm checkpoint.

Windows come from the run's own training data pipeline (config.yaml dataloader_train) with split=test, no prompt
dropout, no rgb augmentation; each batch goes through model.generate_samples_from_batch the way the policy server's
batch path calls it (dataset mode=policy: conditioning frame + state prefix in, future frames + 32 actions out).
Error = |pred - gt| in raw units (rad / hand command) after undoing the quantile normalization, over the 32-step
chunk. Reference rows: "hold" = repeat the current state for the whole chunk (no-motion baseline).
    python rj/openloop_openarm.py <run dir> <iter> <out json> [n_windows=256] [num_steps=4] [guidance=3.0]
11-24 (user "2k 정도 돌면 섞이는지 확인"): OA_RENDER_PRED=1 also decodes the predicted render clip (vision item 1) of
every window and scores it against the window's ground-truth render on the future frames: PSNR, and "leak" = mean
predicted brightness (0..1) where the true render is black background (rgb content showing up in the render). The
first 6 windows are saved as <out>_render/w<k>.png, rows = gt rgb | gt render | pred render | pred rgb, 9 frames.
"""
import os  # noqa: E402,I001

if os.environ.get("OA_RENDER_PRED") == "1":
    os.environ["RJ_RETURN_ALL_VISION"] = "1"   # omni_mot_model keeps every generated vision item (88e58ff)

from cosmos_framework.inference.common.init import init_script  # noqa: I001,E402

init_script()

import copy  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from cosmos_framework.inference.args import OmniSetupOverrides  # noqa: E402
from cosmos_framework.inference.common.init import init_output_dir  # noqa: E402
from cosmos_framework.inference.inference import OmniInference  # noqa: E402
from cosmos_framework.scripts.action_policy_server_utils import (  # noqa: E402
    disable_runtime_ema_for_frozen_config,
    maybe_init_distributed,
)
from cosmos_framework.utils.lazy_config import instantiate  # noqa: E402

run_dir, it, out_json = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])
N_WIN = int(sys.argv[4]) if len(sys.argv) > 4 else 256
STEPS = int(sys.argv[5]) if len(sys.argv) > 5 else 4
GUID = float(sys.argv[6]) if len(sys.argv) > 6 else 3.0
ckpt = run_dir / "checkpoints" / f"iter_{it:09d}"
assert ckpt.is_dir(), ckpt
PARTS = {"neck": slice(0, 2), "left_arm": slice(2, 9), "right_arm": slice(9, 16), "left_hand": slice(16, 22),
         "right_hand": slice(22, 28)}

maybe_init_distributed()
ov = OmniSetupOverrides.model_validate({"checkpoint_path": str(ckpt), "config_file": str(run_dir / "config.yaml")})
ov.output_dir = Path(f"/tmp/minyoung_openloop_{run_dir.name}_{it}")
ov.guardrails = False
setup = disable_runtime_ema_for_frozen_config(ov.build_setup())
init_output_dir(setup.output_dir)
pipe = OmniInference.create(setup)
model = pipe.model.eval()
_rf = model.config.rectified_flow_training_config
_sh = _rf.get("shift") if hasattr(_rf, "get") else getattr(_rf, "shift", None)
SHIFT = float(_sh["256"] if hasattr(_sh, "keys") else _sh)   # the training shift of the "256" bucket (server rule)
print(f"[openloop] loaded {ckpt}  shift={SHIFT}", flush=True)

cfg = OmegaConf.load(run_dir / "config.yaml")
dl = copy.deepcopy(cfg.dataloader_train)
ds = dl.dataloader.datasets.openarm.dataset
ds.split, ds.cfg_dropout_rate, ds.iterable_shuffle = "test", 0.0, True
dl.dataloader.num_workers, dl.dataloader.prefetch_factor, dl.dataloader.persistent_workers = 4, 2, False
# rj17 12-18: the training config has in_order=False -> the first batch came from whichever worker finished first, so
# every run was scored on DIFFERENT windows (12-17/18 strips: other first frames per run). Keep the worker order, and the
# same streams for every run (episode_streams off), so all runs see the same windows.
if "in_order" in dl.dataloader:
    dl.dataloader.in_order = True
if "episode_streams" in ds:
    ds.episode_streams = None
dl.max_samples_per_batch = 8
index = json.load(open(ds.index_path))
aq = (torch.tensor(index["stats"]["action"]["q01"]).float(), torch.tensor(index["stats"]["action"]["q99"]).float())
sq = (torch.tensor(index["stats"]["state"]["q01"]).float(), torch.tensor(index["stats"]["state"]["q99"]).float())


def denorm(y, q):
    span = (q[1] - q[0]).clamp(min=1e-6)
    return (y + 1.0) * span / 2.0 + q[0]


RENDER_PRED = os.environ.get("OA_RENDER_PRED") == "1"


def _clip_u8(x):
    """a ground-truth clip from the batch (nested one-element lists) -> uint8 [C,T,H,W] on cpu"""
    while isinstance(x, (list, tuple)):
        x = x[0]
    x = x if x.dim() == 4 else x.squeeze(0)
    return x.cpu()


def _decode_u8(lat):
    """a generated latent -> uint8 [C,T,H,W] (the policy server's decode rule)"""
    v = model.decode(lat[None] if lat.dim() == 4 else lat).squeeze(0).float().cpu()
    v = (v.clamp(-1, 1) + 1) * 127.5 if v.min() < -0.01 else v.clamp(0, 1) * 255.0
    return v.round().to(torch.uint8)


def _crop_to(gt, pred):
    """the batch clips sit on the bucket canvas with the content top-left and reflection padding right / bottom
    (transforms.reflection_pad_to_target); the decoded prediction is the content only -> crop gt to it"""
    h, w = pred.shape[-2:]
    if gt.shape[-2] >= h and gt.shape[-1] >= w:
        return gt[..., :h, :w]
    return _like(gt, pred)


def _like(x, ref):
    """uint8 [C,T,H,W] resized to ref's H,W (only if they differ)"""
    if x.shape[-2:] == ref.shape[-2:]:
        return x
    y = torch.nn.functional.interpolate(x.permute(1, 0, 2, 3).float(), size=ref.shape[-2:], mode="bilinear",
                                        align_corners=False)
    return y.round().clamp(0, 255).to(torch.uint8).permute(1, 0, 2, 3)


def _render_scores(gt_r, pr_r):
    """future frames (1..): PSNR of pred vs gt render, and leak = mean pred brightness where gt is background"""
    t = min(gt_r.shape[1], pr_r.shape[1])
    g, p = gt_r[:, 1:t].float() / 255.0, pr_r[:, 1:t].float() / 255.0
    mse = ((g - p) ** 2).mean().item()
    bg = (g.max(0).values < 0.04)                                   # [T,H,W] black background of the true render
    leak = p.mean(0)[bg].mean().item() if bg.any() else float("nan")
    return 10 * np.log10(1.0 / max(mse, 1e-10)), leak


def _save_strip(path, rows):
    import cv2
    t = min(r.shape[1] for r in rows)
    img = torch.cat([torch.cat([r[:, k] for k in range(t)], dim=2) for r in rows], dim=1)   # [C, 4H, tW]
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(img.permute(1, 2, 0).numpy(), cv2.COLOR_RGB2BGR))


def run_eval(dl, tag=""):
    loader = instantiate(dl)
    err_m, err_h, n, t0, shown, ex = [], [], 0, time.time(), False, []
    rp_psnr, rp_leak, rp_cond = [], [], []
    for batch in loader:
        if not shown:
            print("[openloop] batch keys:", sorted(batch.keys()), flush=True)
            shown = True
        B = len(batch["action"])
        gt_clips = None
        if RENDER_PRED:   # before the call: _rj_merge_render pops render_video and rewrites video in place
            has_r = batch.get("render_video") is not None      # rgb-only runs: no render item, rgb strips only
            gt_clips = [(_clip_u8(batch["video"][i]), _clip_u8(batch["render_video"][i]) if has_r else None)
                        for i in range(B)]
        with torch.inference_mode():
            samples = model.generate_samples_from_batch(batch, guidance=GUID, seed=list(range(n, n + B)),
                                                        num_steps=STEPS, shift=SHIFT, has_negative_prompt=False)
            if RENDER_PRED:
                for i in range(B):
                    items = samples["vision_all"][i]
                    pr_rgb = _decode_u8(items[0])
                    gt_rgb = _crop_to(gt_clips[i][0], pr_rgb)
                    gt_r = pr_r = None
                    if gt_clips[i][1] is not None:
                        pr_r = _decode_u8(items[-1])
                        gt_r = _crop_to(gt_clips[i][1], pr_r)
                        ps, lk = _render_scores(gt_r, pr_r)
                        rp_psnr.append(ps)
                        rp_leak.append(lk)
                    # sanity: the conditioning frame (given clean) must come back ~unchanged
                    m0 = ((gt_rgb[:, 0].float() - pr_rgb[:, 0].float()) / 255.0).pow(2).mean().item()
                    rp_cond.append(10 * np.log10(1.0 / max(m0, 1e-10)))
                    if n + i < int(os.environ.get("OA_STRIPS", "6")):
                        rgb_row = pr_rgb if pr_rgb.shape[1] == gt_rgb.shape[1] else pr_rgb[:, :1].expand_as(gt_rgb)
                        rows = [gt_rgb, gt_r, pr_r, rgb_row] if gt_r is not None else [gt_rgb, rgb_row]
                        # 11-25: one strip folder per eval set (real-data sets used to overwrite each other)
                        sub = ("_" + tag.strip(" []")) if tag else ""
                        _save_strip(out_json.parent / (out_json.stem + "_render" + sub) / f"w{n + i}.png", rows)
        for i in range(B):
            gt = batch["action"][i]
            gt = (gt[0] if isinstance(gt, (list, tuple)) else gt).float().cpu()
            pr = samples["action"][i].float().cpu().reshape(gt.shape[0], -1)    # [33, raw 28] (gt is padded to 64)
            g, p = denorm(gt[1:, :28], aq), denorm(pr[1:, :28], aq)        # row 0 = clean state prefix
            cur = denorm(gt[0:1, :28], sq)                                   # the conditioning frame's state
            err_m.append((p - g).abs().numpy())
            err_h.append((cur.expand_as(g) - g).abs().numpy())
            if len(ex) < 6:   # 11-24: a few raw chunks to plot (pred vs gt, 28-D)
                ex.append({"pred": p.numpy().round(4).tolist(), "gt": g.numpy().round(4).tolist(),
                           "state": cur[0].numpy().round(4).tolist()})
        n += B
        print(f"[openloop]{tag} {n}/{N_WIN} windows {time.time() - t0:.0f}s  MAE so far {np.mean(err_m):.4f} "
              f"(hold {np.mean(err_h):.4f})", flush=True)
        if n >= N_WIN:
            break
    em, eh = np.stack(err_m), np.stack(err_h)                               # [W, 32, 28]
    extra = {}
    if RENDER_PRED:
        extra = {"render_pred_psnr": float(np.mean(rp_psnr)) if rp_psnr else None,
                 "render_pred_leak": float(np.nanmean(rp_leak)) if rp_leak else None,
                 "cond_frame_rgb_psnr": float(np.mean(rp_cond)),
                 "render_pred_psnr_per_window": np.round(rp_psnr, 3).tolist(),
                 "render_pred_leak_per_window": np.round(rp_leak, 4).tolist()}
        print(f"[openloop]{tag} render pred PSNR {extra['render_pred_psnr']} dB  leak {extra['render_pred_leak']}  "
              f"cond rgb PSNR {extra['cond_frame_rgb_psnr']:.2f}", flush=True)
    return {**extra, "windows": int(len(em)),
            "mae_all": float(em.mean()), "mae_all_hold": float(eh.mean()),
            "mae_by_part": {k: float(em[:, :, s].mean()) for k, s in PARTS.items()},
            "mae_by_part_hold": {k: float(eh[:, :, s].mean()) for k, s in PARTS.items()},
            "mae_right_arm_hand": float(np.concatenate([em[:, :, 9:16], em[:, :, 22:28]], -1).mean()),
            "mae_right_arm_hand_hold": float(np.concatenate([eh[:, :, 9:16], eh[:, :, 22:28]], -1).mean()),
            "mae_by_step_right": np.concatenate([em[:, :, 9:16], em[:, :, 22:28]], -1).mean((0, 2)).round(5).tolist(),
            "examples": ex, "wall_s": round(time.time() - t0, 1)}


res = {"run": run_dir.name, "iter": it, "num_steps": STEPS, "guidance": GUID,
       "eval_clean": os.environ.get("OA_EVAL_CLEAN", "")}   # rj18: which vision item was given as ground truth
# 11-24 (user "학습에 안 쓴 실데이터로도 / slurm 에서 sim 이랑 real inference 빨리"): OA_EVAL_SETS="name=<index>=all|test;..."
# evaluates other indexes (rj/prep_openarm_index.py) with THIS run's normalization (its index stats replace theirs);
# "all" = every episode is a test window source (data never trained on), "test" = only that index's test split.
EVAL_SETS = [s.split("=") for s in os.environ.get("OA_EVAL_SETS", "").split(";") if s.strip()]
if EVAL_SETS:
    res["sets"] = {}
    # 11-25: optional 4th field = the set's video fps. The dataset decodes frame i at time i / 20 (its fps), so a
    # 30 fps recording got frame 1.5 i next to state/action row i (and ran past the video end mid-episode).
    # Here only the decode timestamps change; the model still gets the training conditioning fps.
    from cosmos_framework.data.generator.action.datasets import openarm_render_dataset as _ord
    _orig_decode = _ord.OpenArmRenderDataset._decode

    def _decode_at(vfps):
        def f(self, path, frame_indexes):
            from lerobot.datasets.video_utils import decode_video_frames
            return decode_video_frames(path, [i / vfps for i in frame_indexes], self._tolerance_s)
        return f

    for spec in EVAL_SETS:
        name, path, mode = spec[:3]
        vfps = float(spec[3]) if len(spec) > 3 else None
        _ord.OpenArmRenderDataset._decode = _decode_at(vfps) if vfps else _orig_decode
        ev = json.load(open(path))
        ev["stats"] = index["stats"]
        if mode == "all":
            for e in ev["episodes"]:
                e["split"] = "test"
        tmp = Path(f"/tmp/minyoung_openloop_{run_dir.name}_{it}/eval_{name}.json")
        tmp.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(ev))
        d2 = copy.deepcopy(dl)
        # rj17 12-17: the 12-15 runs train with critical_phase / task_balance, whose sampling weights need
        # <index>_hand.npz next to the index -- the eval copies in /tmp have none (FileNotFoundError). Eval windows
        # need no weighting: switch them off for the eval dataset.
        _ds = d2.dataloader.datasets.openarm.dataset
        for _k, _v in (("critical_phase", False), ("task_balance", None), ("hand_npz", None)):
            if _k in _ds:
                _ds[_k] = _v
        d2.dataloader.datasets.openarm.dataset.index_path = str(tmp)
        res["sets"][name] = run_eval(d2, f" [{name}]")
        print(f"[openloop-set] {name} right MAE {res['sets'][name]['mae_right_arm_hand']:.4f} "
              f"(hold {res['sets'][name]['mae_right_arm_hand_hold']:.4f})", flush=True)
else:
    r = run_eval(dl)
    if not RENDER_PRED:
        r.pop("examples")
    res.update(r)
out_json.parent.mkdir(parents=True, exist_ok=True)
out_json.write_text(json.dumps(res, indent=1))
print("[openloop-done]", json.dumps({k: v for k, v in res.items() if k not in ("mae_by_step_right", "sets")}), flush=True)
