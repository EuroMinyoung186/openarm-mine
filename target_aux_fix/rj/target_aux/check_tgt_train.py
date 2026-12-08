"""rj 12-05 (user "target head 학습 데이터로 확인해봐"): teacher-forced check of the target-aux head. Loads a run's checkpoint
as the server does, builds batches with the run's own training dataloader (config.yaml dataloader_train: same packing,
rgb aug, render, labels, cfg dropout), and calls model.training_step under no_grad -- the exact training forward with a
training noise draw. rj_target_aux.target_loss is wrapped to record, per batch:
  loss            the head's target loss (what training minimised, before the x OA_TARGET_AUX_W weight)
  loss_trivial    the same loss for a trivial output (corners/centre: all-zero heat; mask: all logits -20 = empty mask)
  px / iou        corners/centre: mean px error of the argmax over visible labels; mask: mean IoU at p > 0.5
  px_random       corners/centre: the same for a uniform-random heat (chance level)
and saves the first heats + labels for a picture. Run on split train and split test.
    OA_TARGET_AUX=1 OA_TARGET_MODE=<m> OA_TARGET_ROOT=<labels> python rj/target_aux/check_tgt_train.py <run dir> <iter> <out> [n_batches=16]
"""
from cosmos_framework.inference.common.init import init_script  # noqa: I001

init_script()

import copy  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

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
NB = int(sys.argv[4]) if len(sys.argv) > 4 else 16
assert os.environ.get("OA_TARGET_AUX") == "1"
MODE = rta.MODE
ckpt = run_dir / "checkpoints" / f"iter_{it:09d}"
out_root.mkdir(parents=True, exist_ok=True)
tag = f"{run_dir.name}_{it}"

maybe_init_distributed()
ov = OmniSetupOverrides.model_validate({"checkpoint_path": str(ckpt), "config_file": str(run_dir / "config.yaml")})
ov.output_dir = Path(f"/tmp/minyoung_tgttrain_{tag}")
ov.guardrails = False
setup = disable_runtime_ema_for_frozen_config(ov.build_setup())
init_output_dir(setup.output_dir)
t0 = time.time()
model = OmniInference.create(setup).model.eval()
print(f"[tgt-train] loaded {ckpt} in {time.time() - t0:.0f}s mode={MODE}", flush=True)

REC, KEEP = [], []
_orig = rta.target_loss


def _px_of(heats, kp, vis):   # corners/centre: mean px error of the argmax over visible labels (as target_loss)
    return float(_orig(heats, kp, vis)[1])


def wrapped(heats, kp, vis):
    l, px, n = _orig(heats, kp, vis)
    with torch.no_grad():
        triv = [torch.full_like(h, -20.0) if MODE == "mask" else torch.zeros_like(h) for h in heats]
        r = {"loss": float(l), "n": int(n), "loss_trivial": float(_orig(triv, kp, vis)[0])}
        if MODE == "mask":
            r["iou"] = float(px)
            r["pred_cells_mean"] = float(np.mean([float((torch.sigmoid(h.float()) > 0.5).sum()) / h.shape[0] for h in heats]))
            r["heat_max_prob"] = float(max(float(torch.sigmoid(h.float()).max()) for h in heats))
        else:
            r["px"] = float(px)
            r["px_random"] = _px_of([torch.rand_like(h.float()) for h in heats], kp, vis)
            r["heat_max"] = float(max(float(h.float().max()) for h in heats))
        REC.append(r)
        if len(KEEP) < 4:
            kps = rta._per_sample(kp, len(heats))
            vss = rta._per_sample(vis, len(heats))
            for h, k, v in zip(heats, kps, vss):
                if k is not None and len(KEEP) < 4:
                    KEEP.append({"heat": h.float().cpu().numpy(), "kp": torch.as_tensor(k).float().cpu().numpy(),
                                 "vis": torch.as_tensor(v).cpu().numpy()})
    return l, px, n


rta.target_loss = wrapped
DIAG = []
_cl = model._compute_losses


def _cl_wrap(out_net, *a, **k):   # diagnostics: does the head output / do the labels reach the loss?
    lab = getattr(model, "_rj_target_labels", None)
    DIAG.append({"heat": out_net.get("rj_target_heat") is not None if isinstance(out_net, dict) else None,
                 "lab": None if lab is None else [type(x).__name__ for x in lab],
                 "keys": sorted(out_net.keys())[:12] if isinstance(out_net, dict) else type(out_net).__name__})
    return _cl(out_net, *a, **k)


model._compute_losses = _cl_wrap


def to_cuda(x):
    if torch.is_tensor(x):
        return x.cuda(non_blocking=True)
    if isinstance(x, dict):
        return {k: to_cuda(v) for k, v in x.items()}
    if isinstance(x, list):
        return [to_cuda(v) for v in x]
    if isinstance(x, tuple):
        return tuple(to_cuda(v) for v in x)
    return x


cfg = OmegaConf.load(run_dir / "config.yaml")
summary = {"run": run_dir.name, "iter": it, "mode": MODE}
for split in ("train", "test"):
    dl_cfg = copy.deepcopy(cfg.dataloader_train)
    dl_cfg.dataloader.num_workers = 2
    if "prefetch_factor" in dl_cfg.dataloader:
        dl_cfg.dataloader.prefetch_factor = 2
    dl_cfg.dataloader.datasets.openarm.dataset.split = split
    dl = instantiate(dl_cfg)
    REC.clear()
    KEEP.clear()
    t1 = time.time()
    for b, batch in enumerate(dl):
        if b >= NB:
            break
        torch.manual_seed(1000 + b)
        if b == 0:
            print(f"[tgt-train] batch keys {sorted(batch.keys())}", flush=True)
            kp0 = batch.get("rj_target_kp")
            print(f"[tgt-train] rj_target_kp {type(kp0).__name__} "
                  f"{(len(kp0), type(kp0[0]).__name__) if isinstance(kp0, (list, tuple)) and kp0 else getattr(kp0, 'shape', None)}",
                  flush=True)
        DIAG.clear()
        with torch.no_grad():
            model.training_step(to_cuda(batch), it)
        if b < 2 or not REC:
            print(f"[tgt-train] {split} {b} diag {DIAG}", flush=True)
        if REC:
            print(f"[tgt-train] {split} {b}: {json.dumps(REC[-1])}", flush=True)
    keys = [k for k in (REC[0] if REC else {}) if k != "n"]
    s = {k: float(np.mean([r[k] for r in REC])) for k in keys}
    s["batches"] = len(REC)
    s["sec"] = round(time.time() - t1)
    summary[split] = s
    np.savez_compressed(out_root / f"{tag}_{split}.npz", **{f"{k}_{i}": v[k] for i, v in enumerate(KEEP) for k in v})
    print(f"[tgt-train] {split} summary {json.dumps(s)}", flush=True)
    del dl
json.dump(summary, open(out_root / f"{tag}.json", "w"), indent=1)
print(f"TGT_TRAIN_DONE {json.dumps(summary)}", flush=True)
