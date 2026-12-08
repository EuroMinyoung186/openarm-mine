"""rj 11-26 (release-2026-11 port, user "쥐는 구간 샘플링은 오른손 닫힘으로 켬"): per-episode hand "aperture" traces for the
critical-phase window density of OpenArmRenderDataset (the release's gripper-transition weighting, critical_phase.py).

OpenArm has no 1-D gripper: each hand is 6 joints. Per frame and per hand, the trace is the mean of the hand's 6 ACTION
joints normalized by the index's own action q01 / q99 into [0, 1] (clipped) -- a 1-D "how closed" signal on the
scale critical_phase.gripper_events expects (amplitude 0.10, plateau 0.025 of a [0, 1] aperture). Two columns: left
hand (dims 16:22), right hand (dims 22:28); a right-hand-only sim episode has a flat left column (no events).
Writes <index>_hand.npz: keys ("<root>:<episode_index>"), offsets [E+1], trace [rows, 2] float32 over every frame
0..length-1 of every episode of the index (all splits).
    python rj/rel2611/prep_openarm_hand.py <index.json> [workers=32]
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

idx_path = Path(sys.argv[1])
workers = int(sys.argv[2]) if len(sys.argv) > 2 else 32
index = json.loads(idx_path.read_text())
roots = index["roots"]
q01 = np.asarray(index["stats"]["action"]["q01"], np.float32)
q99 = np.asarray(index["stats"]["action"]["q99"], np.float32)
HANDS = (slice(16, 22), slice(22, 28))


def trace(e):
    r = roots[e["root"]]
    n = int(e["episode_index"])
    p = Path(r["data"]) / "data" / f"chunk-{n // 1000:03d}" / f"episode_{n:06d}.parquet"
    a = np.stack(pq.read_table(p, columns=["action"]).column("action").to_pylist()).astype(np.float32)
    cols = []
    for s in HANDS:
        z = (a[:, s] - q01[s]) / np.maximum(q99[s] - q01[s], 1e-6)
        cols.append(np.clip(z, 0.0, 1.0).mean(1))
    return f"{e['root']}:{n}", np.stack(cols, 1)


if __name__ == "__main__":
    eps = index["episodes"]
    with Pool(workers) as pool:
        out = pool.map(trace, eps, chunksize=16)
    keys = np.asarray([k for k, _ in out])
    lens = np.asarray([len(t) for _, t in out], np.int64)
    offsets = np.concatenate([[0], np.cumsum(lens)])
    tr = np.concatenate([t for _, t in out]).astype(np.float32)
    dst = idx_path.with_name(idx_path.stem + "_hand.npz")
    np.savez(dst, keys=keys, offsets=offsets, trace=tr)
    bad = sum(int(l) != int(e["length"]) for l, e in zip(lens, eps))
    print(f"[hand] {dst} episodes {len(eps)} rows {len(tr)} length mismatches {bad} "
          f"right-hand range {tr[:, 1].min():.2f}..{tr[:, 1].max():.2f}", flush=True)
