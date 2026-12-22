"""rj 11-25 (user "open loop 할 때 시작 지점만 뽑지 말고 중간에 잡는 지점 이렇게 다양하게"): eval indexes whose windows sit
around the grasp and through the middle of each episode instead of at its start.

For every episode of an eval index: right-hand closure c(t) = sum of the 6 right-hand joints (state[:, 22:28]);
t_grasp = first frame whose 8-frame change |c(t+8) - c(t)| exceeds half of the episode's largest such change.
Window starts (32-step chunk): t_grasp - 24 (reaching in), t_grasp - 8 (closing), 50 % and 75 % of the episode.
Each (episode, start) becomes its own index entry with start = s and length = s + chunk + 2 (dataset needs length - start > chunk + 1), so the dataset yields exactly
that one window (OpenArmRenderDataset windows run from `start` to `length - chunk`).
    python make_mid_eval_index.py <in.json> <out.json> [max_episodes=8]
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

CHUNK = 32
src, dst = sys.argv[1], sys.argv[2]
max_ep = int(sys.argv[3]) if len(sys.argv) > 3 else 8
d = json.load(open(src))
roots = d["roots"]
rng = np.random.default_rng(0)
eps = list(d["episodes"])
order = rng.permutation(len(eps))[: max_ep * 3]
out, used = [], 0
for i in order:
    e = eps[int(i)]
    r = roots[e["root"]]
    r = r if isinstance(r, str) else (r.get("data") or r.get("lerobot") or r.get("root"))
    cand = glob.glob(os.path.join(r, "data", "chunk-*", f"episode_{int(e['episode_index']):06d}.parquet"))
    if not cand:
        continue
    df = pd.read_parquet(cand[0], columns=["observation.state"])
    st = np.stack(df["observation.state"].to_numpy())
    L = len(st)
    if L < CHUNK + 40:
        continue
    c = st[:, 22:28].sum(1)
    dc = np.abs(c[8:] - c[:-8])
    tg = int(np.argmax(dc > 0.5 * dc.max())) + 4 if dc.max() > 1e-3 else L // 2
    starts = sorted({max(0, min(L - CHUNK - 2, s)) for s in (tg - 24, tg - 8, int(0.5 * L), int(0.75 * L))})
    for s in starts:
        ne = dict(e)
        ne.update(start=int(s), length=int(s + CHUNK + 2), split="test", t_grasp=tg, where=f"{s}/{L}")
        out.append(ne)
    used += 1
    if used >= max_ep:
        break
d["episodes"] = out
json.dump(d, open(dst, "w"))
print(dst, "episodes", used, "windows", len(out), "starts", [x["where"] for x in out[:12]])
