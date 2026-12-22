"""rj18 12-20 (user: "어제 success case ... 해당 데이터들로만 또 1k 돌려볼까 더 얹어서", "모델에 맞게", "success case는 모두 학습하게"):
per 12-19 model, an index with ONLY that model's own success episodes (task caption, own actions, no rollout_mix ->
plain policy samples: rgb + render future denoised, action supervised). Stats / keys from the training index (same values).
The sim test split of the template is kept so the val split is not empty.
  python mk_succ_index.py <bundle train dir> <template index> <out dir>"""
import json
import sys
from pathlib import Path

bundle, tmpl, out = Path(sys.argv[1]), json.load(open(sys.argv[2])), Path(sys.argv[3])
REP = int(sys.argv[4]) if len(sys.argv) > 4 else 64
for f in sorted((bundle / "index").glob("oa_roll20261219_*.json")):
    label = f.stem.replace("oa_roll20261219_", "")
    src = json.load(open(f))
    succ = [e for e in src["episodes"] if e["result"] == "success" and e["split"] == "train"]
    if not succ:
        print(f"{label}: 0 successes, skip")
        continue
    roots, rmap, eps = [], {}, []
    for e in succ:
        if e["root"] not in rmap:
            rmap[e["root"]] = len(roots)
            roots.append(src["roots"][e["root"]])
        e = dict(e, root=rmap[e["root"]])
        e.pop("rollout_mix", None)
        # 12-20: the loader shards episode blocks over ranks x workers; with 1-6 episodes most shards are empty and
        # their first next() never returns (pre-warm barrier -> NCCL timeout at 30 min). Repeat every episode REP times
        # (same proportions, every shard gets windows).
        eps.extend([dict(e) for _ in range(REP)])
    test = [e for e in tmpl["episodes"] if e["split"] == "test"]
    for e in test:
        k = ("t", e["root"])
        if k not in rmap:
            rmap[k] = len(roots)
            roots.append(tmpl["roots"][e["root"]])
        eps.append(dict(e, root=rmap[k]))
    runs = sorted({(e["run"], e["iter"]) for e in succ})
    assert len(runs) == 1, runs
    idx = dict(roots=roots, episodes=eps, stats=tmpl["stats"], rgb_key=tmpl["rgb_key"], render_key=tmpl["render_key"],
               episode_list=tmpl.get("episode_list", ""), n_train=len(succ), n_test=len(test),
               note=f"rj18 12-20: 12-19 real rollouts of {label} ({runs[0][0]} iter {runs[0][1]}), successes only "
                    f"({len(succ)} episodes, {sum(e['length'] for e in succ)} frames), task caption, own actions; "
                    f"val = the sim test split of the training index", src_run=runs[0][0], src_iter=runs[0][1])
    p = out / f"oa_s1219succ_{label}.json"
    json.dump(idx, open(p, "w"), indent=1)
    print(f"{label}: {len(succ)} success eps {sum(e['length'] for e in succ)} frames, {len(test)} test -> {p} | {runs[0]}")
