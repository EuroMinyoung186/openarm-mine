"""rj 12-01: drop the episodes listed as bad in the render scan log from oa_<src>[_v3] -> oa_<dst>[_v3] (+ hand npz, sets).
    python drop_bad.py <scan log> <src name> <dst name>     e.g. render_scan_1201.log type3k1201b type3k1201c"""
import ast
import json
import re
import shutil
import sys

import numpy as np

I = "/rlwrld-unified-checkpoints/minyoung/vwam/openarm_index"
log, src0, dst0 = sys.argv[1:4]
bad_paths = set()
for line in open(log):
    line = line.strip()
    if line.startswith("("):
        bad_paths.add(ast.literal_eval(line)[1])
print("bad files", len(bad_paths))
for suf in ("", "_v3"):
    src, dst = f"oa_{src0}{suf}", f"oa_{dst0}{suf}"
    d = json.load(open(f"{I}/{src}.json"))
    def rpath(e):
        r, k = d["roots"][e["root"]], int(e["episode_index"])
        return f"{r.get('render')}/videos/chunk-{k // 1000:03d}/{d['render_key']}/episode_{k:06d}.mp4"
    drop = {i for i, e in enumerate(d["episodes"]) if rpath(e) in bad_paths}
    gone = [d["episodes"][i] for i in sorted(drop)]
    d["episodes"] = [e for i, e in enumerate(d["episodes"]) if i not in drop]
    d["n_train"] -= sum(e["split"] == "train" for e in gone)
    d["n_test"] -= sum(e["split"] == "test" for e in gone)
    d["train_frames"] -= sum(e["length"] - e.get("start", 0) for e in gone if e["split"] == "train")
    d.setdefault("dropped_bad_render", []).extend(f"{d['roots'][e['root']]['name']} ep {e['episode_index']}" for e in gone)
    json.dump(d, open(f"{I}/{dst}.json", "w"))
    shutil.copy(f"{I}/{src}_hand.npz", f"{I}/{dst}_hand.npz")   # looked up by "root:episode" key, extra rows unused
    print(dst, "dropped", len(gone), "episodes now", len(d["episodes"]))
shutil.copy(f"{I}/oa_{src0}_sets.txt", f"{I}/oa_{dst0}_sets.txt")
print("DROP_BAD_DONE")
