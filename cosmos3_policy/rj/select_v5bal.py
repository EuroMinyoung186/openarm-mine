"""rj 12-05 (user "v5로만 하는데 양이 너무많다 10000편만 들고오되 ball / bottle / box 각각 3333편씩하고 bin도 오른쪽하고 위에
반반 즉 1666편씩이고 그상항에서 최대한 다양한 위치에서"): episode list for prep_openarm_index.py (OA_EPISODE_LIST) from the
RENDERED v5 augmentation sets only: per (object, bin spot) QUOTA episodes, bin spot = right (sets c_<obj>_rt<shard>_v5) or
centre ("위", sets c_<obj>_r<shard>_v5). Diversity: the episodes of one (object, spot) are bucketed by the 1 cm x 1 cm cell
of the object's start position; cells are visited in a seeded random order, one episode per cell per round, until the
quota is filled -> as many distinct cells as possible, at most one more per cell than any other.
Episode -> position as cap_cells.py (lerobot episode_index = sorted success-h5 stem order; raw/attempts.jsonl obj0).
    python select_v5bal.py <out.tsv> [quota=1666] [sets_out.txt]
"""
import collections
import glob
import json
import math
import os
import random
import re
import sys

A = "/sjw_alinlab/home/minyoung/openarm_sim_data/s2l_aug_dpp"
OUT = sys.argv[1]
QUOTA = int(sys.argv[2]) if len(sys.argv) > 2 else 1666
SETS_OUT = sys.argv[3] if len(sys.argv) > 3 else None

cells = collections.defaultdict(lambda: collections.defaultdict(list))   # (obj, spot) -> cell -> [(lerobot, i)]
sets_used = set()
for d in sorted(glob.glob(f"{A}/c_*_v5/r*/*/*")):
    rd = f"{d}/.render_done"   # rj 12-05: the worker can leave an EMPTY marker (listing hiccup); the real one holds a date
    if not (os.path.isfile(rd) and os.path.getsize(rd) > 0 and os.path.isfile(f"{d}/lerobot/meta/info.json")):
        continue
    top = d[len(A) + 1:].split("/")[0]
    spot = "right" if re.match(r"c_[a-z]+_rt\d+_v5$", top) else "centre"
    obj = os.path.basename(d)
    pos = {}
    for line in open(f"{d}/raw/attempts.jsonl"):
        try:
            r = json.loads(line)
        except Exception:
            continue
        if "obj0" in r:
            pos[(int(r["wave"]), int(r["slot"]))] = r["obj0"]
    stems = sorted(os.path.basename(p)[:-3] for p in glob.glob(f"{d}/raw/episodes/*_success.h5"))
    for i, st in enumerate(stems):
        m = re.search(r"_w(\d+)_s(\d+)_", st)
        p = pos.get((int(m.group(1)), int(m.group(2)))) if m else None
        if p is None:
            continue
        cells[(obj, spot)][(math.floor(p[0] * 100), math.floor(p[1] * 100))].append((f"{d}/lerobot", i))
        sets_used.add(d)

rng = random.Random(0)
keep = []
for key in sorted(cells):
    cs = cells[key]
    for v in cs.values():
        rng.shuffle(v)
    order = sorted(cs)
    rng.shuffle(order)
    got, rnd = [], 0
    while len(got) < QUOTA:
        added = False
        for c in order:
            if rnd < len(cs[c]):
                got.append(cs[c][rnd])
                added = True
                if len(got) == QUOTA:
                    break
        if not added:
            break
        rnd += 1
    n_all = sum(len(v) for v in cs.values())
    xs = [c[0] for c in cs for _ in range(min(len(cs[c]), rnd + 1))]
    print(f"[v5bal] {key[0]:6s} {key[1]:6s}: {len(got):5d} / {QUOTA} from {n_all} episodes in {len(cs)} cells "
          f"(rounds {rnd + 1}; start x {min(c[0] for c in cs)}..{max(c[0] for c in cs)} cm)", flush=True)
    keep += got

with open(OUT, "w") as f:
    f.write("lerobot\tepisode_index\n")
    for d, i in sorted(keep):
        f.write(f"{d}\t{i}\n")
if SETS_OUT:
    used = sorted({os.path.dirname(d) for d, _ in keep})
    with open(SETS_OUT, "w") as f:
        f.write("\n".join(used) + "\n")
short = [k for k in cells if sum(len(v) for v in cells[k].values()) < QUOTA]
missing = [(o, s) for o in ("ball", "bottle", "box") for s in ("right", "centre") if (o, s) not in cells]
print(f"[v5bal] kept {len(keep)} episodes; short of quota: {short or 'none'}; no data: {missing or 'none'}", flush=True)
