"""rj 12-06 (user "6000편은 필요하니깐 칸마다 20편은 있는게 좋겠네" -> "그러면 지금 이렇게 세팅을 하자"): episode list for
prep_openarm_index.py (OA_EPISODE_LIST) from the RENDERED v5 augmentation sets: per (object, bin spot) at most CAP episodes in
every 5 cm x 5 cm square of the object start over the desk area x 0.15-0.55 m, y -0.20..+0.20 m (8 x 8 = 64 squares);
starts outside that area are not used. Inside a square the episodes are spread over its 1 cm cells (round robin over the
cells in a seeded order), so a square's 20 are as spread out as possible. Squares with fewer episodes give what they have.
bin spot = right (sets c_<obj>_rt<shard>_v5) or centre ("위", c_<obj>_r<shard>_v5). Episode -> position as select_v5bal.py.
    python select_v5sq.py <out.tsv> [cap=20] [sets_out.txt]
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
CAP = int(sys.argv[2]) if len(sys.argv) > 2 else 20
SETS_OUT = sys.argv[3] if len(sys.argv) > 3 else None
SQ = [(i, j) for i in range(3, 11) for j in range(-4, 4)]   # 5 cm squares: x 0.15-0.55, y -0.20..0.20

sq = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(list)))  # key -> square -> 1cm cell -> eps
for d in sorted(glob.glob(f"{A}/c_*_v5/r*/*/*")):
    rd = f"{d}/.render_done"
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
        s = (math.floor(p[0] / 0.05), math.floor(p[1] / 0.05))
        if s not in SQ:
            continue
        sq[(obj, spot)][s][(math.floor(p[0] * 100), math.floor(p[1] * 100))].append((f"{d}/lerobot", i))

rng = random.Random(0)
keep = []
for key in sorted(sq):
    got_key, short = 0, []
    for s in SQ:
        cs = sq[key].get(s, {})
        for v in cs.values():
            rng.shuffle(v)
        order = sorted(cs)
        rng.shuffle(order)
        got, rnd = [], 0
        while len(got) < CAP:
            added = False
            for c in order:
                if rnd < len(cs[c]):
                    got.append(cs[c][rnd])
                    added = True
                    if len(got) == CAP:
                        break
            if not added:
                break
            rnd += 1
        if len(got) < CAP:
            short.append((round(s[0] * 0.05, 2), round(s[1] * 0.05, 2), len(got)))
        keep += got
        got_key += len(got)
    print(f"[v5sq] {key[0]:6s} {key[1]:6s}: {got_key:5d} / {CAP * len(SQ)}; squares under {CAP}: {short}", flush=True)

with open(OUT, "w") as f:
    f.write("lerobot\tepisode_index\n")
    for d, i in sorted(keep):
        f.write(f"{d}\t{i}\n")
if SETS_OUT:
    used = sorted({os.path.dirname(d) for d, _ in keep})
    with open(SETS_OUT, "w") as f:
        f.write("\n".join(used) + "\n")
print(f"[v5sq] kept {len(keep)} episodes", flush=True)
