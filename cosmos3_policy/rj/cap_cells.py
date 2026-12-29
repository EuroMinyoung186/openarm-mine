"""rj 12-03 (user "15개 이상인 애들은 15개로 cut해"): episode list for prep_openarm_index.py (OA_EPISODE_LIST) that keeps at
most CAP episodes per 1 cm x 1 cm cell of the object's start position, per object, over the given augmentation sets.
Episode -> position: lerobot episode_index = sorted success-h5 stem order (run_convert.py); the stem carries w<wave>_s<slot>,
and raw/attempts.jsonl gives obj0 for (wave, slot). Cells over CAP keep a seeded random CAP.
    python cap_cells.py <sets.txt> <cap> <out.tsv>"""
import collections, glob, json, math, os, random, re, sys

sets, CAP, OUT = sys.argv[1], int(sys.argv[2]), sys.argv[3]
cells = collections.defaultdict(list)   # (obj, x cm, y cm) -> [(lerobot dir, episode_index)]
miss = 0
for d in (l.strip() for l in open(sets) if l.strip()):
    obj = os.path.basename(d)
    pos = {}
    for l in open(f"{d}/raw/attempts.jsonl"):
        try:
            r = json.loads(l)
        except Exception:
            continue
        if "obj0" in r:
            pos[(int(r["wave"]), int(r["slot"]))] = r["obj0"]
    stems = sorted(os.path.basename(p)[:-3] for p in glob.glob(f"{d}/raw/episodes/*_success.h5"))
    for i, st in enumerate(stems):
        m = re.search(r"_w(\d+)_s(\d+)_", st)
        w, s = int(m.group(1)), int(m.group(2))
        p = pos.get((w, s))
        if p is None:
            miss += 1
            continue
        cells[(obj, math.floor(p[0] * 100), math.floor(p[1] * 100))].append((f"{d}/lerobot", i))
rng = random.Random(0)
keep, tot = [], 0
for k in sorted(cells):
    v = cells[k]; tot += len(v)
    keep += v if len(v) <= CAP else rng.sample(v, CAP)
with open(OUT, "w") as f:
    f.write("lerobot\tepisode_index\n")
    for d, i in sorted(keep):
        f.write(f"{d}\t{i}\n")
over = sum(1 for v in cells.values() if len(v) > CAP)
print(f"[cap] {tot} episodes in {len(cells)} cells, {over} cells over {CAP} -> kept {len(keep)} "
      f"(dropped {tot - len(keep)}), no position {miss}")
