"""rj 11-23 (user "⑤ 수집이 2,000편쯤 되면 또 학습 올리자 / ④·⑤ 위주로 총 15,000개, 지금과 같은 6판 MLXP"): pick whole sim
sets for the next index and report how far the trigger is.

Types (dirs under ~/openarm_sim_data): ① s2l_1122/<obj> (cell centres)  ② s2l_div shard 00-02 bottle (pos + PnP
distractors)  ③ the other s2l_div sets (+ AI2-THOR)  ④ s2l_initq (+ start pose)  ⑤ s2l_crand (+ container position).
Ready = <set>/lerobot/meta/info.json and a render_an mp4 for every LeRobot episode (the render runs need both).
Pick: every ready ④ and ⑤ set, then ③ sets one at a time, always for the object with the fewest picked episodes so far,
until the total reaches TARGET; then ② and ① the same way if ③ ran out.
    python3 select_mix_sets.py <target> [<out list>]     (no out list = report only; prints FIVE_READY <n>)
"""
import glob
import json
import os
import sys
from collections import defaultdict

B = "/sjw_alinlab/home/minyoung/openarm_sim_data"
target = int(sys.argv[1])
out = sys.argv[2] if len(sys.argv) > 2 else None


def kind(d):
    p = os.path.relpath(d, B).split("/")
    if p[0] == "s2l_1122":
        return 1
    if p[0] == "s2l_div":
        return 2 if (p[2] == "bottle" and int(p[1].split("_")[1]) <= 2) else 3
    return {"s2l_initq": 4, "s2l_crand": 5}.get(p[0])


def ready(d):
    try:
        n = json.load(open(f"{d}/lerobot/meta/info.json"))["total_episodes"]
    except Exception:  # noqa: BLE001
        return 0, 0
    if os.environ.get("OA_READY_LEROBOT") == "1":   # 11-24 user "rgb 먼저 학습": converted is enough (render follows)
        return n, n
    a = len([f for f in glob.glob(f"{d}/render_an/videos/chunk-*/observation.images.render_an/episode_*.mp4")
             if ".tmp" not in f])
    return n, a


sets = defaultdict(list)          # kind -> [(dir, obj, n)]
pending = defaultdict(int)        # kind -> converted episodes still missing their robot render
for d in sorted(glob.glob(f"{B}/s2l_1122/*") + glob.glob(f"{B}/s2l_*/shard_*/*")):
    k = kind(d)
    if k is None or not os.path.isdir(f"{d}/raw"):
        continue
    n, a = ready(d)
    if n and a >= n:
        sets[k].append((d, os.path.basename(d), n))
    elif n:
        pending[k] += n
five = sum(n for _, _, n in sets[5])
print(f"FOUR_READY {sum(n for _, _, n in sets[4])}")   # 11-24 user: start when ④ and ⑤ each reach 2,000
print(f"FIVE_READY {five}   (converted but robot render missing: " + ", ".join(f"type{k} {v}" for k, v in sorted(pending.items())) + ")")
for k in (1, 2, 3, 4, 5):
    by = defaultdict(int)
    for _, o, n in sets[k]:
        by[o] += n
    print(f"  ready type {k}: {sum(by.values())} episodes {dict(by)} in {len(sets[k])} sets")

pick = [s for k in (4, 5) for s in sets[k]]
tot, per = sum(n for _, _, n in pick), defaultdict(int)
for _, o, n in pick:
    per[o] += n
for k in (3, 2, 1):
    pool = list(sets[k])
    while tot < target and pool:
        o_need = min({o for _, o, _ in pool}, key=lambda o: per[o])
        s = next(x for x in pool if x[1] == o_need)
        pool.remove(s)
        pick.append(s)
        tot += s[2]
        per[s[1]] += s[2]
print(f"PICK {tot} episodes in {len(pick)} sets, per object {dict(per)}, per type "
      + str({k: sum(n for d, _, n in pick if kind(d) == k) for k in (1, 2, 3, 4, 5)}))
if out:
    with open(out, "w") as f:
        f.write("".join(d + "\n" for d, _, _ in pick))
    print("wrote", out)
