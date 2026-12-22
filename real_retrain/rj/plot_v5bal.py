"""rj 12-05 (user "오른편 상자하고 위편 상자 그리고 물체마다 물체가 어디에 놓여져있는지 시각화한 거 png"): top-down map of the
object start positions, rows = bin spot (centre = "top" / right), columns = object. Centre row: all rendered v5 episodes
(grey) and the 1666 picked by select_v5bal.py (colour). Right row: right-bin v5 collected so far (colour; not yet
rendered = hollow) and the right-spot carry source demos the collection replays (grey).
    python plot_v5bal.py <selected.tsv> <out.png>
"""
import collections
import glob
import json
import os
import random
import re
import sys

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

A = "/sjw_alinlab/home/minyoung/openarm_sim_data/s2l_aug_dpp"
C = "/sjw_alinlab/home/minyoung/openarm_sim_data/s2l_carry"
SEL, OUT = sys.argv[1], sys.argv[2]
OBJS = ("ball", "bottle", "box")
COL = {"ball": "#d1495b", "bottle": "#2e86ab", "box": "#e09f3e"}
BIN = {"centre": (0.62, -0.03), "right": (0.3925, -0.335)}

sel = set()
for line in open(SEL).read().splitlines()[1:]:
    d, i = line.split("\t")
    sel.add((d, int(i)))

pts = collections.defaultdict(list)   # (obj, spot) -> [(x, y, selected, rendered)]
for d in sorted(glob.glob(f"{A}/c_*_v5/r*/*/*")):
    if not os.path.isfile(f"{d}/raw/attempts.jsonl"):
        continue
    top = d[len(A) + 1:].split("/")[0]
    spot = "right" if re.match(r"c_[a-z]+_rt\d+_v5$", top) else "centre"
    obj = os.path.basename(d)
    rendered = os.path.isfile(f"{d}/.render_done") and os.path.isfile(f"{d}/lerobot/meta/info.json")
    if spot == "centre" and not rendered:
        continue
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
        if p is not None:
            pts[(obj, spot)].append((p[0], p[1], (f"{d}/lerobot", i) in sel, rendered))

src = collections.defaultdict(list)   # right-spot carry sources (what the right-bin collection replays)
random.seed(0)
for obj in OBJS:
    fs = glob.glob(f"{C}/shard_*/{obj}/raw/episodes/*_success.h5")
    for f in random.sample(fs, min(1500, len(fs))):
        try:
            with h5py.File(f, "r") as h:
                if str(h.attrs.get("bin_spot", "")) == "right":
                    p = h["obj_pos"][0]
                    src[obj].append((float(p[0]), float(p[1])))
        except Exception:
            pass

fig = plt.figure(figsize=(16, 13))
gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 0.42], hspace=0.32, wspace=0.18)
rows = []
for r, spot in enumerate(("centre", "right")):
    for c, obj in enumerate(OBJS):
        ax = fig.add_subplot(gs[r, c])
        P = pts[(obj, spot)]
        ns = sum(1 for p in P if p[2])
        if spot == "centre":
            allp = [p for p in P if not p[2]]
            ax.scatter([-p[1] for p in allp], [p[0] for p in allp], s=1, c="#c8c8c8", lw=0, label=f"available ({len(P)})")
            sp = [p for p in P if p[2]]
            ax.scatter([-p[1] for p in sp], [p[0] for p in sp], s=5, c=COL[obj], lw=0, label=f"picked ({len(sp)})")
            near = sum(1 for p in sp if p[0] < 0.24)
            cells = len({(int(p[0] * 100), int(p[1] * 100)) for p in sp})
            title = f"{obj} | bin top (centre spot)\npicked {len(sp)}, {cells} cells, x<0.24 m: {100 * near / max(1, len(sp)):.0f}%"
            rows.append([obj, "top (centre)", len(P), len(sp), cells, f"{100 * near / max(1, len(sp)):.0f}%"])
        else:
            S = src[obj]
            ax.scatter([-p[1] for p in S], [p[0] for p in S], s=4, c="#9a9a9a", lw=0, label=f"carry source demos, right bin (sample {len(S)})")
            rp = [p for p in P if p[3]]
            up = [p for p in P if not p[3]]
            if up:
                ax.scatter([-p[1] for p in up], [p[0] for p in up], s=6, facecolors="none", edgecolors=COL[obj], lw=0.4,
                           label=f"v5 right collected, not rendered ({len(up)})")
            if rp:
                ax.scatter([-p[1] for p in rp], [p[0] for p in rp], s=5, c=COL[obj], lw=0, label=f"v5 right rendered ({len(rp)})")
            near = sum(1 for p in P if p[0] < 0.24)
            title = f"{obj} | bin right\nv5 collected {len(P)} (rendered {len(rp)}), x<0.24 m: {100 * near / max(1, len(P)):.0f}%"
            rows.append([obj, "right", len(P), len(rp), "-", f"{100 * near / max(1, len(P)):.0f}%" if P else "-"])
        bx, by = BIN[spot]
        ax.add_patch(Rectangle((-by - 0.09, bx - 0.07), 0.18, 0.14, fill=False, ec="k", lw=1.5, ls="--"))
        ax.text(-by, bx, "bin", ha="center", va="center", fontsize=9)
        ax.axhline(0.24, color="#555", lw=0.8, ls=":")
        ax.text(0.33, 0.245, "x = 0.24 m", fontsize=7, color="#555", ha="right")
        ax.set_xlim(-0.40, 0.48); ax.set_ylim(0.08, 0.72); ax.set_aspect("equal")
        ax.set_xlabel("<- robot left      y (m, right is +)      robot right ->", fontsize=8)
        ax.set_ylabel("x (m, forward from the robot)", fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.legend(loc="upper left", fontsize=7, markerscale=3, framealpha=0.85)
        ax.grid(alpha=0.25)
axt = fig.add_subplot(gs[2, :]); axt.axis("off")
tb = axt.table(cellText=rows, colLabels=["object", "bin", "v5 available", "picked / rendered", "1 cm cells", "start x < 0.24 m"],
               loc="center", cellLoc="center")
tb.auto_set_font_size(False); tb.set_fontsize(9); tb.scale(1, 1.4)
fig.suptitle("v5 augmentation, object start positions (top-down, robot at the bottom) -- target 1666 per object per bin spot",
             fontsize=13)
fig.savefig(OUT, dpi=110, bbox_inches="tight")
print("saved", OUT, {k: len(v) for k, v in pts.items()}, {k: len(v) for k, v in src.items()})
