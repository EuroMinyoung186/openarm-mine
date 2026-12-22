"""rj 12-05 (user "v5 실시간으로 확인할수 있는 코드줘" -> "오른쪽 bin 그러고 중앙 bin 그리고 각 물체마다 어디 위치해 있는지
보여주는거 통계적으로"): live map + statistics of where the objects start in the v5 augmentation data, per bin spot
(top = centre spot, sets c_<obj>_r<shard>_v5 / right = right spot, sets c_<obj>_rt<shard>_v5) and object.
  map  : episodes per 1 cm x 1 cm cell of the object start (top-down, robot at the bottom), log colour; bin outlined
  table: success episodes (rendered), 1 cm cells used, cells with >= 5 episodes, x / y range (1-99 %), share of starts
         closer than 0.24 m to the robot, episodes in the last hour
Read-only (directory listings + raw/attempts.jsonl). Writes one PNG and prints the table.
    cd /rlwrld-unified-checkpoints/minyoung/vwam/vwam_rj2
    .venv/bin/python rj/v5_posmap.py [--out PNG] [--rendered_only] [--watch SECONDS]
"""
import argparse
import collections
import glob
import json
import os
import re
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle

A = "/sjw_alinlab/home/minyoung/openarm_sim_data/s2l_aug_dpp"
OBJS = ("ball", "bottle", "box")
SPOTS = ("top", "right")
BIN = {"top": (0.62, -0.03), "right": (0.3925, -0.335)}
TARGET = 1666
CELL = float(os.environ.get("V5_CELL", "0.05"))   # square size of the count map (m)


def scan(rendered_only, picked=None):
    """picked: set of (lerobot dir, episode_index) from a select_v5bal.py list -> only those episodes."""
    pts = collections.defaultdict(list)   # (obj, spot) -> [(x, y, rendered, recent)]
    now = time.time()
    for d in glob.glob(f"{A}/c_*_v5/r*/*/*"):
        ep = f"{d}/raw/episodes"
        if not (os.path.isdir(ep) and os.path.isfile(f"{d}/raw/attempts.jsonl")):
            continue
        rendered = os.path.isfile(f"{d}/.render_done")
        if rendered_only and not rendered:
            continue
        top = d[len(A) + 1:].split("/")[0]
        spot = "right" if re.match(r"c_[a-z]+_rt\d+_v5$", top) else "top"
        pos = {}
        for line in open(f"{d}/raw/attempts.jsonl"):
            try:
                r = json.loads(line)
            except Exception:
                continue
            if "obj0" in r:
                pos[(int(r["wave"]), int(r["slot"]))] = r["obj0"]
        if picked is not None:
            stems = sorted(n for n in os.listdir(ep) if n.endswith("_success.h5"))
            keep = {stems[i] for (ld, i) in picked if ld == f"{d}/lerobot" and i < len(stems)}
            if not keep:
                continue
        with os.scandir(ep) as it:
            for e in it:
                if picked is not None and e.name not in keep:
                    continue
                m = re.search(r"_w(\d+)_s(\d+)_success\.h5$", e.name)
                p = pos.get((int(m.group(1)), int(m.group(2)))) if m else None
                if p is not None:
                    pts[(os.path.basename(d), spot)].append((p[0], p[1], rendered, now - e.stat().st_mtime < 3600))
    return pts


def stats(P):
    if not P:
        return None
    X = np.array([p[0] for p in P]); Y = np.array([p[1] for p in P])
    cells = collections.Counter(zip(np.floor(X * 100).astype(int), np.floor(Y * 100).astype(int)))
    return dict(n=len(P), n_r=sum(p[2] for p in P), hour=sum(p[3] for p in P), cells=len(cells),
                cells5=sum(v >= 5 for v in cells.values()), x=(np.percentile(X, 1), np.percentile(X, 99)),
                y=(np.percentile(Y, 1), np.percentile(Y, 99)), near=100 * (X < 0.24).mean())


def draw(pts, out, rendered_only):
    fig = plt.figure(figsize=(16, 12.5))
    gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 0.45], hspace=0.33, wspace=0.2)
    xe = np.round(np.arange(0.10, 0.60 + 1e-9, CELL), 3); ye = np.round(np.arange(-0.25, 0.25 + 1e-9, CELL), 3)
    rows = []
    for r, spot in enumerate(SPOTS):
        for c, obj in enumerate(OBJS):
            ax = fig.add_subplot(gs[r, c])
            P = pts.get((obj, spot), [])
            s = stats(P)
            if s:
                # rj 12-05 (user "작은 네모로 특정구간에 몇개있는지로"): count per CELL x CELL square, number written inside
                H, _, _ = np.histogram2d([-p[1] for p in P], [p[0] for p in P], bins=[ye, xe])
                Hm = np.ma.masked_equal(H.T, 0)
                ax.pcolormesh(ye, xe, Hm, cmap="Blues", vmin=0, vmax=max(1, Hm.max()), edgecolors="#bbbbbb", linewidth=0.4)
                for i in range(len(ye) - 1):
                    for j in range(len(xe) - 1):
                        v = int(H[i, j])
                        if v:
                            ax.text((ye[i] + ye[i + 1]) / 2, (xe[j] + xe[j + 1]) / 2, str(v), ha="center", va="center",
                                    fontsize=6, color="white" if v > 0.6 * Hm.max() else "black")
                title = (f"{obj} | bin {spot}: {s['n']} eps ({s['n_r']} rendered)\n"
                         f"{s['cells']} cells, {s['cells5']} with >=5, x<0.24 m {s['near']:.0f}%")
                rows.append([obj, spot, s["n"], s["n_r"], f"{s['n_r'] / TARGET * 100:.0f}%", s["cells"], s["cells5"],
                             f"{s['x'][0]:.2f}..{s['x'][1]:.2f}", f"{s['y'][0]:+.2f}..{s['y'][1]:+.2f}",
                             f"{s['near']:.0f}%", s["hour"]])
            else:
                title = f"{obj} | bin {spot}: no episodes yet"
                rows.append([obj, spot, 0, 0, "0%", 0, 0, "-", "-", "-", 0])
            bx, by = BIN[spot]
            ax.add_patch(Rectangle((-by - 0.09, bx - 0.07), 0.18, 0.14, fill=False, ec="red", lw=1.5, ls="--"))
            ax.text(-by, bx, "bin", ha="center", va="center", fontsize=9, color="red")
            ax.axhline(0.24, color="#444", lw=0.8, ls=":")
            ax.text(0.44, 0.245, "x = 0.24 m", fontsize=7, color="#444", ha="right")
            ax.set_xlim(-0.45, 0.45); ax.set_ylim(0.08, 0.72); ax.set_aspect("equal")
            ax.set_xlabel("<- robot left        y (m)        robot right ->", fontsize=8)
            ax.set_ylabel("x (m, forward from the robot)", fontsize=8)
            ax.set_title(title, fontsize=10); ax.grid(alpha=0.2)
    axt = fig.add_subplot(gs[2, :]); axt.axis("off")
    tb = axt.table(cellText=rows, colLabels=["object", "bin", "success eps", "rendered", "of 1666", "1 cm cells",
                                             "cells >=5", "x range (m)", "y range (m)", "x < 0.24 m", "last 1 h"],
                   loc="center", cellLoc="center")
    tb.auto_set_font_size(False); tb.set_fontsize(9); tb.scale(1, 1.4)
    fig.suptitle(f"v5 augmentation: episodes per {CELL*100:.0f} cm square of the object start, per bin spot and object "
                 f"({os.environ.get('V5_LABEL') or ('rendered sets only' if rendered_only else 'all collected')}) -- {time.strftime('%m-%d %H:%M')}",
                 fontsize=13)
    fig.savefig(out, dpi=105, bbox_inches="tight"); plt.close(fig)
    print(f"== {time.strftime('%m-%d %H:%M:%S')}  -> {out}")
    print(f"{'object':7s} {'bin':6s} {'success':>8s} {'rendered':>9s} {'of1666':>7s} {'cells':>6s} {'>=5':>5s} "
          f"{'x range':>11s} {'y range':>12s} {'x<0.24':>7s} {'1h':>5s}")
    for r in rows:
        print(f"{r[0]:7s} {r[1]:6s} {r[2]:8d} {r[3]:9d} {r[4]:>7s} {r[5]:6d} {r[6]:5d} {r[7]:>11s} {r[8]:>12s} {r[9]:>7s} {r[10]:5d}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/rlwrld-unified-checkpoints/minyoung/vwam/aug_results/v5_posmap_latest.png")
    ap.add_argument("--rendered_only", action="store_true")
    ap.add_argument("--watch", type=int, default=0, help="seconds between refreshes (0 = once)")
    ap.add_argument("--picked", default="", help="select_v5bal.py list (tsv): map only the episodes picked for training")
    a = ap.parse_args()
    while True:
        pk = None
        if a.picked:
            pk = {(l.split("\t")[0], int(l.split("\t")[1])) for l in open(a.picked).read().splitlines()[1:]}
        draw(scan(a.rendered_only, pk), a.out, a.rendered_only)
        if not a.watch:
            break
        time.sleep(a.watch)
