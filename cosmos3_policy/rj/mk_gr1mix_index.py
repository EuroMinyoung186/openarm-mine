"""rj19 12-27 (user "총 3500편 이상 모이면 이거까지 섞어서 rldx2 학습한번 그러고 domain adaptation 넣어서 한번"):
  oa_v5sq20gr1.json    = oa_v5sq20 (7,412 sim episodes, unchanged) + GR1 tabletop demos moved to OpenArm (gr1oa_v1_1227)
  oa_v5sq20gr1rv.json  = the same + real teleop v3 / v4_1 VIDEO ONLY (rgb + robot render, "act_loss_off": the recorded
                         actions are never used), without the 40 v4 test episodes (oa_v4test) and the 15 v3 test ones
Both indexes carry the SAME stats: action range over sim, GR1, state range over sim, GR1, real (min of the per-source q01,
max of the per-source q99; train frames) (sim alone has zero range at the neck and the left arm / hand). Balance groups through ep["task"]: gr1_all, realv_v3, realv_v4.
    python rj/mk_gr1mix_index.py pack|index <gr1oa dir> [workers]"""
import glob, json, os, sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pyarrow as pa, pyarrow.parquet as pq

mode, G = sys.argv[1], Path(sys.argv[2]); W = int(sys.argv[3]) if len(sys.argv) > 3 else 12
I = Path("/rlwrld-unified-checkpoints/minyoung/vwam/openarm_index"); RGB, REN = "observation.images.camera_ego_left", "observation.images.render_an"
vid = lambda e: (G / f"lerobot/videos/chunk-{e // 1000:03d}/{RGB}/episode_{e:06d}.mp4", G / f"render_an_grey/videos/chunk-{e // 1000:03d}/{REN}/episode_{e:06d}.mp4")
par = lambda e: G / f"lerobot/data/chunk-{e // 1000:03d}/episode_{e:06d}.parquet"


def pack(p):
    import cv2
    cv2.setNumThreads(1); e = int(os.path.basename(p)[2:-4]); q = par(e)
    if q.exists(): return None
    z = np.load(p); n = len(z["state"]); c = str(z["cap"]); bad = []
    for v, wh in zip(vid(e), ((256, 192), (512, 320))):   # every frame decodes, right size, right count
        cap, k = cv2.VideoCapture(str(v)), 0
        while True:
            ok, f = cap.read()
            if not ok: break
            k += 1; ok2 = f.shape[1::-1] == wh
            if not ok2: bad.append(f"{v.name} size {f.shape}"); break
        if k != n: bad.append(f"{v} {k} frames, state {n}")
    if not (np.isfinite(z["state"]).all() and np.isfinite(z["action"]).all()): bad.append("not finite")
    if bad: return (e, bad)
    q.parent.mkdir(parents=True, exist_ok=True)
    t = pa.table({"observation.state": pa.array(list(z["state"])), "action": pa.array(list(z["action"])), "language_instruction": [c] * n, "timestamp": pa.array(np.arange(n, dtype=np.float32) / 20), "frame_index": np.arange(n), "episode_index": np.full(n, e)})
    pq.write_table(t, str(q) + ".tmp"); os.replace(str(q) + ".tmp", q); return None


def arr(a):
    p, start = a; t = pq.read_table(p, columns=["observation.state", "action"])
    return tuple(np.stack(t.column(k).to_pylist()).astype(np.float32)[start[0]:start[1]] for k in ("observation.state", "action"))


if __name__ == "__main__":
    E = sorted(glob.glob(str(G / "ep/ep*.npz")))
    with Pool(W) as pool:
        if mode == "pack":
            bad = [r for r in pool.imap_unordered(pack, E, chunksize=8) if r]; print(f"[pack] {len(E)} episodes, bad {len(bad)}", bad[:5], flush=True); sys.exit()
        s = json.load(open(I / "oa_v5sq20.json")); v3 = json.load(open(I / "oa_v5sq20_v3.json")); v4 = json.load(open(I / "oa_v4all.json")); hold = {int(e["episode_index"]) for e in json.load(open(I / "oa_v4test.json"))["episodes"]}
        assert s["rgb_key"] == RGB and s["render_key"] == REN; roots = list(s["roots"]); g0 = len(roots); roots.append(dict(name="gr1oa_v1_1227", data=str(G / "lerobot"), render=str(G / "render_an_grey"), cropped=False)); eps = [dict(e) for e in s["episodes"]]; gr = []
        for p in E:
            e = int(os.path.basename(p)[2:-4])
            if not par(e).exists(): continue
            z = np.load(p); demo = str(z["src"]).split("__v")[0]
            gr.append(dict(root=g0, episode_index=e, length=len(z["state"]), start=0, caption=str(z["cap"]), split="test" if sum(map(ord, demo)) % 25 == 0 else "train", task="gr1_all", src=str(z["src"])))
        real = []; rr = []
        for j, tag, keep in ((v3, "realv_v3", lambda r: "teleop_v3" in r["data"]), (v4, "realv_v4", lambda r: True)):
            m = {}
            for i, r in enumerate(j["roots"]):
                if keep(r): m[i] = g0 + 1 + len(rr); rr.append(r)
            for e in j["episodes"]:
                if e["root"] in m and not (int(e["episode_index"]) in hold if tag == "realv_v4" else e["split"] == "test"): real.append(dict(e, root=m[e["root"]], start=int(e.get("start", 0)), split="train", task=tag, act_loss_off=True))
        assert all("grey" in r["render"] for r in rr), rr
        allr = roots + rr; path = lambda e: (f"{allr[e['root']]['data']}/data/chunk-{e['episode_index'] // 1000:03d}/episode_{e['episode_index']:06d}.parquet", (int(e.get("start", 0)), int(e["length"])))
        X = {k: pool.map(arr, [path(e) for e in v if e["split"] == "train"], chunksize=16) for k, v in (("sim", eps), ("gr1", gr), ("real", real))}
    cat = lambda i, ks: np.concatenate([x[i] for k in ks for x in X[k]])
    stats = {}
    for n, i, ks in (("state", 0, ("sim", "gr1", "real")), ("action", 1, ("sim", "gr1"))):
        x = cat(i, ks); assert x.shape[1] == 28; Q = np.array([[np.quantile(cat(i, (k,)), q, 0) for k in ks] for q in (.01, .99)]); stats[n] = dict(q01=Q[0].min(0).tolist(), q99=Q[1].max(0).tolist(), mean=x.mean(0).tolist(), std=x.std(0).tolist())   # widest of the per-source ranges: pooled quantiles collapse where the (larger) sim part never moves
        r0 = np.array(s["stats"][n]["q99"]) - np.array(s["stats"][n]["q01"]); print(f"[stats] {n} new range / sim-only range (right arm, right hand)", np.round((np.array(stats[n]["q99"]) - np.array(stats[n]["q01"]))[[*range(9, 16), *range(22, 28)]] / np.maximum(r0[[*range(9, 16), *range(22, 28)]], 1e-6), 2).tolist())
        for k in X:
            y = cat(i, (k,)); lo, hi = np.array(stats[n]["q01"]), np.array(stats[n]["q99"]); r = np.maximum(hi - lo, 1e-3); print(f"[stats] {n} {k}: % of frames outside q01-q99 by >10% of the range, per joint", (((y < lo - .1 * r) | (y > hi + .1 * r)).mean(0) * 100).round().astype(int).tolist())
        print(f"[stats] {n} range", np.round(np.array(stats[n]["q99"]) - np.array(stats[n]["q01"]), 2).tolist())
    for name, rs, es in (("oa_v5sq20gr1", roots, eps + gr), ("oa_v5sq20gr1rv", allr, eps + gr + real)):
        tr = [e for e in es if e["split"] == "train"]; out = dict(roots=rs, episodes=es, stats=stats, rgb_key=RGB, render_key=REN, train_frames=int(sum(e["length"] - e.get("start", 0) for e in tr)), n_train=len(tr), n_test=len(es) - len(tr), note=__doc__)
        json.dump(out, open(I / f"{name}.json", "w")); print(f"[index] {name}: {len(es)} episodes", Counter(e.get("task", "sim") + "/" + e["split"] for e in es), flush=True)
    print("[index] gr1 per recorded task", Counter(e["src"].split("__")[0] for e in gr if e["split"] == "train").most_common())
