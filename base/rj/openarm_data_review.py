"""OpenArm real data review for the RLDX-2 runs (2026-11-20): per-subset counts, lengths, instructions, which arm moves,
action ranges, and frame sheets. Output: $OUT/summary.json + $OUT/sheets/*.jpg (start / middle / end frames, left eye;
plus one stereo pair per subset)."""

import json
import sys
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw

ROOT = Path("/sjw_alinlab/home/minyoung/openarm_real_data/openarm_wam_v1/robot")
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "/rlwrld-unified-checkpoints/minyoung/vwam/data_review")
SUBSETS = ["openarm_teleop_v3/bottle", "openarm_teleop_v3/cup", "openarm_teleop_v3/doll", "openarm_teleop_v3/snack",
           "openarm_ego_jungwook"]
CAMS = ["observation.images.camera_ego_left", "observation.images.camera_ego_right"]
ARM_L, ARM_R = slice(2, 9), slice(9, 16)  # 28-d: head 2 | left arm 7 | right arm 7 | left hand 6 | right hand 6
HAND_L, HAND_R = slice(16, 22), slice(22, 28)
(OUT / "sheets").mkdir(parents=True, exist_ok=True)


def frames_at(path: Path, idxs: list[int]) -> list[np.ndarray]:
    want, got = set(idxs), {}
    with av.open(str(path)) as c:
        for i, f in enumerate(c.decode(video=0)):
            if i in want:
                got[i] = f.to_ndarray(format="rgb24")
            if i >= max(idxs):
                break
    last = got[max(got)] if got else np.zeros((192, 256, 3), np.uint8)
    return [got.get(i, last) for i in idxs]


def label(img: np.ndarray, text: str) -> Image.Image:
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, im.width, 14], fill=(0, 0, 0))
    d.text((3, 1), text, fill=(255, 255, 255))
    return im


summary = {}
for sub in SUBSETS:
    base = ROOT / sub
    info = json.loads((base / "meta/info.json").read_text())
    fps = info["fps"]
    eps = [json.loads(l) for l in (base / "meta/episodes.jsonl").read_text().splitlines() if l.strip()]
    tasks = {}
    lens = []
    moves = {"left_arm": 0, "right_arm": 0, "both_arms": 0}
    hand_rng = []
    head_std = []
    for e in eps:
        lens.append(e["length"])
        for t in e.get("tasks", []):
            tasks[t] = tasks.get(t, 0) + 1
        p = base / info["data_path"].format(episode_chunk=e["episode_index"] // 1000, episode_index=e["episode_index"])
        a = np.stack(pq.read_table(p, columns=["action"]).column("action").to_pylist()).astype(np.float32)
        l_mv = float(np.abs(a[:, ARM_L] - a[0, ARM_L]).max())
        r_mv = float(np.abs(a[:, ARM_R] - a[0, ARM_R]).max())
        lm, rm = l_mv > 0.15, r_mv > 0.15
        moves["both_arms" if (lm and rm) else "left_arm" if lm else "right_arm" if rm else "right_arm"] += 1
        hand_rng.append([float(a[:, HAND_L].max() - a[:, HAND_L].min()), float(a[:, HAND_R].max() - a[:, HAND_R].min())])
        head_std.append(float(a[:, 0:2].std(0).max()))
    lens = np.asarray(lens)
    stats = json.loads((base / "meta/stats.json").read_text())
    act = stats.get("action", {})
    summary[sub] = {
        "fps": fps, "episodes": len(eps), "frames": int(lens.sum()),
        "seconds": {"min": round(lens.min() / fps, 1), "median": round(float(np.median(lens)) / fps, 1),
                    "max": round(lens.max() / fps, 1), "total_min": round(lens.sum() / fps / 60, 1)},
        "len_hist_s": np.histogram(lens / fps, bins=[0, 10, 15, 20, 25, 30, 40, 60, 120])[0].tolist(),
        "tasks": dict(sorted(tasks.items(), key=lambda kv: -kv[1])),
        "arm_use": moves,
        "hand_range_median": [round(float(np.median([h[0] for h in hand_rng])), 3),
                              round(float(np.median([h[1] for h in hand_rng])), 3)],
        "head_moves_eps": int(sum(s > 0.02 for s in head_std)),
        "action_min": [round(x, 3) for x in act.get("min", [])],
        "action_max": [round(x, 3) for x in act.get("max", [])],
        "state_names_len": len(info["features"]["observation.state"].get("names", [])),
        "action_names_len": len(info["features"]["action"].get("names", [])),
    }
    # sheet: 4 episodes spread over the subset x (start, middle, end), left eye
    pick = [eps[i] for i in np.linspace(0, len(eps) - 1, 4).astype(int)]
    rows = []
    for e in pick:
        n = e["length"]
        v = base / info["video_path"].format(episode_chunk=e["episode_index"] // 1000, video_key=CAMS[0],
                                             episode_index=e["episode_index"])
        ims = frames_at(v, [0, n // 2, n - 1])
        task = (e.get("tasks") or [""])[0][:48]
        rows.append([label(ims[0], f"ep{e['episode_index']} t=0  {task}"), label(ims[1], f"t={n // 2 / fps:.1f}s"),
                     label(ims[2], f"t={(n - 1) / fps:.1f}s")])
    W, H = 256, 192
    sheet = Image.new("RGB", (W * 3, H * len(rows)), (0, 0, 0))
    for r, row in enumerate(rows):
        for c, im in enumerate(row):
            sheet.paste(im.resize((W, H)), (c * W, r * H))
    name = sub.replace("/", "__")
    sheet.save(OUT / "sheets" / f"{name}.jpg", quality=85)
    # stereo pair at the middle of the first picked episode
    e = pick[1]
    pair = [frames_at(base / info["video_path"].format(episode_chunk=e["episode_index"] // 1000, video_key=k,
                                                        episode_index=e["episode_index"]), [e["length"] // 2])[0]
            for k in CAMS]
    st = Image.new("RGB", (W * 2, H))
    st.paste(label(pair[0], "camera_ego_left").resize((W, H)), (0, 0))
    st.paste(label(pair[1], "camera_ego_right").resize((W, H)), (W, 0))
    st.save(OUT / "sheets" / f"{name}__stereo.jpg", quality=85)
    print(sub, summary[sub]["episodes"], summary[sub]["seconds"], summary[sub]["arm_use"], flush=True)

(OUT / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
print("DONE", OUT)
