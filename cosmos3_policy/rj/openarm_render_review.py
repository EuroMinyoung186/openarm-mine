"""Review of the full v3 robot render (render_fit1, 2026-11-20). VWAM venv (av, numpy, PIL).

Per episode: decode real left-eye video + render video, proxy IoU every 5th frame (real robot ~ dark pixels below the
top 20 %, render robot = non-black pixels). Outputs to $OUT: review.json, sheets/<subset>.jpg (4 episodes x 3 times,
real | overlay), sheets/worst.jpg (6 lowest-IoU episodes), videos/<subset>.mp4 (3 episodes stacked, each row
real | render | overlay)."""

import json
import sys
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw

DATA = Path("/sjw_alinlab/home/minyoung/openarm_real_data/openarm_wam_v1/robot")
REND = Path("/sjw_alinlab/home/minyoung/openarm_real_data/openarm_wam_v1/render_fit1")
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "/rlwrld-unified-checkpoints/minyoung/vwam/openarm_render/review_fit1")
SUBS = ["bottle", "cup", "doll", "snack"]
CAM = "observation.images.camera_ego_left"
RKEY = "observation.images.render_ego_left"
(OUT / "sheets").mkdir(parents=True, exist_ok=True)
(OUT / "videos").mkdir(parents=True, exist_ok=True)


def decode(p: Path) -> np.ndarray:
    with av.open(str(p)) as c:
        return np.stack([f.to_ndarray(format="rgb24") for f in c.decode(video=0)])


def masks(real: np.ndarray, rend: np.ndarray):
    g = real.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    r = g < 60
    r[:, : int(0.2 * 192)] = False
    m = rend.max(-1) > 20
    return r, m


def overlay(real: np.ndarray, m: np.ndarray) -> np.ndarray:
    out = real.astype(np.float32).copy()
    out[m] = 0.45 * out[m] + 0.55 * np.array([255, 80, 40], np.float32)
    e = m ^ (np.roll(m, 1, 0) & np.roll(m, -1, 0) & np.roll(m, 1, 1) & np.roll(m, -1, 1))
    out[e & m] = (255, 255, 0)
    return out.clip(0, 255).astype(np.uint8)


def label(img: np.ndarray, text: str) -> np.ndarray:
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, im.width, 13], fill=(0, 0, 0))
    d.text((3, 1), text, fill=(255, 255, 255))
    return np.asarray(im)


review = {}
allep = []
for sub in SUBS:
    base = DATA / "openarm_teleop_v3" / sub
    info = json.loads((base / "meta/info.json").read_text())
    eps = [json.loads(l) for l in (base / "meta/episodes.jsonl").read_text().splitlines() if l.strip()]
    rows = []
    for e in eps:
        ep = e["episode_index"]
        real = decode(base / info["video_path"].format(episode_chunk=ep // 1000, video_key=CAM, episode_index=ep))
        rend = decode(REND / "openarm_teleop_v3" / sub / "videos" / f"chunk-{ep // 1000:03d}" / RKEY /
                      f"episode_{ep:06d}.mp4")
        n = min(len(real), len(rend))
        ious = []
        for i in range(0, n, 5):
            r, m = masks(real[i], rend[i])
            ious.append(float((r & m).sum()) / (float((r | m).sum()) + 1e-6))
        rec = dict(sub=sub, ep=ep, n_real=len(real), n_render=len(rend), iou=round(float(np.mean(ious)), 4),
                   iou_min=round(float(np.min(ious)), 4), task=(e.get("tasks") or [""])[0])
        rows.append(rec)
        allep.append(rec)
    ious = np.array([r["iou"] for r in rows])
    review[sub] = dict(episodes=len(rows), frames_match=all(r["n_real"] == r["n_render"] for r in rows),
                       iou_mean=round(float(ious.mean()), 4), iou_p10=round(float(np.percentile(ious, 10)), 4),
                       iou_min=round(float(ious.min()), 4), iou_max=round(float(ious.max()), 4),
                       hist=np.histogram(ious, bins=np.linspace(0, 0.8, 17))[0].tolist(), per_episode=rows)
    print(sub, review[sub]["episodes"], review[sub]["frames_match"], review[sub]["iou_mean"], flush=True)

    # sheet: 4 episodes spread over the subset x (25 %, 50 %, 75 %) -> real | overlay
    pick = [rows[i]["ep"] for i in np.linspace(0, len(rows) - 1, 4).astype(int)]
    sheet_rows = []
    for ep in pick:
        real = decode(base / info["video_path"].format(episode_chunk=ep // 1000, video_key=CAM, episode_index=ep))
        rend = decode(REND / "openarm_teleop_v3" / sub / "videos" / f"chunk-{ep // 1000:03d}" / RKEY /
                      f"episode_{ep:06d}.mp4")
        cells = []
        for frac in (0.25, 0.5, 0.75):
            i = int(frac * (min(len(real), len(rend)) - 1))
            _, m = masks(real[i], rend[i])
            cells += [label(real[i], f"ep{ep} t={i / 20:.1f}s real"), label(overlay(real[i], m), "overlay")]
        sheet_rows.append(np.concatenate(cells, 1))
    Image.fromarray(np.concatenate(sheet_rows, 0)).save(OUT / "sheets" / f"{sub}.jpg", quality=85)

    # video: 3 episodes stacked, each row real | render | overlay, cut to the shortest
    vids = []
    for ep in pick[:3]:
        real = decode(base / info["video_path"].format(episode_chunk=ep // 1000, video_key=CAM, episode_index=ep))
        rend = decode(REND / "openarm_teleop_v3" / sub / "videos" / f"chunk-{ep // 1000:03d}" / RKEY /
                      f"episode_{ep:06d}.mp4")
        vids.append((ep, real, rend))
    T = min(min(len(a), len(b)) for _, a, b in vids)
    with av.open(str(OUT / "videos" / f"{sub}.mp4"), "w") as c:
        s = c.add_stream("libx264", rate=20)
        s.width, s.height, s.pix_fmt = 768, 576, "yuv420p"
        s.options = {"crf": "20"}
        for t in range(T):
            fr = []
            for ep, real, rend in vids:
                _, m = masks(real[t], rend[t])
                fr.append(np.concatenate([label(real[t], f"{sub} ep{ep} real"), label(rend[t], "render"),
                                          label(overlay(real[t], m), "overlay")], 1))
            for p in s.encode(av.VideoFrame.from_ndarray(np.concatenate(fr, 0), format="rgb24")):
                c.mux(p)
        for p in s.encode():
            c.mux(p)

# worst 6 episodes: middle frame real | overlay
worst = sorted(allep, key=lambda r: r["iou"])[:6]
wr = []
for r in worst:
    base = DATA / "openarm_teleop_v3" / r["sub"]
    info = json.loads((base / "meta/info.json").read_text())
    ep = r["ep"]
    real = decode(base / info["video_path"].format(episode_chunk=ep // 1000, video_key=CAM, episode_index=ep))
    rend = decode(REND / "openarm_teleop_v3" / r["sub"] / "videos" / f"chunk-{ep // 1000:03d}" / RKEY /
                  f"episode_{ep:06d}.mp4")
    cells = []
    for frac in (0.3, 0.6):
        i = int(frac * (min(len(real), len(rend)) - 1))
        _, m = masks(real[i], rend[i])
        cells += [label(real[i], f"{r['sub']} ep{ep} IoU {r['iou']:.2f}"), label(overlay(real[i], m), "overlay")]
    wr.append(np.concatenate(cells, 1))
Image.fromarray(np.concatenate(wr, 0)).save(OUT / "sheets" / "worst.jpg", quality=85)
review["worst"] = worst
(OUT / "review.json").write_text(json.dumps(review, indent=1, ensure_ascii=False))
print("DONE", OUT)
