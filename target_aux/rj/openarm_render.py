"""OpenArm (RH56F1) robot render from the head ZED camera, for the real teleop data (2026-11-20).

  extract  (VWAM venv: av, pyarrow): real frames + 28-d states of chosen (subset, episode, frame) -> npz
  render   (env_isaaclab: mujoco 3.9): render arms + hands from zed_left_cam / zed_right_cam at 1280x720 and
           overlay on the real frame under two hypotheses for 1280x720 -> 192x256: center 4:3 crop, or squash.
  video    (env_isaaclab): render one whole episode at 192x256 with the chosen mapping -> mp4 side by side

Model: ~/sim2real-dpp/openarm-sim/external/mjcf/openarm/openarm_rh56f1.xml. The ZED optical centers are the sites
zed_left_cam / zed_right_cam on body pitch_motor_rotor_2 (axes in that body: X right, Y forward, Z up); the real
deployment uses the zed_right_cam site as its FK extrinsic (openarm-sim scene_constants.py). Intrinsics: ZED 2i HD720
right, fx = fy = 526.69, cx = 637.29, cy = 359.97 (intrinsics_720p_right.json); used for both eyes.
Hand: 6 driven joints per hand from the data, the rest follow the MJCF equality polycoefs.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np

MJCF = Path.home() / "sim2real-dpp/openarm-sim/external/mjcf/openarm/openarm_rh56f1.xml"
DATA = Path.home() / "openarm_real_data/openarm_wam_v1/robot"
W, H, FX, FY, CX, CY = 1280, 720, 526.6897583, 526.6897583, 637.2944336, 359.9664307
STATE_NAMES = [  # 28-d layout of the data (cup/doll/snack info.json; bottle's list misses left_hand_thumb_1)
    "openarm_head_pitch", "openarm_head_yaw",
    *[f"openarm_left_joint{i}" for i in range(1, 8)], *[f"openarm_right_joint{i}" for i in range(1, 8)],
    *[f"left_hand_{n}_joint" for n in ("thumb_1", "thumb_2", "index_1", "middle_1", "ring_1", "little_1")],
    *[f"right_hand_{n}_joint" for n in ("thumb_1", "thumb_2", "index_1", "middle_1", "ring_1", "little_1")],
]
HIDE_BODIES = {"openarm_base", "pitch_motor_rotor_1", "pitch_motor_rotor_2"}  # head + torso: arms and hands only


# ---------------------------------------------------------------------------------------------- extract (venv)
def extract(out: str, picks: list[tuple[str, int, float]]) -> None:
    import av
    import pyarrow.parquet as pq

    rec = []
    for sub, ep, frac in picks:
        base = DATA / sub
        info = json.loads((base / "meta/info.json").read_text())
        p = base / info["data_path"].format(episode_chunk=ep // 1000, episode_index=ep)
        st = np.stack(pq.read_table(p, columns=["observation.state"]).column("observation.state").to_pylist())
        fi = int(frac * (len(st) - 1))
        imgs = []
        for cam in ("observation.images.camera_ego_left", "observation.images.camera_ego_right"):
            v = base / info["video_path"].format(episode_chunk=ep // 1000, video_key=cam, episode_index=ep)
            with av.open(str(v)) as c:
                for i, f in enumerate(c.decode(video=0)):
                    if i == fi:
                        imgs.append(f.to_ndarray(format="rgb24"))
                        break
        rec.append(dict(sub=sub, ep=ep, frame=fi, state=st[fi].astype(np.float32), left=imgs[0], right=imgs[1]))
        print(sub, ep, fi, imgs[0].shape, flush=True)
    np.savez_compressed(out, recs=np.array(rec, dtype=object))


def extract_episode(out: str, sub: str, ep: int, cam: str = "observation.images.camera_ego_left") -> None:
    import av
    import pyarrow.parquet as pq

    base = DATA / sub
    info = json.loads((base / "meta/info.json").read_text())
    p = base / info["data_path"].format(episode_chunk=ep // 1000, episode_index=ep)
    st = np.stack(pq.read_table(p, columns=["observation.state"]).column("observation.state").to_pylist())
    v = base / info["video_path"].format(episode_chunk=ep // 1000, video_key=cam, episode_index=ep)
    with av.open(str(v)) as c:
        frames = np.stack([f.to_ndarray(format="rgb24") for f in c.decode(video=0)])
    np.savez_compressed(out, state=st.astype(np.float32), frames=frames, fps=info["fps"])
    print("episode", sub, ep, frames.shape, st.shape)


# ---------------------------------------------------------------------------------------------- render (mujoco)
class OpenArmRenderer:
    def __init__(self, width=W, height=H):
        import mujoco

        self.mj = mujoco
        spec = mujoco.MjSpec.from_file(str(MJCF))
        head = spec.body("pitch_motor_rotor_2")
        fovy = math.degrees(2 * math.atan(H / 2 / FY))
        for eye, x in (("left", -0.06), ("right", 0.06)):
            # MuJoCo cameras look along -z with +y up: x_cam = body X, y_cam = body Z, z_cam = -body Y  ->  view along
            # body +Y. That frame is Rx(+90 deg): quat (cos 45, sin 45, 0, 0).
            head.add_camera(name=f"zed_{eye}", pos=[x, 0.047, 0.0285], quat=[0.70710678, 0.70710678, 0, 0], fovy=fovy)
        self.model = spec.compile()
        m = self.model
        for g in range(m.ngeom):
            body = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g])
            if body in HIDE_BODIES or m.geom_rgba[g, 3] == 0:
                m.geom_rgba[g] = (0, 0, 0, 0)
            else:
                m.geom_rgba[g] = (0.62, 0.62, 0.62, 1.0)
        m.vis.global_.offwidth, m.vis.global_.offheight = max(width, 1280), max(height, 720)
        m.vis.quality.offsamples = 4
        self.data = mujoco.MjData(m)
        self.renderer = mujoco.Renderer(m, height=height, width=width)
        self.qadr = {n: m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in
                     [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(m.njnt)]}
        # equality "joint" constraints: joint1 = c1 * joint2 (polycoef c0..c4, c0 = 0 here)
        self.mimic = []
        for e in range(m.neq):
            if m.eq_type[e] == mujoco.mjtEq.mjEQ_JOINT:
                j1, j2 = m.eq_obj1id[e], m.eq_obj2id[e]
                self.mimic.append((m.jnt_qposadr[j1], m.jnt_qposadr[j2], m.eq_data[e, :5].copy()))

    def set_state(self, s28: np.ndarray) -> None:
        q = self.data.qpos
        q[:] = 0
        for name, v in zip(STATE_NAMES, s28):
            q[self.qadr[name]] = v
        for _ in range(3):  # chains (thumb_4 <- thumb_3 <- thumb_2)
            for a1, a2, c in self.mimic:
                x = q[a2]
                q[a1] = c[0] + c[1] * x + c[2] * x ** 2 + c[3] * x ** 3 + c[4] * x ** 4
        self.mj.mj_kinematics(self.model, self.data)
        self.mj.mj_camlight(self.model, self.data)

    def render(self, eye: str) -> tuple[np.ndarray, np.ndarray]:
        r = self.renderer
        r.update_scene(self.data, camera=f"zed_{eye}")
        rgb = r.render().copy()
        r.enable_segmentation_rendering()
        r.update_scene(self.data, camera=f"zed_{eye}")
        seg = r.render()
        r.disable_segmentation_rendering()
        mask = seg[..., 0] >= 0
        return rgb, mask


def to_192x256(img: np.ndarray, how: str) -> np.ndarray:
    import cv2

    h, w = img.shape[:2]
    if how == "crop":
        cw = int(round(h * 4 / 3))
        x0 = (w - cw) // 2
        img = img[:, x0 : x0 + cw]
    return cv2.resize(img.astype(np.uint8), (256, 192), interpolation=cv2.INTER_AREA)


def overlay(real: np.ndarray, rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    import cv2

    out = real.astype(np.float32).copy()
    m = mask.astype(bool)
    out[m] = 0.45 * out[m] + 0.55 * np.array([255, 80, 40], np.float32)
    edge = cv2.Canny(mask.astype(np.uint8) * 255, 50, 150) > 0
    out[edge] = (255, 255, 0)
    return out.clip(0, 255).astype(np.uint8)


def render_overlays(npz: str, out_png: str) -> None:
    import cv2

    recs = np.load(npz, allow_pickle=True)["recs"]
    R = OpenArmRenderer()
    rows = []
    for rec in recs:
        R.set_state(rec["state"])
        row = [rec["left"]]
        for eye in ("left",):
            rgb, mask = R.render(eye)
            for how in ("crop", "squash"):
                m = to_192x256(mask.astype(np.uint8) * 255, how) > 127
                row.append(overlay(rec[eye], None, m))
        rgb, mask = R.render("left")
        row.append(to_192x256(rgb, "crop"))
        rows.append(np.concatenate(row, axis=1))
        print(rec["sub"], rec["ep"], rec["frame"], "mask frac", round(float(mask.mean()), 3), flush=True)
    sheet = np.concatenate(rows, axis=0)
    hdr = np.zeros((18, sheet.shape[1], 3), np.uint8)
    for i, t in enumerate(["real (left eye)", "overlay: center 4:3 crop", "overlay: squash 16:9", "render (crop)"]):
        cv2.putText(hdr, t, (4 + 256 * i, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
    cv2.imwrite(out_png, cv2.cvtColor(np.concatenate([hdr, sheet], 0), cv2.COLOR_RGB2BGR))
    print("wrote", out_png)


def render_video(npz: str, out_mp4: str, fit_json: str, eye: str = "left") -> None:
    """[real | render | overlay] for one whole episode, the render mapped with the fitted window."""
    import cv2

    d = np.load(npz)
    st, frames, fps = d["state"], d["frames"], int(d["fps"])
    _, aspect, h, dx, dy = json.loads(Path(fit_json).read_text())["top"][0]
    R = OpenArmRenderer()
    vw = cv2.VideoWriter(out_mp4, cv2.VideoWriter_fourcc(*"mp4v"), fps, (256 * 3, 192))
    for s, f in zip(st, frames):
        R.set_state(s)
        rgb, mask = R.render(eye)
        r = window_to_192x256(rgb, aspect, h, dx, dy)
        m = window_to_192x256(mask.astype(np.uint8) * 255, aspect, h, dx, dy) > 127
        vw.write(cv2.cvtColor(np.concatenate([f, r, overlay(f, None, m)], 1), cv2.COLOR_RGB2BGR))
    vw.release()
    print("wrote", out_mp4, len(st))


def fit_window(npz: str, out_json: str, eye: str = "left") -> None:
    """Find the 1280x720 window that, resized to 256x192, best matches the real frames. Real "robot" pixels are
    approximated by dark pixels below the top 20 % (black hands / dark arm covers on a light table); the score is
    the IoU with the render mask, summed over all picked frames. Windows: height h, width h * aspect, centre
    offset (dx, dy); aspect 4/3 = a crop, 16/9 = a squash of the full width."""
    import cv2

    recs = np.load(npz, allow_pickle=True)["recs"]
    R = OpenArmRenderer()
    masks, reals = [], []
    for rec in recs:
        R.set_state(rec["state"])
        _, mask = R.render(eye)
        masks.append(cv2.resize(mask.astype(np.uint8), (640, 360), interpolation=cv2.INTER_AREA).astype(np.float32))
        g = cv2.cvtColor(rec[eye], cv2.COLOR_RGB2GRAY)
        d = (g < 60).astype(np.float32)
        d[: int(0.2 * 192)] = 0
        reals.append(d)
    best = []
    for aspect in (4 / 3, 16 / 9, 1.5):
        for h in np.arange(240, 721, 20):  # in 640x360 units h/2
            w = h * aspect
            for dx in range(-160, 161, 10):
                for dy in range(-120, 121, 10):
                    x0 = (1280 - w) / 2 + dx
                    y0 = (720 - h) / 2 + dy
                    # affine from 256x192 output to the 640x360 mask
                    sx, sy = (w / 2) / 256, (h / 2) / 192
                    M = np.array([[sx, 0, x0 / 2], [0, sy, y0 / 2]], np.float32)
                    score = 0.0
                    for mk, rl in zip(masks, reals):
                        m = cv2.warpAffine(mk, M, (256, 192), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP) > 0.5
                        inter = float((m & (rl > 0)).sum())
                        uni = float((m | (rl > 0)).sum()) + 1e-6
                        score += inter / uni
                    best.append((score / len(masks), round(aspect, 3), int(h), dx, dy))
    best.sort(reverse=True)
    ref = {}
    for a in (4 / 3, 16 / 9):
        h = 720
        w = h * (4 / 3 if a == 4 / 3 else 16 / 9)
        ref[round(a, 3)] = [b for b in best if b[1] == round(a, 3) and b[2] == 720 and b[3] == 0 and b[4] == 0]
    out = {"top": best[:15], "center_crop_4x3": ref[round(4 / 3, 3)][:1], "squash_16x9": ref[round(16 / 9, 3)][:1]}
    Path(out_json).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def window_to_192x256(img: np.ndarray, aspect: float, h: float, dx: float, dy: float) -> np.ndarray:
    import cv2

    w = h * aspect
    x0, y0 = (1280 - w) / 2 + dx, (720 - h) / 2 + dy
    M = np.array([[w / 256, 0, x0], [0, h / 192, y0]], np.float32)
    return cv2.warpAffine(img.astype(np.uint8), M, (256, 192), flags=cv2.INTER_AREA | cv2.WARP_INVERSE_MAP)


def render_overlays_fit(npz: str, fit_json: str, out_png: str, eye: str = "left") -> None:
    import cv2

    recs = np.load(npz, allow_pickle=True)["recs"]
    _, aspect, h, dx, dy = json.loads(Path(fit_json).read_text())["top"][0]
    R = OpenArmRenderer()
    rows = []
    for rec in recs:
        R.set_state(rec["state"])
        rgb, mask = R.render(eye)
        m = window_to_192x256(mask.astype(np.uint8) * 255, aspect, h, dx, dy) > 127
        r = window_to_192x256(rgb, aspect, h, dx, dy)
        rows.append(np.concatenate([rec[eye], overlay(rec[eye], None, m), r], axis=1))
    sheet = np.concatenate(rows, axis=0)
    cv2.imwrite(out_png, cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
    print("wrote", out_png, (aspect, h, dx, dy))


def render_all(out_root: str, fit_json: str, subset: str, eye: str = "left") -> None:
    """Render every episode of one subset from the states alone (no real frames) -> 192x256 mp4, robot on black.
    Written in LeRobot layout so it can be added as a video key: <out>/<subset>/videos/chunk-XXX/
    observation.images.render_ego_<eye>/episode_XXXXXX.mp4. Rendered at 640x360 (half of 720p, same fovy) and the
    fitted 1280x720 window is scaled by 1/2. Existing outputs are skipped (requeue-safe)."""
    import shutil
    import subprocess
    import time

    import cv2

    states = np.load(Path(out_root) / subset / "states.npz")  # from dump_states (VWAM venv; no pyarrow here)
    _, aspect, h, dx, dy = json.loads(Path(fit_json).read_text())["top"][0]
    w2, h2, dx2, dy2 = h * aspect / 2, h / 2, dx / 2, dy / 2
    x0, y0 = (640 - w2) / 2 + dx2, (360 - h2) / 2 + dy2
    M = np.array([[w2 / 256, 0, x0], [0, h2 / 192, y0]], np.float32)

    base = DATA / subset
    info = json.loads((base / "meta/info.json").read_text())
    fps = info["fps"]
    eps = [json.loads(l) for l in (base / "meta/episodes.jsonl").read_text().splitlines() if l.strip()]
    key = f"observation.images.render_ego_{eye}"
    out = Path(out_root) / subset
    out.mkdir(parents=True, exist_ok=True)
    (out / "render_meta.json").write_text(json.dumps(dict(
        mjcf=str(MJCF), eye=eye, fit_json=fit_json, window_1280x720=dict(aspect=aspect, h=h, dx=dx, dy=dy),
        fx_192x256=FX * 192 / h, cx_192x256=(CX - ((1280 - h * aspect) / 2 + dx)) * 256 / (h * aspect),
        cy_192x256=(CY - ((720 - h) / 2 + dy)) * 192 / h, hidden=sorted(HIDE_BODIES), fps=fps), indent=1))
    ffmpeg = shutil.which("ffmpeg")
    R = OpenArmRenderer(width=640, height=360)
    t0, nf = time.time(), 0
    for e in eps:
        ep = e["episode_index"]
        dst = out / "videos" / f"chunk-{ep // 1000:03d}" / key / f"episode_{ep:06d}.mp4"
        if dst.exists() and dst.stat().st_size > 0:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        st = states[f"ep{ep}"]
        tmp = dst.with_suffix(".tmp.mp4")
        if ffmpeg:
            proc = subprocess.Popen([ffmpeg, "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                     "-s", "256x192", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt",
                                     "yuv420p", "-crf", "18", "-g", "2", str(tmp)], stdin=subprocess.PIPE)
        else:
            vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (256, 192))
        for s in st:
            R.set_state(s)
            rgb, mask = R.render(eye)
            rgb[~mask] = 0
            r = cv2.warpAffine(rgb, M, (256, 192), flags=cv2.INTER_AREA | cv2.WARP_INVERSE_MAP)
            if ffmpeg:
                proc.stdin.write(np.ascontiguousarray(r).tobytes())
            else:
                vw.write(cv2.cvtColor(r, cv2.COLOR_RGB2BGR))
        if ffmpeg:
            proc.stdin.close()
            assert proc.wait() == 0, f"ffmpeg failed {dst}"
        else:
            vw.release()
        tmp.rename(dst)
        nf += len(st)
        print(f"{subset} ep {ep} {len(st)} frames  total {nf}  {nf / (time.time() - t0):.1f} fps", flush=True)
    print("DONE", subset, nf)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "dump_states":  # VWAM venv: <out>/<subset>/states.npz with ep<N> -> [T, 28]
        import pyarrow.parquet as pq

        base = DATA / sys.argv[3]
        info = json.loads((base / "meta/info.json").read_text())
        eps = [json.loads(l) for l in (base / "meta/episodes.jsonl").read_text().splitlines() if l.strip()]
        d = {}
        for e in eps:
            ep = e["episode_index"]
            p = base / info["data_path"].format(episode_chunk=ep // 1000, episode_index=ep)
            d[f"ep{ep}"] = np.stack(pq.read_table(p, columns=["observation.state"]).column("observation.state")
                                    .to_pylist()).astype(np.float32)
        o = Path(sys.argv[2]) / sys.argv[3]
        o.mkdir(parents=True, exist_ok=True)
        np.savez(o / "states.npz", **d)
        print("states", sys.argv[3], len(d), sum(len(v) for v in d.values()))
        sys.exit(0)
    if cmd == "render_all":
        render_all(sys.argv[2], sys.argv[3], sys.argv[4])
        sys.exit(0)
    if cmd == "extract":
        picks = [("openarm_teleop_v3/bottle", 0, 0.5), ("openarm_teleop_v3/bottle", 31, 0.3),
                 ("openarm_teleop_v3/cup", 0, 0.9), ("openarm_teleop_v3/cup", 35, 0.5),
                 ("openarm_teleop_v3/doll", 10, 0.5), ("openarm_teleop_v3/snack", 40, 0.5)]
        extract(sys.argv[2], picks)
    elif cmd == "extract_episode":
        extract_episode(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    elif cmd == "overlays":
        render_overlays(sys.argv[2], sys.argv[3])
    elif cmd == "fit":
        fit_window(sys.argv[2], sys.argv[3])
    elif cmd == "overlays_fit":
        render_overlays_fit(sys.argv[2], sys.argv[3], sys.argv[4])
    elif cmd == "video":
        render_video(sys.argv[2], sys.argv[3], sys.argv[4])
