"""rj 12-06 (user: rgb-only runs with the target head too -> "head를 rgb 토큰 위로 옮기고, 정답을 rgb 카메라 좌표로 새로
... 이것도 만들어 달라는거였어"): target labels in the RGB image (ego left camera, 256 x 192) instead of the robot render.

Same chain as project_targets.py (h5 obj_pos / obj_quat + the object's local box -> openarm_base frame) with the rgb camera
of the sim renders: sim2lerobot/render/cam_jitter.py mujoco_head_camera(1.1257) (the Isaac head camera in the base frame,
ROS optical: x right, y down, z forward) moved by the episode's own jitter draw (raw/cam_jitter.json[stem], apply_ros,
exactly as run_render.py / boxes_sim.py), pinhole K of cam_jitter (fy = 526.69 * 192 / 720, centre 128, 96).
visible = in front (z > 2 cm) and inside 256 x 192. Occlusion is not modelled (as for the render labels).
Output fields as project_targets.py (kp, vis, ctr, cvis, hull, hn) in RGB px; the train rgb crop aug is applied by the
dataset (rj_target_aux.target_labels(crop=...)).
  check <set dir> <out png>         overlay: 3 episodes x 3 frames of the rgb video with corners (red) + mask outline (green)
  run   <set list> <out root>       <out root>/<lerobot key>/targets.npz
Python: robocasa_gr1 (mujoco, cv2, h5py).
"""
import json
import os
import sys
from multiprocessing import Pool

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/sjw_alinlab/home/minyoung/sim2real-dpp/dataset/sim2lerobot/render")
import cam_jitter as CJ  # noqa: E402
import project_targets as PT  # noqa: E402

W, H = 256, 192
K = CJ.K
BASE_POS, BASE_Q = CJ.mujoco_head_camera(1.1257)
# the rgb video is camera_ego_left = Isaac head_camera_left: scene_constants CAMERA_LEFT_OFFSET_POS = the right camera
# offset - STEREO_BASELINE (0.12 m) along the mount x = the camera x (Rx(-90) keeps x), same orientation
BASE_POS = BASE_POS + CJ._qmat(BASE_Q) @ np.array([-0.12, 0.0, 0.0])
HMAX = PT.HMAX


def cam_of(d, stem, _cache={}):
    if d not in _cache:
        f = f"{d}/raw/cam_jitter.json"
        _cache[d] = json.load(open(f)) if os.path.exists(f) else {}
    draw = _cache[d].get(stem)
    if not draw:
        return BASE_POS, BASE_Q, False
    p, q = CJ.apply_ros(BASE_POS, BASE_Q, draw)
    return p, q, True


def project_rgb(pb, cpos, cq):
    pc = (pb - cpos) @ CJ._qmat(cq)                 # camera coords (ROS optical) for row vectors
    z = pc[..., 2]
    zs = np.where(np.abs(z) < 1e-6, 1e-6, z)
    u = K[0, 0] * pc[..., 0] / zs + K[0, 2]
    v = K[1, 1] * pc[..., 1] / zs + K[1, 2]
    vis = (z > 0.02) & (u >= 0) & (u <= W - 1) & (v >= 0) & (v <= H - 1)
    return np.stack([u, v], -1), vis, z > 0.02


def episode_kp(h5, corners_local, root_pos, obj, cpos, cq):
    import cv2
    with h5py.File(h5, "r") as f:
        p, q = f["obj_pos"][()].astype(float), f["obj_quat"][()].astype(float)
    R = PT.qmat_batch(q)
    ce = np.einsum("tij,kj->tki", R, corners_local) + p[:, None]
    kp, vis, _ = project_rgb(ce - root_pos, cpos, cq)
    sp, c0 = PT.shape_points(obj, corners_local)
    se = np.einsum("tij,kj->tki", R, sp) + p[:, None]
    cc = np.einsum("tij,j->ti", R, c0)[:, None] + p[:, None]
    ctr, cvis, _ = project_rgb(cc - root_pos, cpos, cq)
    uv, _, front = project_rgb(se - root_pos, cpos, cq)
    T = len(p)
    hull, hn = np.zeros((T, HMAX, 2), np.float32), np.zeros(T, np.uint8)
    for t in range(T):
        pts = uv[t][front[t]]
        if len(pts) < 3:
            continue
        pts = np.clip(pts, -4 * W, 5 * W)
        hv = cv2.convexHull(pts.astype(np.float32)).reshape(-1, 2)
        if len(hv) > HMAX:
            hv = hv[np.linspace(0, len(hv) - 1, HMAX).round().astype(int)]
        hull[t, :len(hv)], hull[t, len(hv):] = hv, hv[-1]
        hn[t] = len(hv)
    return kp, vis, ctr, cvis, hull, hn


def do_set(args):
    d, out_root = args
    try:
        m, cl, rp = PT.set_meta(d)
    except Exception as e:  # noqa: BLE001
        return d, f"no meta ({type(e).__name__}: {str(e)[:80]})", 0, 0.0, 0
    od = os.path.join(out_root, PT.key_of(f"{d}/lerobot"))
    os.makedirs(od, exist_ok=True)
    arr, nvis, ntot, ne, njit = {}, 0, 0, 0, 0
    obj = m.get("object", os.path.basename(d))
    for i, h in enumerate(PT.episodes(d)):
        cpos, cq, jit = cam_of(d, os.path.basename(h)[:-3])
        njit += jit
        kp, vis, ctr, cvis, hull, hn = episode_kp(h, cl, rp, obj, cpos, cq)
        arr[f"ep{i}_kp"] = kp.astype(np.float16)
        arr[f"ep{i}_vis"] = vis.astype(np.uint8)
        arr[f"ep{i}_ctr"] = ctr.astype(np.float16)
        arr[f"ep{i}_cvis"] = cvis.astype(np.uint8)
        arr[f"ep{i}_hull"] = hull.astype(np.float16)
        arr[f"ep{i}_hn"] = hn
        nvis += int(vis.sum())
        ntot += vis.size
        ne += 1
    tmp = os.path.join(od, "targets.tmp.npz")
    np.savez(tmp, **arr)
    os.replace(tmp, os.path.join(od, "targets.npz"))
    json.dump({"set": d, "episodes": ne, "visible_frac": nvis / max(ntot, 1), "camera": "rgb ego left 256x192",
               "jittered_episodes": njit, "fields": ["kp", "vis", "ctr", "cvis", "hull", "hn"]},
              open(os.path.join(od, "targets.json"), "w"), indent=1)
    return d, "ok", ne, nvis / max(ntot, 1), njit


def check(d, out_png):
    import cv2
    import glob
    m, cl, rp = PT.set_meta(d)
    obj = m.get("object", os.path.basename(d))
    rows = []
    for i, h in enumerate(PT.episodes(d)[:4]):
        cpos, cq, jit = cam_of(d, os.path.basename(h)[:-3])
        kp, vis, ctr, cvis, hull, hn = episode_kp(h, cl, rp, obj, cpos, cq)
        vid = sorted(glob.glob(f"{d}/lerobot/videos/chunk-*/observation.images.camera_ego_left/episode_{i:06d}.mp4"))
        cap = cv2.VideoCapture(vid[0]) if vid else None
        T = len(kp)
        row = []
        for t in (0, T // 3, (2 * T) // 3):
            img = np.zeros((H, W, 3), np.uint8)
            if cap is not None:
                cap.set(cv2.CAP_PROP_POS_FRAMES, t)
                ok, fr = cap.read()
                if ok:
                    img = cv2.resize(fr, (W, H))
            k = int(hn[t])
            if k >= 3:
                cv2.polylines(img, [hull[t, :k].astype(np.int32)], True, (0, 255, 0), 1)
            for (x, y), v in zip(kp[t], vis[t]):
                if v:
                    cv2.circle(img, (int(x), int(y)), 2, (0, 0, 255), -1)
            cv2.putText(img, f"ep{i} t{t} jit{int(jit)}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            row.append(img)
        rows.append(np.concatenate(row, 1))
    cv2.imwrite(out_png, np.concatenate(rows, 0))
    print(f"[check-rgb] {d} -> {out_png}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check(sys.argv[2], sys.argv[3])
    else:
        sets = [s.strip() for s in open(sys.argv[2]) if s.strip()]
        out_root = sys.argv[3]
        with Pool(int(os.environ.get("WORKERS", "8"))) as pool:
            for d, st, ne, fv, nj in pool.imap_unordered(do_set, [(s, out_root) for s in sets]):
                print(f"[targets-rgb] {st} {d} episodes {ne} visible {fv:.2f} jittered {nj}", flush=True)
        n = sum(os.path.exists(os.path.join(out_root, PT.key_of(f"{s}/lerobot"), "targets.npz")) for s in sets)
        print(f"TARGETS_RGB_SETS {n} / {len(sets)}", flush=True)
