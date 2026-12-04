"""rj 11-30 (user "target 도 training 할 때 rgb 에 해당하는 애가 render 에서 어디에 위치해 있는지 ... target 의 point 좌표를
예측하는 loss" -> head on the render tokens, target 3D box 8 corners): per-frame target box corners in the robot render
(render_an) image, as the training dataset sees it.

The robot render draws the robot only (openarm_render_an.Renderer: MuJoCo camera "an" on openarm_base, pinhole
1280 x 800 fovy 126 -> equidistant fisheye f = 577.4693 px -> 512 x 320), so the target is not in the image: these are
the points where it WOULD be. Chain per frame t of an episode:
  corners_env = R(obj_quat_t) @ corners_local + obj_pos_t          (h5 obj_pos / obj_quat, env-local, wxyz)
  corners_base = R_root^T (corners_env - root_pos)                   (_target_meta.json of rj/reasoner/boxes_sim.py)
  camera: p_c = R_cam^T (p_b - pos_cam) (MuJoCo camera: x right, y up, looks along -z)
  fisheye: theta = atan2(|xy|, -z), r = f_fish * theta, (u, v) = c + r * (x, -y) / |xy|     (1280 x 800)
  -> 512 x 320 (x0.4) -> letterbox into 256 x 192 (openarm_render_dataset.letterbox: x0.5, +16 rows)
visible = in front of the camera and inside the letterboxed image.

  check  <set dir> [<set dir> ...]   base-frame check (Isaac body positions vs MuJoCo FK of the same joints) +
                                     overlay PNG (render frames with the 8 projected corners) per set
  run    <set list> <out root>       <out root>/<lerobot key>/targets.npz: ep<i> -> kp float16 [L,8,2] (256x192 px),
                                     vis uint8 [L,8]; LeRobot episode i = i-th success h5 (sorted names)
Python: robocasa_gr1 (mujoco, cv2, h5py).
"""
import glob
import json
import os
import sys
from multiprocessing import Pool

import h5py
import numpy as np

POSE = "/sjw_alinlab/home/minyoung/openarm_real_data/openarm_wam_v1/render_an/an_cam_pose.json"
MJCF = "/sjw_alinlab/home/minyoung/sim2real-dpp/openarm-sim/external/mjcf/openarm/openarm_rh56f1.xml"
BOXES = "/sjw_alinlab/home/minyoung/openarm_sim_data/boxes"
W0, H0, FOVY, F_FISH = 1280, 800, 126.0, 577.4693
LB_S, LB_Y0, OUT_W, OUT_H = 0.5, 16, 256, 192


def key_of(lerobot):
    return os.path.realpath(lerobot).strip("/").replace("/", "__")


def qmat(q):
    w, x, y, z = (float(v) for v in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def qmat_batch(q):  # [T,4] wxyz -> [T,3,3]
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                     np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


CAM = json.load(open(POSE))
R_CAM, P_CAM = qmat(CAM["quat"]), np.asarray(CAM["pos"], float)


def project_base(pb):
    """[...,3] points in the openarm_base frame -> ([...,2] px in the 256 x 192 letterboxed render, [...] visible)"""
    pc = (pb - P_CAM) @ R_CAM                    # = R_cam^T (p - pos) for row vectors
    x, y, z = pc[..., 0], pc[..., 1], pc[..., 2]
    rxy = np.hypot(x, y)
    th = np.arctan2(rxy, -z)
    r = F_FISH * (W0 / 1280.0) * th
    dx = np.where(rxy > 1e-12, x / np.maximum(rxy, 1e-12), 0.0)
    dy = np.where(rxy > 1e-12, -y / np.maximum(rxy, 1e-12), 0.0)
    u = (W0 - 1) / 2 + r * dx
    v = (H0 - 1) / 2 + r * dy
    u5, v5 = (u + 0.5) * 0.4 - 0.5, (v + 0.5) * 0.4 - 0.5          # 1280 x 800 -> 512 x 320
    ul, vl = (u5 + 0.5) * LB_S - 0.5, (v5 + 0.5) * LB_S - 0.5 + LB_Y0
    vis = (z < 0) & (th < np.radians(85.0)) & (ul >= 0) & (ul <= OUT_W - 1) & (vl >= LB_Y0) & (vl <= OUT_H - 1 - LB_Y0)
    return np.stack([ul, vl], -1), vis


def set_meta(d):
    f = os.path.join(BOXES, key_of(f"{d}/lerobot"), "_target_meta.json")
    if not os.path.exists(f):
        # rj 12-03: augmentation sets (s2l_aug_dpp/...) have no boxes dir -> the meta of a source carry set of the same
        # object (corners_local and the robot root are the same for every shard of one object, checked 12-03)
        obj = os.path.basename(d.rstrip("/"))
        c = sorted(glob.glob(os.path.join(BOXES, f"*s2l_carry__shard_*__{obj}__lerobot", "_target_meta.json")))
        assert c, f"no meta for {d} and no s2l_carry {obj} meta"
        f = c[0]
    m = json.load(open(f))
    rq = np.asarray(m["robot_root_quat_wxyz"], float)
    assert np.allclose(np.abs(rq), [1, 0, 0, 0], atol=1e-4), f"robot root not identity: {rq}"
    return m, np.asarray(m["corners_local"], float), np.asarray(m["robot_root_pos_env"], float)


HMAX = 32   # hull vertices kept per frame (mask labels)


def shape_points(obj, corners_local):
    """rj 12-03 (mask / centre labels): (surface points [N,3], centre [3]) of the target in its local frame, from the
    local box: ball = sphere, bottle = cylinder along the box's long axis, anything else = the box surface."""
    lo, hi = corners_local.min(0), corners_local.max(0)
    c, h = (lo + hi) / 2, (hi - lo) / 2
    o = str(obj).lower()
    if "ball" in o:
        n = 240
        i = np.arange(n) + 0.5
        phi, th = np.arccos(1 - 2 * i / n), np.pi * (1 + 5 ** 0.5) * i
        u = np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], -1)
        return c + u * h.mean(), c
    if "bottle" in o:
        ax = int(np.argmax(h))
        o2 = [k for k in range(3) if k != ax]
        r = float(h[o2].mean())
        a = np.linspace(0, 2 * np.pi, 32, endpoint=False)
        pts = []
        for z in np.linspace(lo[ax], hi[ax], 9):
            for rr in ((r,) if lo[ax] < z < hi[ax] else (r, 0.5 * r, 0.0)):
                p = np.zeros((len(a), 3))
                p[:, ax] = z
                p[:, o2[0]] = c[o2[0]] + rr * np.cos(a)
                p[:, o2[1]] = c[o2[1]] + rr * np.sin(a)
                pts.append(p)
        return np.concatenate(pts), c
    g = np.linspace(0, 1, 7)
    pts = []
    for ax in range(3):
        o2 = [k for k in range(3) if k != ax]
        for side in (lo[ax], hi[ax]):
            uu, vv = np.meshgrid(g, g)
            p = np.zeros((uu.size, 3))
            p[:, ax] = side
            p[:, o2[0]] = lo[o2[0]] + uu.ravel() * (hi[o2[0]] - lo[o2[0]])
            p[:, o2[1]] = lo[o2[1]] + vv.ravel() * (hi[o2[1]] - lo[o2[1]])
            pts.append(p)
    return np.concatenate(pts), c


def episode_kp(h5, corners_local, root_pos, obj=None):
    """corners (kp [T,8,2], vis [T,8]); with obj also centre (ctr [T,1,2], cvis [T,1]) and the mask outline
    (hull [T,HMAX,2] px of the 256 x 192 letterboxed render, padded by repeating the last vertex; hn [T] = #vertices,
    0 = behind the camera)."""
    with h5py.File(h5, "r") as f:
        p, q = f["obj_pos"][()].astype(float), f["obj_quat"][()].astype(float)
    R = qmat_batch(q)                                                   # [T,3,3]
    ce = np.einsum("tij,kj->tki", R, corners_local) + p[:, None]        # [T,8,3]
    kp, vis = project_base(ce - root_pos)
    if obj is None:
        return kp, vis
    import cv2
    sp, c0 = shape_points(obj, corners_local)
    se = np.einsum("tij,kj->tki", R, sp) + p[:, None]                   # [T,N,3]
    cc = np.einsum("tij,j->ti", R, c0)[:, None] + p[:, None]            # [T,1,3]
    ctr, cvis = project_base(cc - root_pos)
    uv, _ = project_base(se - root_pos)
    front = (((se - root_pos) - P_CAM) @ R_CAM)[..., 2] < 0             # in front of the camera (z < 0)
    T = len(p)
    hull, hn = np.zeros((T, HMAX, 2), np.float32), np.zeros(T, np.uint8)
    for t in range(T):
        pts = uv[t][front[t]]
        if len(pts) < 3:
            continue
        hv = cv2.convexHull(pts.astype(np.float32)).reshape(-1, 2)
        if len(hv) > HMAX:
            hv = hv[np.linspace(0, len(hv) - 1, HMAX).round().astype(int)]
        hull[t, :len(hv)], hull[t, len(hv):] = hv, hv[-1]
        hn[t] = len(hv)
    return kp, vis, ctr, cvis, hull, hn


def episodes(d):
    return sorted(glob.glob(f"{d}/raw/episodes/*_success.h5"), key=os.path.basename)


def do_set(args):
    d, out_root = args
    try:
        m, cl, rp = set_meta(d)
    except Exception as e:  # noqa: BLE001
        return d, f"no meta ({type(e).__name__}: {str(e)[:80]})", 0, 0.0
    od = os.path.join(out_root, key_of(f"{d}/lerobot"))
    os.makedirs(od, exist_ok=True)
    arr, nvis, ntot, ne = {}, 0, 0, 0
    for i, h in enumerate(episodes(d)):
        kp, vis, ctr, cvis, hull, hn = episode_kp(h, cl, rp, obj=m.get("object", os.path.basename(d)))
        arr[f"ep{i}_kp"] = kp.astype(np.float16)
        arr[f"ep{i}_vis"] = vis.astype(np.uint8)
        arr[f"ep{i}_ctr"] = ctr.astype(np.float16)          # rj 12-03: centre point [T,1,2] / [T,1]
        arr[f"ep{i}_cvis"] = cvis.astype(np.uint8)
        arr[f"ep{i}_hull"] = hull.astype(np.float16)        # rj 12-03: mask outline [T,HMAX,2] + #vertices [T]
        arr[f"ep{i}_hn"] = hn
        nvis += int(vis.sum())
        ntot += vis.size
        ne += 1
    tmp = os.path.join(od, "targets.tmp.npz")
    np.savez(tmp, **arr)
    os.replace(tmp, os.path.join(od, "targets.npz"))
    json.dump({"set": d, "episodes": ne, "visible_frac": nvis / max(ntot, 1), "meta": m["object"],
               "corners_local": m["corners_local"], "fields": ["kp", "vis", "ctr", "cvis", "hull", "hn"]},
              open(os.path.join(od, "targets.json"), "w"), indent=1)
    return d, "ok", ne, nvis / max(ntot, 1)


def check(dirs):
    import cv2
    import mujoco
    mm = mujoco.MjModel.from_xml_path(MJCF)
    md = mujoco.MjData(mm)
    for d in dirs:
        m, cl, rp = set_meta(d)
        c = m["check"]
        md.qpos[:] = 0
        hit = 0
        for n, v in zip(c["joint_names"], c["joint_pos"]):
            j = mujoco.mj_name2id(mm, mujoco.mjtObj.mjOBJ_JOINT, n)
            if j >= 0:
                md.qpos[mm.jnt_qposadr[j]] = v
                hit += 1
        mujoco.mj_forward(mm, md)
        b0 = mujoco.mj_name2id(mm, mujoco.mjtObj.mjOBJ_BODY, "openarm_base")
        Rb, pb0 = md.xmat[b0].reshape(3, 3), md.xpos[b0]
        diffs = []
        for n, pe in c["body_pos_env"].items():
            b = mujoco.mj_name2id(mm, mujoco.mjtObj.mjOBJ_BODY, n)
            if b < 0:
                continue
            p_mj = Rb.T @ (md.xpos[b] - pb0)                       # MuJoCo, openarm_base frame
            p_is = np.asarray(pe) - rp                              # Isaac, robot root frame
            diffs.append((n, np.linalg.norm(p_mj - p_is), p_is - p_mj))
        diffs.sort(key=lambda t: -t[1])
        e = np.array([t[1] for t in diffs])
        print(f"[check] {d}: joints matched {hit}/{len(c['joint_names'])}, bodies {len(diffs)}: "
              f"median {np.median(e) * 100:.2f} cm, max {e.max() * 100:.2f} cm ({diffs[0][0]}), "
              f"mean offset {np.mean([t[2] for t in diffs], 0).round(4).tolist()}", flush=True)
        # overlay: 3 episodes x 3 frames of the render (if rendered) with the 8 corners
        tiles = []
        for h in episodes(d)[:3]:
            i = episodes(d).index(h)
            vid = sorted(glob.glob(f"{d}/render_an/videos/chunk-*/observation.images.render_an/episode_{i:06d}.mp4"))
            kp, vis = episode_kp(h, cl, rp)
            with h5py.File(h, "r") as f:   # robot links by MuJoCo FK of the recorded joints -> projection check on the hand
                jp = f["joint_pos"][()]
                jn = json.loads(f.attrs["joint_names_json"])
            adr = [(mm.jnt_qposadr[j], k) for k, n in enumerate(jn)
                   if (j := mujoco.mj_name2id(mm, mujoco.mjtObj.mjOBJ_JOINT, n)) >= 0]
            links = [b for b in (mujoco.mj_name2id(mm, mujoco.mjtObj.mjOBJ_BODY, n) for n in
                                 ("openarm_right_link7", "openarm_left_link7", "openarm_right_link4", "openarm_left_link4")) if b >= 0]
            cap = cv2.VideoCapture(vid[0]) if vid else None
            T = len(kp)
            row = []
            for t in (0, T // 2, T - 1):
                img = np.zeros((320, 512, 3), np.uint8)
                if cap is not None:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, t)
                    ok, fr = cap.read()
                    if ok:
                        img = fr
                lb = np.zeros((OUT_H, OUT_W, 3), np.uint8)
                lb[LB_Y0:LB_Y0 + 160] = cv2.resize(img, (256, 160), interpolation=cv2.INTER_AREA)
                md.qpos[:] = 0
                for qa, k in adr:
                    md.qpos[qa] = jp[t, k]
                mujoco.mj_forward(mm, md)
                pl = np.stack([Rb.T @ (md.xpos[b] - pb0) for b in links]) if links else np.zeros((0, 3))
                uvl, vl_ = project_base(pl)
                for (uu, vv), ok_ in zip(uvl, vl_):
                    cv2.circle(lb, (int(round(uu)), int(round(vv))), 3, (255, 128, 0) if ok_ else (128, 0, 128), 1)
                for k in range(8):
                    col = (0, 255, 0) if vis[t, k] else (0, 0, 255)
                    cv2.circle(lb, (int(round(kp[t, k, 0])), int(round(kp[t, k, 1]))), 2, col, -1)
                row.append(cv2.resize(lb, (512, 384), interpolation=cv2.INTER_NEAREST))
            tiles.append(np.concatenate(row, 1))
        out = os.path.join(BOXES, key_of(f"{d}/lerobot"), "_target_overlay.png")
        cv2.imwrite(out, np.concatenate(tiles, 0))
        print(f"[check] overlay {out}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check(sys.argv[2:])
    elif sys.argv[1] == "run":
        dirs = [l.strip() for l in open(sys.argv[2]) if l.strip()]
        out_root = sys.argv[3]
        with Pool(int(os.environ.get("WORKERS", "16"))) as pool:
            for d, st, n, fv in pool.imap_unordered(do_set, [(d, out_root) for d in dirs]):
                print(f"[targets] {st} {d} eps {n} visible {fv:.3f}", flush=True)
        print("TARGETS_DONE", flush=True)
