"""Where each openarm-sim success episode's useful part starts (2026-11-22, user-approved "crop v2b":
"keep 의 기준은 target object 가 움직이는 때 -- 팔이 물체 쪽으로 움직이고 잡고 돌아가는 거까지" -> "지금 버전 좋다").
Same rule as sim2real-dpp/mine_patches/s2l_crop2.py (the preview tool):
  t_grasp = last frame the target rests on the desk (z < z_desk + 1 cm) before its final lift (z > z_desk + 3 cm)
  t_start = last frame before t_grasp with the hand (mean of the 6 wrist/fingertip keypoints) farther than 10 cm from the
            target (mean of its 128 cloud points), both in the head-camera frame, 9-frame smoothed; if the hand closed and
            reopened after that (a failed try near the object), the last reopening instead; minus 5 frames
Keep = [t_start, end]. Needs the raw schema-v2 h5 (hand_points, manip_points, obj_pos, joint_pos).
"""
import json

import h5py
import numpy as np

FAR_M = 0.10
PREROLL = 5


def crop_start(path) -> dict:
    with h5py.File(path, "r") as f:
        z = f["obj_pos"][:, 2]
        hand = f["hand_points"][...].mean(1)
        obj = f["manip_points"][...].mean(1)
        names = json.loads(f.attrs["joint_names_json"])
        q = f["joint_pos"][...]
    T = len(z)
    best = None
    for side in ("right", "left"):  # the grasping hand = the one whose finger closure moves most
        ix = [i for i, n in enumerate(names) if n.startswith(f"{side}_hand") and "thumb" not in n]
        if ix:
            cc = q[:, ix].mean(1)
            if best is None or float(cc.max() - cc.min()) > best[0]:
                best = (float(cc.max() - cc.min()), cc)
    closure = best[1]
    zd = float(np.median(z[: max(5, T // 10)]))
    above = z > zd + 0.03
    runs = np.flatnonzero(np.diff(above.astype(int)) == 1) + 1
    if not above.any() or not len(runs):
        return dict(T=T, start=0, grasp=0, note="no lift")
    lift = int(runs[-1])
    on_desk = np.where(z[:lift] < zd + 0.01)[0]
    t_grasp = int(on_desk.max()) if len(on_desk) else lift
    d = np.linalg.norm(hand - obj, axis=1)
    k = 9
    ds = np.convolve(np.pad(d, (k // 2, k // 2), mode="edge"), np.ones(k) / k, mode="valid")
    far = np.where(ds[:t_grasp] > FAR_M)[0]
    t = int(far.max()) if len(far) else 0
    c = closure[: t_grasp + 1]
    lo = (c - c.min()) / max(float(c.max() - c.min()), 1e-6)
    closed_after = np.where(lo[t:] > 0.6)[0]
    if len(closed_after):
        first_close = t + int(closed_after[0])
        reopen = np.where(lo[first_close:t_grasp] < 0.3)[0]
        if len(reopen):
            t = first_close + int(reopen.max())
    return dict(T=T, start=max(0, t - PREROLL), grasp=t_grasp)
