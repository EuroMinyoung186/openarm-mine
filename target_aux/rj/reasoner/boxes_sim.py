"""rj 11-27 (user "rgb 위 물체 박스 텍스트" -- code only, not run yet): exact object boxes on the sim episodes from Isaac
instance segmentation, by the same kinematic replay as run_render.py / run_depth.py (same scene, THOR distractors,
per-episode bin offset and camera jitter), ego-left camera at 256 x 192.

  $ISAACLAB/isaaclab.sh -p boxes_sim.py --object bottle --out_root <collection root> --boxes_root <dir> [--stride 4]
Out: <boxes_root>/<realpath(<out_root>/<object>/lerobot) with / -> __>/episode_XXXXXX.json
     {"stride": s, "frames": [[{label, bbox_2d (0-1000)}], ...]} -- the format rj_reasoner_image.boxes_for reads.
LeRobot episode i = the i-th success h5 in sorted file-name order (the converter's order, as in render_an).
Labels from prim paths: bottle / snack box / tennis ball / yellow marker / container, THOR prims -> their USD name.
Boxes smaller than 4 px or with < 20 visible pixels are dropped (hidden behind the hand / out of view).

rj 11-30 (user "reasoner ... 더 맞는 세팅으로" + target aux loss "박스 8꼭짓점"):
  * per-episode rgb camera jitter (raw/cam_jitter.json) applied exactly as run_render.py does -- the v2 sets have it,
    so without this the boxes would be in the un-jittered view, not the rgb the model sees;
  * <boxes dir>/_target_meta.json once per set: the manipulated object's 3D box in its root frame (USD bound x the
    prim's xformOp:scale, 8 corners), the robot root pose (env-local) and, for one replayed frame, the robot body
    positions + its 28-D state, so the render-camera projection (rj/target_aux/project_targets.py) can check the
    Isaac base frame against the MuJoCo openarm_base frame of the robot render.
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

_REPO = Path("/sjw_alinlab/home/minyoung/sim2real-dpp")
for sub in ("dataset", "residual-rl", "openarm-sim"):
    if str(_REPO / sub) not in sys.path:
        sys.path.insert(0, str(_REPO / sub))

ap = argparse.ArgumentParser()
ap.add_argument("--object", choices=["ball", "box", "bottle"], required=True)
ap.add_argument("--out_root", type=Path, required=True)
ap.add_argument("--boxes_root", type=Path, required=True)
ap.add_argument("--stride", type=int, default=4)
ap.add_argument("--num_envs", type=int, default=64)
ap.add_argument("--first_only", action="store_true",
                help="rj 12-02 user \"처음애만 알게끔\" (i2v-like first-frame condition): boxes of frame 0 only; the first batch still replays 11 frames for the _target_meta check")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--only_tsv", type=str, default=os.environ.get("BOXES_ONLY_TSV", ""),
                help="rj 12-01 user \"박스 학습에 쓰는 편만\": a selection tsv (h5 column); only its episodes get boxes")
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
args.headless = True
args.enable_cameras = True
app = AppLauncher(args).app

import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402

from sim2lerobot.constants import VIDEO_H, VIDEO_W  # noqa: E402
from sim2lerobot.h5_utils import discover_raw_episodes, read_attrs  # noqa: E402
from sim2lerobot.layout import RunLayout  # noqa: E402
from sim2lerobot.render.replay import KinematicReplayer, build_replay_env_cfg  # noqa: E402

SEG = "instance_id_segmentation_fast"
NAMES = [("bottle", "bottle"), ("snack", "snack box"), ("box", "snack box"), ("ball", "tennis ball"),
         ("marker", "yellow marker"), ("container", "container"), ("bin", "container"), ("basket", "container")]
SKIP = ("robot", "table", "desk", "ground", "light", "camera", "wall")


def label_of(path, thor_names):
    p = path.lower()
    if any(s in p for s in SKIP):
        return None
    m = re.search(r"thor[_]?(\d+)", p)
    if m and int(m.group(1)) < len(thor_names):
        return thor_names[int(m.group(1))]
    for k, lab in NAMES:
        if k in p:
            return lab
    return None


def main():
    layout = RunLayout(args.out_root, args.object)
    lerobot = os.path.realpath(layout.raw_dir.parent / "lerobot")
    outd = args.boxes_root / lerobot.strip("/").replace("/", "__")
    outd.mkdir(parents=True, exist_ok=True)
    eps = sorted(discover_raw_episodes(layout.episodes_dir, include="success"), key=lambda p: p.name)
    todo = [(i, p) for i, p in enumerate(eps) if not (outd / f"episode_{i:06d}.json").exists()]
    if args.only_tsv:
        import csv
        sel = {os.path.realpath(r["h5"]) for r in csv.DictReader(open(args.only_tsv), delimiter="\t")}
        todo = [(i, p) for i, p in todo if os.path.realpath(str(p)) in sel]
        print(f"[boxes-sim] only episodes in {args.only_tsv}: {sum(os.path.realpath(str(p)) in sel for p in eps)} of {len(eps)}", flush=True)
    print(f"[boxes-sim] {lerobot}: {len(todo)}/{len(eps)} episodes to do", flush=True)
    if not todo:
        app.close()
        return
    cfg = build_replay_env_cfg(args.object, args.num_envs, args.seed, 1, camera_backend="tiled")
    for attr in ("head_camera", "head_camera_left"):
        c = getattr(cfg.scene, attr)
        # rj 12-01: colorize off -> int32 ids [N,H,W,1] and integer idToLabels keys (with the default colorize=True the
        # keys are RGBA tuples and int(sid) raised TypeError on the first frame -> 377876 hung 6 h with 0 episodes)
        setattr(cfg.scene, attr, c.replace(data_types=[SEG], width=VIDEO_W, height=VIDEO_H,
                                           colorize_instance_id_segmentation=False))
    cj = json.loads((layout.raw_dir / "config.json").read_text())
    thor = json.loads(cj.get("thor_usds", "[]") or "[]")
    thor_names = [re.sub(r"_\d+$", "", Path(u).stem).replace("_", " ").lower() for u in thor]
    if thor:
        from res_rl.sim2.thor import add_to_cfg
        add_to_cfg(cfg, thor)
    env = ManagerBasedRLEnv(cfg=cfg)
    rep = KinematicReplayer(env, args.object, sync_mode="step")
    env.reset()
    rep.park_static()
    cam = env.scene["head_camera_left"]
    ids_all = torch.arange(args.num_envs, device=env.device)
    # rj 11-30: the rgb camera jitter of each episode, as run_render.py (base = un-jittered camera world pose, ROS)
    _cj_path = layout.raw_dir / "cam_jitter.json"
    camj = json.loads(_cj_path.read_text()) if _cj_path.exists() else {}
    cam_base = {}
    if camj:
        sys.path.insert(0, str(_REPO / "dataset" / "sim2lerobot" / "render"))
        import cam_jitter as CJ
        for a in ("head_camera", "head_camera_left"):
            c = env.scene[a]
            c._update_poses(ids_all)
            cam_base[a] = (c.data.pos_w.clone(), c.data.quat_w_ros.clone())
        print(f"[boxes-sim] camera jitter table: {len(camj)} episodes", flush=True)
    meta_done = (outd / "_target_meta.json").exists()
    if not meta_done:
        from pxr import Usd, UsdGeom
        import omni.usd
        stage = omni.usd.get_context().get_stage()
        ppath = rep.manip.cfg.prim_path.replace("env_.*", "env_0")
        prim = stage.GetPrimAtPath(ppath)
        assert prim.IsValid(), ppath
        bb = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render],
                               useExtentsHint=False).ComputeUntransformedBound(prim)
        rng_ = bb.ComputeAlignedRange()
        lo, hi = np.array(rng_.GetMin(), float), np.array(rng_.GetMax(), float)
        sc = np.ones(3)
        for op in UsdGeom.Xformable(prim).GetOrderedXformOps():
            if op.GetOpType() == UsdGeom.XformOp.TypeScale:
                sc = sc * np.array(op.Get(), float)
        lo, hi = lo * sc, hi * sc
        corners = [[float(v) for v in (x, y, z)] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
        robot = env.scene["robot"]
        tmeta = {"object": args.object, "prim": ppath, "corners_local": corners, "scale": sc.tolist(),
                 "robot_root_pos_env": (robot.data.root_pos_w[0] - env.scene.env_origins[0]).tolist(),
                 "robot_root_quat_wxyz": robot.data.root_quat_w[0].tolist(), "check": None}
    for b0 in range(0, len(todo), args.num_envs):
        batch = todo[b0:b0 + args.num_envs]
        paths = [p for _, p in batch]
        n_active = len(paths)
        while len(paths) < args.num_envs:
            paths.append(paths[0])
        q, pose, _ = rep.load_batch(paths)
        if camj:   # rj 11-30: this batch's rgb camera poses (padding slots keep the base view)
            for a, (bp, bq) in cam_base.items():
                P, Q = bp.clone(), bq.clone()
                for i in range(n_active):
                    d = camj.get(paths[i].stem)
                    if d:
                        p_, q_ = CJ.apply_ros(bp[i].double().cpu().numpy(), bq[i].double().cpu().numpy(), d)
                        P[i] = torch.as_tensor(p_, dtype=P.dtype, device=P.device)
                        Q[i] = torch.as_tensor(q_, dtype=Q.dtype, device=Q.device)
                env.scene[a].set_world_poses(P, Q, env_ids=ids_all, convention="ros")
        from openarm_sim import container_offset as _co
        if _co.RAND is not None:
            _d = [(json.loads(read_attrs(p).get("container_dxy_json", "") or "[]") or [0.0, 0.0]) for p in paths]
            _y = [bool(int(read_attrs(p).get("container_yaw180", 0) or 0)) for p in paths]
            _co.apply(env, ids_all, np.asarray(_d, np.float32), yaw180=np.asarray(_y, bool))
            env.scene.write_data_to_sim()
        T = max(int(read_attrs(p)["length"]) for p in paths[:n_active])
        if args.first_only:
            T = 1 if meta_done else min(T, 11)
        lens = [int(read_attrs(p)["length"]) for p in paths[:n_active]]
        res = [[] for _ in range(n_active)]
        for t in range(T):
            rep.write_frame(q[:, t], pose[:, t])
            rep.write_others(t)
            env.sim.step(render=(t % args.stride == 0 and not (args.first_only and t > 0)))   # rj 12-02: render only the frames whose boxes are kept
            env.scene.update(dt=env.cfg.sim.dt)
            if not meta_done and t == min(10, lens[0] - 1):   # rj 11-30: one frame of Isaac body positions for the check
                robot = env.scene["robot"]
                tmeta["check"] = {"stem": paths[0].stem, "frame": t, "joint_names": list(robot.data.joint_names),
                                  "joint_pos": robot.data.joint_pos[0].tolist(),
                                  "body_pos_env": {n: (robot.data.body_pos_w[0, k] - env.scene.env_origins[0]).tolist()
                                                   for k, n in enumerate(robot.data.body_names)}}
                json.dump(tmeta, open(outd / "_target_meta.json", "w"), indent=1)
                meta_done = True
                print(f"[boxes-sim] target meta: {tmeta['object']} box {lo.round(4).tolist()}..{hi.round(4).tolist()}", flush=True)
            if t % args.stride or (args.first_only and t > 0):
                continue
            # rj 12-02 (user "너무 오래 걸려 ... 최대화"): the boxes of all envs on the GPU at once (was a numpy pass per env and
            # per instance id on the CPU, GPU idle at 3 %). Same rule: >= 20 visible px and >= 4 px wide / tall, 0-1000 grid.
            segt = cam.data.output[SEG][:n_active]          # [n,H,W,C] on the GPU
            ids_t = segt[..., 0]
            id2path = cam.data.info[SEG]["idToLabels"] if isinstance(cam.data.info, dict) else cam.data.info[0][SEG]["idToLabels"]
            labs, stats = [], []
            for sid, path in id2path.items():
                lab = label_of(str(path), thor_names)
                if lab is None:
                    continue
                if isinstance(sid, (tuple, list)):   # colorized fallback: match the full RGBA colour
                    m = (segt == torch.as_tensor(sid, dtype=segt.dtype, device=segt.device)).all(-1)
                else:
                    m = ids_t == int(sid)
                rows, cols = m.any(2), m.any(1)                       # [n,H], [n,W]
                H_, W_ = rows.shape[1], cols.shape[1]
                y0 = rows.float().argmax(1); y1 = H_ - 1 - rows.flip(1).float().argmax(1)
                x0 = cols.float().argmax(1); x1 = W_ - 1 - cols.flip(1).float().argmax(1)
                stats.append(torch.stack([m.flatten(1).sum(1), x0, y0, x1, y1], 1))
                labs.append(lab)
            st_all = torch.stack(stats, 1).cpu().numpy() if stats else np.zeros((n_active, 0, 5), np.int64)   # [n,K,5]
            for i in range(n_active):
                if t >= lens[i]:
                    continue
                objs = []
                for k, lab in enumerate(labs):
                    cnt, x0_, y0_, x1_, y1_ = (int(v) for v in st_all[i, k])
                    if cnt < 20 or x1_ - x0_ < 4 or y1_ - y0_ < 4:
                        continue
                    objs.append({"label": lab, "bbox_2d": [int(x0_ / VIDEO_W * 1000), int(y0_ / VIDEO_H * 1000),
                                                           int(x1_ / VIDEO_W * 1000), int(y1_ / VIDEO_H * 1000)]})
                res[i].append(objs)
        for (ei, p), r in zip(batch, res):
            json.dump({"stride": args.stride, "source": "isaac instance segmentation", "stem": p.stem, "frames": r,
                       "first_only": bool(args.first_only)},
                      open(outd / f"episode_{ei:06d}.json", "w"))
        print(f"[boxes-sim] {min(b0 + args.num_envs, len(todo))}/{len(todo)}", flush=True)
    env.close()
    app.close()


if __name__ == "__main__":
    # rj 12-01: an uncaught error left the process hanging in the Isaac shutdown for hours -> print and hard-exit
    try:
        main()
    except BaseException:
        import traceback
        traceback.print_exc()
        print("[boxes-sim] Error: aborted", flush=True)
        sys.stdout.flush(); sys.stderr.flush()
        os._exit(1)
