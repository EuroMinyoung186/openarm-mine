"""rj 11-27 (user "rgb 위 물체 박스 텍스트" -- code only, not run yet): exact object boxes on the sim episodes from Isaac
instance segmentation, by the same kinematic replay as run_render.py / run_depth.py (same scene, THOR distractors,
per-episode bin offset and camera jitter), ego-left camera at 256 x 192.

  $ISAACLAB/isaaclab.sh -p boxes_sim.py --object bottle --out_root <collection root> --boxes_root <dir> [--stride 4]
Out: <boxes_root>/<realpath(<out_root>/<object>/lerobot) with / -> __>/episode_XXXXXX.json
     {"stride": s, "frames": [[{label, bbox_2d (0-1000)}], ...]} -- the format rj_reasoner_image.boxes_for reads.
LeRobot episode i = the i-th success h5 in sorted file-name order (the converter's order, as in render_an).
Labels from prim paths: bottle / snack box / tennis ball / yellow marker / container, THOR prims -> their USD name.
Boxes smaller than 4 px or with < 20 visible pixels are dropped (hidden behind the hand / out of view).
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
ap.add_argument("--seed", type=int, default=42)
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
    print(f"[boxes-sim] {lerobot}: {len(todo)}/{len(eps)} episodes to do", flush=True)
    if not todo:
        app.close()
        return
    cfg = build_replay_env_cfg(args.object, args.num_envs, args.seed, 1, camera_backend="tiled")
    for attr in ("head_camera", "head_camera_left"):
        c = getattr(cfg.scene, attr)
        setattr(cfg.scene, attr, c.replace(data_types=[SEG], width=VIDEO_W, height=VIDEO_H))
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
    for b0 in range(0, len(todo), args.num_envs):
        batch = todo[b0:b0 + args.num_envs]
        paths = [p for _, p in batch]
        n_active = len(paths)
        while len(paths) < args.num_envs:
            paths.append(paths[0])
        q, pose, _ = rep.load_batch(paths)
        from openarm_sim import container_offset as _co
        if _co.RAND is not None:
            _d = [(json.loads(read_attrs(p).get("container_dxy_json", "") or "[]") or [0.0, 0.0]) for p in paths]
            _y = [bool(int(read_attrs(p).get("container_yaw180", 0) or 0)) for p in paths]
            _co.apply(env, ids_all, np.asarray(_d, np.float32), yaw180=np.asarray(_y, bool))
            env.scene.write_data_to_sim()
        T = max(int(read_attrs(p)["length"]) for p in paths[:n_active])
        lens = [int(read_attrs(p)["length"]) for p in paths[:n_active]]
        res = [[] for _ in range(n_active)]
        for t in range(T):
            rep.write_frame(q[:, t], pose[:, t])
            rep.write_others(t)
            env.sim.step(render=True)
            env.scene.update(dt=env.cfg.sim.dt)
            if t % args.stride:
                continue
            seg = cam.data.output[SEG][..., 0].cpu().numpy()                  # [N,H,W] instance ids
            id2path = cam.data.info[SEG]["idToLabels"] if isinstance(cam.data.info, dict) else cam.data.info[0][SEG]["idToLabels"]
            for i in range(n_active):
                if t >= lens[i]:
                    continue
                objs = []
                for sid, path in id2path.items():
                    lab = label_of(str(path), thor_names)
                    if lab is None:
                        continue
                    ys, xs = np.nonzero(seg[i] == int(sid))
                    if len(xs) < 20 or xs.ptp() < 4 or ys.ptp() < 4:
                        continue
                    objs.append({"label": lab, "bbox_2d": [int(xs.min() / VIDEO_W * 1000), int(ys.min() / VIDEO_H * 1000),
                                                           int(xs.max() / VIDEO_W * 1000), int(ys.max() / VIDEO_H * 1000)]})
                res[i].append(objs)
        for (ei, p), r in zip(batch, res):
            json.dump({"stride": args.stride, "source": "isaac instance segmentation", "stem": p.stem, "frames": r},
                      open(outd / f"episode_{ei:06d}.json", "w"))
        print(f"[boxes-sim] {min(b0 + args.num_envs, len(todo))}/{len(todo)}", flush=True)
    env.close()
    app.close()


if __name__ == "__main__":
    main()
