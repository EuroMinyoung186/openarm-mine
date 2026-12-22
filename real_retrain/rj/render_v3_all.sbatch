#!/bin/bash
#SBATCH --gpus=1
#SBATCH --requeue
# Robot render (MJCF + ZED left eye, fit_v1 window) for all OpenArm teleop_v3 episodes -> 192x256 mp4, LeRobot layout.
set -e
R=/rlwrld-unified-checkpoints/minyoung/vwam/vwam_rj
OUT=/sjw_alinlab/home/minyoung/openarm_real_data/openarm_wam_v1/render_fit1
FIT=/rlwrld-unified-checkpoints/minyoung/vwam/openarm_render/fit_v1.json
SUBS="openarm_teleop_v3/bottle openarm_teleop_v3/cup openarm_teleop_v3/doll openarm_teleop_v3/snack"
mkdir -p $OUT/logs
for s in $SUBS; do [ -f $OUT/$s/states.npz ] || $R/.venv/bin/python $R/rj/openarm_render.py dump_states $OUT $s; done
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
for s in $SUBS; do
  ~/miniforge3/envs/env_isaaclab/bin/python $R/rj/openarm_render.py render_all $OUT $FIT $s > $OUT/logs/$(basename $s).log 2>&1 &
done
wait
tail -n 1 $OUT/logs/*.log