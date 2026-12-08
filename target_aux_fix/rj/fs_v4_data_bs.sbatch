#!/bin/bash
#SBATCH --gpus=1
#SBATCH --requeue
#SBATCH --exclude=worker-node100,worker-node1000
# rj 12-08 (user "few shot 해줘야해 ... openarm_teleop_v4_1 ... 1개 5개"): data for the v4 few-shot runs.
# 1) rj/fs_v4_prep.py data (rgb crop to the v3 / sim window, states, splits)  2) grey ActionNet-camera robot render
# (openarm_render_an.py render_states, OA_RENDER_BG=128, 4 processes; = the v3 render the v5 runs trained with)
# 3) index over everything, then oa_v4fs1 / oa_v4fs5 / oa_v4test (v5 stats)  4) hand traces + render check.
# Every step skips finished outputs (requeue-safe).
set -uo pipefail
mkdir -p -- "${CODE_OUTPUT_DIR:-/tmp}"
V=/rlwrld-unified-checkpoints/minyoung/vwam; cd $V/vwam_rj7
O=/sjw_alinlab/home/minyoung/openarm_real_data/openarm_teleop_v4_1_fs; I=$V/openarm_index
PY=$PWD/.venv/bin/python; RG=/sjw_alinlab3/home/suhyeok/miniconda3/envs/robocasa_gr1/bin/python
G=/sjw_alinlab/home/minyoung/sim_dex/gr1_openarm; R=/sjw_alinlab/home/minyoung/openarm_real_data/openarm_wam_v1
mkdir -p $O
echo "fs-v4 data host=$(hostname) $(date -Is)"
$PY rj/fs_v4_prep.py data $O 16 || exit 1
(cd $G; for p in 0 1 2 3; do OA_RENDER_BG=128 MUJOCO_GL=egl $RG openarm_render_an.py render_states $R/render_an/an_cam_pose.json \
   $O/states.npz $O/render_an_grey $p 4 > $O/render_${SLURM_JOB_ID:-x}_$p.log 2>&1 & done; wait)
tail -n 2 $O/render_${SLURM_JOB_ID:-x}_*.log
N=$(find $O/render_an_grey/videos -name "episode_*.mp4" ! -name "*.tmp*" | wc -l); echo "render videos $N"
[ "$N" -ge 261 ] || exit 1
$PY rj/prep_openarm_index.py $I/oa_v4all.json v4=$O/lerobot:$O/render_an_grey || exit 1
$PY rj/fs_v4_prep.py index $O $I || exit 1
for k in 1 5; do $PY rj/rel2611/prep_openarm_hand.py $I/oa_v4fs$k.json 16 || exit 1; $PY rj/check_openarm_render.py $I/oa_v4fs$k.json || exit 1; done
echo "FS_V4_DATA_DONE $(date -Is)"
