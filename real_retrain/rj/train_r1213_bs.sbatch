#!/bin/bash
#SBATCH --nodes=1
#SBATCH --gpus=4
#SBATCH --requeue
#SBATCH --exclude=worker-node100,worker-node1000
# rj13 12-13 (user: retrain from 0 with the 12-13 real rollouts of the sim-only runs mixed into sim, fixed head,
# rgb only and rgb + render; 3 ways a / v / q): same recipe as train_v5bal_slurm_bs.sbatch (vwam_rj2, rel2611, GBS 32
# = 4 x 8 x GA 1, 60k, checkpoint every 10k), code vwam_rj13 (rollouts = task group "roll", per-episode mode), the
# rollouts get 10 % of the windows like v3 did ("uniform,roll=0.1").
#   rj/train_r1213_bs.sbatch <index name: oa_v5sq20r1213a | oa_v5sq20r1213v | oa_v5sq20r1213q> <norender | oursie>
set -uo pipefail
mkdir -p -- "${CODE_OUTPUT_DIR:-/tmp}"
V=/rlwrld-unified-checkpoints/minyoung/vwam
cd $V/vwam_rj13
export RJ_VARIANT=${2:?variant} OA_INDEX=$V/openarm_index/${1:?index}.json OA_TASK_BALANCE="${OA_TASK_BALANCE:-uniform,roll=0.1}"
export NPROC_PER_NODE=4 GBS=32 GRAD_ACCUM=${GRAD_ACCUM:-1}
export PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-expandable_segments:True}
echo "train $RJ_VARIANT $OA_INDEX balance=$OA_TASK_BALANCE host=$(hostname) gpus=${CUDA_VISIBLE_DEVICES:-} part=${SLURM_JOB_PARTITION:-} $(date -Is)"
if [ "$RJ_VARIANT" != norender ]; then $PWD/.venv/bin/python rj/check_openarm_render.py $OA_INDEX || exit 1; fi
bash rj/train_openarm.sh
