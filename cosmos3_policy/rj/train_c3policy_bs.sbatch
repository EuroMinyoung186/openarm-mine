#!/bin/bash
#SBATCH --nodes=1
#SBATCH --gpus=4
#SBATCH --requeue
#SBATCH --exclude=worker-node100,worker-node1000
# rj 12-28 official Cosmos3-Edge policy, OpenArm sim; $1 = what the action reads: renderrgbcur | renderonly | rgbrender | rgbonly. Resumes from latest_checkpoint.txt.
set -uo pipefail
mkdir -p -- "${CODE_OUTPUT_DIR:-/tmp}"
cd /rlwrld-unified-checkpoints/minyoung/vwam/vwam_c3po
export NPROC_PER_NODE=4 GBS=32 GRAD_ACCUM=1 C3P_MODE=${1:?renderrgbcur|renderonly|rgbrender|rgbonly} PYTORCH_ALLOC_CONF=expandable_segments:True
echo "c3edge policy mode=$C3P_MODE host=$(hostname) part=${SLURM_JOB_PARTITION:-} $(date -Is)"
$PWD/.venv/bin/python rj/check_openarm_render.py /rlwrld-unified-checkpoints/minyoung/vwam/openarm_index/oa_v5sq20.json || exit 1
bash rj/train_c3policy.sh
