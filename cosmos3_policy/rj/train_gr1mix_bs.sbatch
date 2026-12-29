#!/bin/bash
#SBATCH --nodes=1
#SBATCH --gpus=4
#SBATCH --requeue
#SBATCH --exclude=worker-node100,worker-node1000
# rj19 12-27 (user "총 3500편 이상 모이면 이거까지 섞어서 rldx2 학습한번 그러고 domain adaptation 넣어서 한번"): same recipe as the
# sim-only 60k (rj/train_v5bal_slurm_bs.sbatch, oursie, GBS 32 = 4 x 8, 60k from Cosmos3-Nano), only the data changes:
#   oa_v5sq20gr1   uniform,gr1=0.33            sim + GR1 demos moved to OpenArm
#   oa_v5sq20gr1rv uniform,gr1=0.3,realv=0.1   the same + real teleop videos without actions (video loss only)
# Resumes from latest_checkpoint.txt on a requeue (train_openarm.sh), checkpoint every 10k.
#   rj/train_gr1mix_bs.sbatch <index name> [variant=oursie]
set -uo pipefail
mkdir -p -- "${CODE_OUTPUT_DIR:-/tmp}"
V=/rlwrld-unified-checkpoints/minyoung/vwam; cd $V/vwam_rj19
case ${1:?index} in oa_v5sq20gr1) B="uniform,gr1=0.33" ;; oa_v5sq20gr1rv) B="uniform,gr1=0.3,realv=0.1" ;; *) echo "bad index $1"; exit 1 ;; esac
export RJ_VARIANT=${2:-oursie} OA_INDEX=$V/openarm_index/$1.json OA_TASK_BALANCE="${OA_TASK_BALANCE:-$B}"
[ -f ${OA_INDEX%.json}_hand.npz ] || { echo "no ${OA_INDEX%.json}_hand.npz"; exit 1; }
export NPROC_PER_NODE=4 GBS=32 GRAD_ACCUM=1 PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-expandable_segments:True}
echo "gr1mix $RJ_VARIANT $OA_INDEX balance=$OA_TASK_BALANCE host=$(hostname) part=${SLURM_JOB_PARTITION:-} $(date -Is)"
$PWD/.venv/bin/python rj/check_openarm_render.py $OA_INDEX || exit 1
bash rj/train_openarm.sh
