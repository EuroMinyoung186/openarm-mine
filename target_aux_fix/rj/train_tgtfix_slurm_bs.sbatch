#!/bin/bash
#SBATCH --nodes=1
#SBATCH --gpus=4
#SBATCH --requeue
#SBATCH --exclude=worker-node100,worker-node1000
# rj 12-03 (user "mask 랑 8꼭짓점 중심점 1개 다 돌려보자", data "둘 다"): rgb + render (oursie) run with the target-aux head
# on the render tokens, label mode OA_TARGET_MODE (corners | centre | mask), labels target_aux_v2 (sim / augmentation
# episodes only; teleop v3 episodes have none and skip the loss). vwam_rj3 tree, same recipe as
# vwam_rj2/rj/train_type3k_slurm_bs.sbatch (rel2611, uniform task balance, 4 GPU x 8 x GA 1 = 32, 60k, ckpt every 10k,
# resumes on a requeue). Loss weight: heatmaps 100 (DexWM lambda), mask (BCE + dice) 0.1.
# rj 12-05: vwam_rj5 (target-aux fix: the head output now reaches the loss), runs tagged tgt<mode>fix.
#   rj/train_tgt_slurm_bs.sbatch <index name: oa_augonly1203_v3 | oa_type3k1201b> <corners|centre|mask>
set -uo pipefail
mkdir -p -- "${CODE_OUTPUT_DIR:-/tmp}"
V=/rlwrld-unified-checkpoints/minyoung/vwam
cd $V/vwam_rj5
M=${2:?mode}
export RJ_VARIANT=oursie OA_INDEX=$V/openarm_index/${1:?index}.json OA_TASK_BALANCE=uniform
export OA_TARGET_AUX=1 OA_TARGET_ROOT=/sjw_alinlab/home/minyoung/openarm_sim_data/target_aux_v2 OA_TARGET_MODE=$M RJ_RUN_TAG=tgt${M}fix
if [ $M = mask ]; then export OA_TARGET_AUX_W=${OA_TARGET_AUX_W:-0.1}; else export OA_TARGET_AUX_W=${OA_TARGET_AUX_W:-100}; fi
export NPROC_PER_NODE=4 GBS=32 GRAD_ACCUM=${GRAD_ACCUM:-1}
export PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-expandable_segments:True}
echo "train-tgt $M w=$OA_TARGET_AUX_W $OA_INDEX host=$(hostname) gpus=${CUDA_VISIBLE_DEVICES:-} part=${SLURM_JOB_PARTITION:-} $(date -Is)"
.venv/bin/python rj/check_openarm_render.py $OA_INDEX || exit 1
bash rj/train_openarm.sh
