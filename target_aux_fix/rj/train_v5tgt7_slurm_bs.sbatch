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
# rj 12-06 vwam_rj6 copy (user "v4 안된애는 v5로" + 3 x 3 grid): v5 data, any render variant (oursie | rgbcurie; the head
# reads the render item = odd payload, so NOT norender), task balance uniform with v3 = 10 %.
#   rj/train_v5tgt_slurm_bs.sbatch <index name, e.g. oa_v5sq20_v3> <oursie|rgbcurie> <corners|centre|mask>
# rj 12-07 rj7 copy (user "v5로 타겟 학습도 올려놔줘"): same recipe, runs the vwam_rj7 tree (target head MHA init fix afbadce).
set -uo pipefail
mkdir -p -- "${CODE_OUTPUT_DIR:-/tmp}"
V=/rlwrld-unified-checkpoints/minyoung/vwam
cd $V/vwam_rj7
VAR=${2:?variant}; M=${3:?mode}
case $VAR in oursie|rgbcurie) ;; *) echo "target head needs a render item: $VAR"; exit 1;; esac
export RJ_VARIANT=$VAR OA_INDEX=$V/openarm_index/${1:?index}.json OA_TASK_BALANCE="${OA_TASK_BALANCE:-uniform,v3=0.1}"
export OA_TARGET_AUX=1 OA_TARGET_ROOT=/sjw_alinlab/home/minyoung/openarm_sim_data/target_aux_v2 OA_TARGET_MODE=$M RJ_RUN_TAG=tgt${M}fix
if [ $M = mask ]; then export OA_TARGET_AUX_W=${OA_TARGET_AUX_W:-0.1}; else export OA_TARGET_AUX_W=${OA_TARGET_AUX_W:-100}; fi
export NPROC_PER_NODE=4 GBS=32 GRAD_ACCUM=${GRAD_ACCUM:-1}
export PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-expandable_segments:True}
echo "train-v5tgt $VAR $M tb=$OA_TASK_BALANCE w=$OA_TARGET_AUX_W $OA_INDEX host=$(hostname) gpus=${CUDA_VISIBLE_DEVICES:-} part=${SLURM_JOB_PARTITION:-} $(date -Is)"
.venv/bin/python rj/check_openarm_render.py $OA_INDEX || exit 1
bash rj/train_openarm.sh
