#!/bin/bash
#SBATCH --gpus=1
#SBATCH --exclude=worker-node100
# 2026-11-23 user "왜 달라지지, 저기(RoboDojo)도 이렇게 했을 텐데": does the und K/V cache's bit-exact check fail on this GPU
# type? One-GPU smoke (frozen backbone, GBS 4, oa_sim_v3 rgb only), cache ON, 120 iterations (the check reports at 100).
set -uo pipefail
mkdir -p -- "${CODE_OUTPUT_DIR:-/tmp}"
cd /rlwrld-unified-checkpoints/minyoung/vwam/vwam_rj
G=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr ' ' '_')
echo "diag undkv host=$(hostname) gpu=$G $(date -Is)"
export SMOKE=1 MAX_ITER=120 GBS=4 RJ_VARIANT=norender OA_INDEX=/rlwrld-unified-checkpoints/minyoung/vwam/openarm_index/oa_sim_v3.json
export RUN_NAME=diag_undkv_${G}_${SLURM_JOB_ID:-x}
export EXTRA_TAIL_OVERRIDES="model.config.cache_frozen_und_kv=True trainer.logging_iter=20"
bash rj/train_openarm.sh > /tmp/minyoung_diag_$$.log 2>&1
grep -h "und_kv_cache\|Iteration 1[02]0:" /tmp/minyoung_diag_$$.log | cut -c1-600
grep -q "differed between batches" /tmp/minyoung_diag_$$.log && echo "DIAG $G: MISMATCH" || echo "DIAG $G: no mismatch reported"
cp /tmp/minyoung_diag_$$.log /rlwrld-unified-checkpoints/minyoung/vwam/rj_runs/logs/$RUN_NAME.full.log
