#!/bin/bash
#SBATCH --nodes=1
#SBATCH --gpus=2
#SBATCH --requeue
#SBATCH --exclude=worker-node100
# 2026-11-24 (user "배치 엄청 줄여도 되니깐 gpu 하나나 2개로 먼저 해 줘"): the 2k render-leak check on 2 A100 80 GB.
# The 2-GPU runs died in FusedAdam.step (optimizer states + the EMA copy of a 7.8 B model, not activations), so:
# EMA off, GBS 16 = 2 ranks x 4 x GA 2, own run name. (1 GPU does not fit even so.)
#   ./rj/train_openarm_2gpu_noema_bs.sbatch <variant> <index name> <max_iter> <save_iter> <run name>
set -uo pipefail
cd /rlwrld-unified-checkpoints/minyoung/vwam/vwam_rj
export RUN_NAME="${5:?run name}" GBS=16 EXTRA_TAIL_OVERRIDES="model.config.ema.enabled=False"
bash rj/train_openarm_bs.sbatch "$1" "$2" "$3" "$4" 2 2
