#!/bin/bash
#SBATCH --nodes=1
#SBATCH --gpus=2
#SBATCH --requeue
#SBATCH --exclude=worker-node100
# 2026-11-24 (user "혹시 또 꺼질 수 있으니 다른 것도 올려 놔"): a backup of a 2-GPU 2k run under its own run name,
# so it can hold a slot next to the primary without sharing its output dir. 2 GPUs x 4 per rank x GA 8 (GBS 64),
# lighter on memory than the primary (8 x GA 4). Does not edit the scripts the primaries are running.
#   ./rj/train_openarm_2gpu_backup_bs.sbatch <variant> <index name> <max_iter> <save_iter> <grad accum> <run name>
set -uo pipefail
cd /rlwrld-unified-checkpoints/minyoung/vwam/vwam_rj
export RUN_NAME="${6:?run name}"
bash rj/train_openarm_bs.sbatch "$1" "$2" "$3" "$4" 2 "${5:-8}"
