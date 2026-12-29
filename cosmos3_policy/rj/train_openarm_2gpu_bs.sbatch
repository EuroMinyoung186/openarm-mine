#!/bin/bash
#SBATCH --nodes=1
#SBATCH --gpus=2
#SBATCH --requeue
#SBATCH --exclude=worker-node100
# 2026-11-24 (user "GPU 2장짜리로 바꿔서 다시 올려줘"): rj/train_openarm_bs.sbatch on 2 GPUs with grad accum 4 (5th arg), so
# GBS 64 = 2 ranks x 8 x GA 4.
#   ./rj/train_openarm_2gpu_bs.sbatch <variant> <index name> [max_iter] [save_iter]
set -uo pipefail
cd /rlwrld-unified-checkpoints/minyoung/vwam/vwam_rj
# 11-24: GA 2 (16 per rank) ran out of memory on A100 80 GB (render runs, 2-way sharding) -> GA 4 (8 per rank)
bash rj/train_openarm_bs.sbatch "$1" "$2" "${3:-}" "${4:-}" 2 "${5:-4}"
