#!/bin/bash
#SBATCH --gpus=1
#SBATCH --exclude=worker-node100
# 2026-11-22: rj/smoke_openarm.sh (norender / ours / rgbcur, 4 iterations each, frozen backbone, one GPU) as its own job --
# the first try ran by ssh on worker-node109 and landed on another job's GPU (several of my jobs share that node), so it
# was killed before it did anything. Summary: /rlwrld-unified-checkpoints/minyoung/vwam/rj_runs/logs/smoke_openarm_rel_summary.txt
set -uo pipefail
mkdir -p -- "${CODE_OUTPUT_DIR:-/tmp}"
cd /rlwrld-unified-checkpoints/minyoung/vwam/vwam_rj2
echo "smoke host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES:-} $(date -Is)"
[ -n "${1:-}" ] && export VARIANTS="$1"   # e.g. "rgbcur" (11-22 rerun of the one that failed)
[ -n "${2:-}" ] && export OA_TASK_BALANCE="$2"   # 11-27: off | uniform
bash rj/smoke_openarm_rel.sh
cat /rlwrld-unified-checkpoints/minyoung/vwam/rj_runs/logs/smoke_openarm_rel_summary.txt
