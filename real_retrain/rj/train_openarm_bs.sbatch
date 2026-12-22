#!/bin/bash
#SBATCH --nodes=1
#SBATCH --gpus=4
#SBATCH --requeue
#SBATCH --exclude=worker-node100
# 2026-11-23: one of the six RLDX-2 OpenArm runs (rj/train_openarm.sh: 60k full FT, GBS 64 on 4 GPUs, save every 10k,
# resumes from latest_checkpoint.txt on a requeue).
#   ./rj/train_openarm_bs.sbatch <variant norender|ours|rgbcur|oursie|rgbcurie> <index name oa_sim|oa_sim_v3> [max_iter] [save_iter]
#   11-24: max_iter / save_iter for short checks (e.g. 2000 2000: does the render prediction still carry rgb?)
set -uo pipefail
mkdir -p -- "${CODE_OUTPUT_DIR:-/tmp}"
V=/rlwrld-unified-checkpoints/minyoung/vwam
cd $V/vwam_rj
export RJ_VARIANT=${1:?variant} OA_INDEX=$V/openarm_index/${2:?index}.json
[ -n "${3:-}" ] && export MAX_ITER=$3
[ -n "${4:-}" ] && export SAVE_ITER=$4
[ -n "${5:-}" ] && export NPROC_PER_NODE=$5   # 11-24: 2-GPU variant (rj/train_openarm_2gpu_bs.sbatch)
[ -n "${6:-}" ] && export GRAD_ACCUM=$6
echo "train $RJ_VARIANT $OA_INDEX host=$(hostname) gpus=${CUDA_VISIBLE_DEVICES:-} part=${SLURM_JOB_PARTITION:-} $(date -Is)"
if [ "$RJ_VARIANT" != norender ]; then $PWD/.venv/bin/python rj/check_openarm_render.py $OA_INDEX || exit 1; fi
bash rj/train_openarm.sh
