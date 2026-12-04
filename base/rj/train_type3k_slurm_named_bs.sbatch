#!/bin/bash
#SBATCH --nodes=1
#SBATCH --gpus=4
#SBATCH --requeue
#SBATCH --exclude=worker-node100,worker-node1000
# 2026-12-01 user "slurm이라도 올려": the type3k1130 rgb-only runs are also queued on MLXP (Jobs
# minyoung-rldx2-oa-type3k1130[-v3]-norender-rel, Suspended since 11-30 23:36) -> the same two runs on Slurm too.
# 12-01 user "렌더 4판도 slurm에 올려": 2nd arg = variant (oursie | rgbcurie for the render runs; default norender).
# Same recipe as the MLXP Job: vwam_rj2 (OA_RECIPE rel2611), task balance uniform, GBS 32.
# 80 GB GPUs here (MLXP is 141 GB H200 at 2 x 16): 2 ranks x 4 x GA 4 = 32, the same total batch
# (11-24: 16 per rank on 2 x A100 80 GB ran out of memory with the render item).
# Resumes from latest_checkpoint.txt on a requeue (train_openarm.sh), checkpoint every 10k.
#   rj/train_type3k_slurm_bs.sbatch <index name: oa_type3k1130 | oa_type3k1130_v3> [variant]
# rj 12-02 15:05 (user "그냥 따로 또 올려놔"): 382451 (v3 rgbcurie) landed on worker-node10 = A100 PCIe, no NVLink ->
# 4.87 s/step (FSDP traffic over PCIe). Same run again, submitted to sjw_alinlab,h100 only (H100 nodes), under its
# own RUN_NAME (3rd arg) so it never shares a run dir with 382451 / the MLXP Job.
#   rj/train_type3k_slurm_named_bs.sbatch <index name> <variant> <run name>
set -uo pipefail
export RUN_NAME=${3:?run name}
mkdir -p -- "${CODE_OUTPUT_DIR:-/tmp}"
V=/rlwrld-unified-checkpoints/minyoung/vwam
cd $V/vwam_rj2
export RJ_VARIANT=${2:-norender} OA_INDEX=$V/openarm_index/${1:?index}.json OA_TASK_BALANCE=uniform
# 12-01 11:42: 381143/381145 OOM at the first optimizer step with GA 2 (79.05 of 79.14 GiB, short by 96 MiB)
# -> GA 4 (2 x 4 x GA 4 = 32) + expandable segments against fragmentation.
# 12-01 12:15: GA 4 (4 per rank) OOM again at the first optimizer step (77.90 GiB allocated vs 77.88 with 8 per rank)
# -> user "batch를 1/2씩 줄여": 2 per rank, GA 8 (2 x 2 x GA 8 = 32).
# 12-01 12:50: GA 8 (2 per rank) OOM too (77.92 GiB) -- model + optimizer state alone fill 2 x 80 GB, batch does not
# matter -> user "slurm에는 4장해": 4 GPUs, 4 x 8 x GA 1 = 32 (state split 4 ways).
export NPROC_PER_NODE=4 GBS=32 GRAD_ACCUM=${GRAD_ACCUM:-1}
export PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-expandable_segments:True}
echo "train $RJ_VARIANT $OA_INDEX host=$(hostname) gpus=${CUDA_VISIBLE_DEVICES:-} part=${SLURM_JOB_PARTITION:-} $(date -Is)"
if [ "$RJ_VARIANT" != norender ]; then $PWD/.venv/bin/python rj/check_openarm_render.py $OA_INDEX || exit 1; fi
bash rj/train_openarm.sh