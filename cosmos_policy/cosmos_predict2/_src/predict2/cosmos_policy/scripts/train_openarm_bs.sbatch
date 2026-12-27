#!/bin/bash
# Cosmos Policy (Predict2.5 2B, init = released RoboCasa policy) on OpenArm SIM -- 2026-12-23.
#   sim index oa_v5sq20 (the sim set of the sim-only RLDX-2 runs), rgb + render, Reason1 full_concat caption embeddings
#   (text table row 0 = released empty-string embedding, rows 1.. = the 3 captions), 4 GPU, batch 25 / GPU (GBS 100),
#   lr 2e-4, 40k iterations, checkpoint every 5k. Resumes from latest_checkpoint.txt on requeue.
#
#   bundle-sbatch --job-kind train --code-git-root /sjw_alinlab/home/minyoung/cosmos_policy_src/cosmos-predict2.5 \
#     --checkpoint /rlwrld-unified-checkpoints/minyoung/cosmos_policy/hf/Cosmos-Predict2.5-2B/robot/policy/robocasa -- \
#     --job-name='<50+ chars>' --wckey=project-short-name:sub_vdmwam_rend --partition=sjw_alinlab_premium,h100 \
#     --time=2-00:00:00 -- <this file> [job_name=oa_v5sq20_sim_r1cap_b100_40k] [max_iter=40000]
# 2026-12-27: same recipe, but the action side cannot read the rgb
#   (CP_BLOCK_RGB=1, models/openarm_rgb_block.py), as block_action_rgb of the RLDX-2 `oursie` runs.
#SBATCH --nodes=1
#SBATCH --gpus=4
#SBATCH --requeue
#SBATCH --exclude=worker-node100,worker-node1000,worker-node107
set -uo pipefail
mkdir -p -- "${CODE_OUTPUT_DIR:-/tmp}"
C=/rlwrld-unified-checkpoints/minyoung/cosmos_policy/cp_rgbblock
R=/rlwrld-unified-checkpoints/minyoung/cosmos_policy
V=/sjw_alinlab/home/minyoung/cosmos_src/cosmos-predict2.5/.venv
cd $C
export PATH=$V/bin:$PATH PYTHONPATH=$C:$R/pydeps
export IMAGINAIRE_OUTPUT_ROOT=$R/runs HF_HOME=$R/hf_home HF_TOKEN_PATH=/sjw_alinlab/home/minyoung/.cache/huggingface/token
export CP_INDEX=${CP_INDEX:-/rlwrld-unified-checkpoints/minyoung/vwam/openarm_index/oa_v5sq20.json}
export CP_TEXT_TABLE=${CP_TEXT_TABLE:-$R/text/text_table_v5sq20.pt}
export CP_ARRAYS=${CP_ARRAYS:-$R/cache/oa_v5sq20}
export CP_BLOCK_RGB=${CP_BLOCK_RGB:-1}
export CP_JOB_NAME=${1:-oa_v5sq20_sim_r1cap_rgbblock_b100_40k} CP_MAX_ITER=${2:-40000}
export CP_BS=${CP_BS:-25} CP_WORKERS=${CP_WORKERS:-8} CP_SAVE_ITER=${CP_SAVE_ITER:-5000} CP_LR=${CP_LR:-2e-4}
export CP_COMPILE=${CP_COMPILE:-block} CP_LOG_EVERY=${CP_LOG_EVERY:-50}
export WANDB_MODE=disabled TORCH_LOGS=${TORCH_LOGS:-recompiles} PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-expandable_segments:True}
for f in $CP_INDEX $CP_TEXT_TABLE $CP_ARRAYS.state.npy $CP_ARRAYS.action.npy $R/hf/Cosmos-Predict2.5-2B/robot/policy/robocasa/model.pt; do
  [ -f $f ] || { echo "missing $f"; exit 1; }
done
OUT=$R/runs/cosmos_policy/cosmos_policy_openarm/$CP_JOB_NAME
mkdir -p $OUT && echo "{\"block_action_rgb\": $([ $CP_BLOCK_RGB = 1 ] && echo true || echo false), \"index\": \"$CP_INDEX\"}" > $OUT/openarm_run.json
echo "cosmos-policy openarm run=$CP_JOB_NAME block_rgb=$CP_BLOCK_RGB index=$CP_INDEX text=$CP_TEXT_TABLE bs=$CP_BS x 4 iters=$CP_MAX_ITER save=$CP_SAVE_ITER" \
     "host=$(hostname) gpus=${CUDA_VISIBLE_DEVICES:-} part=${SLURM_JOB_PARTITION:-} job=${SLURM_JOB_ID:-} resume=$([ -f $OUT/checkpoints/latest_checkpoint.txt ] && cat $OUT/checkpoints/latest_checkpoint.txt || echo none) $(date -Is)"
git -C $C log -1 --format='code %h %s'
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
torchrun --nproc_per_node=4 --master_port=$((29500 + ${SLURM_JOB_ID:-0} % 1000)) \
  -m cosmos_predict2._src.predict2.cosmos_policy.scripts.openarm_train \
  --config=cosmos_predict2/_src/predict2/cosmos_policy/config/config.py -- experiment=cosmos_policy_openarm
rc=$?
echo "TRAIN_EXIT $rc $CP_JOB_NAME latest=$(cat $OUT/checkpoints/latest_checkpoint.txt 2>/dev/null) $(date -Is)"
exit $rc
