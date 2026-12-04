#!/bin/bash
#SBATCH --gpus=1
#SBATCH --requeue
# rj 11-30 (reasoner sim+v3 run, user "전체 17.5GB (v3 박스까지)"): rj/reasoner/boxes_real.py (local Qwen3-VL-8B grounding)
# on the four teleop v3 subsets. Array task i = subset i / NP, part i % NP. Resumes per episode.
#   ./rj/reasoner/boxes_real_bs.sbatch [boxes_root=~/openarm_sim_data/boxes] [NP=4] [stride=4]
set -uo pipefail
mkdir -p -- "${CODE_OUTPUT_DIR:-/tmp}"
V=/rlwrld-unified-checkpoints/minyoung/vwam
source $V/env.sh
BR=${1:-/sjw_alinlab/home/minyoung/openarm_sim_data/boxes}; NP=${2:-4}; ST=${3:-4}
SUBS=(bottle cup doll snack); i=${SLURM_ARRAY_TASK_ID:-0}
S=${SUBS[$((i / NP))]}; P=$((i % NP))
R=/sjw_alinlab/home/minyoung/openarm_real_data/openarm_wam_v1/robot/openarm_teleop_v3/$S
cd $V/vwam_rj3
echo "boxes-real $S part $P/$NP stride $ST $(hostname) $(date -Is)"
HF_HUB_OFFLINE=1 .venv/bin/python rj/reasoner/boxes_real.py $R $BR --stride $ST --part $P --nparts $NP 2>&1 \
  | grep -E "boxes-real|BOXES_REAL|Error|error|Traceback" | tail -30
