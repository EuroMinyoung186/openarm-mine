#!/bin/bash
#SBATCH --gpus=1
#SBATCH --exclude=worker-node100
# rj 11-23 (user "10k 로 sim 재고 open-loop 도 재 줘"): open-loop action MAE of RLDX-2 OpenArm runs at one iteration
# (rj/openloop_openarm.py), one run per array task.
#   ./rj/openloop_openarm_bs.sbatch <iter> <run name,run name,...> [n_windows=256] [runs root=rj_runs]
# Output: /rlwrld-unified-checkpoints/minyoung/vwam/rj_eval/openloop/<run>_iter<iter>.json
set -uo pipefail
mkdir -p -- "${CODE_OUTPUT_DIR:-/tmp}"
V=/rlwrld-unified-checkpoints/minyoung/vwam
cd $V/vwam_rj
source $V/env.sh
export PATH="$PWD/.venv/bin:$PATH"
IT=${1:?iter}; IFS=, read -ra RUNS <<< "${2:?runs}"; NW=${3:-256}; ROOT=${4:-rj_runs}
R=${RUNS[${SLURM_ARRAY_TASK_ID:-0}]}
D=$V/$ROOT/cosmos3_action_expert/action_expert/$R
TAG=$R; [ "$ROOT" != rj_runs ] && TAG=${ROOT#rj_runs_}_$R   # 11-24: MLXP copies (rj_runs_mlxp) -> mlxp_<run>, no clash
OUT=$V/rj_eval/openloop/${TAG}_iter${IT}.json
# 11-24 (user "slurm 에서 sim 이랑 real inference 빨리"): 5th arg = OA_EVAL_SETS ("name=<index>=all|test;..."), 6th = out subdir
if [ -n "${5:-}" ]; then export OA_EVAL_SETS="$5"; OUT=$V/rj_eval/${6:-openloop_sets}/${TAG}_iter${IT}.json; fi
# 11-24 (user "2k 정도 돌면 섞이는지 확인"): 7th arg 1 = also score the decoded render prediction (OA_RENDER_PRED)
if [ "${7:-0}" = 1 ]; then export OA_RENDER_PRED=1; [ -z "${5:-}" ] && OUT=$V/rj_eval/${6:-render_leak}/${TAG}_iter${IT}.json; fi
echo "openloop $R iter $IT windows $NW host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) $(date -Is)"
PYTHONPATH=$PWD python rj/openloop_openarm.py "$D" "$IT" "$OUT" "$NW"
