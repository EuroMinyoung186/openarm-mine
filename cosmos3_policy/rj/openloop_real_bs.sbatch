#!/bin/bash
#SBATCH --gpus=1
#SBATCH --exclude=worker-node100,worker-node1000
# rj17 12-17 (user "real로 openloop"): open-loop on REAL data of the sim-only / partial fine-tune runs (LoRA runs need
# rj14+ code -> run from vwam_rj17), with the predicted video strips (OA_RENDER_PRED=1, 8 windows per set saved as
# <out>_render_<set>/w<k>.png, rows = gt rgb | gt render | pred render | pred rgb). Sets = eval_real_1125_mid (v3 test
# teleop + 3 other real recordings, mid-episode windows, 30 fps fix) + deploy1215 = the 12-15 deploy rollouts of the
# run's own input variant from their first frame (trained on by the 12-15 runs, unseen by the sim-only run).
#   ./rj/openloop_real_bs.sbatch <iter> <run,run,...> <norender|oursie> [windows per set=8]
set -uo pipefail
mkdir -p -- "${CODE_OUTPUT_DIR:-/tmp}"
V=/rlwrld-unified-checkpoints/minyoung/vwam
cd $V/vwam_rj17
source $V/env.sh
export PATH="$PWD/.venv/bin:$PATH"
IT=${1:?iter}; IFS=, read -ra RUNS <<< "${2:?runs}"; VAR=${3:?norender|oursie}; NW=${4:-8}
R=${RUNS[${SLURM_ARRAY_TASK_ID:-0}]}
D=$V/rj_runs/cosmos3_action_expert/action_expert/$R
M=$V/openarm_index/eval_real_1125_mid
DEP=/sjw_alinlab/home/minyoung/openarm_real_data/rollouts_20261215/openarm_rollouts_20261215/index/oa_roll20261215_oa_v5sq20_${VAR}.json
export OA_EVAL_SETS="deploy1215=$DEP=all;v3_test=$M/v3_test.json=all;banana=$M/banana.json=all=30;toilet_paper=$M/toilet_paper.json=all=30"
export OA_RENDER_PRED=1 OA_STRIPS=$NW
OUT=$V/rj_eval/${OA_OL_DIR:-openloop_real_1217}/${R}_iter${IT}.json   # rj17 12-18: OA_OL_DIR
echo "openloop-real $R iter $IT sets $OA_EVAL_SETS host=$(hostname) $(date -Is)"
PYTHONPATH=$PWD python rj/openloop_openarm.py "$D" "$IT" "$OUT" "$NW"
