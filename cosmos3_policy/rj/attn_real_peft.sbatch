#!/bin/bash
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --exclude=worker-node100,worker-node1000
# rj13 12-14 (user: "평가는 real에서 attention map을 보는걸로 하자"): where the ACTION tokens look in the image, on the same
# 8 real v3 teleop frames (+ 8 sim test windows) that rj_eval/attn_robot_1213 used for the sim-only runs, now for the
# retrain runs (sim + 12-13 real rollouts) at <iter>. Same script (rj/attn_robot_1213.py, copied from vwam_rj2), 1 GPU,
# ~5 min per run. Runs without that checkpoint are skipped.
# rj14 12-15: same eval for the partial fine-tune runs (LoRA / action-DiT-only, 10k); vwam_rj14 code so LoRA builds.
#   rj/attn_real_r1213.sbatch <iter> <run> [<run> ...]
set -uo pipefail
mkdir -p -- "${CODE_OUTPUT_DIR:-/tmp}"
V=/rlwrld-unified-checkpoints/minyoung/vwam; R=$V/rj_runs/cosmos3_action_expert/action_expert
IT=${1:?iter}; shift
O=$V/rj_eval/attn_real_peft1215/it$IT
cd $V/vwam_rj14 && source $V/env.sh && export PATH="$PWD/.venv/bin:$PATH" PYTHONPATH=$PWD
mkdir -p $O
echo "attn-real-r1213 $(hostname) $(date -Is) iter=$IT runs=$*"
for run in "$@"; do
  c=$R/$run/checkpoints/iter_$(printf %09d $IT)
  if [ ! -d "$c" ]; then echo "skip $run: no $c"; continue; fi
  echo "== $run $(date -Is)"
  python rj/attn_robot_1213.py $R/$run $IT $O 8 > $O/log_$run.log 2>&1
  grep -a "\[attn-robot\]\|ATTN_ROBOT_DONE\|Error" $O/log_$run.log | tail -20 | cut -c1-220
done
echo "ATTN_REAL_R1213_DONE $(date -Is)"
