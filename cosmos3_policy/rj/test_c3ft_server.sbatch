#!/bin/bash
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --exclude=worker-node100,worker-node1000
# c3pr 12-29: loads the fine-tuned runs in the policy server and sends real rollout frames. args: <iter> <weights net|ema> <run name>...
set -uo pipefail
mkdir -p -- "${CODE_OUTPUT_DIR:-/tmp}"
V=/rlwrld-unified-checkpoints/minyoung/vwam; cd $V/vwam_c3pr; RR=$V/rj_runs/cosmos3_policy/openarm; IT=$1; W=$2; shift 2; rc=0
D=/sjw_alinlab/home/minyoung/openarm_real_data/rollouts_20261229/openarm_rollouts_20261229
P=$((8300 + SLURM_JOB_ID % 90))
for RUN in "$@"; do
  P=$((P + 1)); L=/tmp/srv_${SLURM_JOB_ID}_$P.log; case $RUN in *renderrgbcur*) X=cosmos3_render_current_rgb_60k; N=1 ;; *) X=cosmos3_rgb_only_60k; N=0 ;; esac
  .venv/bin/python rj/policy_server_c3policy.py --run $RR/$RUN --iter $IT --port $P --weights $W --no-compile > $L 2>&1 & S=$!
  for t in $(seq 180); do grep -q "ready on" $L && break; kill -0 $S 2>/dev/null || break; sleep 5; done
  echo "===== $RUN"; grep -aE "c3policy-server|c3-lora|Error|missing|unexpected" $L | cut -c1-300 | awk '!s[$0]++' | tail -14
  if grep -q "ready on" $L; then .venv/bin/python rj/test_c3ft_server.py $P $D/$X $N || { rc=1; tail -20 $L | cut -c1-300; }; else rc=1; tail -20 $L | cut -c1-300; fi
  kill $S 2>/dev/null; wait $S 2>/dev/null
done
echo "SERVER_TEST_DONE rc=$rc $(date -Is)"; exit $rc
