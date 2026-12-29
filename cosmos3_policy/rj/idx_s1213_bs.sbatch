#!/bin/bash
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --exclude=worker-node100,worker-node1000
# rj13 12-15 (user: own-policy rollouts only): hand arrays + render check + video scan for the per-source indexes
# oa_v5sq20s1213{a,v,q}{n,o} (n = rgb-only policy rollouts, o = rgb+render policy rollouts). v/q share a's episodes.
set -uo pipefail
mkdir -p -- "${CODE_OUTPUT_DIR:-/tmp}"
V=/rlwrld-unified-checkpoints/minyoung/vwam; I=$V/openarm_index; cd $V/vwam_rj13
W=$(( $(nproc) > 32 ? 32 : $(nproc) )); echo "idx s1213 $(hostname) cpus=$(nproc) $(date -Is)"
for t in n o; do
  .venv/bin/python rj/rel2611/prep_openarm_hand.py $I/oa_v5sq20s1213a$t.json $W || exit 1
  for k in v q; do cp $I/oa_v5sq20s1213a${t}_hand.npz $I/oa_v5sq20s1213$k${t}_hand.npz; done
  .venv/bin/python rj/check_openarm_render.py $I/oa_v5sq20s1213a$t.json || { echo RENDER_MISSING $t; exit 1; }
  .venv/bin/python rj/scan_videos.py $I/oa_v5sq20s1213a$t.json $I/oa_v5sq20s1213a${t}_badvideos.txt $W 2>&1 | tail -3
done
echo "IDX_S1213_READY $(date -Is)"
