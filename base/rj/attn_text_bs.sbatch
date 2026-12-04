#!/bin/bash
#SBATCH --gpus=1
#SBATCH --exclude=worker-node100,worker-node1000
# rj 12-03 (user "sim 이랑 v3 랑 test 영상이랑 지금 보내준 거 각각 attention map", "zip 은 하나씩 잘라서 render 초기랑 rgb
# 초기만"): instruction-token -> vision attention (rj/attn_text.py) for
#   live_real   real-robot start frames (the user's zip, input half, label inpainted) on the deployed rgb-only 50k
#   sim_rgb     sim test "snack box" windows, rgb-only sim run (MLXP norender 50k)
#   sim_render  sim test "snack box" windows, rgb + render sim run (oursie 50k)
#   v3_rgb      real teleop v3 "butter cookie" test windows, rgb-only v3 run (60k)
#   v3_render   real teleop v3 "butter cookie" test windows, rgb + render v3 run (30k, the latest saved)
# Output /rlwrld-unified-checkpoints/minyoung/vwam/attn_text_1203/<tag>/*.npz; plots locally.
set -uo pipefail
mkdir -p -- "${CODE_OUTPUT_DIR:-/tmp}"
V=/rlwrld-unified-checkpoints/minyoung/vwam
cd $V/vwam_rj2
source $V/env.sh
export PATH="$PWD/.venv/bin:$PATH" PYTORCH_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$PWD:${PYTHONPATH:-}"   # the venv's cosmos_framework is ~/RLDX-2-VWAM, not this worktree
O=$V/attn_text_1203; mkdir -p $O
R=$V/rj_runs/cosmos3_action_expert/action_expert; RM=$V/rj_runs_mlxp/cosmos3_action_expert/action_expert
CAPT="Move the snack box to the container"
one() {   # one <tag> <args...>
  local tag=$1; shift
  [ -f $O/$tag/DONE ] && { echo "skip $tag"; return 0; }
  mkdir -p $O/$tag
  echo "=== $tag $(date -Is)"
  python rj/attn_text.py "$@" > $O/$tag.log 2>&1
  grep -q ATTN_TEXT_DONE $O/$tag.log && date -Is > $O/$tag/DONE || { echo "$tag FAILED"; tail -25 $O/$tag.log; }
  grep -a "\[attn-text\]" $O/$tag.log | head -4 | cut -c1-400
}
one live_real  $RM/oa_type3k1201b_norender_rel_b32_60k 50000 $O/live_real live $O/live_frames.txt "$CAPT"
one sim_rgb    $RM/oa_type3k1201b_norender_rel_b32_60k 50000 $O/sim_rgb data 6 "snack box"
one sim_render $R/oa_type3k1201b_oursie_rel_b32_60k 50000 $O/sim_render data 6 "snack box"
one v3_rgb     $R/oa_type3k1201b_v3_norender_rel_b32_60k 60000 $O/v3_rgb data 6 "butter cookie"
one v3_render  $R/oa_type3k1201b_v3_oursie_rel_b32_60k 30000 $O/v3_render data 6 "butter cookie"
echo "ATTN_TEXT_JOB_DONE $(date -Is)"
