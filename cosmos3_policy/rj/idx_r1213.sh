#!/bin/bash
# rj13 12-13: hand arrays + render check + video scan for the sim + rollout indexes (a; v has the same episodes)
V=/rlwrld-unified-checkpoints/minyoung/vwam; I=$V/openarm_index; cd $V/vwam_rj13
W=$(( $(nproc) > 32 ? 32 : $(nproc) )); echo "idx r1213 $(hostname) cpus=$(nproc) $(date -Is)"
.venv/bin/python rj/rel2611/prep_openarm_hand.py $I/oa_v5sq20r1213a.json $W || exit 1
cp $I/oa_v5sq20r1213a_hand.npz $I/oa_v5sq20r1213v_hand.npz
.venv/bin/python rj/check_openarm_render.py $I/oa_v5sq20r1213a.json || { echo RENDER_MISSING; exit 1; }
.venv/bin/python rj/scan_videos.py $I/oa_v5sq20r1213a.json $I/oa_v5sq20r1213a_badvideos.txt $W 2>&1 | tail -3
echo "IDX_R1213_READY $(date -Is)"
