#!/bin/bash
#SBATCH --gpus=1
#SBATCH --exclude=worker-node100,worker-node1000
# rj 12-06 rgb-target smoke (vwam_rj7): (1) the rgb labels after the train crop drawn on the cropped rgb (corners + mask),
# (2) SMOKE=1 training (frozen backbone, 1 GPU, GBS 2) of the rgb-only run with the head on the rgb item, 30 steps per
# mode, the target loss printed every step. Out: vwam/rj_eval/tgt_rgb_check/crop_<mode>.jpg + this log.
set -uo pipefail
mkdir -p -- "${CODE_OUTPUT_DIR:-/tmp}"
V=/rlwrld-unified-checkpoints/minyoung/vwam
cd $V/vwam_rj7 && source $V/env.sh && export PATH="$PWD/.venv/bin:$PATH"
export OA_TARGET_ITEM=rgb OA_TARGET_ROOT=/sjw_alinlab/home/minyoung/openarm_sim_data/target_aux_rgb RJ_VARIANT=norender
for m in corners mask; do
  OA_TARGET_MODE=$m PYTHONPATH=$PWD python rj/target_aux/check_rgb_crop_labels.py $V/openarm_index/oa_v5sq20_v3.json $V/rj_eval/tgt_rgb_check/crop_$m.jpg 6 2>&1 | tail -2
done
for m in corners mask; do
  echo "=== smoke $m $(date -Is)"
  SMOKE=1 MAX_ITER=30 OA_TARGET_PRINT_EVERY=1 OA_TARGET_AUX=1 OA_TARGET_MODE=$m RJ_RUN_TAG=tgtrgb${m} \
    OA_INDEX=$V/openarm_index/oa_v5sq20_v3.json OA_TASK_BALANCE="uniform,v3=0.1" \
    OA_TARGET_AUX_W=$([ $m = mask ] && echo 0.1 || echo 100) bash rj/train_openarm.sh > $V/rj_eval/tgt_rgb_check/smoke_$m.log 2>&1
  echo "rc=$?"; grep -a "\[rj-target\]" $V/rj_eval/tgt_rgb_check/smoke_$m.log | sed -n '1p;10p;20p;$p'
  grep -a "Traceback\|Error" $V/rj_eval/tgt_rgb_check/smoke_$m.log | grep -v Warning | tail -3
done
echo "SMOKE_RGBTGT_DONE $(date -Is)"
