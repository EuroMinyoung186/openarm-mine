#!/bin/bash
# rj13 12-13: SMOKE=1 (1 GPU, frozen backbone, GBS 2, 20 it) on the video-only index with rollouts at 50 % so mixed
# batches (image2video + policy samples) are hit, oursie then norender.
V=/rlwrld-unified-checkpoints/minyoung/vwam; cd $V/vwam_rj13; source $V/env.sh 2>/dev/null
for var in ${SMOKE_VARS:-oursie norender}; do
  echo "== smoke $var $(date -Is)"
  RUN_NAME=oa_v5sq20r1213v_${var}_smoke_$(date +%H%M) EXTRA_TAIL_OVERRIDES="dataloader_train.dataloader.num_workers=4 dataloader_train.dataloader.prefetch_factor=2 model.config.ema.enabled=False trainer.callbacks.compile_tokenizer.enabled=False" SMOKE=1 RJ_VARIANT=$var OA_INDEX=$V/openarm_index/oa_v5sq20r1213v.json OA_TASK_BALANCE=uniform,roll=0.5 bash rj/train_openarm.sh > $V/logs/smoke_r1213_$var.log 2>&1
  echo "rc=$? $(date -Is)"; grep -aE "task_balance|share|iteration|Loss|Error|Traceback|image2video" $V/logs/smoke_r1213_$var.log | tail -8 | cut -c1-250
done
echo SMOKE_R1213_DONE
