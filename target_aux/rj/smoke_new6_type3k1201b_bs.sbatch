#!/bin/bash
#SBATCH --gpus=1
#SBATCH --requeue
# rj 12-01 copy for type3k1201 (re-selected with the objs_pose row fix; was type3k1130) (user "3종류 x 3000"). one-GPU smoke of the two new run kinds on oa_type3k1201b before their MLXP launch (frozen backbone, 4 iterations,
# as smoke_openarm_rel.sh):  reason = rgbcurie + OA_REASONER_RGB=1 + OA_BOXES_ROOT,  tgt = oursie + OA_TARGET_AUX=1 + OA_TARGET_ROOT.
# PASS = both reach "Done with training." and the reasoner log shows the Qwen3-VL ViT loaded. Prints SMOKE_NEW6_PASS / _FAIL.
set -uo pipefail
mkdir -p -- "${CODE_OUTPUT_DIR:-/tmp}"
cd /rlwrld-unified-checkpoints/minyoung/vwam/vwam_rj3
H=/sjw_alinlab/home/minyoung
OUT=/rlwrld-unified-checkpoints/minyoung/vwam/rj_runs/logs; mkdir -p $OUT
export OA_INDEX=/rlwrld-unified-checkpoints/minyoung/vwam/openarm_index/oa_type3k1201b.json OA_TASK_BALANCE=uniform
echo "smoke-new6 host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES:-} $(date -Is)"
run() {  # run <tag> <variant> VAR=value ...
  local tag=$1 v=$2; shift 2
  export SMOKE=1 RJ_VARIANT=$v MAX_ITER=4 RUN_NAME=oa_type3k1201b_${v}_${tag}_rel_smoke4 RJ_RUN_TAG=$tag
  export EXTRA_TAIL_OVERRIDES="dataloader_train.dataloader.num_workers=4 dataloader_train.dataloader.prefetch_factor=2 model.config.ema.enabled=False trainer.callbacks.compile_tokenizer.enabled=False"
  export LOG_FILENAME=${RUN_NAME}.log; rm -f $OUT/$LOG_FILENAME
  env "$@" bash rj/train_openarm.sh > $OUT/${RUN_NAME}_console.log 2>&1 &
  local pid=$! st=timeout
  for _ in $(seq 1 150); do
    sleep 10
    if grep -q "Done with training." $OUT/$LOG_FILENAME 2>/dev/null; then st=ok; break; fi
    if ! kill -0 $pid 2>/dev/null; then st=exited; break; fi
  done
  pkill -f "cosmos_framework.scripts.train"; sleep 5; pkill -9 -f "cosmos_framework.scripts.train"; wait $pid 2>/dev/null
  echo "=== $tag $v: $st"
  grep -hE "\[rj\]|\[rj-reasoner\]|rj_target|Iteration [0-9]+:" $OUT/$LOG_FILENAME $OUT/${RUN_NAME}_console.log 2>/dev/null | cut -c1-300 | tail -25
  grep -hE "Error|error:|Traceback" $OUT/$LOG_FILENAME $OUT/${RUN_NAME}_console.log 2>/dev/null | tail -8 | cut -c1-300
  [ $st = ok ]
}
rc=0
run reason rgbcurie OA_REASONER_RGB=1 OA_BOXES_ROOT=$H/openarm_sim_data/boxes HF_HUB_OFFLINE=1 || rc=1
grep -qh "\[rj-reasoner\] loaded" $OUT/oa_type3k1201b_rgbcurie_reason_rel_smoke4*.log || { echo "reasoner ViT not loaded"; rc=1; }
run tgt oursie OA_TARGET_AUX=1 OA_TARGET_ROOT=$H/openarm_sim_data/target_aux || rc=1
grep -qh "rj_target" $OUT/oa_type3k1201b_oursie_tgt_rel_smoke4*.log || echo "WARN: no rj_target_* key in the logs (logging?)"
if [ $rc = 0 ]; then echo SMOKE_NEW6_PASS; else echo SMOKE_NEW6_FAIL; exit 1; fi
