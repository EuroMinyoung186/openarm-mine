#!/bin/bash
#SBATCH --gpus=1
#SBATCH --requeue
#SBATCH --exclude=worker-node100,worker-node1000
# rj 12-03 (user "mask 랑 8꼭짓점 중심점 1개 다 돌려보자"): one-GPU smoke of the three target-aux label modes
# (OA_TARGET_MODE corners | centre | mask, labels target_aux_v2) on oa_augonly1203_v3, rgb + render (oursie), 4 iterations
# each, as smoke_new6_type3k1201b_bs.sbatch. PASS = all three reach "Done with training." with an rj_target key in the log.
set -uo pipefail
mkdir -p -- "${CODE_OUTPUT_DIR:-/tmp}"
cd /rlwrld-unified-checkpoints/minyoung/vwam/vwam_rj3
H=/sjw_alinlab/home/minyoung
OUT=/rlwrld-unified-checkpoints/minyoung/vwam/rj_runs/logs; mkdir -p $OUT
export OA_INDEX=/rlwrld-unified-checkpoints/minyoung/vwam/openarm_index/oa_augonly1203_v3.json OA_TASK_BALANCE=uniform
export OA_TARGET_AUX=1 OA_TARGET_ROOT=$H/openarm_sim_data/target_aux_v2
echo "smoke-tgt3 host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES:-} $(date -Is)"
run() {  # run <mode> <weight>
  local m=$1 w=$2
  export SMOKE=1 RJ_VARIANT=oursie MAX_ITER=4 RUN_NAME=oa_augonly1203_v3_oursie_tgt${m}_rel_smoke4 RJ_RUN_TAG=tgt$m
  export OA_TARGET_MODE=$m OA_TARGET_AUX_W=$w
  export EXTRA_TAIL_OVERRIDES="dataloader_train.dataloader.num_workers=4 dataloader_train.dataloader.prefetch_factor=2 model.config.ema.enabled=False trainer.callbacks.compile_tokenizer.enabled=False"
  export LOG_FILENAME=${RUN_NAME}.log; rm -f $OUT/$LOG_FILENAME
  bash rj/train_openarm.sh > $OUT/${RUN_NAME}_console.log 2>&1 &
  local pid=$! st=timeout
  for _ in $(seq 1 150); do
    sleep 10
    if grep -q "Done with training." $OUT/$LOG_FILENAME 2>/dev/null; then st=ok; break; fi
    if ! kill -0 $pid 2>/dev/null; then st=exited; break; fi
  done
  pkill -f "cosmos_framework.scripts.train"; sleep 5; pkill -9 -f "cosmos_framework.scripts.train"; wait $pid 2>/dev/null
  echo "=== $m (w $w): $st"
  grep -hE "rj_target|Iteration [0-9]+:" $OUT/$LOG_FILENAME $OUT/${RUN_NAME}_console.log 2>/dev/null | cut -c1-300 | tail -8
  grep -hE "Error|error:|Traceback" $OUT/$LOG_FILENAME $OUT/${RUN_NAME}_console.log 2>/dev/null | tail -8 | cut -c1-300
  [ $st = ok ] && grep -qh "rj_target" $OUT/$LOG_FILENAME $OUT/${RUN_NAME}_console.log
}
rc=0
run corners 100 || rc=1
run centre 100 || rc=1
run mask 0.1 || rc=1
if [ $rc = 0 ]; then echo SMOKE_TGT3_PASS; else echo SMOKE_TGT3_FAIL; exit 1; fi
