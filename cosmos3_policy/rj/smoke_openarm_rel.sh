#!/usr/bin/env bash
# rj (2026-11-22): short smoke of the OpenArm variants on one GPU (frozen backbone, no EMA, 4 iterations), like
# smoke_variants.sh. Each run is killed once "Done with training." is logged (the trainer saves a 37 GB ckpt at the end).
#   OA_INDEX (default oa_v3.json: the only index that exists before the sim export)   VARIANTS (norender ours rgbcur)
# Summary: $OUT/smoke_openarm_summary.txt
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/.."
OUT=/rlwrld-unified-checkpoints/minyoung/vwam/rj_runs/logs
SUM=$OUT/smoke_openarm_rel_summary.txt
mkdir -p "$OUT"; : > "$SUM"
export OA_INDEX="${OA_INDEX:-/rlwrld-unified-checkpoints/minyoung/vwam/openarm_index/oa_mix15k_v3.json}"
for v in ${VARIANTS:-norender ours rgbcur}; do
    export SMOKE=1 RJ_VARIANT=$v MAX_ITER=4 RUN_NAME=oa_$(basename "$OA_INDEX" .json | sed 's/^oa_//')_${v}_rel_smoke4
    export EXTRA_TAIL_OVERRIDES="dataloader_train.dataloader.num_workers=4 dataloader_train.dataloader.prefetch_factor=2 model.config.ema.enabled=False trainer.callbacks.compile_tokenizer.enabled=False"
    export LOG_FILENAME=${RUN_NAME}.log
    rm -f "$OUT/$LOG_FILENAME"
    bash rj/train_openarm.sh > "$OUT/${RUN_NAME}_console.log" 2>&1 &
    pid=$!
    status=timeout
    for _ in $(seq 1 120); do   # up to 20 min (the backbone load from the ckpt storage can be slow)
        sleep 10
        if grep -q "Done with training." "$OUT/$LOG_FILENAME" 2>/dev/null; then status=ok; break; fi
        if ! kill -0 $pid 2>/dev/null; then status=exited; break; fi
    done
    pkill -f "cosmos_framework.scripts.train" ; sleep 5; pkill -9 -f "cosmos_framework.scripts.train"; wait $pid 2>/dev/null
    {
        echo "=== $v: $status"
        grep -E "\[rj\]|Iteration [0-9]+:" "$OUT/$LOG_FILENAME" | cut -c1-260
        grep -E "Error|error:" "$OUT/$LOG_FILENAME" "$OUT/${RUN_NAME}_console.log" | tail -4 | cut -c1-300
    } >> "$SUM"
    sleep 5
done
echo ALL_DONE >> "$SUM"
