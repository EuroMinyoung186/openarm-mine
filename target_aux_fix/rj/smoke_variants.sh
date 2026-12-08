#!/usr/bin/env bash
# rj: short smoke of each variant on one GPU (frozen backbone, no EMA, 4 iterations). The trainer always saves a
# 37 GB checkpoint at the end, so each run is killed as soon as "Done with training." is logged.
# Summary: $OUT/smoke_variants_summary.txt
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/.."
OUT=/rlwrld-unified-checkpoints/minyoung/vwam/rj_runs/logs
SUM=$OUT/smoke_variants_summary.txt
: > "$SUM"
for v in ${VARIANTS:-ours rgbgt norender both}; do
    export SMOKE=1 RJ_VARIANT=$v MAX_ITER=4 RUN_NAME=an24_rj_${v}_smoke4
    export EXTRA_TAIL_OVERRIDES="dataloader_train.dataloader.num_workers=4 dataloader_train.dataloader.prefetch_factor=2 model.config.ema.enabled=False trainer.callbacks.compile_tokenizer.enabled=False"
    export LOG_FILENAME=${RUN_NAME}.log
    rm -f "$OUT/$LOG_FILENAME"
    bash rj/train_an24.sh > "$OUT/${RUN_NAME}_console.log" 2>&1 &
    pid=$!
    status=timeout
    for _ in $(seq 1 90); do   # up to 15 min
        sleep 10
        if grep -q "Done with training." "$OUT/$LOG_FILENAME" 2>/dev/null; then status=ok; break; fi
        if ! kill -0 $pid 2>/dev/null; then status=exited; break; fi
    done
    pkill -f "cosmos_framework.scripts.train" ; sleep 5; pkill -9 -f "cosmos_framework.scripts.train"; wait $pid 2>/dev/null
    {
        echo "=== $v: $status"
        grep -E "\[rj\]|Iteration [0-9]+:" "$OUT/$LOG_FILENAME" | cut -c1-260
        grep -E "Error" "$OUT/$LOG_FILENAME" | tail -3 | cut -c1-260
    } >> "$SUM"
    sleep 5
done
echo ALL_DONE >> "$SUM"
