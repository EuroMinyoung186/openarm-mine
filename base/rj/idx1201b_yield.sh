#!/bin/bash
# rj 12-01 19:15 (user: training first): when the type3k1201b index is ready (training jobs released), put the box tasks
# back in the queue (held, not cancelled) so node109/119 GPUs go to training; task 0 (runs the index / MLXP sync) last.
L=/rlwrld-unified-checkpoints/minyoung/vwam/logs/idx1201b_1907.log
for k in $(seq 1 360); do grep -q INDEX_READY $L && break; grep -qE "^Traceback|exit 1" $L && exit 1; sleep 10; done
grep -q INDEX_READY $L || exit 1
T=$(squeue -u minyoung -h -t R -o %i | grep -E "^382561_" | grep -v "^382561_0$" | paste -sd,)
[ -n "$T" ] && scontrol requeuehold $T && echo "$(date -Is) requeuehold $T"
for k in $(seq 1 360); do grep -qE "IDX1201B_DONE|MLXP_SYNC_DONE" $L && break; sleep 10; done
sleep 30; scontrol requeuehold 382561_0 && echo "$(date -Is) requeuehold 382561_0"
