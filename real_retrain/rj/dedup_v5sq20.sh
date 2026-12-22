#!/bin/bash
# rj 12-06 (user "응 먼저 시작한 쪽 남기고 나머지는 내려"): the five oa_v5sq20_v3 runs queued on BOTH Slurm and MLXP -- every
# 2 min: Slurm job RUNNING -> delete its MLXP Job (once the sync has created it); MLXP pod Running -> scancel the Slurm job.
# A pair is done when one side runs and the other is gone. Log: vwam/logs/dedup_v5sq20.log
export PATH="/sjw_alinlab/home/minyoung/.local/bin:$PATH"
NS=p-rlwrld
V=/rlwrld-unified-checkpoints/minyoung/vwam
PAIRS="394350:minyoung-rldx2-v5sq20-rgbcurie 393898:minyoung-rldx2-v5sq20-rgbcurie-tgtcornersfix"
declare -A DONE
echo "dedup start $(date -Is)"
while true; do
  synced=0; grep -q "MLXP_V5SQ20_DONE" $V/logs/mlxp_v5sq20_sync.log 2>/dev/null && synced=1
  left=0
  for p in $PAIRS; do
    J=${p%%:*}; N=${p#*:}
    [ -n "${DONE[$J]:-}" ] && continue
    left=$((left + 1))
    s=$(squeue -j $J -h -o %T 2>/dev/null)
    jobx=0; timeout 60 kubectl get job -n $NS $N > /dev/null 2>&1 && jobx=1
    # 12-06: a pod is "started" only once its log shows a training step (the first pods were Running for a minute and
    # died on a missing checkpoint, after this watcher had already cancelled the Slurm copies)
    ph=""; lg=$(timeout 60 kubectl exec -n $NS minyoung-flux3a-data -- sh -c "ls -t /data/minyoung/vwam_logs/$N-2*.out 2>/dev/null | head -1")
    [ -n "$lg" ] && timeout 60 kubectl exec -n $NS minyoung-flux3a-data -- sh -c "grep -a \"seconds per iteration\" $lg | grep -v \"Loss: nan\" | grep -q ."   # 12-06: "iter_speed" also matched the callback setup line 2>/dev/null && ph=" Running "
    if [ "$s" = RUNNING ]; then
      if [ $jobx = 1 ]; then
        timeout 60 kubectl delete job -n $NS $N && echo "$(date -Is) $J runs on Slurm -> deleted MLXP Job $N"
        DONE[$J]=slurm
      elif [ $synced = 1 ]; then DONE[$J]=slurm; echo "$(date -Is) $J runs on Slurm, no MLXP Job"; fi
    elif [[ " $ph " == *" Running "* ]]; then
      [ -n "$s" ] && scancel $J && echo "$(date -Is) $N runs on MLXP -> scancel Slurm $J"
      DONE[$J]=mlxp
    elif [ -z "$s" ] && [ $jobx = 0 ] && [ $synced = 1 ]; then
      DONE[$J]=gone; echo "$(date -Is) $J: neither side queued any more"
    fi
  done
  [ $left = 0 ] && { echo "DEDUP_ALL_DONE $(date -Is)"; break; }
  sleep 120
done
