#!/bin/bash
# rj 12-02 (user "이거 mlxp에서 잘 해야할듯", 382451 = v3 rgbcurie on an A100 at 4.87 s/step while the MLXP Job of the same
# run waits Suspended): copy each new Slurm checkpoint (model + optim + scheduler + trainer, ~147 GB, DCP so 4 -> 2 GPU
# reshards) to the MLXP run dir and point latest_checkpoint.txt at it, so the MLXP Job resumes from there instead of 0.
# Never copies while the MLXP pod is Running, and only an iter newer than the MLXP latest (MLXP checkpoints are never touched).
# 1 GiB dd pieces through the data pod, sizes checked (a single kubectl-exec tar stream broke after ~7 GB). One copy only.
# Measured 12-02: 34 MB/s (2 GiB in 60 s, md5 equal) -> ~147 GB in ~75 min. Run it inside the Slurm job's cgroup (ssh to its node).
#   bash rj/mlxp_push_ckpt.sh <run> <mlxp job>
set -uo pipefail
export PATH="/sjw_alinlab/home/minyoung/.local/bin:$PATH"
RUN=${1:?run}; JOB=${2:?mlxp job}
NS=p-rlwrld; POD=minyoung-flux3a-data; K="timeout 300 kubectl"
SRC=/rlwrld-unified-checkpoints/minyoung/vwam/rj_runs/cosmos3_action_expert/action_expert/$RUN/checkpoints
DST=/data/rlwrld-unified-checkpoints/minyoung/vwam/rj_runs_mlxp/cosmos3_action_expert/action_expert/$RUN/checkpoints
MK=/rlwrld-unified-checkpoints/minyoung/vwam/logs/mlxp_push_$RUN; mkdir -p $MK
exec 9> $MK/.lock; flock -n 9 || { echo "another push is running"; exit 1; }
MB=1048576; CH=1024
mlxp_running() { [ "$(timeout 40 kubectl get pods -n $NS -l job-name=$JOB -o jsonpath='{.items[*].status.phase}' 2>/dev/null | grep -c Running)" -gt 0 ]; }
rsize() { $K exec -n $NS $POD -- stat -c %s "$1" 2>/dev/null || echo -1; }
echo "push $RUN -> MLXP $JOB $(date -Is)"
while true; do
  if mlxp_running; then echo "MLXP running $(date -Is)"; sleep 600; continue; fi
  IT=$(tr -cd '0-9' < $SRC/latest_checkpoint.txt 2>/dev/null | sed 's/^0*//')
  if [ -z "$IT" ] || [ -f $MK/.pushed_$IT ]; then sleep 600; continue; fi
  RL=$($K exec -n $NS $POD -- cat $DST/latest_checkpoint.txt 2>/dev/null | tr -cd '0-9' | sed 's/^0*//')
  if [ -n "$RL" ] && [ "$RL" -ge "$IT" ]; then echo "MLXP already at $RL >= $IT"; touch $MK/.pushed_$IT; continue; fi
  ITD=iter_$(printf %09d $IT); t0=$(date +%s)
  (cd $SRC && find $ITD -type f -printf "%p %s\n") > $MK/files_$IT.txt
  n=$(wc -l < $MK/files_$IT.txt)
  echo "iter $IT: $n files $(awk '{s+=$2} END {printf "%.1f GB", s/1e9}' $MK/files_$IT.txt) $(date -Is)"
  bad=0
  while read -r f S <&3; do
    mlxp_running && { echo "MLXP started during the copy -> latest not touched $(date -Is)"; bad=2; break; }
    [ "$(rsize $DST/$f)" = "$S" ] && continue
    $K exec -n $NS $POD -- sh -c "mkdir -p '$(dirname $DST/$f)' && : > '$DST/$f'"
    off=0; fails=0
    while [ $off -lt $S ]; do
      blk=$((off / MB)); want=$(( S - off < CH * MB ? S - off : CH * MB ))
      # the remote dd must print something: a bare `kubectl exec -i -- dd` is cut off at stdin EOF (12-02 test: 2.0 of 3 MB)
      r=$(dd if="$SRC/$f" bs=$MB skip=$blk count=$CH status=none | \
        $K exec -i -n $NS $POD -- sh -c "dd of='$DST/$f' bs=$MB seek=$blk conv=notrunc iflag=fullblock status=none && echo DD_OK")
      got=$(( $(rsize $DST/$f) - off )); [ "$r" = DD_OK ] || got=0
      if [ $got -ge $want ]; then off=$((off + want)); fails=0
      else fails=$((fails + 1)); echo "  retry $f off=$off got=$got want=$want"; [ $fails -ge 5 ] && { bad=1; break; }
        $K exec -n $NS $POD -- truncate -s $off "$DST/$f"; fi
    done
    [ $bad = 1 ] && break
    $K exec -n $NS $POD -- truncate -s $S "$DST/$f"
  done 3< $MK/files_$IT.txt
  ok=$(while read -r f S; do [ "$(rsize $DST/$f)" = "$S" ] && echo y; done < $MK/files_$IT.txt | wc -l)
  echo "iter $IT: files $ok/$n in $(( $(date +%s) - t0 ))s bad=$bad $(date -Is)"
  if [ "$ok" = "$n" ] && [ $bad = 0 ]; then
    mlxp_running && { echo "MLXP started -> latest not touched"; sleep 600; continue; }
    $K exec -n $NS $POD -- sh -c "echo $ITD > $DST/latest_checkpoint.txt" && touch $MK/.pushed_$IT && \
      echo "PUSH_OK $RUN $IT -> MLXP resumes from $IT $(date -Is)"
  else
    sleep 300
  fi
done
