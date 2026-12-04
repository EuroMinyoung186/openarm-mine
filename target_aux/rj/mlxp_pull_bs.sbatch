#!/bin/bash
# rj 11-24 (user "60k 결과 나오면 실험 돌리고 사이트 만들어 줘"): bring one MLXP RLDX-2 OpenArm checkpoint to Slurm for the
# evals (MLXP = train only, evals on Slurm). Same layout on both sides:
#   MLXP  /data/rlwrld-unified-checkpoints/minyoung/vwam/rj_runs_mlxp/cosmos3_action_expert/action_expert/<run>/
#   Slurm /rlwrld-unified-checkpoints/minyoung/vwam/rj_runs_mlxp/cosmos3_action_expert/action_expert/<run>/
# config.yaml + checkpoints/iter_<N>/model only (~90 GB; optim not needed). 1 GiB dd pieces through the data pod, size
# checked, retried (a single kubectl-exec tar stream broke after ~7 GB, ~/mlxp_pull/pull2.sh). Marker .pulled_<N>.
#   ./rj/mlxp_pull_bs.sbatch <run> <iter>
set -uo pipefail
export PATH="/sjw_alinlab/home/minyoung/.local/bin:$PATH"
mkdir -p -- "${CODE_OUTPUT_DIR:-/tmp}"
RUN=${1:?run}; IT=${2:?iter}; ITD=checkpoints/iter_$(printf %09d $IT)
NS=p-rlwrld; POD=minyoung-flux3a-data
SRC=/data/rlwrld-unified-checkpoints/minyoung/vwam/rj_runs_mlxp/cosmos3_action_expert/action_expert/$RUN
D=/rlwrld-unified-checkpoints/minyoung/vwam/rj_runs_mlxp/cosmos3_action_expert/action_expert/$RUN
mkdir -p $D
MB=1048576; CH=1024; t0=$(date +%s)
kubectl exec -n $NS $POD -- sh -c "cd $SRC && find config.yaml $ITD/model -type f | while read f; do echo \"\$f \$(stat -c %s \$f)\"; done" > $D/.files_$IT.txt
n=$(wc -l < $D/.files_$IT.txt); echo "pull $RUN iter $IT: $n files $(awk '{s+=$2} END {printf "%.1f GB", s/1e9}' $D/.files_$IT.txt) $(date -Is)"
[ $n -gt 1 ] || { echo "nothing to pull"; exit 1; }
bad=0
while read -r f S; do
  mkdir -p "$(dirname $D/$f)"
  [ -f "$D/$f" ] && [ "$(stat -c %s $D/$f)" = "$S" ] && [ ! -f "$D/$f.part" ] && continue
  : > "$D/$f"; touch "$D/$f.part"
  off=0; fails=0
  while [ $off -lt $S ]; do
    blk=$((off / MB)); want=$(( S - off < CH * MB ? S - off : CH * MB ))
    kubectl exec -n $NS $POD -- dd if="$SRC/$f" bs=$MB skip=$blk count=$CH status=none | dd of="$D/$f" bs=$MB seek=$blk conv=notrunc status=none iflag=fullblock
    got=$(( $(stat -c %s "$D/$f") - off ))
    if [ $got -ge $want ]; then off=$((off + want)); fails=0
    else fails=$((fails + 1)); echo "  retry $f off=$off got=$got want=$want"; [ $fails -ge 5 ] && { bad=1; break; }; truncate -s $off "$D/$f"; fi
  done
  truncate -s $S "$D/$f"; rm -f "$D/$f.part"
done < $D/.files_$IT.txt
ok=$(while read -r f S; do [ "$(stat -c %s $D/$f 2>/dev/null)" = "$S" ] && echo y; done < $D/.files_$IT.txt | wc -l)
echo "$(date -Is) $RUN files $ok/$n $(( $(date +%s) - t0 ))s $(du -sh $D/$ITD | cut -f1) bad=$bad"
[ "$ok" = "$n" ] && [ $bad = 0 ] || exit 1
touch $D/.pulled_$IT; echo "PULL_OK $RUN $IT"
