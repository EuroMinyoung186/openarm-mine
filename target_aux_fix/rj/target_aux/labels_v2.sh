#!/bin/bash
# rj 12-03 (user "mask 랑 8꼭짓점 중심점 1개 다 돌려보자", data "둘 다"): target labels with corners + centre + mask outline
# (project_targets.py 12-03) for the type3k1201b sets (79) and the rendered augmentation sets of oa_augonly1203 (23)
# -> openarm_sim_data/target_aux_v2/<lerobot key>/targets.npz. Inside one of my running jobs (CPU work).
set -uo pipefail
H=/sjw_alinlab/home/minyoung; V3=/rlwrld-unified-checkpoints/minyoung/vwam/vwam_rj3
RG=/sjw_alinlab3/home/suhyeok/miniconda3/envs/robocasa_gr1/bin/python
OUTR=$H/openarm_sim_data/target_aux_v2; mkdir -p $OUTR
L=$OUTR/sets.txt
tail -n +2 $H/openarm_sim_data/lists/type3k1201b.tsv | cut -f5 | sort -u | xargs -n1 dirname > $L
cat /rlwrld-unified-checkpoints/minyoung/vwam/openarm_index/oa_augonly1203_sets.txt >> $L
echo "labels_v2 $(hostname) $(date -Is) sets $(wc -l < $L) cpus $(nproc)"
cd $V3
WORKERS=${WORKERS:-8} $RG rj/target_aux/project_targets.py run $L $OUTR 2>&1 | grep -v "^\[targets\] ok" | tail -20
n=$(ls $OUTR/*/targets.npz 2>/dev/null | wc -l); m=$(wc -l < $L)
echo "TARGETS_SETS $n / $m $(date -Is)"
[ $n -ge $m ] && echo LABELS_V2_DONE
