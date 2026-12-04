#!/bin/bash
# rj 11-30 22:20 (user "3000개씩 / 3종류, 왼팔 화면 밖 없앰 / 된 만큼으로 바로 / node107 srun 에서 지금"): rgb-only (norender)
# rel2611 runs on MLXP on lists/type3k1130 (select_type3k.py, 24,533 eps). Same steps as mixnow_rgb_bs.sbatch minus select.
set -uo pipefail
NAME=${1:-type3k1130}
H=/sjw_alinlab/home/minyoung; R=$H/openarm_sim_data
V=/rlwrld-unified-checkpoints/minyoung/vwam; I=$V/openarm_index
W=$(( $(nproc) > 16 ? 16 : $(nproc) ))
echo "type3k rgb $NAME $(hostname) $(date -Is) cpus=$(nproc) W=$W"
test -s $R/lists/$NAME.tsv || { echo "no list"; exit 1; }
bash $V/vwam_rj/rj/index_mix_bs.sbatch $NAME - 0 $R/lists/$NAME.tsv || exit 1
for x in oa_$NAME oa_${NAME}_v3; do
  $V/vwam_rj2/.venv/bin/python $V/vwam_rj2/rj/rel2611/prep_openarm_hand.py $I/$x.json $W || exit 1
done
cd $V/vwam_rj2
VWAM_TREE=vwam_rj2 bash $V/vwam_rj2/rj/mlxp_vwam_sync_bs.sbatch "oa_$NAME:norender oa_${NAME}_v3:norender" $I/oa_${NAME}_sets.txt || exit 1
echo "TYPE3K_RGB_DONE $(date -Is)"
