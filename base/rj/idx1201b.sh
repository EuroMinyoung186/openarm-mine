#!/bin/bash
# rj 12-01 19:05 (user "rgb only는 돌릴수 있고 cpu가 왜필요해?"): the index for type3k1201b was waiting on a cpu-partition node
# (382441). Run the same steps inside my own running box task (srun --overlap), then release the training jobs
# from their afterok:382441, then the MLXP sync of the four render runs, then drop 382441.
set -uo pipefail
NAME=type3k1201b
H=/sjw_alinlab/home/minyoung; R=$H/openarm_sim_data
V=/rlwrld-unified-checkpoints/minyoung/vwam; I=$V/openarm_index
W=$(( $(nproc) > 16 ? 16 : $(nproc) ))
echo "idx $NAME $(hostname) $(date -Is) cpus=$(nproc) W=$W"
bash $V/vwam_rj/rj/index_mix_bs.sbatch $NAME - 0 $R/lists/$NAME.tsv || exit 1
for x in oa_$NAME oa_${NAME}_v3; do
  $V/vwam_rj2/.venv/bin/python $V/vwam_rj2/rj/rel2611/prep_openarm_hand.py $I/$x.json $W || exit 1
done
echo "INDEX_READY $(date -Is)"
scontrol update jobid=382569,382443,382445,382447,382449,382451 dependency="" && echo "released training jobs"
scontrol update jobid=382565 dependency=afterok:382563 && echo "smoke now waits only for targets"
cd $V/vwam_rj2
$V/vwam_rj2/.venv/bin/python rj/check_openarm_render.py $I/oa_$NAME.json || { echo "RENDER_MISSING"; exit 1; }
VWAM_TREE=vwam_rj2 bash $V/vwam_rj2/rj/mlxp_vwam_sync_bs.sbatch \
  "oa_$NAME:oursie oa_${NAME}_v3:oursie oa_$NAME:rgbcurie oa_${NAME}_v3:rgbcurie" $I/oa_${NAME}_sets.txt || exit 1
echo "MLXP_SYNC_DONE $(date -Is)"
scancel 382441 && echo "cancelled 382441"
echo "IDX1201B_DONE $(date -Is)"
