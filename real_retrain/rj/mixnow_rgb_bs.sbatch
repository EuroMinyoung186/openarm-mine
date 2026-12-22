#!/bin/bash
# rj 11-30 14:40 (user "mlxp 에 올려" -> "rgb only 2판 지금 시작"): the rgb-only (norender) rel2611 runs on MLXP now, on
# the part of the 20k mix that is rgb-converted already -- same rules as select_mix20k.py (half left hand, varied bin
# position first, 1 cm cap 100, objects equal), so ~4.2k per object instead of 6.7k. The full-20k chains stay queued.
#   ./rj/mixnow_rgb_bs.sbatch [name=mixnow1130]
set -uo pipefail
mkdir -p -- "${CODE_OUTPUT_DIR:-/tmp}"
NAME=${1:-mixnow1130}
H=/sjw_alinlab/home/minyoung; R=$H/openarm_sim_data; S=$H/sim2real-dpp
V=/rlwrld-unified-checkpoints/minyoung/vwam; I=$V/openarm_index
W=$(( $(nproc) > 32 ? 32 : $(nproc) ))
echo "mixnow $NAME $(hostname) $(date -Is) cpus=$(nproc)"
cd $S/mine_patches
SELECT_REQUIRE_RENDER=0 $H/miniforge3/envs/env_isaaclab/bin/python select_mix20k.py $NAME 20000 100 $W || exit 1
bash $V/vwam_rj/rj/index_mix_bs.sbatch $NAME - 0 $R/lists/$NAME.tsv || exit 1
for x in oa_$NAME oa_${NAME}_v3; do
  $V/vwam_rj2/.venv/bin/python $V/vwam_rj2/rj/rel2611/prep_openarm_hand.py $I/$x.json $W || exit 1
done
cd $V/vwam_rj2
VWAM_TREE=vwam_rj2 bash $V/vwam_rj2/rj/mlxp_vwam_sync_bs.sbatch "oa_$NAME:norender oa_${NAME}_v3:norender" $I/oa_${NAME}_sets.txt || exit 1
echo "MIXNOW_DONE $(date -Is)"
