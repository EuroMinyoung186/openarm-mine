#!/bin/bash
# rj 11-29 (user "이걸로 이제 학습 돌려" -> "일단 rgb only만 올리고"): once the rgb renders are done, the 20k mix
# (sim2real-dpp mine_patches/select_mix20k.py) -> indexes oa_<name>.json / oa_<name>_v3.json (vwam_rj index_mix_bs.sbatch,
# render not required) -> hand traces (rel2611) -> MLXP copy + the two rgb-only (norender) rel2611 runs.
# Stops before any training when a set of the trial selection lists/dry_mix20k.tsv is still not converted (the mix
# would change). CPU job, submitted afterany the rgb render jobs.
#   ./rj/mix20k_rgb_chain_bs.sbatch [name=mix20k]
set -uo pipefail
mkdir -p -- "${CODE_OUTPUT_DIR:-/tmp}"
NAME=${1:-mix20k}
H=/sjw_alinlab/home/minyoung; R=$H/openarm_sim_data; S=$H/sim2real-dpp
V=/rlwrld-unified-checkpoints/minyoung/vwam; I=$V/openarm_index
W=$(( $(nproc) > 32 ? 32 : $(nproc) ))
echo "chain $NAME $(hostname) $(date -Is) cpus=$(nproc)"
miss=0
for d in $(tail -n +2 $R/lists/dry_mix20k.tsv | cut -f5 | sort -u); do
  [ -f $d/meta/info.json ] || { echo "not converted: $d"; miss=$((miss+1)); }
done
[ $miss = 0 ] || { echo "CHAIN_STOP $miss sets not converted, no training started"; exit 1; }
cd $S/mine_patches
SELECT_REQUIRE_RENDER=0 $H/miniforge3/envs/env_isaaclab/bin/python select_mix20k.py $NAME 20000 100 $W || exit 1
bash $V/vwam_rj/rj/index_mix_bs.sbatch $NAME - 0 $R/lists/$NAME.tsv || exit 1
for x in oa_$NAME oa_${NAME}_v3; do
  $V/vwam_rj2/.venv/bin/python $V/vwam_rj2/rj/rel2611/prep_openarm_hand.py $I/$x.json $W || exit 1
done
VWAM_TREE=vwam_rj2 bash $V/vwam_rj2/rj/mlxp_vwam_sync_bs.sbatch "oa_$NAME:norender oa_${NAME}_v3:norender" $I/oa_${NAME}_sets.txt || exit 1
echo "CHAIN_DONE $(date -Is)"
