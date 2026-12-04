#!/bin/bash
#SBATCH --nodes=1
# rj 12-01 (user "바른 순서로 다시 고르고 학습 교체"): type3k1130 was selected with the wrong objs_pose row order for
# box/ball (select_mix20k.py OBJ_ORDER) -> re-selected as lists/type3k1201 (select_type3k.py, target from obj_pos).
# Same steps as rj/type3k_rgb.sh, plus the four render runs in the same MLXP sync when every set of the mix has its
# robot render (rj/check_openarm_render.py):
#   index (oa_type3k1201, _v3, _sets.txt) -> critical-phase hands x2 -> MLXP Jobs
#   oa_type3k1201[_v3]:norender, :oursie, :rgbcurie  (2 GPU H200, GBS 32, task balance uniform, from the template).
# CPU job.   ./rj/type3k1201b_render_chain_bs.sbatch [name=type3k1201b]
# rj 12-01 17:00 copy: type3k1201b = type3k1201 minus 14 truncated-rgb episodes; MLXP gets only the four render runs
# (user 15:55 "mlxp 쪽 rgb only는 내려" -- rgb only trains on Slurm).
set -uo pipefail
mkdir -p -- "${CODE_OUTPUT_DIR:-/tmp}"
NAME=${1:-type3k1201b}
H=/sjw_alinlab/home/minyoung; R=$H/openarm_sim_data
V=/rlwrld-unified-checkpoints/minyoung/vwam; I=$V/openarm_index
W=$(( $(nproc) > 16 ? 16 : $(nproc) ))
echo "type3k chain $NAME $(hostname) $(date -Is) cpus=$(nproc) W=$W"
for k in $(seq 1 90); do grep -q SELECT_DONE $R/lists/${NAME}_select.log 2>/dev/null && break; sleep 20; done
grep -q SELECT_DONE $R/lists/${NAME}_select.log || { echo "selection not done"; exit 1; }
test -s $R/lists/$NAME.tsv || { echo "no list"; exit 1; }
bash $V/vwam_rj/rj/index_mix_bs.sbatch $NAME - 0 $R/lists/$NAME.tsv || exit 1
for x in oa_$NAME oa_${NAME}_v3; do
  $V/vwam_rj2/.venv/bin/python $V/vwam_rj2/rj/rel2611/prep_openarm_hand.py $I/$x.json $W || exit 1
done
cd $V/vwam_rj2
RUNS=""
if $V/vwam_rj2/.venv/bin/python rj/check_openarm_render.py $I/oa_$NAME.json; then
  RUNS="oa_$NAME:oursie oa_${NAME}_v3:oursie oa_$NAME:rgbcurie oa_${NAME}_v3:rgbcurie"
else
  echo "RENDER_MISSING: no MLXP runs"; exit 1
fi
echo "runs: $RUNS"
VWAM_TREE=vwam_rj2 bash $V/vwam_rj2/rj/mlxp_vwam_sync_bs.sbatch "$RUNS" $I/oa_${NAME}_sets.txt || exit 1
echo "TYPE3K_CHAIN_DONE $(date -Is)"
