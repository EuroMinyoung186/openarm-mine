#!/bin/bash
# rj 12-06 copy for select_v5sq.py (user "칸마다 20편" -> "이렇게 세팅을 하자"): 20 per 5 cm square per (object, bin spot)
# rj 12-05 (user "v5로만 ... 10000편 ... 물체마다 3333, bin 오른쪽 / 위 반반 1666, 최대한 다양한 위치"): index of 10k v5
# augmentation episodes picked by rj/select_v5sq.py (rendered sets only, grey robot render render_an_grey) [+ the real
# teleop v3 sets in the _v3 index], then the rel2611 hand arrays and the render check. Same steps as idx1203augonly.sh.
# Run inside one of my jobs (srun --overlap).
#   bash rj/idx_v5bal.sh [name=v5bal10k] [quota=1666]
set -uo pipefail
NAME=${1:-v5sq20}; QUOTA=${2:-20}
H=/sjw_alinlab/home/minyoung
V=/rlwrld-unified-checkpoints/minyoung/vwam; I=$V/openarm_index
W=$(( $(nproc) > 32 ? 32 : $(nproc) ))
echo "idx $NAME quota $QUOTA $(hostname) $(date -Is) cpus=$(nproc)"
python3 $V/vwam_rj2/rj/select_v5sq.py $I/oa_${NAME}_list.tsv $QUOTA $I/oa_${NAME}_sets.txt || exit 1
specs=()
while read -r d; do
  [ -n "$d" ] || continue
  rel=${d#$H/openarm_sim_data/}
  specs+=("$(echo $rel | sed 's#/#_#g')=$d/lerobot:$d/render_an_grey")
done < $I/oa_${NAME}_sets.txt
echo "sets: ${#specs[@]}"
v3=(); for s in bottle cup doll snack; do
  v3+=("v3_$s=$H/openarm_real_data/openarm_wam_v1/robot/openarm_teleop_v3/$s:$H/openarm_real_data/openarm_wam_v1/render_an_grey/openarm_teleop_v3/$s")
done
cd $V/vwam_rj
PY=$PWD/.venv/bin/python
export OA_REQUIRE_RENDER=1 OA_WORKERS=$W OA_EPISODE_LIST=$I/oa_${NAME}_list.tsv
$PY rj/prep_openarm_index.py $I/oa_$NAME.json.new "${specs[@]}" || exit 1
$PY rj/prep_openarm_index.py $I/oa_${NAME}_v3.json.new "${specs[@]}" "${v3[@]}" || exit 1
mv $I/oa_$NAME.json.new $I/oa_$NAME.json; mv $I/oa_${NAME}_v3.json.new $I/oa_${NAME}_v3.json
for x in oa_$NAME oa_${NAME}_v3; do
  $V/vwam_rj2/.venv/bin/python $V/vwam_rj2/rj/rel2611/prep_openarm_hand.py $I/$x.json $W || exit 1
done
cd $V/vwam_rj2
$V/vwam_rj2/.venv/bin/python rj/check_openarm_render.py $I/oa_${NAME}_v3.json || { echo "RENDER_MISSING"; exit 1; }
echo "IDX_V5SQ_READY $NAME $(date -Is)"
