#!/bin/bash
# rj 12-05 (user "증강 먼저 학습해"): copy of idx1203augonly.sh; the glob also picks the v5 sets (c_*_v5/raug/aug_k/<obj>), so v4 + v5 together, CAP 15 per 1 cm cell.
# rj 12-03 13:55 (user "기존것들은 넣지말고 이번에 증강으로 새롭게 한 애들로 해줘"): index of ONLY the rendered centre-bin
# augmentation chunk sets (s2l_aug_dpp/c_*/r*/*/<obj> with .render_done, whole sets) -- no type3k1201b sim episodes --
# [+ the real teleop v3 sets in the _v3 index]. Robot render = grey-background renders (render_an_grey). Then the
# rel2611 hand arrays. Copy of idx1203aug.sh without the type3k1201b list. Run inside one of my GPU jobs (srun --overlap).
#   bash rj/idx1203augonly.sh [name=augonly1203]
set -uo pipefail
NAME=${1:-aug1205}
H=/sjw_alinlab/home/minyoung; R=$H/openarm_sim_data
V=/rlwrld-unified-checkpoints/minyoung/vwam; I=$V/openarm_index
W=$(( $(nproc) > 32 ? 32 : $(nproc) ))
echo "idx $NAME $(hostname) $(date -Is) cpus=$(nproc)"
LIST=$I/oa_${NAME}_sets.txt.new
: > $LIST
for d in $R/s2l_aug_dpp/c_*/r*/*/*; do
  [ -f $d/.render_done ] && [ -f $d/lerobot/meta/info.json ] && echo $d >> $LIST
done
echo "sets: $(wc -l < $LIST) rendered augmentation chunks"
specs=()
while read -r d; do
  rel=${d#$R/}
  name=$(echo $rel | sed 's#/#_#g')
  specs+=("$name=$d/lerobot:$d/render_an_grey")
done < $LIST
v3=(); for s in bottle cup doll snack; do
  v3+=("v3_$s=$H/openarm_real_data/openarm_wam_v1/robot/openarm_teleop_v3/$s:$H/openarm_real_data/openarm_wam_v1/render_an_grey/openarm_teleop_v3/$s")
done
cd $V/vwam_rj
PY=$PWD/.venv/bin/python
unset OA_EPISODE_LIST
export OA_REQUIRE_RENDER=1 OA_WORKERS=$W   # augmentation sets: whole
# rj 12-03 (user "15개 이상인 애들은 15개로 cut해"): at most CAP episodes per 1 cm cell of the start position (CAP=0: all)
CAP=${CAP:-15}
if [ "$CAP" -gt 0 ]; then
  python3 $V/vwam_rj2/rj/cap_cells.py $LIST $CAP $I/oa_${NAME}_cap.tsv || exit 1
  export OA_EPISODE_LIST=$I/oa_${NAME}_cap.tsv
fi
$PY rj/prep_openarm_index.py $I/oa_$NAME.json.new "${specs[@]}" || exit 1
$PY rj/prep_openarm_index.py $I/oa_${NAME}_v3.json.new "${specs[@]}" "${v3[@]}" || exit 1
mv $LIST $I/oa_${NAME}_sets.txt
mv $I/oa_$NAME.json.new $I/oa_$NAME.json; mv $I/oa_${NAME}_v3.json.new $I/oa_${NAME}_v3.json
$PY -c "
import json
for n in ('oa_$NAME', 'oa_${NAME}_v3'):
    x = json.load(open('$I/' + n + '.json')); e = x['episodes']
    aug = sum(1 for v in e if 's2l_aug_dpp' in str(x['roots'][int(v['root'])]))
    print(n, len(e), 'episodes', sum(1 for v in e if v['split'] == 'train'), 'train,', aug, 'from the augmentation')"
for x in oa_$NAME oa_${NAME}_v3; do
  $V/vwam_rj2/.venv/bin/python $V/vwam_rj2/rj/rel2611/prep_openarm_hand.py $I/$x.json $W || exit 1
done
cd $V/vwam_rj2
$V/vwam_rj2/.venv/bin/python rj/check_openarm_render.py $I/oa_${NAME}_v3.json || { echo "RENDER_MISSING"; exit 1; }
echo "IDX_AUG_READY $NAME $(date -Is)"
