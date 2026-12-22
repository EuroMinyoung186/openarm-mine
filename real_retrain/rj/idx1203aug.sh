#!/bin/bash
# rj 12-03 (user "렌더하고 real 이랑 섞어서 학습 올려"): index of the next RLDX-2 OpenArm runs = the type3k1201b sim episodes
# (same 26,094-episode list) + every rendered centre-bin augmentation chunk set (s2l_aug_dpp/c_*/r*/*/<obj> with
# .render_done, whole sets) [+ the real teleop v3 sets in the _v3 index]. Robot render = the grey-background renders
# (render_an_grey) everywhere, as oa_type3k1201bg. Then the rel2611 hand arrays. Run inside one of my GPU jobs
# (srun --overlap), not as a cpu-partition job.
#   bash rj/idx1203aug.sh [name=type3k1203aug]
set -uo pipefail
NAME=${1:-type3k1203aug}
H=/sjw_alinlab/home/minyoung; R=$H/openarm_sim_data
V=/rlwrld-unified-checkpoints/minyoung/vwam; I=$V/openarm_index
EPL=$R/lists/type3k1201b.tsv
W=$(( $(nproc) > 32 ? 32 : $(nproc) ))
echo "idx $NAME $(hostname) $(date -Is) cpus=$(nproc)"
LIST=$I/oa_${NAME}_sets.txt.new
tail -n +2 $EPL | cut -f5 | sort -u | xargs -n1 dirname > $LIST
n0=$(wc -l < $LIST)
for d in $R/s2l_aug_dpp/c_*/r*/*/*; do
  [ -f $d/.render_done ] && [ -f $d/lerobot/meta/info.json ] && echo $d >> $LIST
done
echo "sets: $n0 type3k1201b + $(( $(wc -l < $LIST) - n0 )) rendered augmentation chunks"
specs=()
while read -r d; do
  [ -f $d/lerobot/meta/info.json ] || { echo "not converted: $d"; exit 1; }
  rel=${d#$R/}
  name=$(echo $rel | sed 's#/#_#g')
  specs+=("$name=$d/lerobot:$d/render_an_grey")
done < $LIST
v3=(); for s in bottle cup doll snack; do
  v3+=("v3_$s=$H/openarm_real_data/openarm_wam_v1/robot/openarm_teleop_v3/$s:$H/openarm_real_data/openarm_wam_v1/render_an_grey/openarm_teleop_v3/$s")
done
cd $V/vwam_rj
PY=$PWD/.venv/bin/python
export OA_EPISODE_LIST=$EPL OA_REQUIRE_RENDER=1 OA_WORKERS=$W   # listed sets: only their listed episodes; augmentation sets: whole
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
