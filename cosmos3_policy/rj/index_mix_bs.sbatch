#!/bin/bash
# rj 11-23 (user "⑤ 2,000편쯤 되면 또 학습 / ④·⑤ 위주로 총 15,000개, 지금과 같은 6판 MLXP"): indexes of the next six runs
# from an explicit set list (rj/select_mix_sets.py): oa_<name>.json (sim) and oa_<name>_v3.json (sim + teleop v3), set
# list oa_<name>_sets.txt. Render REQUIRED this time (the sets were picked only once their robot render existed). Never
# writes oa_sim*.json (the running runs' indexes). CPU job.
#   ./rj/index_mix_bs.sbatch <name> <set list file>
set -uo pipefail
NAME=${1:?name}; LIST=${2:?set list}
REQ=${3:-1}   # 11-24 user "rgb 먼저 학습": 0 = robot render may still be missing (render runs check it before they start)
mkdir -p -- "${CODE_OUTPUT_DIR:-/tmp}"
V=/rlwrld-unified-checkpoints/minyoung/vwam; H=/sjw_alinlab/home/minyoung
cd $V/vwam_rj
PY=$PWD/.venv/bin/python
I=$V/openarm_index
[ "$NAME" != sim ] || { echo "refusing to overwrite oa_sim*"; exit 2; }
echo "index $NAME from $LIST ($(wc -l < $LIST) sets) $(hostname) $(date -Is) cpus=$(nproc)"
specs=()
while read -r d; do
  [ -f $d/lerobot/meta/info.json ] || { echo "not converted: $d"; exit 1; }
  rel=${d#$H/openarm_sim_data/}
  name=$(echo $rel | sed 's#s2l_1122/#c_#; s#s2l_div/shard_#d#; s#s2l_initq/shard_#q#; s#s2l_crand/shard_#r#; s#/#_#g')
  specs+=("$name=$d/lerobot:$d/render_an")
done < $LIST
v3=(); for s in bottle cup doll snack; do
  v3+=("v3_$s=$H/openarm_real_data/openarm_wam_v1/robot/openarm_teleop_v3/$s:$H/openarm_real_data/openarm_wam_v1/render_an/openarm_teleop_v3/$s")
done
export OA_REQUIRE_RENDER=$REQ OA_WORKERS=$(( $(nproc) > 32 ? 32 : $(nproc) ))
$PY rj/prep_openarm_index.py $I/oa_$NAME.json.new "${specs[@]}" || exit 1
$PY rj/prep_openarm_index.py $I/oa_${NAME}_v3.json.new "${specs[@]}" "${v3[@]}" || exit 1
cp $LIST $I/oa_${NAME}_sets.txt
mv $I/oa_$NAME.json.new $I/oa_$NAME.json; mv $I/oa_${NAME}_v3.json.new $I/oa_${NAME}_v3.json
$PY -c "
import json
for n in ('oa_$NAME', 'oa_${NAME}_v3'):
    x = json.load(open('$I/' + n + '.json')); e = x['episodes']
    print(n, len(e), 'episodes', sum(1 for v in e if v['split'] == 'train'), 'train')"
echo "INDEX_MIX_DONE $NAME $(date -Is)"
