#!/bin/bash
# 2026-11-23 user "1시까지 나온 애들로 학습 돌려볼까": the OpenArm indexes of the six RLDX-2 runs from every sim set converted
# by now (<obj>/lerobot/meta/info.json) -- oa_sim.json (sim) and oa_sim_v3.json (sim + teleop v3 bottle/cup/doll/snack).
# Built with OA_REQUIRE_RENDER=0 (the sim robot render is still being drawn): all six runs use the same episodes and the
# same q01/q99; the render runs check the render files first (rj/check_openarm_render.py). Crop v2b per sim episode.
# CPU job (cpu partition). The set list used is saved next to the indexes (oa_sim_sets.txt).
set -uo pipefail
mkdir -p -- "${CODE_OUTPUT_DIR:-/tmp}"
V=/rlwrld-unified-checkpoints/minyoung/vwam; H=/sjw_alinlab/home/minyoung
cd $V/vwam_rj
PY=$PWD/.venv/bin/python
I=$V/openarm_index; mkdir -p $I
echo "index start $(hostname) $(date -Is) cpus=$(nproc)"
specs=(); : > $I/oa_sim_sets.txt.new
for d in $H/openarm_sim_data/s2l_1122/* $H/openarm_sim_data/s2l_div/shard_*/*; do
  [ -f $d/lerobot/meta/info.json ] || continue
  rel=${d#$H/openarm_sim_data/}; name=$(echo $rel | sed 's#s2l_1122/#c_#; s#s2l_div/shard_#d#; s#/#_#g')
  specs+=("$name=$d/lerobot:$d/render_an"); echo $d >> $I/oa_sim_sets.txt.new
done
echo "sim sets: ${#specs[@]}"
v3=(); for s in bottle cup doll snack; do
  v3+=("v3_$s=$H/openarm_real_data/openarm_wam_v1/robot/openarm_teleop_v3/$s:$H/openarm_real_data/openarm_wam_v1/render_an/openarm_teleop_v3/$s")
done
export OA_REQUIRE_RENDER=0 OA_WORKERS=$(( $(nproc) > 32 ? 32 : $(nproc) ))
$PY rj/prep_openarm_index.py $I/oa_sim.json.new "${specs[@]}" || exit 1
$PY rj/prep_openarm_index.py $I/oa_sim_v3.json.new "${specs[@]}" "${v3[@]}" || exit 1
mv $I/oa_sim.json.new $I/oa_sim.json; mv $I/oa_sim_v3.json.new $I/oa_sim_v3.json; mv $I/oa_sim_sets.txt.new $I/oa_sim_sets.txt
echo "INDEX_DONE $(date -Is)"
