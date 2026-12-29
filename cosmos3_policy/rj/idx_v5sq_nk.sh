#!/bin/bash
# rj 12-11 (user after the professor meeting: sim only, v5, no rgb current; "각도를 다양하게" + "background도 다양하게"):
# sim-only index = the oa_v5sq20 sets (same episode list) + their neck-angle / random-look mirrors <set>/../<NK>/<obj>
# (nk_render_bs.sbatch, every mirror episode kept: mirrors are made from the selected episodes only), then the rel2611
# hand arrays and the render check. Same steps as idx_v5sq.sh without the v3 index. Run inside one of my jobs.
# 12-12 user "원본은 빼도 될듯" (the original head angle would dominate): arg 3 ORIG=0 -> mirrors only.
#   bash rj/idx_v5sq_nk.sh [mirror dir name=nkl3] [out name=v5sq20nk] [orig=1]
set -uo pipefail
NK=${1:-nkl3}; NAME=${2:-v5sq20nk}; ORIG=${3:-1}
H=/sjw_alinlab/home/minyoung
V=/rlwrld-unified-checkpoints/minyoung/vwam; I=$V/openarm_index
W=$(( $(nproc) > 32 ? 32 : $(nproc) ))
echo "idx $NAME mirrors $NK orig=$ORIG $(hostname) $(date -Is) cpus=$(nproc)"
specs=(); miss=0
while read -r d; do
  [ -n "$d" ] || continue
  d=${d%/}
  rel=${d#$H/openarm_sim_data/}
  [ "$ORIG" = 1 ] && specs+=("$(echo $rel | sed 's#/#_#g')=$d/lerobot:$d/render_an_grey")
  m=$(dirname $d)/$NK/$(basename $d)
  if [ -f $m/.nk_done ] && [ -d $m/lerobot ]; then
    specs+=("$(echo ${m#$H/openarm_sim_data/} | sed 's#/#_#g')=$m/lerobot:$m/render_an_grey")
  else
    miss=$((miss + 1)); echo "no mirror: $m"
  fi
done < $I/oa_v5sq20_sets.txt
echo "specs: ${#specs[@]} (mirror sets missing: $miss)"
cd $V/vwam_rj
PY=$PWD/.venv/bin/python
export OA_REQUIRE_RENDER=1 OA_WORKERS=$W OA_EPISODE_LIST=$I/oa_v5sq20_list.tsv   # lists the original sets only -> mirrors kept whole
$PY rj/prep_openarm_index.py $I/oa_$NAME.json.new "${specs[@]}" || exit 1
mv $I/oa_$NAME.json.new $I/oa_$NAME.json
$V/vwam_rj2/.venv/bin/python $V/vwam_rj2/rj/rel2611/prep_openarm_hand.py $I/oa_$NAME.json $W || exit 1
cd $V/vwam_rj2
$V/vwam_rj2/.venv/bin/python rj/check_openarm_render.py $I/oa_$NAME.json || { echo "RENDER_MISSING"; exit 1; }
$V/vwam_rj2/.venv/bin/python rj/scan_videos.py $I/oa_$NAME.json $I/oa_${NAME}_badvideos.txt $W 2>&1 | tail -3
python3 - $I/oa_$NAME.json <<'EOF'
import json, sys
d = json.load(open(sys.argv[1]))
st = d["stats"]["state"]
print("episodes", len(d["episodes"]), "roots", len(d["roots"]))
print("neck pitch q01/q99", round(st["q01"][0], 3), round(st["q99"][0], 3), "yaw", round(st["q01"][1], 3), round(st["q99"][1], 3))
EOF
echo "IDX_V5SQ_NK_READY $NAME $(date -Is)"
