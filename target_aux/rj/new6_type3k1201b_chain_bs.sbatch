#!/bin/bash
# rj 12-01 copy for type3k1201 (re-selected with the objs_pose row fix; was type3k1130) (user "3종류 x 3000"). (user: reasoner on rgb current, sim / sim+v3; target aux on rgb+render and rgb current, sim / sim+v3): after
# the smoke passed, check every box / label file the six runs read, then copy to MLXP and start them (vwam_rj3,
# rj/mlxp_vwam_sync_bs.sbatch run tags reason / tgt). Stops before any run when something is missing. CPU job.
set -uo pipefail
mkdir -p -- "${CODE_OUTPUT_DIR:-/tmp}"
H=/sjw_alinlab/home/minyoung; V=/rlwrld-unified-checkpoints/minyoung/vwam; I=$V/openarm_index
BR=$H/openarm_sim_data/boxes; TG=$H/openarm_sim_data/target_aux
key() { realpath -m "$1" | sed 's#^/##; s#/#__#g'; }
echo "new6 chain $(hostname) $(date -Is)"
miss=0
while read -r d; do
  n=$(ls $d/raw/episodes/*_success.h5 | wc -l); k=$(key $d/lerobot)
  b=$(ls $BR/$k/episode_*.json 2>/dev/null | wc -l); [ $b -ge $n ] || { echo "sim boxes $b/$n $d"; miss=$((miss+1)); }
  [ -f $TG/$k/targets.npz ] || { echo "no target labels $d"; miss=$((miss+1)); }
done < $I/oa_type3k1201b_sets.txt
for s in bottle cup doll snack; do
  R=$H/openarm_real_data/openarm_wam_v1/robot/openarm_teleop_v3/$s
  n=$(ls $R/videos/chunk-*/observation.images.camera_ego_left/episode_*.mp4 | wc -l); b=$(ls $BR/$(key $R)/episode_*.json 2>/dev/null | wc -l)
  [ $b -ge $n ] || { echo "v3 boxes $b/$n $s"; miss=$((miss+1)); }
done
[ $miss = 0 ] || { echo "CHAIN_STOP $miss missing, no runs started"; exit 1; }
cd $V/vwam_rj3
VWAM_TREE=vwam_rj3 bash rj/mlxp_vwam_sync_bs.sbatch \
  "oa_type3k1201b:rgbcurie:reason oa_type3k1201b_v3:rgbcurie:reason oa_type3k1201b:oursie:tgt oa_type3k1201b_v3:oursie:tgt oa_type3k1201b:rgbcurie:tgt oa_type3k1201b_v3:rgbcurie:tgt" \
  $I/oa_type3k1201b_sets.txt || exit 1
echo "NEW6_CHAIN_DONE $(date -Is)"
