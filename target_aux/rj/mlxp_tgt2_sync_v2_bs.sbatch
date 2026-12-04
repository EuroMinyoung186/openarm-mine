#!/bin/bash
# rj 12-04 (user "389554 target 8꼭짓점 (증강 + v3) ... mlxp로 올려"): copy what a target-aux v2 run (rj/train_tgt_slurm_bs.sbatch:
# OA_TARGET_MODE corners | centre | mask, labels openarm_sim_data/target_aux_v2, grey-background robot renders render_an_grey)
# needs to MLXP through the data pod, then start its MLXP Job. Same mechanism as rj/mlxp_vwam_sync_bs.sbatch (which copies
# render_an and target_aux v1 only): pieces with a marker are skipped, the code / labels / indexes are always refreshed.
# v2 12-04 12:30: a kubectl exec to the data pod sometimes never returns (twice, ~1 h each): every exec gets a timeout
# (120 s, 5 retries on timeout only), every tar stream 1800 s.
#   ./rj/mlxp_tgt2_sync_v2_bs.sbatch [index=oa_augonly1203_v3] [mode=corners] [sets file=openarm_index/oa_augonly1203_sets.txt]
set -uo pipefail
export PATH="/sjw_alinlab/home/minyoung/.local/bin:$PATH"
mkdir -p -- "${CODE_OUTPUT_DIR:-/tmp}"
NS=p-rlwrld; POD=minyoung-flux3a-data
H=/sjw_alinlab/home/minyoung; D=/data/minyoung/f3a_mirror/sjw_home
U=/rlwrld-unified-checkpoints/minyoung; DU=/data/rlwrld-unified-checkpoints/minyoung
V=$U/vwam; I=$V/openarm_index; T=vwam_rj3
IDX=${1:-oa_augonly1203_v3}; MODE=${2:-corners}; SETS=${3:-$I/oa_augonly1203_sets.txt}
if [ $MODE = mask ]; then W=0.1; else W=100; fi
KX() {   # exec in the data pod; retry only when it hangs (timeout rc 124), a real non-zero rc (e.g. test -f) is returned
  local i rc
  for i in 1 2 3 4 5; do
    timeout 120 kubectl exec -n $NS $POD -- "$@"; rc=$?
    [ $rc = 124 ] || return $rc
    echo "[kx timeout, retry $i] $*" >&2
  done
  return 124
}
echo "tgt2 sync v2 start $(hostname) $(date -Is) index=$IDX mode=$MODE w=$W sets=$SETS"
$V/$T/.venv/bin/python $V/$T/rj/check_openarm_render.py $I/$IDX.json || exit 1
KX mkdir -p $D/.sync $D/RLDX-2-VWAM $DU/vwam/openarm_index || exit 1
piece() {  # piece <tag> <src parent> <dst parent> <names...>
  local tag=$1 src=$2 dst=$3; shift 3
  if KX test -f $D/.sync/$tag.done; then echo "[skip] $tag"; return 0; fi
  local t0=$(date +%s)
  KX mkdir -p $dst
  tar cf - -C $src "$@" | timeout 1800 kubectl exec -i -n $NS $POD -- tar xf - -C $dst
  local rc=${PIPESTATUS[0]}${PIPESTATUS[1]}
  echo "[$tag] rc=$rc $(( $(date +%s) - t0 ))s"
  [ "$rc" = "00" ] || { echo "FATAL $tag tar failed"; exit 1; }
  KX touch $D/.sync/$tag.done
}
piece vwam_venv $H/RLDX-2-VWAM $D/RLDX-2-VWAM .venv
KX rm -f $D/.sync/vwam_code_$T.done
piece vwam_code_$T $U $DU --exclude=vwam/$T/outputs vwam/$T vwam/env.sh
KX test -f $DU/vwam/vwam_rj/examples/checkpoints/Cosmos3-Nano/checkpoint.json \
  || piece vwam_code_examples $U $DU vwam/vwam_rj/examples/checkpoints
piece vwam_ckpt $U $DU vwam/checkpoints
[ -d $V/hf ] && piece vwam_hf $U $DU vwam/hf
TG=openarm_sim_data/target_aux_v2
KX rm -f $D/.sync/target_aux_v2.done; piece target_aux_v2 $H $D $TG
R=openarm_real_data/openarm_wam_v1
piece v3_robot4 $H $D $R/robot/openarm_teleop_v3/bottle $R/robot/openarm_teleop_v3/cup $R/robot/openarm_teleop_v3/doll $R/robot/openarm_teleop_v3/snack
piece v3_render_grey $H $D $R/render_an_grey/openarm_teleop_v3
while read -r d; do
  rel=${d#$H/}; tag=$(echo $rel | tr '/' '_')
  piece "${tag}_lerobot" $H $D $rel/lerobot
  piece "${tag}_render_an_grey" $H $D $rel/render_an_grey/videos $rel/render_an_grey/render_meta.json
done < $SETS
tar cf - -C $U vwam/openarm_index | timeout 600 kubectl exec -i -n $NS $POD -- tar xf - -C $DU || exit 1
KX touch $DU/vwam/openarm_index/MLXP_VWAM_SYNC_DONE
echo "tgt2 sync done $(date -Is)"
name="minyoung-rldx2-${IDX//_/-}-oursie-tgt${MODE}-rel"
EXTRA=", {\"name\": \"OA_TARGET_AUX\", \"value\": \"1\"}, {\"name\": \"OA_TARGET_ROOT\", \"value\": \"$H/$TG\"}, {\"name\": \"OA_TARGET_MODE\", \"value\": \"$MODE\"}, {\"name\": \"OA_TARGET_AUX_W\", \"value\": \"$W\"}, {\"name\": \"RJ_RUN_TAG\", \"value\": \"tgt$MODE\"}"
if timeout 120 kubectl get job -n $NS $name > /dev/null 2>&1; then echo "[exists] $name"; exit 0; fi
sed "s#__NAME__#$name#g; s#__VARIANT__#oursie#g; s#__INDEX__#$IDX#g; s#__TREE__#$T#g; s#__TB__#uniform#g; s#__EXTRA_ENV__#$EXTRA#g" \
  $V/$T/rj/mlxp_vwam_train.json.tmpl > /tmp/$name.json
python3 -c "import json,sys; json.load(open(sys.argv[1]))" /tmp/$name.json || { echo "FATAL bad job json $name"; exit 1; }
timeout 300 kubectl apply -f /tmp/$name.json && timeout 120 kubectl get job -n $NS $name
echo "TGT2_MLXP_STARTED $name $(date -Is)"
