#!/bin/bash
# 2026-11-23 user "mlxp에서 최대한 돌리게끔": copy what the RLDX-2 OpenArm runs need to MLXP through the data pod
# (tar | kubectl exec -i ... tar xf, as sim2real-dpp/dataset/slurm/mlxp_sync_bs.sbatch), then start one MLXP Job per run.
#   ./rj/mlxp_vwam_sync_bs.sbatch "<index>:<variant> ..."     e.g. "oa_sim:norender oa_sim_v3:norender"
# To the F3A mirror /data/minyoung/f3a_mirror/sjw_home: the VWAM venv, the sim sets of oa_sim_sets.txt (lerobot; also
# render_an when a run needs the render), teleop v3 (robot + render_an). To /data/rlwrld-unified-checkpoints/minyoung:
# vwam/{vwam_rj, checkpoints, hf, env.sh, openarm_index}. Pieces with a marker are skipped (a rerun resumes / adds).
# CPU only (cpu partition).
set -uo pipefail
export PATH="/sjw_alinlab/home/minyoung/.local/bin:$PATH"
mkdir -p -- "${CODE_OUTPUT_DIR:-/tmp}"
# rj 11-30 (vwam_rj3: reasoner + target aux runs): a run may carry a third field, <index>:<variant>:<tag>
#   reason  OA_REASONER_RGB=1 + OA_BOXES_ROOT (Qwen3-VL image + object boxes in the reasoner prompt)
#   tgt     OA_TARGET_AUX=1 + OA_TARGET_ROOT (render-token heatmap head on the target box corners)
# the tag goes into the Job name and RUN_NAME (RJ_RUN_TAG) so these runs never share a run folder with the plain
# ones; the boxes / target labels / Qwen3-VL-8B HF cache are synced when a run needs them.
RUNS=${1:?"<index>:<variant>[:<tag>] ..."}
SETS=${2:-/rlwrld-unified-checkpoints/minyoung/vwam/openarm_index/oa_sim_sets.txt}   # 11-23: the next runs' own set list
NS=p-rlwrld; POD=minyoung-flux3a-data
H=/sjw_alinlab/home/minyoung; D=/data/minyoung/f3a_mirror/sjw_home
U=/rlwrld-unified-checkpoints/minyoung; DU=/data/rlwrld-unified-checkpoints/minyoung
V=$U/vwam; I=$V/openarm_index
# 11-27 (user "release-2026-11 구조 ... MLXP H200, 세팅만"): this branch's worktree is vwam_rj2 (the release-2026-11 recipe,
# OA_RECIPE=rel2611 by default in its train_openarm.sh). Its code goes to MLXP next to vwam_rj (vwam_rj2/examples/checkpoints
# links to vwam_rj's Cosmos3-Nano), Jobs are named ...-rel and run from vwam_rj2. OA_TASK_BALANCE (default uniform, user
# 11-27 "과제마다 같은 비중") goes into the Job env.
T=${VWAM_TREE:-vwam_rj2}; TB=${OA_TASK_BALANCE:-uniform}
KX() { kubectl exec -n $NS $POD -- "$@"; }
echo "vwam sync start $(hostname) $(date -Is) runs: $RUNS"
NEED_RENDER=0; NEED_REASON=0; NEED_TGT=0
for r in $RUNS; do
  vt=${r#*:}; v=${vt%%:*}; t=; [[ "$vt" == *:* ]] && t=${vt#*:}
  case "$v" in norender | none) ;; *) NEED_RENDER=1 ;; esac   # none = copy only
  case "$t" in "") ;; reason) NEED_REASON=1 ;; tgt) NEED_TGT=1 ;; *) echo "unknown run tag $t"; exit 2 ;; esac
done
if [ $NEED_RENDER = 1 ]; then
  for idx in $(for r in $RUNS; do echo ${r%%:*}; done | sort -u); do
    $V/$T/.venv/bin/python $V/$T/rj/check_openarm_render.py $I/$idx.json || exit 1
  done
fi
KX mkdir -p $D/.sync $D/RLDX-2-VWAM $DU/vwam/openarm_index || exit 1
piece() {  # piece <tag> <src parent> <dst parent> <names...> [-- excludes]
  local tag=$1 src=$2 dst=$3; shift 3
  if KX test -f $D/.sync/$tag.done; then echo "[skip] $tag"; return 0; fi
  local t0=$(date +%s)
  KX mkdir -p $dst
  tar cf - -C $src "$@" | kubectl exec -i -n $NS $POD -- tar xf - -C $dst
  local rc=${PIPESTATUS[0]}${PIPESTATUS[1]}
  echo "[$tag] rc=$rc $(( $(date +%s) - t0 ))s"
  [ "$rc" = "00" ] || { echo "FATAL $tag tar failed"; exit 1; }
  KX touch $D/.sync/$tag.done
}
piece vwam_venv $H/RLDX-2-VWAM $D/RLDX-2-VWAM .venv
[ "${KEEP_CODE:-0}" = 1 ] || KX rm -f $D/.sync/vwam_code_$T.done   # KEEP_CODE=1 (11-24): runs are training on it. the code is small (31 MB) and changes (11-23 rgb aug): always refresh it
piece vwam_code_$T $U $DU --exclude=vwam/$T/outputs vwam/$T vwam/env.sh
KX test -f $DU/vwam/vwam_rj/examples/checkpoints/Cosmos3-Nano/checkpoint.json \
  || piece vwam_code_examples $U $DU vwam/vwam_rj/examples/checkpoints   # the target of vwam_rj2's examples/checkpoints link
piece vwam_ckpt $U $DU vwam/checkpoints
BX=openarm_sim_data/boxes; TG=openarm_sim_data/target_aux
if [ $NEED_REASON = 1 ]; then
  piece vwam_hf_qwen3vl8b $U $DU vwam/hf/hub/models--Qwen--Qwen3-VL-8B-Instruct   # 11-30: ViT of the reasoner
  KX rm -f $D/.sync/boxes.done; piece boxes $H $D $BX                                # small; always refreshed
fi
if [ $NEED_TGT = 1 ]; then KX rm -f $D/.sync/target_aux.done; piece target_aux $H $D $TG; fi
[ -d $V/hf ] && piece vwam_hf $U $DU vwam/hf
R=openarm_real_data/openarm_wam_v1
piece v3_robot $H $D $R/robot/openarm_teleop_v3/cup $R/robot/openarm_teleop_v3/doll $R/robot/openarm_teleop_v3/snack
piece v3_render $H $D $R/render_an/openarm_teleop_v3
while read -r d; do
  rel=${d#$H/}; tag=$(echo $rel | tr '/' '_')
  piece "${tag}_lerobot" $H $D $rel/lerobot
  [ $NEED_RENDER = 1 ] && piece "${tag}_render_an" $H $D $rel/render_an/videos
done < $SETS
# the indexes (small; always refreshed) -- after the data, so a pod never sees an index without its data
tar cf - -C $U vwam/openarm_index | kubectl exec -i -n $NS $POD -- tar xf - -C $DU || exit 1
KX touch $DU/vwam/openarm_index/MLXP_VWAM_SYNC_DONE
echo "vwam sync done $(date -Is)"
for r in $RUNS; do
  idx=${r%%:*}; vt=${r#*:}; var=${vt%%:*}; tag=; [[ "$vt" == *:* ]] && tag=${vt#*:}
  name="minyoung-rldx2-${idx//_/-}-${var}${tag:+-$tag}$([ $T != vwam_rj ] && echo -rel)"
  case "$tag" in
    reason) EXTRA=", {\"name\": \"OA_REASONER_RGB\", \"value\": \"1\"}, {\"name\": \"OA_BOXES_ROOT\", \"value\": \"$H/$BX\"}, {\"name\": \"HF_HUB_OFFLINE\", \"value\": \"1\"}, {\"name\": \"RJ_RUN_TAG\", \"value\": \"reason\"}" ;;
    tgt) EXTRA=", {\"name\": \"OA_TARGET_AUX\", \"value\": \"1\"}, {\"name\": \"OA_TARGET_ROOT\", \"value\": \"$H/$TG\"}, {\"name\": \"RJ_RUN_TAG\", \"value\": \"tgt\"}" ;;
    *) EXTRA= ;;
  esac
  [ "$var" = none ] && continue
  if kubectl get job -n $NS $name > /dev/null 2>&1; then echo "[exists] $name"; continue; fi
  sed "s#__NAME__#$name#g; s#__VARIANT__#$var#g; s#__INDEX__#$idx#g; s#__TREE__#$T#g; s#__TB__#$TB#g; s#__EXTRA_ENV__#$EXTRA#g" \
    $V/$T/rj/mlxp_vwam_train.json.tmpl > /tmp/$name.json
  python3 -c "import json,sys; json.load(open(sys.argv[1]))" /tmp/$name.json || { echo "FATAL bad job json $name"; exit 1; }
  kubectl apply -f /tmp/$name.json && kubectl get job -n $NS $name
done
