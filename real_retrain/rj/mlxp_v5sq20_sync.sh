#!/bin/bash
# rj 12-06 (user "mlxp에도 올려"): the oa_v5sq20_v3 runs that wait on Slurm, also on MLXP (2 x H200, GBS 32 = Slurm's 4 x 8).
# Copy of rj/mlxp_vwam_sync_bs.sbatch for this data: grey robot render (render_an_grey, not render_an), the three code trees
# (vwam_rj2 plain, vwam_rj6 render-item target, vwam_rj7 rgb-item target), the target labels (target_aux_v2 + target_aux_rgb),
# all four teleop v3 tasks with render_an_grey; then one Job per run with the target env. Pieces with a marker are skipped.
#   bash rj/mlxp_v5sq20_sync.sh "<tree>:<variant>:<none|corners|mask>:<render|rgb> ..."
set -uo pipefail
export PATH="/sjw_alinlab/home/minyoung/.local/bin:$PATH"
RUNS=${1:?runs}
IDX=oa_v5sq20_v3
NS=p-rlwrld; POD=minyoung-flux3a-data
H=/sjw_alinlab/home/minyoung; D=/data/minyoung/f3a_mirror/sjw_home
U=/rlwrld-unified-checkpoints/minyoung; DU=/data/rlwrld-unified-checkpoints/minyoung
V=$U/vwam; I=$V/openarm_index
KX() { timeout 120 kubectl exec -n $NS $POD -- "$@"; }   # 12-06: one exec hung 21 min -> time limit
echo "v5sq20 mlxp sync start $(hostname) $(date -Is) runs: $RUNS"
KX mkdir -p $D/.sync $D/RLDX-2-VWAM $DU/vwam/openarm_index || exit 1
piece() {  # piece <tag> <src parent> <dst parent> <names...>
  local tag=$1 src=$2 dst=$3; shift 3
  if KX test -f $D/.sync/$tag.done; then echo "[skip] $tag"; return 0; fi
  local t0=$(date +%s)
  KX mkdir -p $dst
  tar cf - -C $src "$@" | timeout 3600 kubectl exec -i -n $NS $POD -- tar xf - -C $dst
  local rc=${PIPESTATUS[0]}${PIPESTATUS[1]}
  echo "[$tag] rc=$rc $(( $(date +%s) - t0 ))s"
  [ "$rc" = "00" ] || { echo "FATAL $tag tar failed"; exit 1; }
  KX touch $D/.sync/$tag.done
}
piece vwam_venv $H/RLDX-2-VWAM $D/RLDX-2-VWAM .venv
for T in $(for r in $RUNS; do echo ${r%%:*}; done | sort -u); do
  KX rm -f $D/.sync/vwam_code_$T.done   # code is small and changes: always refresh
  piece vwam_code_$T $U $DU --exclude=vwam/$T/outputs vwam/$T vwam/env.sh
done
# 12-06: /data had lost the whole vwam_rj folder, so vwam_rj2/examples/checkpoints (-> vwam_rj/examples/checkpoints ->
# /rlwrld-unified-checkpoints/minyoung/vwam/checkpoints, absolute links that resolve inside the training pods) pointed
# nowhere and the 5 pods died. Recreate the vwam_rj link and check the real files (the data pod has no /rlwrld link).
KX test -L $DU/vwam/vwam_rj/examples/checkpoints || { KX rm -f $D/.sync/vwam_code_examples.done; piece vwam_code_examples $U $DU vwam/vwam_rj/examples/checkpoints; }
piece vwam_ckpt $U $DU vwam/checkpoints
KX test -f $DU/vwam/checkpoints/Cosmos3-Nano/model/.metadata || { echo "FATAL Cosmos3-Nano missing on /data"; exit 1; }
[ -d $V/hf ] && piece vwam_hf $U $DU vwam/hf
R=openarm_real_data/openarm_wam_v1
piece v3_robot_all $H $D $R/robot/openarm_teleop_v3
piece v3_render_grey $H $D $R/render_an_grey/openarm_teleop_v3
# 12-06: one set per piece spent ~2 min a set on kubectl exec round trips (4 per piece) for ~25 s of data -> sets go in
# chunks of 40 (one tar stream); a set already copied one by one (both markers) is skipped.
DONE=$(KX ls $D/.sync)
todo=()
while read -r d; do
  rel=${d#$H/}; tag=$(echo $rel | tr '/' '_')
  if grep -qx "${tag}_lerobot.done" <<< "$DONE" && grep -qx "${tag}_render_an_grey.done" <<< "$DONE"; then continue; fi
  todo+=("$rel/lerobot" "$rel/render_an_grey/videos")
done < $I/oa_v5sq20_sets.txt
echo "[sets] $(( ${#todo[@]} / 2 )) sets to copy in chunks of 40"
for ((k = 0; k < ${#todo[@]}; k += 80)); do
  chunk=("${todo[@]:k:80}")
  h=$(printf "%s\n" "${chunk[@]}" | md5sum | cut -c1-10)
  ( piece "v5sq20_chunk_$h" $H $D "${chunk[@]}"; echo "[sets] chunk $((k / 80 + 1)) / $(( (${#todo[@]} + 79) / 80 )) $(date -Is)" ) &
  while [ $(jobs -rp | wc -l) -ge 3 ]; do sleep 10; done   # 3 streams at once
done
wait
DONE=$(KX ls $D/.sync)
for ((k = 0; k < ${#todo[@]}; k += 80)); do
  chunk=("${todo[@]:k:80}")
  h=$(printf "%s\n" "${chunk[@]}" | md5sum | cut -c1-10)
  grep -qx "v5sq20_chunk_$h.done" <<< "$DONE" || { echo "FATAL chunk $h not done"; exit 1; }
done
KX rm -f $D/.sync/target_labels_v5sq20.done   # labels: refresh (small)
piece target_labels_v5sq20 $H $D openarm_sim_data/target_aux_v2 openarm_sim_data/target_aux_rgb
tar cf - -C $U vwam/openarm_index | kubectl exec -i -n $NS $POD -- tar xf - -C $DU || exit 1
KX touch $DU/vwam/openarm_index/MLXP_VWAM_SYNC_DONE
echo "v5sq20 sync done $(date -Is)"
for r in $RUNS; do
  IFS=: read -r T VAR MODE ITEM <<< "$r"
  tag=""; [ "$MODE" != none ] && tag="tgt$([ "$ITEM" = rgb ] && echo rgb)${MODE}$([ "$ITEM" = rgb ] || echo fix)"
  name="minyoung-rldx2-v5sq20-${VAR}${tag:+-$tag}"
  if kubectl get job -n $NS $name > /dev/null 2>&1; then echo "[exists] $name"; continue; fi
  python3 - "$V/vwam_rj2/rj/mlxp_vwam_train.json.tmpl" "/tmp/$name.json" "$name" "$VAR" "$IDX" "$T" "$MODE" "$ITEM" "$tag" <<'P'
import json, sys
tmpl, out, name, var, idx, tree, mode, item, tag = sys.argv[1:]
s = open(tmpl).read()
for k, v in (("__NAME__", name), ("__VARIANT__", var), ("__INDEX__", idx), ("__TREE__", tree), ("__TB__", "uniform,v3=0.1")):
    s = s.replace(k, v)
j = json.loads(s)
env = j["spec"]["template"]["spec"]["containers"][0]["env"]
if mode != "none":
    root = "target_aux_rgb" if item == "rgb" else "target_aux_v2"
    env += [{"name": "OA_TARGET_AUX", "value": "1"}, {"name": "OA_TARGET_MODE", "value": mode},
            {"name": "OA_TARGET_ROOT", "value": f"/sjw_alinlab/home/minyoung/openarm_sim_data/{root}"},
            {"name": "OA_TARGET_AUX_W", "value": "0.1" if mode == "mask" else "100"},
            {"name": "RJ_RUN_TAG", "value": tag}]
    if item == "rgb":
        env.append({"name": "OA_TARGET_ITEM", "value": "rgb"})
json.dump(j, open(out, "w"), indent=1)
print("job", name, "env", [e["name"] + "=" + e["value"] for e in env])
P
  kubectl apply -f /tmp/$name.json && kubectl get job -n $NS $name
done
echo "MLXP_V5SQ20_DONE $(date -Is)"
