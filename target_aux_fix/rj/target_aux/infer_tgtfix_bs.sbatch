#!/bin/bash
#SBATCH --gpus=1
#SBATCH --exclude=worker-node100,worker-node1000
# rj 12-05 (user "위치주는거 한번 inference돌려줘"): server-style inference of the FIXED target-aux runs (vwam_rj5, runs
# *_tgt<mode>fix_*) on their newest saved 10k checkpoint: check_tgt_infer.py (16 held-out sim windows: px error /
# IoU vs labels, overlays) and check_tgt_video.py (4 held-out clips: rgb | render + label | predicted render + heat).
# Out: vwam/rj_eval/tgt_check_fix/<run>_<it>/ and vwam/rj_eval/tgt_video_fix/<run>_<it>/.
set -uo pipefail
mkdir -p -- "${CODE_OUTPUT_DIR:-/tmp}"
V=/rlwrld-unified-checkpoints/minyoung/vwam; R=$V/rj_runs/cosmos3_action_expert/action_expert
OC=$V/rj_eval/tgt_check_fix; OV=$V/rj_eval/tgt_video_fix; mkdir -p $OC $OV
cd $V/vwam_rj5 && source $V/env.sh && export PATH="$PWD/.venv/bin:$PATH"
export OA_TARGET_AUX=1 OA_TARGET_ROOT=/sjw_alinlab/home/minyoung/openarm_sim_data/target_aux_v2
echo "infer-tgtfix host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES:-} $(date -Is)"
for rd in $R/*_tgt*fix_rel_b32_60k; do
  run=$(basename $rd); mode=$(echo $run | grep -oP "_tgt\K(corners|centre|mask)")
  latest=$(cat $rd/checkpoints/latest_checkpoint.txt 2>/dev/null | sed 's/.*_0*//'); latest=${latest:-0}
  it=$(ls -d $rd/checkpoints/iter_* 2>/dev/null | while read d; do n=$((10#${d##*_})); \
       [ $((n % 10000)) -eq 0 ] && [ $n -le $latest ] && [ -f $d/model/.metadata ] && echo $n; done | sort -n | tail -1)
  [ -n "$it" ] || { echo "== $run: no 10k checkpoint yet"; continue; }
  echo "== $run $it $mode $(date -Is)"
  OA_TARGET_MODE=$mode PYTHONPATH=$PWD python rj/target_aux/check_tgt_infer.py $rd $it $OC 16 > $OC/log_${run}_${it}.log 2>&1
  grep -a "head params\|TGT_CHECK_DONE\|Traceback\|Error" $OC/log_${run}_${it}.log | tail -3 | cut -c1-400
  OA_TARGET_MODE=$mode PYTHONPATH=$PWD python rj/target_aux/check_tgt_video.py $rd $it $OV 4 > $OV/log_${run}_${it}.log 2>&1
  grep -a "TGT_VIDEO_DONE\|Traceback\|Error" $OV/log_${run}_${it}.log | tail -3 | cut -c1-400
done
echo "INFER_TGTFIX_ALL_DONE $(date -Is)"
