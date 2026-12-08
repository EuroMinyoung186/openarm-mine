#!/bin/bash
#SBATCH --gpus=1
#SBATCH --exclude=worker-node100,worker-node1000
# rj 12-05 (user "target head 학습 데이터로 확인해봐"): rj/target_aux/check_tgt_train.py on the newest saved 10k checkpoint
# of every target-aux run (teacher-forced: the run's own training dataloader + model.training_step under no_grad),
# split train and test, 16 batches each. Out: vwam/rj_eval/tgt_train/<run>_<iter>{.json,_train.npz,_test.npz}.
set -uo pipefail
mkdir -p -- "${CODE_OUTPUT_DIR:-/tmp}"
V=/rlwrld-unified-checkpoints/minyoung/vwam; R=$V/rj_runs/cosmos3_action_expert/action_expert; O=$V/rj_eval/tgt_train
mkdir -p $O
cd $V/vwam_rj3 && source $V/env.sh && export PATH="$PWD/.venv/bin:$PATH"
export OA_TARGET_AUX=1 OA_TARGET_ROOT=/sjw_alinlab/home/minyoung/openarm_sim_data/target_aux_v2
echo "tgt-train host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES:-} $(date -Is)"
for run in oa_type3k1201b_oursie_tgtcorners_rel_b32_60k oa_augonly1203_v3_oursie_tgtmask_rel_b32_60k \
           oa_augonly1203_v3_oursie_tgtcentre_rel_b32_60k oa_type3k1201b_oursie_tgtmask_rel_b32_60k \
           oa_type3k1201b_oursie_tgtcentre_rel_b32_60k oa_augonly1203_v3_oursie_tgtcorners_rel_b32_60k; do
  mode=$(echo $run | sed 's/.*_tgt\([a-z]*\)_.*/\1/')
  latest=$(cat $R/$run/checkpoints/latest_checkpoint.txt 2>/dev/null | sed 's/.*_0*//')
  it=""
  for d in $(ls -d $R/$run/checkpoints/iter_* 2>/dev/null | sort -r); do
    n=$((10#${d##*_})); if [ $((n % 10000)) -eq 0 ] && [ $n -le ${latest:-0} ] && [ -f $d/model/.metadata ]; then it=$n; break; fi
  done
  [ -z "$it" ] && { echo "== $run: no 10k checkpoint"; continue; }
  echo "== $run $it $mode $(date -Is)"
  OA_TARGET_MODE=$mode PYTHONPATH=$PWD python rj/target_aux/check_tgt_train.py $R/$run $it $O 16 > $O/log_${run}_${it}.log 2>&1
  grep -a "tgt-train\] loaded\|summary\|TGT_TRAIN_DONE\|Traceback\|Error" $O/log_${run}_${it}.log | tail -6 | cut -c1-400
done
echo "TGT_TRAIN_ALL_DONE $(date -Is)"
