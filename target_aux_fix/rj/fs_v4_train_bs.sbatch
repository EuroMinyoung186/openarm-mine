#!/bin/bash
#SBATCH --nodes=1
#SBATCH --gpus=4
#SBATCH --requeue
#SBATCH --exclude=worker-node100,worker-node1000
# rj 12-08 (user "openarm_teleop_v4_1 ... 이걸로 few shot 지금 학습된애들 1개 5개 few shot 올려줘", "v5 로 학습한애들"):
# few-shot fine-tune of one v5-trained run (its 60k checkpoint) on real teleop v4_1: k = 1 and 5 episodes per task
# (4 tasks: ball, bottle, small box, doll; rj/fs_v4_prep.py), 1000 iterations each (user 12-08: "1개 5개로 1000 step 정도"), GBS 32 = 4 GPUs x 8,
# lr 5e-5 with a 100-step warm-up, task balance off, v5 normalization. Then open-loop action MAE on the 40 held-out v4
# episodes (rj/openloop_openarm.py, OA_EVAL_SETS) for the source 60k (= 0-shot), k1 and k5 at 1000.
#   rj/fs_v4_train_bs.sbatch <source run name | base> <norender | oursie | rgbcurie>
# Warm start loads EVERYTHING but the EMA copy: the v5 config skips "action_dit" (it warm-started from the Cosmos3-Nano
# base with a scratch action expert) -> checkpoint.keys_to_skip_loading=[net_ema.] here, or the trained action expert
# would be thrown away. "base" = the same few-shot from Cosmos3-Nano itself (no v5 / sim training; reference row).
# Target-aux runs fine-tune without the target loss (real data has no object labels). Requeue: train_openarm.sh resumes
# each run from its own latest checkpoint; finished evals are skipped.
set -uo pipefail
mkdir -p -- "${CODE_OUTPUT_DIR:-/tmp}"
V=/rlwrld-unified-checkpoints/minyoung/vwam; cd $V/vwam_rj7
SRC=${1:?source run | base}; VAR=${2:?variant}
I=$V/openarm_index; RR=$V/rj_runs/cosmos3_action_expert/action_expert; E=$V/rj_eval/fewshot_v4
mkdir -p $E
if [ "$SRC" = base ]; then
  CK=$V/vwam_rj7/examples/checkpoints/Cosmos3-Nano; SHORT=nano_$VAR; SKIP=""
else
  CK=$RR/$SRC/checkpoints/iter_000060000; SHORT=${SRC#oa_v5sq20_v3_}; SHORT=${SHORT%_rel_b32_60k}
  SKIP="checkpoint.keys_to_skip_loading=[net_ema.]"
fi
[ -d "$CK" ] || { echo "no checkpoint $CK"; exit 1; }
for f in $I/oa_v4fs1.json $I/oa_v4fs5.json $I/oa_v4test.json $I/oa_v4fs1_hand.npz $I/oa_v4fs5_hand.npz; do [ -f $f ] || { echo "missing $f (rj/fs_v4_data_bs.sbatch)"; exit 1; }; done
export RJ_VARIANT=$VAR OA_TASK_BALANCE=off BASE_CHECKPOINT_PATH=$CK
# rj 12-08 fix: 2 x 8 x GA 2 went CUDA OOM at the first step on 80 GB (397958, 399024-28: FSDP over 2 ranks holds twice
# the per-GPU model state of the 4-GPU v5 runs) -> 2 x 4 x GA 4, same GBS 32.
# rj 12-08 fix 2: 2 x 4 x GA 4 still OOM -- in the fused Adam step (model + optimizer state over only 2 FSDP ranks),
# not activations -> 4 GPUs like the source runs. 1000 iterations.
export NPROC_PER_NODE=4 GBS=32 GRAD_ACCUM=1 MAX_ITER=1000 SAVE_ITER=1000   # final checkpoint only (~150 GB each)
export PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-expandable_segments:True}
export EXTRA_TAIL_OVERRIDES="scheduler.warm_up_steps=[100] $SKIP"
echo "fs-v4 $SRC ($SHORT) $VAR from $CK host=$(hostname) gpus=${CUDA_VISIBLE_DEVICES:-} part=${SLURM_JOB_PARTITION:-} $(date -Is)"
for K in 1 5; do
  RUN=oa_v4fs${K}_${SHORT}_b32_1k
  [ -d $RR/$RUN/checkpoints/iter_000001000 ] && { echo "$RUN already trained"; continue; }
  OA_INDEX=$I/oa_v4fs$K.json RUN_NAME=$RUN bash rj/train_openarm.sh
  [ -d $RR/$RUN/checkpoints/iter_000001000 ] || { echo "FS_V4_TRAIN_FAILED $RUN"; exit 1; }
  echo "FS_V4_TRAINED $RUN $(date -Is)"
done
# open-loop on the held-out v4 episodes; one process per GPU
source $V/env.sh; export PATH="$PWD/.venv/bin:$PATH" OA_EVAL_SETS="v4test=$I/oa_v4test.json=test"
ev() {   # <gpu> <run dir> <iter> <tag>
  local o=$E/$4.json; [ -s $o ] && return 0
  CUDA_VISIBLE_DEVICES=$1 MASTER_PORT=$(( 21000 + ${SLURM_JOB_ID:-0} % 20000 + $1 )) PYTHONPATH=$PWD \
    python rj/openloop_openarm.py "$2" "$3" "$o" 200 > $E/log_$4.log 2>&1
  grep -a "openloop-set" $E/log_$4.log | tail -1
}
F1=$RR/oa_v4fs1_${SHORT}_b32_1k; F5=$RR/oa_v4fs5_${SHORT}_b32_1k
( [ "$SRC" != base ] && ev 0 $RR/$SRC 60000 ${SHORT}_k0; ev 0 $F1 1000 ${SHORT}_k1 ) &
( ev 1 $F5 1000 ${SHORT}_k5 ) &
wait
echo "FS_V4_DONE $SRC $(date -Is)"
