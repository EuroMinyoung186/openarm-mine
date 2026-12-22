#!/bin/bash
#SBATCH --nodes=1
#SBATCH --gpus=4
#SBATCH --requeue
#SBATCH --exclude=worker-node100,worker-node1000
# rj17 12-19 (user "1k를 하면 괜찮네 ... instruction이나 그냥 하는것도 1k 빨리 돌려줘 내일 실험 돌리게"): the 12-15 partial
# fine-tunes again, short (1k) and with the fixed sampler (3291198), from vwam_rj17. Same recipe as train_peft_day_bs.sbatch
# (rj14) / train_vidnotext_bs.sbatch (rj16), only the index kind, max_iter and save_iter are arguments:
#   kind a = own actions (rollouts train video + own actions, real instruction)   index oa_v5sq20s${DAY}a{n,o}
#   kind w = video only (action loss off, real instruction)                      index oa_v5sq20s${DAY}w{n,o}
#   kind e = video only, EMPTY instruction                                        index oa_v5sq20s${DAY}e{n,o}
#   rj/train_kind_bs.sbatch <norender|oursie> <lora|dit> <a|w|e> [day=1215] [max_iter=1000] [save_iter=1000]
set -uo pipefail
mkdir -p -- "${CODE_OUTPUT_DIR:-/tmp}"
V=/rlwrld-unified-checkpoints/minyoung/vwam; cd $V/vwam_rj17
VAR=${1:?norender|oursie}; M=${2:?lora|dit}; K=${3:?a|w|e}; DAY=${4:-1215}; MI=${5:-1000}; SI=${6:-1000}
case $VAR in norender) T=n ;; oursie) T=o ;; *) echo "bad variant $VAR"; exit 1 ;; esac
case $K in a|w|e) ;; *) echo "bad kind $K"; exit 1 ;; esac
RR=$V/rj_runs/cosmos3_action_expert/action_expert
SRC=oa_v5sq20_${VAR}_rel_b32_60k; CK=$RR/$SRC/checkpoints/iter_000060000
[ -d $CK/model ] || { echo "no checkpoint $CK"; exit 1; }
export OA_INDEX=$V/openarm_index/oa_v5sq20s${DAY}${K}$T.json
[ -f ${OA_INDEX%.json}_hand.npz ] || { echo "no ${OA_INDEX%.json}_hand.npz (index prep)"; exit 1; }
export RJ_VARIANT=$VAR BASE_CHECKPOINT_PATH=$CK OA_TASK_BALANCE="uniform,roll=0.5" RJ_IDM_P="" RJ_LOG_EVERY=100 RJ_ROLL_MODES=""
export NPROC_PER_NODE=4 GBS=32 GRAD_ACCUM=1 MAX_ITER=$MI SAVE_ITER=$SI
export PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-expandable_segments:True}
export RUN_NAME=oa_s${DAY}${K}${T}_${VAR}_${M}_b32_$((MI / 1000))k_fs
X="scheduler.warm_up_steps=[200] checkpoint.keys_to_skip_loading=[net_ema.,lora_]"
case $M in
  lora) X="$X model.config.lora_enabled=True model.config.lora_rank=32 model.config.lora_alpha=32 model.config.lora_target_modules=rj_gen_attn_dit optimizer.lr=1e-4" ;;
  dit)  X="$X model.config.action_expert.train_backbone=False" ;;
  *) echo "bad method $M"; exit 1 ;;
esac
export EXTRA_TAIL_OVERRIDES="$X"
echo "kind $K $M $VAR from $SRC index=$OA_INDEX run=$RUN_NAME max_iter=$MI save=$SI host=$(hostname) part=${SLURM_JOB_PARTITION:-} $(date -Is)"
if [ "$VAR" != norender ]; then $PWD/.venv/bin/python rj/check_openarm_render.py $OA_INDEX || exit 1; fi
bash rj/train_openarm.sh
[ -d $RR/$RUN_NAME/checkpoints/iter_$(printf %09d $MI) ] && echo "KIND_TRAINED $RUN_NAME $(date -Is)" || { echo "KIND_TRAIN_FAILED $RUN_NAME"; exit 1; }
