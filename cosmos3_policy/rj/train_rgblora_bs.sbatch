#!/bin/bash
#SBATCH --nodes=1
#SBATCH --gpus=4
#SBATCH --requeue
#SBATCH --exclude=worker-node100,worker-node1000
# rj18 12-19 (user "2번 코드도 같이 짜줘" + "interpolation 이나 dropout 을 하려고 했던건데"): the predicted rgb loses the
# real objects (frozen sim backbone) -> adapt ONLY the rgb tokens to the real scene:
#   LoRA preset rj_gen_attn_dit_rgb = gen-tower q/k/v/o LoRA whose delta is applied on the rgb item's tokens only
#   (mot/rj_lora_mask.py; render tokens keep the frozen sim weights) + the action-DiT LoRA (mapping), r32, lr 1e-4.
#   Own 12-15 rollouts (index oa_v5sq20s${DAY}io = rollout_mix episodes, empty caption) with RJ_ROLL_MODES=rgbdrop=1:
#   render fully clean (no plan is learned from the failures), action supervised, rgb future denoised with
#   a = latent 1 (~t+0.8 s) given clean / b = latent 2 (~t+1.6 s) given clean / c = neither (weights RJ_RGBDROP).
#   Sim windows train as before (policy, both items denoised). Warm start: the sim-only 60k (net only).
#   rj/train_rgblora_bs.sbatch [day=1215] [max_iter=5000] [save_iter=1000] [rgbdrop=a=1,b=1,c=1] [roll share=0.5]
#   smoke: max_iter < 1000 (e.g. 30) -> run name ..._smoke<N>
set -uo pipefail
mkdir -p -- "${CODE_OUTPUT_DIR:-/tmp}"
V=/rlwrld-unified-checkpoints/minyoung/vwam; cd $V/vwam_rj18
DAY=${1:-1215}; MI=${2:-5000}; SI=${3:-1000}; DROP=${4:-a=1,b=1,c=1}; ROLL=${5:-0.5}
VAR=oursie; RR=$V/rj_runs/cosmos3_action_expert/action_expert
SRC=oa_v5sq20_${VAR}_rel_b32_60k; CK=$RR/$SRC/checkpoints/iter_000060000
[ -d $CK/model ] || { echo "no checkpoint $CK"; exit 1; }
export OA_INDEX=$V/openarm_index/oa_v5sq20s${DAY}io.json
[ -f ${OA_INDEX%.json}_hand.npz ] || { echo "no ${OA_INDEX%.json}_hand.npz (index prep)"; exit 1; }
export RJ_VARIANT=$VAR BASE_CHECKPOINT_PATH=$CK OA_TASK_BALANCE="uniform,roll=$ROLL" RJ_IDM_P="" RJ_LOG_EVERY=100
export RJ_ROLL_MODES="rgbdrop=1" RJ_RGBDROP="$DROP"
export NPROC_PER_NODE=${NPROC_PER_NODE:-4} GBS=${GBS:-32} GRAD_ACCUM=1 MAX_ITER=$MI SAVE_ITER=$SI
export PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-expandable_segments:True}
TAG=drop$(echo "$DROP" | tr -d '=,.')
if [ $((MI % 1000)) = 0 ]; then KS=$((MI / 1000))k; else KS=smoke$MI; fi
export RUN_NAME=oa_s${DAY}io_${VAR}_rgblora_b${GBS}_${KS}_${TAG}
X="scheduler.warm_up_steps=[200] checkpoint.keys_to_skip_loading=[net_ema.,lora_]"
X="$X model.config.lora_enabled=True model.config.lora_rank=32 model.config.lora_alpha=32"
X="$X model.config.lora_target_modules=rj_gen_attn_dit_rgb optimizer.lr=1e-4"
export EXTRA_TAIL_OVERRIDES="$X"
echo "rgblora from $SRC index=$OA_INDEX roll=$ROLL drop=$DROP run=$RUN_NAME max_iter=$MI save=$SI host=$(hostname) part=${SLURM_JOB_PARTITION:-} $(date -Is)"
$PWD/.venv/bin/python rj/check_openarm_render.py $OA_INDEX || exit 1
bash rj/train_openarm.sh
[ -d $RR/$RUN_NAME/checkpoints/iter_$(printf %09d $MI) ] && echo "RGBLORA_TRAINED $RUN_NAME $(date -Is)" || { echo "RGBLORA_TRAIN_FAILED $RUN_NAME"; exit 1; }
