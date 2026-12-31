#!/bin/bash
#SBATCH --nodes=1
#SBATCH --gpus=4
#SBATCH --requeue
#SBATCH --exclude=worker-node100,worker-node1000
# rj21 12-29 (user): sim + own 12-15 failed rollouts + their real2sim twins; 3 methods x DA on/off x 2 twin kinds = 12 runs.
#   rj/train_r2s_bs.sbatch <phys|track> <rgbdrop|idm|alllora> <da|noda> [max_iter] [da lambda=0.1]
#   rgbdrop : LoRA r32 on the rgb tokens + action DiT, lr 1e-4, 1k; rollouts and twins: render clean, rgb future dropout, action
#   idm     : whole action DiT + LoRA r32 on the backbone attention, lr 5e-5, 10k; rollouts and twins: 80 % all-clean
#             (inverse dynamics: ground-truth video in, action out), 20 % video only (12-29 user: 8:2, was 1:1)
#   alllora : LoRA r32 on every backbone token + action DiT, lr 1e-4, 1k; rollouts and twins: plain policy samples (both
#             futures denoised, action supervised), empty caption as in the other two
#   Windows: 50 % sim, 25 % real rollouts, 25 % twins. da = gradient reversal on the render tokens (real vs twin);
#   noda = the same discriminator as a probe only (no gradient to the model).
set -uo pipefail
mkdir -p -- "${CODE_OUTPUT_DIR:-/tmp}"
V=/rlwrld-unified-checkpoints/minyoung/vwam; cd $V/vwam_rj21
D=${1:?phys|track}; M=${2:?rgbdrop|idm|alllora}; A=${3:?da|noda}; LAM=${5:-0.1}
case $D in phys|track) ;; *) echo "bad data $D"; exit 1 ;; esac
case $A in da) export RJ_DA=$LAM ;; noda) export RJ_DA=0 ;; *) echo "bad da $A"; exit 1 ;; esac
VAR=oursie; RR=$V/rj_runs/cosmos3_action_expert/action_expert; SRC=oa_v5sq20_${VAR}_rel_b32_60k; CK=$RR/$SRC/checkpoints/iter_000060000
[ -d $CK/model ] || { echo "no checkpoint $CK"; exit 1; }
export OA_INDEX=$V/openarm_index/oa_v5sq20r2s1215$D.json
[ -f ${OA_INDEX%.json}_hand.npz ] || { echo "no hand npz"; exit 1; }
export RJ_VARIANT=$VAR BASE_CHECKPOINT_PATH=$CK OA_TASK_BALANCE="uniform,roll=0.25,twin=0.25" RJ_IDM_P=""
X="scheduler.warm_up_steps=[200] checkpoint.keys_to_skip_loading=[net_ema.,lora_,rj_da_head] model.config.lora_enabled=True model.config.lora_rank=32 model.config.lora_alpha=32"
case $M in
  rgbdrop) MI=${4:-1000};  export RJ_ROLL_MODES="rgbdrop=1" RJ_RGBDROP="a=1,b=1,c=1"; X="$X model.config.lora_target_modules=rj_gen_attn_dit_rgb optimizer.lr=1e-4" ;;
  idm)     MI=${4:-10000}; export RJ_ROLL_MODES="" RJ_IDM_P=0.8;          X="$X model.config.lora_target_modules=rj_gen_attn_ditfull optimizer.lr=5e-5" ;;
  alllora) MI=${4:-1000};  export RJ_ROLL_MODES="policy=1";  X="$X model.config.lora_target_modules=rj_gen_attn_dit optimizer.lr=1e-4" ;;
  *) echo "bad method $M"; exit 1 ;;
esac
export MAX_ITER=$MI SAVE_ITER=$(( MI >= 1000 ? (MI > 5000 ? 5000 : MI) : 1000000 )) RJ_LOG_EVERY=100
[ -n "${SAVE_SMOKE:-}" ] && export SAVE_ITER=$MI
export NPROC_PER_NODE=${NPROC_PER_NODE:-4} GBS=${GBS:-32} GRAD_ACCUM=1 PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-expandable_segments:True}
if [ $((MI % 1000)) = 0 ]; then KS=$((MI / 1000))k; else KS=smoke$MI; fi
T=$M; [ $M = idm ] && T=idm82
export RUN_NAME=r2s1215_${D}_${T}_${A}_b${GBS}_${KS} EXTRA_TAIL_OVERRIDES="$X"
echo "r2s $D $M $A lambda=$RJ_DA from $SRC index=$OA_INDEX run=$RUN_NAME max_iter=$MI host=$(hostname) gpus=${CUDA_VISIBLE_DEVICES:-} part=${SLURM_JOB_PARTITION:-} $(date -Is)"
$PWD/.venv/bin/python rj/check_openarm_render.py $OA_INDEX || exit 1
bash rj/train_openarm.sh
[ $MI -lt 1000 ] && [ -z "${SAVE_SMOKE:-}" ] && exit 0
[ -d $RR/$RUN_NAME/checkpoints/iter_$(printf %09d $MI) ] && echo "R2S_TRAINED $RUN_NAME $(date -Is)" || { echo "R2S_TRAIN_FAILED $RUN_NAME"; exit 1; }
