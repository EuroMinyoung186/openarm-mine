#!/bin/bash
#SBATCH --nodes=1
#SBATCH --gpus=4
#SBATCH --requeue
#SBATCH --exclude=worker-node100,worker-node1000
# c3pr 12-29 (user: "train 파일은 cosmos를 idm dit랑 rgb dropout 2개의 학습 방식처럼 ... rgb랑 render+rgb current를"): Cosmos 3 policy
# (Edge) fine-tuned from its own sim-only 60k on sim + its OWN 18 real rollouts of 12-29 (all failures, empty caption, 50 % of the windows).
#   rj/train_c3ft_bs.sbatch <rgbonly|renderrgbcur> <idm|rgbdrop>
#   idm     (RLDX-2 "idm DiT", 10k): rollouts = all video ground truth, action supervised; only the action tokens' weights train
#           (LoRA r64 on their attention + MLP, action heads in full; lr 5e-5). Video path frozen.
#   rgbdrop (RLDX-2 "rgb dropout LoRA", 1k): render ground truth, rgb future with latent 1 / latent 2 / neither given (1:1:1);
#           LoRA r32 lr 1e-4 on the rgb + action tokens. rgbonly has no render: one of the two rgb latents is always given (1:1).
set -uo pipefail
mkdir -p -- "${CODE_OUTPUT_DIR:-/tmp}"
V=/rlwrld-unified-checkpoints/minyoung/vwam; cd $V/vwam_c3pr
MODE=${1:?rgbonly|renderrgbcur}; M=${2:?idm|rgbdrop}
RR=$V/rj_runs/cosmos3_policy/openarm; CK=$RR/c3edge_v5sq20_${MODE}_b32_60k/checkpoints/iter_000060000
[ -f $CK/model/.metadata ] || { echo "no checkpoint $CK"; exit 1; }
case $MODE in rgbonly) S=c3rgb; DROP=a=1,b=1 ;; renderrgbcur) S=c3cur; DROP=a=1,b=1,c=1 ;; *) echo "bad mode"; exit 1 ;; esac
export OA_INDEX=$V/openarm_index/oa_v5sq20s1229i_$S.json C3P_MODE=$MODE BASE_CHECKPOINT_PATH=$CK OA_TASK_BALANCE="${ROLL_BALANCE:-uniform,roll=0.5}" RJ_IDM_P=""
OA_TASK_BALANCE=${OA_TASK_BALANCE/roll=1.0/roll=0.95}   # the loader needs a share below 1
export NPROC_PER_NODE=${NPROC_PER_NODE:-4} GBS=${GBS:-32} GRAD_ACCUM=1 PYTORCH_ALLOC_CONF=expandable_segments:True
X="scheduler.warm_up_steps=[200] checkpoint.keys_to_skip_loading=[net_ema.,lora_] model.config.lora_enabled=True"
case $M in
  idm) export RJ_ROLL_MODES=idm=1 MAX_ITER=${MAX_ITER:-10000} SAVE_ITER=${SAVE_ITER:-5000}
       X="$X model.config.lora_rank=64 model.config.lora_alpha=64 model.config.lora_target_modules=c3_action optimizer.lr=5e-5 optimizer.keys_to_select=[lora_,action2llm,llm2action,action_modality_embed]" ;;
  rgbdrop) export RJ_ROLL_MODES=rgbdrop=1 RJ_RGBDROP=$DROP MAX_ITER=${MAX_ITER:-1000} SAVE_ITER=${SAVE_ITER:-500}
       X="$X model.config.lora_rank=32 model.config.lora_alpha=32 model.config.lora_target_modules=c3_rgb_action optimizer.lr=1e-4 optimizer.keys_to_select=[lora_]" ;;
  *) echo "bad method $M"; exit 1 ;;
esac
export EXTRA_TAIL_OVERRIDES="$X ${MORE:-}"
export RUN_NAME=${RUN_NAME:-c3edge_s1229_${MODE}_${M}_b32_$((MAX_ITER / 1000))k}
echo "c3 fine-tune $MODE $M from $CK index=$OA_INDEX run=$RUN_NAME host=$(hostname) part=${SLURM_JOB_PARTITION:-} $(date -Is)"
[ $MODE = rgbonly ] || $PWD/.venv/bin/python rj/check_openarm_render.py $OA_INDEX || exit 1
bash rj/train_c3policy.sh
[ -d $RR/$RUN_NAME/checkpoints/iter_$(printf %09d $MAX_ITER) ] && echo "C3FT_TRAINED $RUN_NAME $(date -Is)" || { echo "C3FT_FAILED $RUN_NAME"; exit 1; }
