#!/bin/bash
# rj17 12-16 (user: inverse dynamics = "영상하고 action mapping"): rollouts with an EMPTY caption, per sample (p 0.5)
# inverse_dynamics (clip clean, GT action supervised) or video only (policy, action loss off); index oa_v5sq20s${DAY}i{n,o}.
#   rj/train_idm_bs.sbatch <norender|oursie> lora [day=1215] [max_iter=10000] [task balance=uniform,roll=0.5] [RJ_IDM_P] [RJ_LOG_EVERY=1000] [RJ_ROLL_MODES e.g. idm=1,render_gt=1,rgb_gt=1] [save_iter=5000]
#   smoke: ... oursie lora 1215 300 uniform,roll=1.0 0.5   (all windows rollouts -> some micro-batches are all-IDM)
# rj16 12-16 (user: "2번 지금 당장 올려줘" + "instruction 안주는것도 먼저해보고"): same as train_vidonly_bs.sbatch but the
# rollouts carry an EMPTY caption (index oa_v5sq20s${DAY}e{n,o}); GT-action forward dynamics is impossible here (one-way backbone).
# rj15 12-16 (user: VLAW-style "영상으로만 world model을 고치는 데" -> "이걸로도 해볼래?"): own rollouts VIDEO ONLY
# (index oa_v5sq20s${DAY}w{n,o}: same episodes as a, act_loss_off) -> only LoRA makes sense (dit freezes the video backbone).
#SBATCH --nodes=1
#SBATCH --gpus=4
#SBATCH --requeue
#SBATCH --exclude=worker-node100,worker-node1000
# rj14 12-15 (user: "자기껄로하는데 LoRA나 IP-Adapter 같은거나 RoboTTT같은걸로 해서 전부 말고 일부만 10k 학습시키는걸로 해보자"):
# 12-15 21:20 user ("이걸로 해봐" + the 12-15 bundle): same, with the 12-15 own rollouts (DAY=1215: index oa_v5sq20s1215a{n,o}
# = 7412 sim + 45 rgb-only / 42 rgb+render own rollouts, all 20 s timeouts, own actions)
# partial fine-tune of a sim-only 60k run on sim + ITS OWN real rollouts, 10k iterations, warm start from that run's 60k (net only, not the EMA).
#   rj/train_peft_day_bs.sbatch <norender | oursie> <lora | dit> [day=1215]
#   lora: LoRA r32 / alpha 32 on the gen-tower attention + the action DiT attention and MLP; everything else frozen; lr 1e-4
#   dit : backbone frozen, the whole action DiT trains (model.config.action_expert.train_backbone=False); lr 5e-5
# Rollouts get 50 % of the windows (OA_TASK_BALANCE uniform,roll=0.5). GBS 32 = 4 x 8, warm-up 200, checkpoint 5k / 10k.
set -uo pipefail
mkdir -p -- "${CODE_OUTPUT_DIR:-/tmp}"
V=/rlwrld-unified-checkpoints/minyoung/vwam; cd $V/vwam_rj18
VAR=${1:?norender|oursie}; M=${2:?lora|dit}; DAY=${3:-1215}
case $VAR in norender) T=n ;; oursie) T=o ;; *) echo "bad variant $VAR"; exit 1 ;; esac
RR=$V/rj_runs/cosmos3_action_expert/action_expert
SRC=oa_v5sq20_${VAR}_rel_b32_60k; CK=$RR/$SRC/checkpoints/iter_000060000
[ -d $CK/model ] || { echo "no checkpoint $CK"; exit 1; }
export OA_INDEX=$V/openarm_index/oa_v5sq20s${DAY}i$T.json
[ -f ${OA_INDEX%.json}_hand.npz ] || { echo "no ${OA_INDEX%.json}_hand.npz (index prep)"; exit 1; }
export RJ_VARIANT=$VAR BASE_CHECKPOINT_PATH=$CK OA_TASK_BALANCE="${5:-uniform,roll=0.5}" RJ_IDM_P="${6:-}" RJ_LOG_EVERY="${7:-1000}" RJ_ROLL_MODES="${8:-}"
export NPROC_PER_NODE=4 GBS=32 GRAD_ACCUM=1 MAX_ITER=${4:-10000} SAVE_ITER=${9:-5000}
export PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-expandable_segments:True}
# rj17 12-17: max_iter a multiple of 1000 -> _b32_<k>k (user "이번엔 1k만"), else the smoke name
MI=${4:-10000}; if [ $((MI % 1000)) = 0 ]; then KS=$((MI / 1000))k; else KS=10k; fi
export RUN_NAME=oa_s${DAY}i${T}_${VAR}_${M}_b32_${KS}${8:+_rm$(echo $8 | tr -d '=,_.')}; [ $((MI % 1000)) != 0 ] && RUN_NAME=${RUN_NAME}_smoke${4}${7:+_log$7}
X="scheduler.warm_up_steps=[200] checkpoint.keys_to_skip_loading=[net_ema.,lora_]"
case $M in
  lora) X="$X model.config.lora_enabled=True model.config.lora_rank=32 model.config.lora_alpha=32 model.config.lora_target_modules=rj_gen_attn_dit optimizer.lr=1e-4" ;;
  dit)  X="$X model.config.action_expert.train_backbone=False" ;;
  *) echo "bad method $M"; exit 1 ;;
esac
export EXTRA_TAIL_OVERRIDES="$X"
echo "peft $M $VAR from $SRC index=$OA_INDEX balance=$OA_TASK_BALANCE run=$RUN_NAME host=$(hostname) gpus=${CUDA_VISIBLE_DEVICES:-} part=${SLURM_JOB_PARTITION:-} $(date -Is)"
if [ "$VAR" != norender ]; then $PWD/.venv/bin/python rj/check_openarm_render.py $OA_INDEX || exit 1; fi
bash rj/train_openarm.sh
[ -d $RR/$RUN_NAME/checkpoints/iter_$(printf %09d ${4:-10000}) ] && echo "PEFT_TRAINED $RUN_NAME $(date -Is)" || { echo "PEFT_TRAIN_FAILED $RUN_NAME"; exit 1; }
