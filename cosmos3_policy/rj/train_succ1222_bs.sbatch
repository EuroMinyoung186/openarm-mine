#!/bin/bash
#SBATCH --nodes=1
#SBATCH --gpus=4
#SBATCH --requeue
#SBATCH --exclude=worker-node100,worker-node1000
# rj19 12-28 (user "저기서 써서 1k 빠르게 돌리자"): train_succ_bs.sbatch for the 12-22 successes (index oa_s1222succ_<label>), plus the
#   method rgblora = the LoRA of the rgb dropout runs (preset rj_gen_attn_dit_rgb: delta on the rgb tokens only + action-DiT LoRA).
# rj18 12-20 (user: "어제 success case 있잖아 해당 데이터들로만 또 1k 돌려볼까 더 얹어서", "모델에 맞게",
# "success case는 모두 학습하게"): continue a 12-19 deployed model on ITS OWN 12-19 real successes only, 1k.
#   index oa_s1219succ_<label> (mk_succ_index.py): success episodes, task caption, own actions, no rollout_mix
#   -> plain policy samples (rgb + render future denoised, action supervised). Same method as the source run
#   (lora: rj_gen_attn_dit r32 lr 1e-4 / dit: backbone frozen lr default), warm start = the source checkpoint
#   INCLUDING its LoRA weights (only net_ema. skipped). GBS 32 = 4 x 8, warm-up 200.
#   rj/train_succ1222_bs.sbatch <label> <src run> <src iter> <lora|rgblora|dit> [max_iter=1000] [save_iter=1000]
set -uo pipefail
mkdir -p -- "${CODE_OUTPUT_DIR:-/tmp}"
V=/rlwrld-unified-checkpoints/minyoung/vwam; cd $V/vwam_rj19
LB=${1:?label}; SR=${2:?src run}; SI=${3:?src iter}; M=${4:?lora|rgblora|dit}; MI=${5:-1000}; SV=${6:-1000}
VAR=oursie; RR=$V/rj_runs/cosmos3_action_expert/action_expert
CK=$RR/$SR/checkpoints/iter_$(printf %09d $SI)
[ -d $CK/model ] || { echo "no checkpoint $CK"; exit 1; }
export OA_INDEX=$V/openarm_index/oa_s1222succ_${LB}.json
[ -f ${OA_INDEX%.json}_hand.npz ] || { echo "no ${OA_INDEX%.json}_hand.npz (index prep)"; exit 1; }
export RJ_VARIANT=$VAR BASE_CHECKPOINT_PATH=$CK OA_TASK_BALANCE=uniform RJ_IDM_P="" RJ_ROLL_MODES="" RJ_LOG_EVERY=100
export NPROC_PER_NODE=${NPROC_PER_NODE:-4} GBS=${GBS:-32} GRAD_ACCUM=1 MAX_ITER=$MI SAVE_ITER=$SV
export PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-expandable_segments:True}
if [ $((MI % 1000)) = 0 ]; then KS=$((MI / 1000))k; else KS=smoke$MI; fi
export RUN_NAME=oa_s1222succ_${LB}_p${KS}
X="scheduler.warm_up_steps=[200] checkpoint.keys_to_skip_loading=[net_ema.]"
case $M in
  lora) X="$X model.config.lora_enabled=True model.config.lora_rank=32 model.config.lora_alpha=32 model.config.lora_target_modules=rj_gen_attn_dit optimizer.lr=1e-4" ;;
  rgblora) X="$X model.config.lora_enabled=True model.config.lora_rank=32 model.config.lora_alpha=32 model.config.lora_target_modules=rj_gen_attn_dit_rgb optimizer.lr=1e-4" ;;
  dit)  X="$X model.config.action_expert.train_backbone=False" ;;
  *) echo "bad method $M"; exit 1 ;;
esac
export EXTRA_TAIL_OVERRIDES="$X"
echo "succ $M $LB from $SR iter $SI index=$OA_INDEX run=$RUN_NAME max_iter=$MI host=$(hostname) part=${SLURM_JOB_PARTITION:-} $(date -Is)"
$PWD/.venv/bin/python rj/check_openarm_render.py $OA_INDEX || exit 1
bash rj/train_openarm.sh
[ -d $RR/$RUN_NAME/checkpoints/iter_$(printf %09d $MI) ] && echo "SUCC_TRAINED $RUN_NAME $(date -Is)" || { echo "SUCC_TRAIN_FAILED $RUN_NAME"; exit 1; }
