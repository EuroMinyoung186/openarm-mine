#!/usr/bin/env bash
# rj 12-28 (user "cosmos 3"): official Cosmos3 policy on Cosmos3-Edge on OpenArm sim, C3P_MODE=renderrgbcur|renderonly|rgbrender|rgbonly (what the action reads).
# NPROC_PER_NODE (4) GBS (32) GRAD_ACCUM (1) MAX_ITER (60000) SAVE_ITER (5000) RUN_NAME; SMOKE=1: heads only, 1 GPU.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
V=/rlwrld-unified-checkpoints/minyoung/vwam; source $V/env.sh; export PATH="$PWD/.venv/bin:$PATH"
export C3P_MODE=${C3P_MODE:-renderonly} OA_INDEX=${OA_INDEX:-$V/openarm_index/oa_v5sq20.json} OA_CRITICAL_PHASE=${OA_CRITICAL_PHASE:-1} OA_TASK_BALANCE=${OA_TASK_BALANCE:-uniform}
[[ -f $OA_INDEX && -f ${OA_INDEX%.json}_hand.npz ]] || { echo "no $OA_INDEX / _hand.npz"; exit 2; }
export C3P_SIZE=${C3P_SIZE:-edge} BASE_CHECKPOINT_PATH=${BASE_CHECKPOINT_PATH:-examples/checkpoints/Cosmos3-Edge} WAN_VAE_PATH=examples/checkpoints/wan22_vae/Wan2.2_VAE.pth TCMALLOC=${TCMALLOC:-1}
[[ -n "${SLURM_JOB_ID:-}" ]] && export MASTER_PORT="${MASTER_PORT:-$(( 20000 + SLURM_JOB_ID % 30000 ))}"
SMOKE=${SMOKE:-0}; [[ $SMOKE == 1 ]] && { NPROC_PER_NODE=1; GBS=${GBS:-2}; MAX_ITER=${MAX_ITER:-8}; SAVE_ITER=1000000; }
export NPROC_PER_NODE=${NPROC_PER_NODE:-4}; GBS=${GBS:-32}; GRAD_ACCUM=${GRAD_ACCUM:-1}; MAX_ITER=${MAX_ITER:-60000}; SAVE_ITER=${SAVE_ITER:-5000}
PER_RANK=$(( GBS / NPROC_PER_NODE / GRAD_ACCUM )); export C3P_PER_RANK=$PER_RANK
export COSMOS_VAE_AOT_CACHE_DIR=${COSMOS_VAE_AOT_CACHE_DIR:-$V/aot_cache}; mkdir -p $COSMOS_VAE_AOT_CACHE_DIR  # VAE packages shared between runs
TAG=$(basename $OA_INDEX .json); TAG=${TAG#oa_}
RUN_NAME=${RUN_NAME:-c3edge_${TAG}_${C3P_MODE}_b${GBS}_$(( MAX_ITER / 1000 ))k}
export OUTPUT_ROOT=${OUTPUT_ROOT:-$V/rj_runs}
LATEST=$OUTPUT_ROOT/cosmos3_policy/openarm/$RUN_NAME/checkpoints/latest_checkpoint.txt
VWAM_RESUME_ITER=0; [[ -f $LATEST ]] && VWAM_RESUME_ITER=$(tr -cd '0-9' < $LATEST | sed 's/^0*//'); export VWAM_RESUME_ITER=${VWAM_RESUME_ITER:-0}
TOML_FILE=examples/toml/sft_config/action_policy_openarm_rj.toml
TAIL_OVERRIDES=( "model.config.diffusion_expert_config.enable_fps_modulation=True" "model.config.tokenizer.encode_exact_durations=[9]"
  "dataloader_train.max_samples_per_batch=$PER_RANK" "trainer.grad_accum_iter=$GRAD_ACCUM" "trainer.max_iter=$MAX_ITER"
  "scheduler.cycle_lengths=[$MAX_ITER]" "checkpoint.save_iter=$SAVE_ITER" "job.name=$RUN_NAME" )
[[ $SMOKE == 1 ]] && TAIL_OVERRIDES+=( "optimizer.keys_to_select=[action2llm,llm2action,action_modality_embed$([[ $C3P_MODE != rgbonly ]] && echo ,rj_render_item_embed)]" "model.config.ema.enabled=False" "trainer.logging_iter=1" "scheduler.warm_up_steps=[0]" )
TAIL_OVERRIDES+=( ${EXTRA_TAIL_OVERRIDES:-} )
LOG_FILENAME=${RUN_NAME}_$(date -u +%Y%m%dT%H%M%SZ).log
echo "[c3p] mode=$C3P_MODE $OA_INDEX balance=$OA_TASK_BALANCE critical=$OA_CRITICAL_PHASE run=$RUN_NAME GBS $GBS = $NPROC_PER_NODE x $PER_RANK x GA $GRAD_ACCUM iters $MAX_ITER save $SAVE_ITER resume $VWAM_RESUME_ITER"
source examples/_sft_launcher_common.sh
