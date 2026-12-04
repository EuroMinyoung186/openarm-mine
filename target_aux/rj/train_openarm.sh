#!/usr/bin/env bash
# rj (2026-11-22): Video-WAM Base WAM (MoT) on OpenArm (28-D) -- the user's six RLDX-2 runs:
#   OA_INDEX = .../openarm_index/oa_sim.json | oa_sim_v3.json        (data: sim only | sim + teleop v3)
#   RJ_VARIANT = norender (rgb only) | ours (rgb + render) | rgbcur (rgb current frame + render)   [both | rgbgt too]
#   NPROC_PER_NODE (4)  GBS (64)  GRAD_ACCUM (1)  MAX_ITER (60000)  SAVE_ITER (5000)  RUN_NAME (oa_<data>_<variant>_b<GBS>_<len>)
#   SMOKE=1: frozen backbone (only the ActionDiT trains, fits one 80 GB GPU), GBS 2, 20 iterations, no saving
#   OUTPUT_ROOT (default /rlwrld-unified-checkpoints/minyoung/vwam/rj_runs -- not the home: its quota fills up)
# Usage (from the clone root, inside a GPU allocation or job):  OA_INDEX=... RJ_VARIANT=ours bash rj/train_openarm.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
_die() { echo "[rj] FATAL: $*" >&2; exit 2; }

export RJ_VARIANT="${RJ_VARIANT:-ours}"
case "$RJ_VARIANT" in norender | ours | rgbcur | both | rgbgt | oursie | rgbcurie) ;; *) _die "RJ_VARIANT=$RJ_VARIANT" ;; esac
V=/rlwrld-unified-checkpoints/minyoung/vwam
source "$V/env.sh"   # HF_HOME, HF_TOKEN_PATH, LD_LIBRARY_PATH=, PATH with uvx
export PATH="$PWD/.venv/bin:$PATH"   # torchrun / python of the repo venv (symlink to ~/RLDX-2-VWAM/.venv)
export OA_INDEX="${OA_INDEX:-$V/openarm_index/oa_sim.json}"
# rj 11-26: this worktree (vwam_rj2) is the release-2026-11 (no long video) branch; OA_RECIPE=rel2611 (default here)
# switches on its recipe: ActionDiT 30 blocks, the action's own sigma, detach_backbone_kv, critical-phase density
# from the hands (needs <index>_hand.npz, rj/rel2611/prep_openarm_hand.py), task balance (OA_TASK_BALANCE).
OA_RECIPE="${OA_RECIPE:-rel2611}"
case "$OA_RECIPE" in rel2611 | ref) ;; *) _die "OA_RECIPE=$OA_RECIPE (rel2611 | ref)" ;; esac
if [[ "$OA_RECIPE" == rel2611 ]]; then
    export OA_CRITICAL_PHASE="${OA_CRITICAL_PHASE:-1}" OA_TASK_BALANCE="${OA_TASK_BALANCE:-off}"
    [[ "$OA_CRITICAL_PHASE" == 0 || -f "${OA_INDEX%.json}_hand.npz" ]] \
        || _die "OA_CRITICAL_PHASE=1 needs ${OA_INDEX%.json}_hand.npz (rj/rel2611/prep_openarm_hand.py)"
fi
[[ -f "$OA_INDEX" ]] || _die "no index OA_INDEX=$OA_INDEX (rj/prep_openarm_index.py)"
DATA_TAG="$(basename "$OA_INDEX" .json)"; DATA_TAG="${DATA_TAG#oa_}"
export BASE_CHECKPOINT_PATH="${BASE_CHECKPOINT_PATH:-examples/checkpoints/Cosmos3-Nano}"
export WAN_VAE_PATH="${WAN_VAE_PATH:-examples/checkpoints/wan22_vae/Wan2.2_VAE.pth}"
export TCMALLOC="${TCMALLOC:-1}"
# 11-23: two runs on one node both took the launcher default 50012 -> EADDRINUSE; one port per Slurm job
[[ -n "${SLURM_JOB_ID:-}" ]] && export MASTER_PORT="${MASTER_PORT:-$(( 20000 + SLURM_JOB_ID % 30000 ))}"

SMOKE="${SMOKE:-0}"
if [[ "$SMOKE" == 1 ]]; then
    NPROC_PER_NODE="${NPROC_PER_NODE:-1}"; GBS="${GBS:-2}"; MAX_ITER="${MAX_ITER:-20}"; SAVE_ITER="${SAVE_ITER:-1000000}"
fi
NPROC_PER_NODE="${NPROC_PER_NODE:-4}"
GBS="${GBS:-64}"
GRAD_ACCUM="${GRAD_ACCUM:-1}"
MAX_ITER="${MAX_ITER:-60000}"
SAVE_ITER="${SAVE_ITER:-10000}"   # user 11-22: 60k full FT, a checkpoint every 10k
WORLD=$(( NPROC_PER_NODE * ${NNODES:-1} ))
(( GBS % (WORLD * GRAD_ACCUM) == 0 )) || _die "GBS=$GBS not divisible by ranks x GA = $WORLD x $GRAD_ACCUM"
PER_RANK=$(( GBS / WORLD / GRAD_ACCUM ))
if (( MAX_ITER % 1000 == 0 )); then LEN="$(( MAX_ITER / 1000 ))k"; else LEN="${MAX_ITER}it"; fi
# rj 11-30 vwam_rj3: RJ_RUN_TAG (reason | tgt) keeps the reasoner / target-aux runs out of the plain runs' folders
RUN_NAME="${RUN_NAME:-oa_${DATA_TAG}_${RJ_VARIANT}${RJ_RUN_TAG:+_$RJ_RUN_TAG}$([[ $OA_RECIPE == rel2611 ]] && echo _rel)_b${GBS}_${LEN}$([[ $SMOKE == 1 ]] && echo _smoke)}"
CHUNK="${OA_CHUNK_LENGTH:-32}"; RATIO="${OA_ACTION_VIDEO_FREQ_RATIO:-4}"
CLIP_FRAMES=$(( CHUNK / RATIO + 1 ))
DURATIONS="[${CLIP_FRAMES}]"
[[ "$RJ_VARIANT" == rgbcur* ]] && DURATIONS="[${CLIP_FRAMES},1]"   # the one-frame rgb item is encoded as is (no pad)

export OUTPUT_ROOT="${OUTPUT_ROOT:-$V/rj_runs}"
LATEST="$OUTPUT_ROOT/cosmos3_action_expert/action_expert/$RUN_NAME/checkpoints/latest_checkpoint.txt"
VWAM_RESUME_ITER=0
[[ -f "$LATEST" ]] && VWAM_RESUME_ITER="$(tr -cd '0-9' < "$LATEST" | sed 's/^0*//')"
export VWAM_RESUME_ITER="${VWAM_RESUME_ITER:-0}"

TOML_FILE=examples/toml/sft_config/action_expert_openarm_rj_4gpu_b64.toml
TAIL_OVERRIDES=(
    "model.config.diffusion_expert_config.enable_fps_modulation=True"
    "model.config.tokenizer.encode_exact_durations=${DURATIONS}"
    "dataloader_train.max_samples_per_batch=${PER_RANK}"
    "trainer.grad_accum_iter=${GRAD_ACCUM}"
    "trainer.max_iter=${MAX_ITER}"
    "scheduler.cycle_lengths=[${MAX_ITER}]"
    "checkpoint.save_iter=${SAVE_ITER}"
    "job.name=${RUN_NAME}"
    "model.config.action_expert.init=scratch"
    "model.config.rectified_flow_training_config.independent_action_schedule=$([[ $OA_RECIPE == rel2611 ]] && echo True || echo False)"
    "model.config.action_expert.dropout=0.0"
    "model.config.action_expert.image_aug_hue_on_gpu=False"
    "model.config.action_expert.image_color_jitter_on_gpu=False"
    # 11-23: the RoboDojo plate turns on the und K/V cache, exact only for a frozen und tower; the 60k full FT run
    # died at iteration ~60 on its capture check ("a prompt's und K/V differed between batches") -> off, as RoboTwin
    "model.config.cache_frozen_und_kv=False"
)
[[ "$OA_RECIPE" == rel2611 ]] && TAIL_OVERRIDES+=(
    "model.config.action_expert.detach_backbone_kv=True"
    "model.config.action_expert.num_layers=${OA_ACTION_LAYERS:-30}"
)
[[ "$SMOKE" == 1 ]] && TAIL_OVERRIDES+=( "model.config.action_expert.train_backbone=False" "trainer.logging_iter=1" )
TAIL_OVERRIDES+=( ${EXTRA_TAIL_OVERRIDES:-} )
LOG_FILENAME="${LOG_FILENAME:-${RUN_NAME}_$(date -u +%Y%m%dT%H%M%SZ).log}"

echo "[rj] openarm data=${DATA_TAG} (${OA_INDEX}) variant=${RJ_VARIANT} recipe=${OA_RECIPE} critical_phase=${OA_CRITICAL_PHASE:-0} task_balance=${OA_TASK_BALANCE:-off} run=${RUN_NAME} | GBS ${GBS} = ${WORLD} x ${PER_RANK} x GA ${GRAD_ACCUM} | iters ${MAX_ITER} save ${SAVE_ITER} | clip ${CLIP_FRAMES} frames, durations ${DURATIONS} | resume ${VWAM_RESUME_ITER} | out ${OUTPUT_ROOT}"
[[ "${RJ_DRY_RUN:-0}" == 1 ]] && { printf '  %s\n' "${TAIL_OVERRIDES[@]}"; exit 0; }
source examples/_sft_launcher_common.sh
