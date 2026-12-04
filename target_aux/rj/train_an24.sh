#!/usr/bin/env bash
# rj (render-joint, 2026-11-20): Video-WAM Base WAM (MoT) on an24 with flux3a's robot render stream.
#
#   RJ_VARIANT=ours|both|rgbgt|norender  (default ours; see the experiment file)
#   NPROC_PER_NODE (4)  GBS (64)  GRAD_ACCUM (1)  MAX_ITER (60000)  SAVE_ITER (5000)  RUN_NAME (an24_rj_<variant>_b<GBS>_<len>)
#   SMOKE=1: frozen backbone (only the ActionDiT trains, fits one 80 GB GPU), GBS 2, 20 iterations, no saving
#   OUTPUT_ROOT (default /rlwrld-unified-checkpoints/minyoung/vwam/rj_runs -- not the home: its quota fills up)
#
# Usage (from the clone root, inside a GPU allocation or job):  RJ_VARIANT=ours bash rj/train_an24.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
_die() { echo "[rj] FATAL: $*" >&2; exit 2; }

export RJ_VARIANT="${RJ_VARIANT:-ours}"
case "$RJ_VARIANT" in ours | both | rgbgt | norender) ;; *) _die "RJ_VARIANT=$RJ_VARIANT" ;; esac
V=/rlwrld-unified-checkpoints/minyoung/vwam
source "$V/env.sh"   # HF_HOME, HF_TOKEN_PATH, LD_LIBRARY_PATH=, PATH with uvx
export PATH="$PWD/.venv/bin:$PATH"   # torchrun / python of the repo venv (symlink to ~/RLDX-2-VWAM/.venv)
export AN24_ROOT="${AN24_ROOT:-/rlwrld-unified-checkpoints/minyoung/sim_replay_ancam320}"
[[ -f "$AN24_ROOT/index/an24.json" ]] || _die "no an24 index under AN24_ROOT=$AN24_ROOT"
export BASE_CHECKPOINT_PATH="${BASE_CHECKPOINT_PATH:-examples/checkpoints/Cosmos3-Nano}"
export WAN_VAE_PATH="${WAN_VAE_PATH:-examples/checkpoints/wan22_vae/Wan2.2_VAE.pth}"
export TCMALLOC="${TCMALLOC:-1}"

SMOKE="${SMOKE:-0}"
if [[ "$SMOKE" == 1 ]]; then
    NPROC_PER_NODE="${NPROC_PER_NODE:-1}"; GBS="${GBS:-2}"; MAX_ITER="${MAX_ITER:-20}"; SAVE_ITER="${SAVE_ITER:-1000000}"
fi
NPROC_PER_NODE="${NPROC_PER_NODE:-4}"
GBS="${GBS:-64}"
GRAD_ACCUM="${GRAD_ACCUM:-1}"
MAX_ITER="${MAX_ITER:-60000}"
SAVE_ITER="${SAVE_ITER:-5000}"
WORLD=$(( NPROC_PER_NODE * ${NNODES:-1} ))
(( GBS % (WORLD * GRAD_ACCUM) == 0 )) || _die "GBS=$GBS not divisible by ranks x GA = $WORLD x $GRAD_ACCUM"
PER_RANK=$(( GBS / WORLD / GRAD_ACCUM ))
if (( MAX_ITER % 1000 == 0 )); then LEN="$(( MAX_ITER / 1000 ))k"; else LEN="${MAX_ITER}it"; fi
RUN_NAME="${RUN_NAME:-an24_rj_${RJ_VARIANT}_b${GBS}_${LEN}$([[ $SMOKE == 1 ]] && echo _smoke)}"
CHUNK="${AN24_CHUNK_LENGTH:-32}"; RATIO="${AN24_ACTION_VIDEO_FREQ_RATIO:-4}"
CLIP_FRAMES=$(( CHUNK / RATIO + 1 ))

export OUTPUT_ROOT="${OUTPUT_ROOT:-$V/rj_runs}"   # _sft_launcher_common: logs in $OUTPUT_ROOT/logs, runs under it
LATEST="$OUTPUT_ROOT/cosmos3_action_expert/action_expert/$RUN_NAME/checkpoints/latest_checkpoint.txt"
VWAM_RESUME_ITER=0
[[ -f "$LATEST" ]] && VWAM_RESUME_ITER="$(tr -cd '0-9' < "$LATEST" | sed 's/^0*//')"
export VWAM_RESUME_ITER="${VWAM_RESUME_ITER:-0}"

TOML_FILE=examples/toml/sft_config/action_expert_an24_rj_4gpu_b64.toml
TAIL_OVERRIDES=(
    "model.config.diffusion_expert_config.enable_fps_modulation=True"
    "model.config.tokenizer.encode_exact_durations=[${CLIP_FRAMES}]"
    "dataloader_train.max_samples_per_batch=${PER_RANK}"
    "trainer.grad_accum_iter=${GRAD_ACCUM}"
    "trainer.max_iter=${MAX_ITER}"
    "scheduler.cycle_lengths=[${MAX_ITER}]"
    "checkpoint.save_iter=${SAVE_ITER}"
    "job.name=${RUN_NAME}"
    "model.config.action_expert.init=scratch"
    "model.config.rectified_flow_training_config.independent_action_schedule=False"
    "model.config.action_expert.dropout=0.0"
    "model.config.action_expert.image_aug_hue_on_gpu=False"
    "model.config.action_expert.image_color_jitter_on_gpu=False"
)
[[ "$SMOKE" == 1 ]] && TAIL_OVERRIDES+=( "model.config.action_expert.train_backbone=False" "trainer.logging_iter=1" )
TAIL_OVERRIDES+=( ${EXTRA_TAIL_OVERRIDES:-} )
LOG_FILENAME="${LOG_FILENAME:-${RUN_NAME}_$(date -u +%Y%m%dT%H%M%SZ).log}"

echo "[rj] variant=${RJ_VARIANT} run=${RUN_NAME} | GBS ${GBS} = ${WORLD} x ${PER_RANK} x GA ${GRAD_ACCUM} | iters ${MAX_ITER} save ${SAVE_ITER} | clip ${CLIP_FRAMES} frames, chunk ${CHUNK} | resume ${VWAM_RESUME_ITER} | out ${OUTPUT_ROOT}"
[[ "${RJ_DRY_RUN:-0}" == 1 ]] && { printf '  %s\n' "${TAIL_OVERRIDES[@]}"; exit 0; }
source examples/_sft_launcher_common.sh
