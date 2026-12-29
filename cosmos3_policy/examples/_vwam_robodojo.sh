#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

# Body of the Video-WAM RoboDojo launcher, launch_vwam_robodojo.sh (sourced, not run directly), and of the RoboTwin 2.0
# one: _vwam_robotwin.sh sets RoboTwin's data facts and sources this file. A run is one arm, optionally changed knob by
# knob:
#   base_wam        Base WAM (MoT): the RoboCasa Base WAM (MoT) of _vwam_robocasa.sh on this data: the MoT expert
#                   trained from scratch, no dropout, action sigma = video sigma; plus the conditioning frame's joint
#                   state as one clean action row, and InternW0-Delta's colour jitter in place of FRED's augmentation
# Base WAM + FRED is RoboCasa only for now: VWAM_HISTORY and VWAM_FRED_SD are refused here.
# Entry points: vwam/train.sh (a config file with recipe.benchmark robodojo) and launch_vwam_robodojo.sh (VWAM_ARM). The
# arm trains on toml/sft_config/action_expert_robodojo_h32_latent2_sharedsched_4gpu_b64_60k.toml with the overrides and
# dataset env set here. docs/vwam/recipes.md defines the arm and every knob.
#
# Knobs replace the arm's value; a run that changes any of them must set its own RUN_NAME:
#   VWAM_INIT interp_from_gen|scratch   VWAM_DROPOUT <float>   VWAM_ACTION_SCHEDULE shared|independent
#   VWAM_CAPTURE_SIGMA none|1.0   VWAM_CAPTURE_GRAD 0|1   VWAM_DETACH_KV 0|1
#   VWAM_IMAGE_AUG color_jitter|moderate_allview|none   VWAM_HUE_ON_GPU 0|1 (acts with moderate_allview)
#   VWAM_JITTER_ON_GPU 0|1 (acts with color_jitter)   VWAM_STATE_PREFIX 0|1
# Options on top of the arm (off by default; listed in the knob summary only when set):
#   VWAM_VIDEO_CHUNK_LENGTH <steps> (RoboDojo only: the native steps the video clip covers, default the action chunk;
#   64 = a 17-frame clip, 1 conditioning + 4 future latents, against the same 32 actions)
#   VWAM_ACTION_VISIBLE_LATENTS all|<n> (the action reads only the first n latents of the clip, the conditioning one
#   included; the later ones are still denoised and trained by the video loss; refused when it hides nothing)
#   VWAM_ACTION_LAYERS <blocks> (1 to 36: the ActionDiT's blocks, block j reading backbone layer j, so the deepest
#   backbone layers go unread; they still run for the video)
#   VWAM_CRITICAL_PHASE_SAMPLING 0|1 (RoboDojo only: windows around each gripper's open / close transitions drawn more
#   often)   VWAM_TASK_BALANCE off|uniform (RoboDojo only: every task's episodes repeated to equal expected windows)
#   VWAM_SEED <int> (the training seed, default the experiment's 42: trainer.seed, from which each rank seeds the RNGs of
#   the ActionDiT's init, the noise and timestep draws and its loader workers' augmentation, and the stream's
#   episode_shuffle_seed, its episode order and sampling draws; the train/val split and the normalization stats keep theirs)
#
# Plate: GBS = NPROC_PER_NODE x NNODES x per-rank clips x GRAD_ACCUM; the per-rank count is derived. GBS 64:
#   base_wam       H200 x4: 16/rank, GA 1     H100 x8: 8/rank, GA 1
#
# Required env: ROBODOJO_ROOT (RoboDojo_lerobot_v30_video LeRobot v3.0 dir: meta/, data/, videos/).
# Optional env: NPROC_PER_NODE (4), NNODES (1; with NODE_RANK / MASTER_ADDR as torchrun takes them), GBS (64),
#   GRAD_ACCUM (1), MAX_ITER (60000), SAVE_ITER (15000),
#   RUN_NAME (job.name; default vwam_robodojo_<arm>_<init>_b<GBS>_<k>k, or _<n>it when MAX_ITER is not a multiple of 1000),
#   BASE_CHECKPOINT_PATH (examples/checkpoints/Cosmos3-Nano), WAN_VAE_PATH, OUTPUT_ROOT, MASTER_PORT,
#   ROBODOJO_VIDEO_BACKEND (torchcodec; pyav decodes the same AV1 files), ROBODOJO_TASKS (a comma-separated task
#   subset; needs RUN_NAME), VWAM_WANDB (auto | online | offline | disabled; auto = online with WANDB_API_KEY or a
#   ~/.netrc login whose server answers, else disabled), EXTRA_TAIL_OVERRIDES (appended last; needs RUN_NAME),
#   VWAM_DRY_RUN=1 (print the resolved arm, knobs, env and overrides, then exit without training),
#   TCMALLOC (1: preload tcmalloc_minimal into the ranks and their loader workers, TCMALLOC_LIB its path; 0: glibc
#   malloc). Throughput switches that change no recipe value (UPSTREAM.md, "Throughput patches") are environment
#   variables passed through to the ranks, e.g. COSMOS_BATCHED_GLUE=0; they do not need RUN_NAME.

set -uo pipefail
_vwam_die() { echo "[vwam] FATAL: $*" >&2; exit 2; }

# The data: RoboDojo unless _vwam_robotwin.sh set RoboTwin's facts before sourcing this body.
_VWAM_BENCH="${_VWAM_BENCH:-robodojo}"    # run-name prefix
_VWAM_ENV="${_VWAM_ENV:-ROBODOJO}"        # prefix of the env the experiment reads: <ENV>_ROOT, <ENV>_CHUNK_LENGTH, ...
_VWAM_TITLE="${_VWAM_TITLE:-RoboDojo}"
_VWAM_DATA="${_VWAM_DATA:-RoboDojo_lerobot_v30_video}"
_VWAM_TOML="${_VWAM_TOML:-examples/toml/sft_config/action_expert_robodojo_h32_latent2_sharedsched_4gpu_b64_60k.toml}"
# Temporal layout: chunk actions at the native rate against every ratio-th frame (32 at 25 Hz, every 4th frame).
_VWAM_CHUNK="${_VWAM_CHUNK:-32}"
_VWAM_RATIO="${_VWAM_RATIO:-4}"

VWAM_ARM="${VWAM_ARM:-base_wam}"
_a_init=scratch _a_dropout=0.0 _a_action_schedule=shared _a_capture_sigma=none _a_capture_grad=0 _a_detach_kv=0
_a_image_aug=color_jitter _a_hue_on_gpu=1 _a_jitter_on_gpu=1 _a_state_prefix=1
case "$VWAM_ARM" in
    base_wam) ;;
    base_wam_fred) _vwam_die "VWAM_ARM=base_wam_fred: FRED's history and self-distillation are RoboCasa only for now (${_VWAM_TITLE}: base_wam)" ;;
    *) _vwam_die "unknown VWAM_ARM '${VWAM_ARM}' (base_wam; other settings are knobs on it)" ;;
esac
# FRED's model components have no ${_VWAM_TITLE} recipe yet (history needs the loader's history window and serving's
# history frames; self-distillation its keys in the experiment): refused rather than ignored.
[[ "${VWAM_HISTORY:-0}" == 0 ]] \
    || _vwam_die "VWAM_HISTORY=${VWAM_HISTORY}: FRED's history is RoboCasa only for now (${_VWAM_TITLE} trains without it)"
[[ "${VWAM_FRED_SD:-0}" == 0 && -z "${VWAM_FRED_SD_LAYERS:-}${VWAM_FRED_SD_GAMMA:-}" ]] \
    || _vwam_die "VWAM_FRED_SD / VWAM_FRED_SD_LAYERS / VWAM_FRED_SD_GAMMA: FRED's self-distillation is RoboCasa only for now"

# A knob that is set keeps its value, an unset one takes the arm's; every value that differs from the arm is listed.
_VWAM_CHANGED=()
_vwam_same() {  # equal as strings, or as numbers when both are numbers (0 == 0.0, 0.10 == 0.1)
    [[ "$1" == "$2" ]] && return 0
    [[ "$1" =~ ^[0-9]+(\.[0-9]+)?$ && "$2" =~ ^[0-9]+(\.[0-9]+)?$ ]] || return 1
    awk -v a="$1" -v b="$2" 'BEGIN { exit !(a + 0 == b + 0) }'
}
_vwam_knob() {
    local name=$1 arm=$2
    if [[ -z "${!name:-}" ]]; then
        printf -v "$name" '%s' "$arm"
    elif _vwam_same "${!name}" "$arm"; then
        printf -v "$name" '%s' "$arm"
    else
        _VWAM_CHANGED+=("${name}=${!name}")
    fi
}
_vwam_knob VWAM_INIT "$_a_init"
_vwam_knob VWAM_DROPOUT "$_a_dropout"
_vwam_knob VWAM_ACTION_SCHEDULE "$_a_action_schedule"
_vwam_knob VWAM_CAPTURE_SIGMA "$_a_capture_sigma"
_vwam_knob VWAM_CAPTURE_GRAD "$_a_capture_grad"
_vwam_knob VWAM_DETACH_KV "$_a_detach_kv"
_vwam_knob VWAM_IMAGE_AUG "$_a_image_aug"
_vwam_knob VWAM_HUE_ON_GPU "$_a_hue_on_gpu"
_vwam_knob VWAM_JITTER_ON_GPU "$_a_jitter_on_gpu"
_vwam_knob VWAM_STATE_PREFIX "$_a_state_prefix"
# Options: knobs that the summary lists only when they differ from the arm, so a run without them prints as before.
_VWAM_OPTIONS=""
_vwam_option() {
    _vwam_knob "$1" "$2"
    [[ "${!1}" == "$2" ]] || _VWAM_OPTIONS+=" $(printf '%s' "${1#VWAM_}" | tr '[:upper:]' '[:lower:]')=${!1}"
}
# The plain clip: the video covers the action chunk.
_vwam_option VWAM_VIDEO_CHUNK_LENGTH "$_VWAM_CHUNK"
# ... and the action reads all of it.
_vwam_option VWAM_ACTION_VISIBLE_LATENTS all
# The ActionDiT's depth: 36 blocks, block j reading backbone layer j, over all 36 backbone layers.
_vwam_option VWAM_ACTION_LAYERS 36
# The plain training stream: every window once per epoch, in episode blocks.
_vwam_option VWAM_CRITICAL_PHASE_SAMPLING 0
_vwam_option VWAM_TASK_BALANCE off
# The experiment's training seed: 42 in trainer.seed and in the stream's episode_shuffle_seed.
_vwam_option VWAM_SEED 42
# A task subset trains on part of the data, so it makes another run as a knob does.
[[ "$_VWAM_BENCH" == robodojo && -n "${ROBODOJO_TASKS:-}" ]] && _VWAM_CHANGED+=("ROBODOJO_TASKS=${ROBODOJO_TASKS}")

_vwam_float() { [[ "$1" =~ ^[0-9]+(\.[0-9]+)?$ ]]; }
_vwam_bit() { [[ "${!1}" == 0 || "${!1}" == 1 ]] || _vwam_die "$1 must be 0 or 1 (got '${!1}')"; }
_vwam_posint() { [[ "${!1}" =~ ^[1-9][0-9]*$ ]] || _vwam_die "$1 must be a positive integer (got '${!1}')"; }
[[ "$VWAM_INIT" == interp_from_gen || "$VWAM_INIT" == scratch ]] \
    || _vwam_die "VWAM_INIT must be interp_from_gen or scratch (got '$VWAM_INIT')"
_vwam_float "$VWAM_DROPOUT" || _vwam_die "VWAM_DROPOUT must be a number (got '$VWAM_DROPOUT')"
# below 1e9: each rank seeds numpy with seed + rank, which must stay under 2^32
[[ "$VWAM_SEED" =~ ^(0|[1-9][0-9]{0,8})$ ]] \
    || _vwam_die "VWAM_SEED must be a non-negative integer below 1000000000 (got '$VWAM_SEED')"
[[ "$VWAM_ACTION_SCHEDULE" == shared || "$VWAM_ACTION_SCHEDULE" == independent ]] \
    || _vwam_die "VWAM_ACTION_SCHEDULE must be shared or independent (got '$VWAM_ACTION_SCHEDULE')"
_vwam_same "$VWAM_CAPTURE_SIGMA" 1.0 && VWAM_CAPTURE_SIGMA=1.0
[[ "$VWAM_CAPTURE_SIGMA" == none || "$VWAM_CAPTURE_SIGMA" == 1.0 ]] \
    || _vwam_die "VWAM_CAPTURE_SIGMA must be none or 1.0 (got '$VWAM_CAPTURE_SIGMA')"
_vwam_bit VWAM_DETACH_KV
_vwam_bit VWAM_CAPTURE_GRAD
[[ "$VWAM_CAPTURE_GRAD" == 0 || ( "$VWAM_CAPTURE_SIGMA" == 1.0 && "$VWAM_DETACH_KV" == 0 ) ]] \
    || _vwam_die "VWAM_CAPTURE_GRAD=1 needs VWAM_CAPTURE_SIGMA=1.0 and VWAM_DETACH_KV=0"
[[ "$VWAM_IMAGE_AUG" == moderate_allview || "$VWAM_IMAGE_AUG" == color_jitter || "$VWAM_IMAGE_AUG" == none ]] \
    || _vwam_die "VWAM_IMAGE_AUG must be moderate_allview, color_jitter or none (got '$VWAM_IMAGE_AUG')"
_vwam_bit VWAM_HUE_ON_GPU
_vwam_bit VWAM_JITTER_ON_GPU
_vwam_bit VWAM_STATE_PREFIX
# Knobs that would change nothing are refused, so a run named after an ablation cannot train the plain arm.
[[ "$VWAM_DETACH_KV" == 0 || "$VWAM_CAPTURE_SIGMA" == none ]] \
    || _vwam_die "VWAM_DETACH_KV=1 does nothing with VWAM_CAPTURE_SIGMA=1.0: the expert then reads the sigma-1 capture, which is detached unless VWAM_CAPTURE_GRAD=1"
[[ "$VWAM_IMAGE_AUG" == moderate_allview || "$VWAM_HUE_ON_GPU" == "$_a_hue_on_gpu" ]] \
    || _vwam_die "VWAM_HUE_ON_GPU acts only with VWAM_IMAGE_AUG=moderate_allview (got '$VWAM_IMAGE_AUG')"
[[ "$VWAM_IMAGE_AUG" == color_jitter || "$VWAM_JITTER_ON_GPU" == "$_a_jitter_on_gpu" ]] \
    || _vwam_die "VWAM_JITTER_ON_GPU acts only with VWAM_IMAGE_AUG=color_jitter (got '$VWAM_IMAGE_AUG')"
# Future video: the clip takes every ratio-th frame over the video horizon, the native steps it covers (>= the action
# chunk, divisible by the stride; rows past the episode end repeat its last frame), and must sit on the causal VAE's
# 4n+1 boundary. The actions stay the dense chunk.
_vwam_posint VWAM_VIDEO_CHUNK_LENGTH
[[ "$VWAM_VIDEO_CHUNK_LENGTH" == "$_VWAM_CHUNK" || "$_VWAM_BENCH" == robodojo ]] \
    || _vwam_die "VWAM_VIDEO_CHUNK_LENGTH=${VWAM_VIDEO_CHUNK_LENGTH} is RoboDojo only (the ${_VWAM_TITLE} experiment has no video horizon)"
(( VWAM_VIDEO_CHUNK_LENGTH >= _VWAM_CHUNK && VWAM_VIDEO_CHUNK_LENGTH % _VWAM_RATIO == 0 )) \
    || _vwam_die "VWAM_VIDEO_CHUNK_LENGTH=${VWAM_VIDEO_CHUNK_LENGTH} must be >= the ${_VWAM_CHUNK}-action chunk and divisible by the video stride ${_VWAM_RATIO}"
CLIP_FRAMES=$(( VWAM_VIDEO_CHUNK_LENGTH / _VWAM_RATIO + 1 ))
(( CLIP_FRAMES % 4 == 1 )) \
    || _vwam_die "a ${CLIP_FRAMES}-frame clip (VWAM_VIDEO_CHUNK_LENGTH ${VWAM_VIDEO_CHUNK_LENGTH} / stride ${_VWAM_RATIO} + 1) is off the causal VAE's 4n+1 boundary"
# The visibility window: the action reads only the first n of the clip's latents (the conditioning latent is the first).
if [[ "$VWAM_ACTION_VISIBLE_LATENTS" != all ]]; then
    _vwam_posint VWAM_ACTION_VISIBLE_LATENTS
    (( VWAM_ACTION_VISIBLE_LATENTS < (CLIP_FRAMES - 1) / 4 + 1 )) \
        || _vwam_die "VWAM_ACTION_VISIBLE_LATENTS=${VWAM_ACTION_VISIBLE_LATENTS} hides nothing: the clip has $(( (CLIP_FRAMES - 1) / 4 + 1 )) latents"
fi
# A shallower ActionDiT reads the first backbone layers only; one block per layer at most.
_vwam_posint VWAM_ACTION_LAYERS
(( VWAM_ACTION_LAYERS <= 36 )) \
    || _vwam_die "VWAM_ACTION_LAYERS=${VWAM_ACTION_LAYERS}: each ActionDiT block reads one backbone layer, and the backbone has 36"
# The training stream's options (the dataset's critical_phase / task_balance).
_vwam_bit VWAM_CRITICAL_PHASE_SAMPLING
[[ "$VWAM_TASK_BALANCE" == off || "$VWAM_TASK_BALANCE" == uniform ]] \
    || _vwam_die "VWAM_TASK_BALANCE must be off or uniform (got '$VWAM_TASK_BALANCE')"
[[ "$_VWAM_BENCH" == robodojo || ( "$VWAM_CRITICAL_PHASE_SAMPLING" == 0 && "$VWAM_TASK_BALANCE" == off ) ]] \
    || _vwam_die "VWAM_CRITICAL_PHASE_SAMPLING / VWAM_TASK_BALANCE are RoboDojo only (the ${_VWAM_TITLE} experiment has no sampling options)"

TOML_FILE="$_VWAM_TOML"
# Throughput patch A2 (UPSTREAM.md): tcmalloc for the training processes (allocator only; _sft_launcher_common.sh).
export TCMALLOC="${TCMALLOC:-1}"
: "${BASE_CHECKPOINT_PATH:=examples/checkpoints/Cosmos3-Nano}"

NPROC_PER_NODE="${NPROC_PER_NODE:-4}"
GBS="${GBS:-64}"
GRAD_ACCUM="${GRAD_ACCUM:-1}"
MAX_ITER="${MAX_ITER:-60000}"
SAVE_ITER="${SAVE_ITER:-15000}"
# _sft_launcher_common.sh hands NNODES to torchrun, so the data-parallel world is NPROC_PER_NODE x NNODES ranks.
_VWAM_WORLD=$(( NPROC_PER_NODE * ${NNODES:-1} ))
(( GBS % (_VWAM_WORLD * GRAD_ACCUM) == 0 )) \
    || _vwam_die "GBS=$GBS is not divisible by ranks x GRAD_ACCUM = ${_VWAM_WORLD} x ${GRAD_ACCUM}"
PER_RANK=$(( GBS / _VWAM_WORLD / GRAD_ACCUM ))
# EXTRA_TAIL_OVERRIDES can change anything, so a run that uses them names itself too; job.name comes from RUN_NAME only.
[[ " ${EXTRA_TAIL_OVERRIDES:-} " != *" job.name="* ]] || _vwam_die "set RUN_NAME instead of job.name in EXTRA_TAIL_OVERRIDES"
if [[ -z "${RUN_NAME:-}" ]]; then
    (( ${#_VWAM_CHANGED[@]} == 0 )) \
        || _vwam_die "knobs differ from arm ${VWAM_ARM} (${_VWAM_CHANGED[*]}): set RUN_NAME so the run is not named after the arm"
    [[ -z "${EXTRA_TAIL_OVERRIDES:-}" ]] \
        || _vwam_die "EXTRA_TAIL_OVERRIDES is set: set RUN_NAME so the run is not named after arm ${VWAM_ARM}"
    # The name carries the ActionDiT init and the exact length, so a run with another init or another MAX_ITER never
    # resumes this one's checkpoints.
    if (( MAX_ITER % 1000 == 0 )); then _VWAM_LEN="$(( MAX_ITER / 1000 ))k"; else _VWAM_LEN="${MAX_ITER}it"; fi
    RUN_NAME="vwam_${_VWAM_BENCH}_${VWAM_ARM}_${VWAM_INIT}_b${GBS}_${_VWAM_LEN}"
fi
# The trainer does not restore the data stream: every launch streams the shuffle and the augmentation draws from their
# start, so a resumed run would replay what it saw first. VWAM_RESUME_ITER, the iteration of the checkpoint this launch
# resumes from (0 on a fresh start), salts the stream's episode order and the loader workers' augmentation RNG
# (ActionIterableShuffleDataset). The run dir is the trainer's: <output root>/<project>/<group>/<RUN_NAME>, with a relative
# output root taken from the repository root (where _sft_launcher_common.sh starts the run) and the TOML's project and
# group unless EXTRA_TAIL_OVERRIDES sets job.project / job.group.
_VWAM_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
_VWAM_ROOT="${IMAGINAIRE_OUTPUT_ROOT:-${OUTPUT_ROOT:-outputs/train}}"
[[ "$_VWAM_ROOT" = /* ]] || _VWAM_ROOT="$_VWAM_REPO/$_VWAM_ROOT"
_VWAM_PROJECT=cosmos3_action_expert _VWAM_GROUP=action_expert
_vwam_unquote() { local v="$1"; v="${v#[\"\']}"; v="${v%[\"\']}"; printf '%s' "$v"; }   # hydra drops the quotes too
for _o in ${EXTRA_TAIL_OVERRIDES:-}; do
    case "$_o" in
        job.project=* | +job.project=* | ++job.project=*) _VWAM_PROJECT="$(_vwam_unquote "${_o#*job.project=}")" ;;
        job.group=* | +job.group=* | ++job.group=*) _VWAM_GROUP="$(_vwam_unquote "${_o#*job.group=}")" ;;
    esac
done
_VWAM_LATEST="$_VWAM_ROOT/$_VWAM_PROJECT/$_VWAM_GROUP/${RUN_NAME}/checkpoints/latest_checkpoint.txt"
VWAM_RESUME_ITER=0
if [[ -f "$_VWAM_LATEST" ]]; then
    VWAM_RESUME_ITER="$(tr -cd '0-9' < "$_VWAM_LATEST" | sed 's/^0*//')"
    VWAM_RESUME_ITER="${VWAM_RESUME_ITER:-0}"
fi
export VWAM_RESUME_ITER
# One log per attempt: a requeued or resumed run keeps the logs of its earlier attempts.
LOG_FILENAME="${LOG_FILENAME:-${RUN_NAME}_$(date -u +%Y%m%dT%H%M%SZ).log}"

_VWAM_ROOT_VAR="${_VWAM_ENV}_ROOT"
[[ -n "${!_VWAM_ROOT_VAR:-}" ]] \
    || _vwam_die "${_VWAM_ROOT_VAR} must be the ${_VWAM_DATA} LeRobot v3.0 dir (holds meta/info.json)"
[[ -f "${!_VWAM_ROOT_VAR}/meta/info.json" ]] || _vwam_die "no meta/info.json under ${_VWAM_ROOT_VAR}=${!_VWAM_ROOT_VAR}"
export "${_VWAM_ROOT_VAR}"

# Read by the experiment at import. The temporal layout, the canvas and the data contract are the recipe: another
# inherited value would change it under the same name, so a conflicting one is refused rather than silently replaced.
_vwam_pin() {
    local name="${_VWAM_ENV}_$1" value=$2
    [[ -z "${!name:-}" || "${!name}" == "$value" ]] || _vwam_die "${name}=${!name} is set; $3"
    export "${name}=${value}"
}
# chunk / ratio + 1 = 9 frames = 3 latents (1 conditioning + 2 future), on a causal-VAE boundary (4n+1); a longer video
# horizon (VWAM_VIDEO_CHUNK_LENGTH) adds future latents, not actions.
_vwam_pin CHUNK_LENGTH "$_VWAM_CHUNK" "the Video-WAM ${_VWAM_TITLE} arm predicts ${_VWAM_CHUNK} actions"
_vwam_pin ACTION_VIDEO_FREQ_RATIO "$_VWAM_RATIO" "the Video-WAM ${_VWAM_TITLE} arm keeps every ${_VWAM_RATIO}th frame"
# The 320x256 t320 canvas lands on the 256 tier's 3,4 bucket at scale 1.0 (also the video shift, 3).
_vwam_pin RESOLUTION 256 "the Video-WAM arms train at 256"
_vwam_pin CANVAS stretch "the Video-WAM arms stretch each view to its tile"
_vwam_pin CANVAS_LAYOUT t320 "the Video-WAM arms train on the t320 canvas"
_vwam_pin STATE_PREFIX "$VWAM_STATE_PREFIX" "this run uses VWAM_STATE_PREFIX=${VWAM_STATE_PREFIX}"
_vwam_pin IMAGE_AUG "$VWAM_IMAGE_AUG" "this run uses VWAM_IMAGE_AUG=${VWAM_IMAGE_AUG}"
[[ "$_VWAM_BENCH" != robodojo ]] || _vwam_pin ACTION_SPACE joint14 "the Video-WAM RoboDojo arm trains on the 14D joint actions"
# An option's variable is pinned while the option is on; while it is off, an inherited value other than the off one is
# refused (the experiment would act on it) and nothing is exported, so the run's environment is the one without it.
_vwam_pin_option() {  # <suffix> <value> <off value> <knob>
    local name="${_VWAM_ENV}_$1"
    if [[ "$2" == "$3" ]]; then
        [[ -z "${!name:-}" || "${!name}" == "$3" ]] || _vwam_die "${name}=${!name} is set; this run uses $4=$2"
    else
        _vwam_pin "$1" "$2" "this run uses $4=$2"
    fi
}
_vwam_pin_option VIDEO_CHUNK_LENGTH "$VWAM_VIDEO_CHUNK_LENGTH" "$_VWAM_CHUNK" VWAM_VIDEO_CHUNK_LENGTH
_vwam_pin_option CRITICAL_PHASE "$VWAM_CRITICAL_PHASE_SAMPLING" 0 VWAM_CRITICAL_PHASE_SAMPLING
_vwam_pin_option TASK_BALANCE "$VWAM_TASK_BALANCE" off VWAM_TASK_BALANCE
_VWAM_BACKEND_VAR="${_VWAM_ENV}_VIDEO_BACKEND"
export "${_VWAM_BACKEND_VAR}=${!_VWAM_BACKEND_VAR:-torchcodec}"

TAIL_OVERRIDES=(
    # latent2 layout; the structured [model] TOML forbids these two
    "model.config.diffusion_expert_config.enable_fps_modulation=True"
    "model.config.tokenizer.encode_exact_durations=[${CLIP_FRAMES}]"
    "dataloader_train.max_samples_per_batch=${PER_RANK}"
    "trainer.grad_accum_iter=${GRAD_ACCUM}"
    "trainer.max_iter=${MAX_ITER}"
    # the TOML's LambdaLinear cycle is [60000]; a run of another length decays over its own length
    "scheduler.cycle_lengths=[${MAX_ITER}]"
    "checkpoint.save_iter=${SAVE_ITER}"
    "job.name=${RUN_NAME}"
    # The experiment's own values are spelled out too (init, dropout 0), so the resolved config names them.
    # shared: the action tokens are noised with the sigma the video RF drew (waver, shift 3 at 256), and the
    # experiment's logit-normal action density (shift_action 5) is inert; independent: the action sigma is drawn
    # from that density on its own, which is what lets serving run the video and the action on different step counts.
    "model.config.action_expert.init=${VWAM_INIT}"
    "model.config.rectified_flow_training_config.independent_action_schedule=$([[ "$VWAM_ACTION_SCHEDULE" == independent ]] && echo True || echo False)"
    "model.config.action_expert.dropout=${VWAM_DROPOUT}"
)
# the training seed, set only when it differs from the experiment's 42: the trainer's (each rank seeds its global RNGs
# with it + its rank) and the stream's (the episode order and the sampling options' draws, the same in every rank); the
# dataset's own seed, which picks the train/val split, stays 0
[[ "$VWAM_SEED" != 42 ]] && TAIL_OVERRIDES+=(
    "trainer.seed=${VWAM_SEED}"
    "dataloader_train.dataloader.datasets.${_VWAM_BENCH}.dataset.episode_shuffle_seed=${VWAM_SEED}"
)
# detach: the action loss trains only the expert; the backbone learns from the video loss alone
[[ "$VWAM_DETACH_KV" == 1 ]] && TAIL_OVERRIDES+=( "model.config.action_expert.detach_backbone_kv=True" )
# depth: n ActionDiT blocks reading the first n backbone layers; the deepest backbone layers go unread (they still run)
[[ "$VWAM_ACTION_LAYERS" != 36 ]] && TAIL_OVERRIDES+=( "model.config.action_expert.num_layers=${VWAM_ACTION_LAYERS}" )
# visibility window: the action reads only the K/V of the first n video latents of each clip
[[ "$VWAM_ACTION_VISIBLE_LATENTS" != all ]] \
    && TAIL_OVERRIDES+=( "model.config.action_expert.visible_video_latents=${VWAM_ACTION_VISIBLE_LATENTS}" )
# capture: the expert reads the K/V of a separate no_grad forward whose future latents are pure noise (sigma 1),
# the conditioning one-step K/V-cache serving gives it, instead of the K/V of the video-training forward
[[ "$VWAM_CAPTURE_SIGMA" == 1.0 ]] && TAIL_OVERRIDES+=( "model.config.action_expert.capture_sigma_future=1.0" )
# capture grad: that sigma-1 forward runs with grad, so the action loss also trains the backbone through its K/V
[[ "$VWAM_CAPTURE_GRAD" == 1 ]] && TAIL_OVERRIDES+=( "model.config.action_expert.capture_grad=True" )
# The augmentation itself is <ENV>_IMAGE_AUG above (the experiment maps it to the dataset). Each one's costly step runs
# on the GPU, on the composed frames, instead of on each view in the loader workers (0: in the workers); the experiment
# ties the dataset to these model keys. moderate_allview: its hue step. color_jitter: the whole jitter, per canvas
# tile. Both switches are spelled out, so the run does not depend on the experiment's defaults (the same values).
TAIL_OVERRIDES+=(
    "model.config.action_expert.image_aug_hue_on_gpu=$([[ "$VWAM_IMAGE_AUG" == moderate_allview && "$VWAM_HUE_ON_GPU" == 1 ]] && echo True || echo False)"
    "model.config.action_expert.image_color_jitter_on_gpu=$([[ "$VWAM_IMAGE_AUG" == color_jitter && "$VWAM_JITTER_ON_GPU" == 1 ]] && echo True || echo False)"
)

# wandb: auto = online when WANDB_API_KEY is set, or when ~/.netrc holds an api.wandb.ai login and the server answers
# within 10 s (a failed online init can leave wandb's service hanging at exit); otherwise the TOML's disabled.
VWAM_WANDB="${VWAM_WANDB:-auto}"
case "$VWAM_WANDB" in
    online | offline) ;;
    disabled) VWAM_WANDB="" ;;
    auto)
        VWAM_WANDB=""
        if [[ -n "${WANDB_API_KEY:-}" ]]; then
            VWAM_WANDB=online
        elif [[ -n "${HOME:-}" && -r "$HOME/.netrc" ]] && grep -qs "api.wandb.ai" "$HOME/.netrc" \
            && [[ "$(curl -s -o /dev/null -w '%{http_code}' --max-time 10 https://api.wandb.ai/healthz 2>/dev/null)" == 200 ]]; then
            VWAM_WANDB=online
        fi ;;
    *) _vwam_die "VWAM_WANDB must be auto, online, offline or disabled (got '$VWAM_WANDB')" ;;
esac
[[ -n "$VWAM_WANDB" ]] && TAIL_OVERRIDES+=( "job.wandb_mode=${VWAM_WANDB}" )
# shellcheck disable=SC2206
TAIL_OVERRIDES+=( ${EXTRA_TAIL_OVERRIDES:-} )

_VWAM_ENV_SHOWN=()
for _v in ROOT CHUNK_LENGTH ACTION_VIDEO_FREQ_RATIO RESOLUTION CANVAS CANVAS_LAYOUT ACTION_SPACE STATE_PREFIX IMAGE_AUG \
    VIDEO_BACKEND TASKS VIDEO_CHUNK_LENGTH CRITICAL_PHASE TASK_BALANCE; do
    _n="${_VWAM_ENV}_${_v}"
    [[ -n "${!_n:-}" ]] && _VWAM_ENV_SHOWN+=("${_n}=${!_n}")
done
KNOBS="init=${VWAM_INIT} dropout=${VWAM_DROPOUT} action_schedule=${VWAM_ACTION_SCHEDULE} capture_sigma=${VWAM_CAPTURE_SIGMA} capture_grad=${VWAM_CAPTURE_GRAD} detach_kv=${VWAM_DETACH_KV} image_aug=${VWAM_IMAGE_AUG} hue_on_gpu=${VWAM_HUE_ON_GPU} jitter_on_gpu=${VWAM_JITTER_ON_GPU} state_prefix=${VWAM_STATE_PREFIX}${_VWAM_OPTIONS}"
SUMMARY="arm=${VWAM_ARM} run=${RUN_NAME} | GBS ${GBS} = ${_VWAM_WORLD} ranks (${NNODES:-1} node(s) x ${NPROC_PER_NODE}) x ${PER_RANK} x GA ${GRAD_ACCUM} | max_iter ${MAX_ITER} save_iter ${SAVE_ITER} | chunk ${_VWAM_CHUNK}, clip ${CLIP_FRAMES} frames"
if [[ "${VWAM_DRY_RUN:-0}" == 1 ]]; then
    echo "[vwam] dry run: ${SUMMARY}"
    echo "[vwam] knobs: ${KNOBS}"
    echo "[vwam] changed from the arm: ${_VWAM_CHANGED[*]:-none}"
    echo "[vwam] resume: VWAM_RESUME_ITER=${VWAM_RESUME_ITER} (${_VWAM_LATEST})"
    echo "[vwam] env: ${_VWAM_ENV_SHOWN[*]}"
    echo "[vwam] toml: ${TOML_FILE}"
    _vwam_tp=("TCMALLOC=${TCMALLOC}")
    for _v in $(compgen -e | grep -E '^(COSMOS_|CUDA_DEVICE_MAX_CONNECTIONS$|TCMALLOC_LIB$)' || true); do
        _vwam_tp+=("${_v}=${!_v}")
    done
    echo "[vwam] throughput switches: ${_vwam_tp[*]}"
    printf '[vwam] override: %s\n' "${TAIL_OVERRIDES[@]}"
    exit 0
fi

echo ">>> Video-WAM ${_VWAM_TITLE}: ${SUMMARY}"
echo ">>> knobs: ${KNOBS} | changed from the arm: ${_VWAM_CHANGED[*]:-none}"
source "$(dirname "${BASH_SOURCE[0]}")/_sft_launcher_common.sh"
