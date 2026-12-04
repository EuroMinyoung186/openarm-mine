#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

# Body of the Video-WAM RoboCasa launcher, launch_vwam_robocasa.sh (sourced, not run directly). A run is one of two
# arms, optionally changed knob by knob:
#   base_wam        Base WAM (MoT): upstream's shared-schedule action-expert run plus FRED's image augmentation;
#                   the MoT expert trained from scratch, no dropout, action sigma = video sigma
#   base_wam_fred   Base WAM + FRED: base_wam + FRED's model components, one history latent and self-distillation
#                   (36 layers, gamma 0.1)
# Entry points: vwam/train.sh (a config file) and launch_vwam_robocasa.sh (VWAM_ARM). Both arms train on
# upstream's shared-schedule action-expert TOML
# (toml/sft_config/action_expert_robocasa_gr00t_latent2_sharedsched_4gpu_b256_16k.toml) and differ only in the
# overrides and dataset env set here. docs/vwam/recipes.md defines both arms and every knob.
#
# Knobs replace the arm's value; a run that changes any of them must set its own RUN_NAME:
#   VWAM_INIT interp_from_gen|scratch   VWAM_DROPOUT <float>   VWAM_ACTION_SCHEDULE shared|independent
#   VWAM_CAPTURE_SIGMA none|1.0   VWAM_CAPTURE_GRAD 0|1   VWAM_DETACH_KV 0|1   VWAM_HISTORY <latents>   VWAM_LOSS_OVER all|noisy
#   VWAM_FRED_SD 0|1   VWAM_FRED_SD_LAYERS "[i,j,...]"   VWAM_FRED_SD_GAMMA <float>
#   VWAM_IMAGE_AUG none|moderate_allview   VWAM_HUE_ON_GPU 0|1
#
# Plate: GBS = NPROC_PER_NODE x NNODES x per-rank clips x GRAD_ACCUM; the per-rank count is derived. Plates that ran,
# GBS 64 (both recipes; history + SD needs no accumulation at this batch):
#   base_wam       H200 x4: 16/rank, GA 1     H100 x8: 8/rank, GA 1
#   history + SD   H200 x4: 16/rank, GA 1     H100 x8: 8/rank, GA 1
# GBS 256 (the upstream plate):
#   base_wam       H200 x4: 64/rank, GA 1     H100 x8: 32/rank, GA 1 (~52 GB peak)
#   history + SD   H200 x4: 32/rank, GA 2     H100 x8: none (16/rank GA 2 failed at the first checkpoint save)
#
# Required env: ROBOCASA_GR00T_ROOT (robocasa_mg_gr00t_300 LeRobot v2.0 dir: meta/, data/, videos/).
# Optional env: NPROC_PER_NODE (4), NNODES (1; with NODE_RANK / MASTER_ADDR as torchrun takes them), GBS (64),
#   GRAD_ACCUM (1), MAX_ITER (60000), SAVE_ITER (10000),
#   RUN_NAME (job.name; default vwam_robocasa_<arm>_<init>_b<GBS>_<k>k, or _<n>it when MAX_ITER is not a multiple of 1000),
#   BASE_CHECKPOINT_PATH (examples/checkpoints/Cosmos3-Nano), WAN_VAE_PATH, OUTPUT_ROOT, MASTER_PORT,
#   VWAM_WANDB (auto | online | offline | disabled; auto = online with WANDB_API_KEY or a ~/.netrc login whose server
#   answers, else disabled), EXTRA_TAIL_OVERRIDES (appended last; needs RUN_NAME),
#   VWAM_DRY_RUN=1 (print the resolved arm, knobs, env and overrides, then exit without training).

set -uo pipefail
_vwam_die() { echo "[vwam] FATAL: $*" >&2; exit 2; }

VWAM_ARM="${VWAM_ARM:-base_wam}"
_all_layers=({0..35})
_a_init=scratch _a_dropout=0.0 _a_action_schedule=shared _a_capture_sigma=none _a_capture_grad=0 _a_detach_kv=0 _a_history=0
_a_fred_sd=0 _a_fred_sd_layers="[$(IFS=,; echo "${_all_layers[*]}")]" _a_fred_sd_gamma=0.1
_a_image_aug=moderate_allview _a_hue_on_gpu=1
case "$VWAM_ARM" in
    base_wam) ;;
    base_wam_fred) _a_history=1 _a_fred_sd=1 ;;
    *) _vwam_die "unknown VWAM_ARM '${VWAM_ARM}' (base_wam or base_wam_fred; other settings are knobs on one of them)" ;;
esac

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
_vwam_knob VWAM_HISTORY "$_a_history"
_vwam_knob VWAM_FRED_SD "$_a_fred_sd"
_vwam_knob VWAM_FRED_SD_LAYERS "$_a_fred_sd_layers"
_vwam_knob VWAM_FRED_SD_GAMMA "$_a_fred_sd_gamma"
_vwam_knob VWAM_IMAGE_AUG "$_a_image_aug"
_vwam_knob VWAM_HUE_ON_GPU "$_a_hue_on_gpu"

_vwam_float() { [[ "$1" =~ ^[0-9]+(\.[0-9]+)?$ ]]; }
[[ "$VWAM_INIT" == interp_from_gen || "$VWAM_INIT" == scratch ]] \
    || _vwam_die "VWAM_INIT must be interp_from_gen or scratch (got '$VWAM_INIT')"
_vwam_float "$VWAM_DROPOUT" || _vwam_die "VWAM_DROPOUT must be a number (got '$VWAM_DROPOUT')"
[[ "$VWAM_ACTION_SCHEDULE" == shared || "$VWAM_ACTION_SCHEDULE" == independent ]] \
    || _vwam_die "VWAM_ACTION_SCHEDULE must be shared or independent (got '$VWAM_ACTION_SCHEDULE')"
_vwam_same "$VWAM_CAPTURE_SIGMA" 1.0 && VWAM_CAPTURE_SIGMA=1.0
[[ "$VWAM_CAPTURE_SIGMA" == none || "$VWAM_CAPTURE_SIGMA" == 1.0 ]] \
    || _vwam_die "VWAM_CAPTURE_SIGMA must be none or 1.0 (got '$VWAM_CAPTURE_SIGMA')"
[[ "$VWAM_DETACH_KV" == 0 || "$VWAM_DETACH_KV" == 1 ]] || _vwam_die "VWAM_DETACH_KV must be 0 or 1 (got '$VWAM_DETACH_KV')"
[[ "$VWAM_CAPTURE_GRAD" == 0 || "$VWAM_CAPTURE_GRAD" == 1 ]] \
    || _vwam_die "VWAM_CAPTURE_GRAD must be 0 or 1 (got '$VWAM_CAPTURE_GRAD')"
[[ "$VWAM_CAPTURE_GRAD" == 0 || ( "$VWAM_CAPTURE_SIGMA" == 1.0 && "$VWAM_DETACH_KV" == 0 ) ]] \
    || _vwam_die "VWAM_CAPTURE_GRAD=1 needs VWAM_CAPTURE_SIGMA=1.0 and VWAM_DETACH_KV=0"
[[ "$VWAM_HISTORY" =~ ^[0-9]+$ ]] || _vwam_die "VWAM_HISTORY must be a latent count (got '$VWAM_HISTORY')"
# Loss denominator. Upstream averages each loss over every frame of the item, with the conditioning frames at zero
# (rectified_flow_training_config.normalize_loss_by_active=False). Clean history latents then enlarge the denominator
# and leave the numerator alone: the video loss of a clip weighs (future latents) / (all latents) of a mean over its
# future latents, 2/3 without history and 2 / (3 + H) with H history latents. A run with history averages over the
# noisy frames alone instead, so its video loss does not shrink with the history (FRED's own code takes the mean over
# the future latents too); a loss whose stream has no clean frame (the action loss here) is unchanged.
# VWAM_LOSS_OVER=all keeps the upstream mean: the runs with history trained before 2026-11-20 used it.
_vwam_knob VWAM_LOSS_OVER "$( (( VWAM_HISTORY > 0 )) && echo noisy || echo all )"
[[ "$VWAM_LOSS_OVER" == all || "$VWAM_LOSS_OVER" == noisy ]] \
    || _vwam_die "VWAM_LOSS_OVER must be all or noisy (got '$VWAM_LOSS_OVER')"
[[ "$VWAM_FRED_SD" == 0 || "$VWAM_FRED_SD" == 1 ]] || _vwam_die "VWAM_FRED_SD must be 0 or 1 (got '$VWAM_FRED_SD')"
[[ "$VWAM_FRED_SD_LAYERS" =~ ^\[[0-9]+(,[0-9]+)*\]$ ]] \
    || _vwam_die "VWAM_FRED_SD_LAYERS must look like [21] or [0,1,2] (got '$VWAM_FRED_SD_LAYERS')"
_vwam_float "$VWAM_FRED_SD_GAMMA" || _vwam_die "VWAM_FRED_SD_GAMMA must be a number (got '$VWAM_FRED_SD_GAMMA')"
[[ "$VWAM_IMAGE_AUG" == none || "$VWAM_IMAGE_AUG" == moderate_allview ]] \
    || _vwam_die "VWAM_IMAGE_AUG must be none or moderate_allview (got '$VWAM_IMAGE_AUG')"
[[ "$VWAM_HUE_ON_GPU" == 0 || "$VWAM_HUE_ON_GPU" == 1 ]] || _vwam_die "VWAM_HUE_ON_GPU must be 0 or 1 (got '$VWAM_HUE_ON_GPU')"
# Knobs that would change nothing are refused, so a run named after an ablation cannot train the plain arm.
[[ "$VWAM_FRED_SD" == 1 ]] || { _vwam_same "$VWAM_FRED_SD_LAYERS" "$_a_fred_sd_layers" && _vwam_same "$VWAM_FRED_SD_GAMMA" "$_a_fred_sd_gamma"; } \
    || _vwam_die "VWAM_FRED_SD_LAYERS / VWAM_FRED_SD_GAMMA act only with VWAM_FRED_SD=1"
[[ "$VWAM_DETACH_KV" == 0 || "$VWAM_CAPTURE_SIGMA" == none ]] \
    || _vwam_die "VWAM_DETACH_KV=1 does nothing with VWAM_CAPTURE_SIGMA=1.0: the expert then reads the sigma-1 capture, which is detached unless VWAM_CAPTURE_GRAD=1"

TOML_FILE="examples/toml/sft_config/action_expert_robocasa_gr00t_latent2_sharedsched_4gpu_b256_16k.toml"
: "${BASE_CHECKPOINT_PATH:=examples/checkpoints/Cosmos3-Nano}"

NPROC_PER_NODE="${NPROC_PER_NODE:-4}"
GBS="${GBS:-64}"
GRAD_ACCUM="${GRAD_ACCUM:-1}"
MAX_ITER="${MAX_ITER:-60000}"
SAVE_ITER="${SAVE_ITER:-10000}"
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
    # The name carries the ActionDiT init and the exact length, so a run with another init (the recipes moved from the
    # gen-tower warm start to scratch) or another MAX_ITER never resumes this one's checkpoints.
    if (( MAX_ITER % 1000 == 0 )); then _VWAM_LEN="$(( MAX_ITER / 1000 ))k"; else _VWAM_LEN="${MAX_ITER}it"; fi
    RUN_NAME="vwam_robocasa_${VWAM_ARM}_${VWAM_INIT}_b${GBS}_${_VWAM_LEN}"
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

: "${ROBOCASA_GR00T_ROOT:?ROBOCASA_GR00T_ROOT must be the robocasa_mg_gr00t_300 LeRobot dir (holds meta/info.json)}"
[[ -f "$ROBOCASA_GR00T_ROOT/meta/info.json" ]] || _vwam_die "no meta/info.json under ROBOCASA_GR00T_ROOT=$ROBOCASA_GR00T_ROOT"
export ROBOCASA_GR00T_ROOT

# latent2 / stride 2, read by the experiment at import: 16 actions at the native rate against every 2nd frame,
# so the clip is 9 frames = 3 latents (1 conditioning + 2 future).
export ROBOCASA_GR00T_CHUNK_LENGTH=16
export ROBOCASA_GR00T_ACTION_VIDEO_FREQ_RATIO=2
# The 256 bucket (also the video shift, 3): another inherited value would change the recipe under the same name.
[[ -z "${ROBOCASA_GR00T_RESOLUTION:-}" || "${ROBOCASA_GR00T_RESOLUTION}" == 256 ]] \
    || _vwam_die "ROBOCASA_GR00T_RESOLUTION=${ROBOCASA_GR00T_RESOLUTION} is set; the Video-WAM arms train at 256"
export ROBOCASA_GR00T_RESOLUTION=256
# History: clean past latents in front of the clip (one latent = frames -8..0 -> latents {-8}, {-6..0}, FRED's range).
# A conflicting inherited value is refused rather than silently replaced.
[[ -z "${ROBOCASA_GR00T_NUM_HISTORY_VIDEO_LATENTS:-}" || "${ROBOCASA_GR00T_NUM_HISTORY_VIDEO_LATENTS}" == "$VWAM_HISTORY" ]] \
    || _vwam_die "ROBOCASA_GR00T_NUM_HISTORY_VIDEO_LATENTS=${ROBOCASA_GR00T_NUM_HISTORY_VIDEO_LATENTS} is set; this run uses VWAM_HISTORY=${VWAM_HISTORY}"
export ROBOCASA_GR00T_NUM_HISTORY_VIDEO_LATENTS=$VWAM_HISTORY
# The clip has to sit on a causal-VAE boundary (4n+1): 9 frames without history, 13 with one past latent.
CLIP_FRAMES=$(( VWAM_HISTORY * 4 + ROBOCASA_GR00T_CHUNK_LENGTH / ROBOCASA_GR00T_ACTION_VIDEO_FREQ_RATIO + 1 ))

TAIL_OVERRIDES=(
    # latent2 layout; the structured [model] TOML forbids these two, so the upstream launcher passes them too
    "model.config.diffusion_expert_config.enable_fps_modulation=True"
    "model.config.tokenizer.encode_exact_durations=[${CLIP_FRAMES}]"
    "dataloader_train.max_samples_per_batch=${PER_RANK}"
    "trainer.grad_accum_iter=${GRAD_ACCUM}"
    "trainer.max_iter=${MAX_ITER}"
    # the TOML's LambdaLinear cycle is [16000]; a run of another length decays over its own length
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
# detach: the action loss trains only the expert; the backbone learns from the video loss alone
[[ "$VWAM_DETACH_KV" == 1 ]] && TAIL_OVERRIDES+=( "model.config.action_expert.detach_backbone_kv=True" )
# loss over the noisy frames alone (VWAM_LOSS_OVER above); 'all' leaves the upstream key at its default
[[ "$VWAM_LOSS_OVER" == noisy ]] && TAIL_OVERRIDES+=( "model.config.rectified_flow_training_config.normalize_loss_by_active=True" )
# capture: the expert reads the K/V of a separate no_grad forward whose future latents are pure noise (sigma 1),
# the conditioning one-step K/V-cache serving gives it, instead of the K/V of the video-training forward
[[ "$VWAM_CAPTURE_SIGMA" == 1.0 ]] && TAIL_OVERRIDES+=( "model.config.action_expert.capture_sigma_future=1.0" )
# capture grad: that sigma-1 forward runs with grad, so the action loss also trains the backbone through its K/V
[[ "$VWAM_CAPTURE_GRAD" == 1 ]] && TAIL_OVERRIDES+=( "model.config.action_expert.capture_grad=True" )
if [[ "$VWAM_FRED_SD" == 1 ]]; then
    TAIL_OVERRIDES+=(
        "model.config.action_expert.fred_sd_layers=${VWAM_FRED_SD_LAYERS}"
        "model.config.action_expert.fred_sd_gamma=${VWAM_FRED_SD_GAMMA}"
        "model.config.action_expert.fred_sd_grad_accum=${GRAD_ACCUM}"
        # the student heads train at x5 like the ActionDiT (experiment lr_multipliers); teacher heads are
        # buffers and never reach the optimizer, and neither is in the base checkpoint
        "optimizer.keys_to_select=[moe_gen,time_embedder,vae2llm,llm2vae,action_dit,fred_sd_student]"
        "checkpoint.keys_to_skip_loading=['net_ema.',action_dit,fred_sd_]"
    )
fi
# FRED's augmentation (one draw per clip on every view: crop, small rotation, mild colour jitter). Training only;
# serving gives an augmented run's checkpoints FRED's deterministic centred crop (vwam/eval/serve_fred_policy.py).
[[ "$VWAM_IMAGE_AUG" != none ]] \
    && TAIL_OVERRIDES+=( "dataloader_train.dataloader.datasets.robocasa_gr00t.dataset.image_aug=${VWAM_IMAGE_AUG}" )
# hue_on_gpu (both arms): its hue step, the costly one on the CPU, runs on the GPU on the composed frames instead of on
# each view in the loader workers (0: in the workers, as before). The experiment ties the dataset to this model key.
[[ "$VWAM_HUE_ON_GPU" == 1 ]] && TAIL_OVERRIDES+=( "model.config.action_expert.image_aug_hue_on_gpu=True" )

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

KNOBS="init=${VWAM_INIT} dropout=${VWAM_DROPOUT} action_schedule=${VWAM_ACTION_SCHEDULE} capture_sigma=${VWAM_CAPTURE_SIGMA} capture_grad=${VWAM_CAPTURE_GRAD} detach_kv=${VWAM_DETACH_KV} history=${VWAM_HISTORY} loss_over=${VWAM_LOSS_OVER} fred_sd=${VWAM_FRED_SD} fred_sd_layers=${VWAM_FRED_SD_LAYERS} fred_sd_gamma=${VWAM_FRED_SD_GAMMA} image_aug=${VWAM_IMAGE_AUG} hue_on_gpu=${VWAM_HUE_ON_GPU}"
SUMMARY="arm=${VWAM_ARM} run=${RUN_NAME} | GBS ${GBS} = ${_VWAM_WORLD} ranks (${NNODES:-1} node(s) x ${NPROC_PER_NODE}) x ${PER_RANK} x GA ${GRAD_ACCUM} | max_iter ${MAX_ITER} save_iter ${SAVE_ITER} | clip ${CLIP_FRAMES} frames"
if [[ "${VWAM_DRY_RUN:-0}" == 1 ]]; then
    echo "[vwam] dry run: ${SUMMARY}"
    echo "[vwam] knobs: ${KNOBS}"
    echo "[vwam] changed from the arm: ${_VWAM_CHANGED[*]:-none}"
    echo "[vwam] resume: VWAM_RESUME_ITER=${VWAM_RESUME_ITER} (${_VWAM_LATEST})"
    echo "[vwam] env: ROBOCASA_GR00T_ROOT=${ROBOCASA_GR00T_ROOT} ROBOCASA_GR00T_RESOLUTION=${ROBOCASA_GR00T_RESOLUTION} ROBOCASA_GR00T_CHUNK_LENGTH=${ROBOCASA_GR00T_CHUNK_LENGTH} ROBOCASA_GR00T_ACTION_VIDEO_FREQ_RATIO=${ROBOCASA_GR00T_ACTION_VIDEO_FREQ_RATIO} ROBOCASA_GR00T_NUM_HISTORY_VIDEO_LATENTS=${ROBOCASA_GR00T_NUM_HISTORY_VIDEO_LATENTS}"
    echo "[vwam] toml: ${TOML_FILE}"
    printf '[vwam] override: %s\n' "${TAIL_OVERRIDES[@]}"
    exit 0
fi

echo ">>> Video-WAM RoboCasa: ${SUMMARY}"
echo ">>> knobs: ${KNOBS} | changed from the arm: ${_VWAM_CHANGED[*]:-none}"
source "$(dirname "${BASH_SOURCE[0]}")/_sft_launcher_common.sh"
