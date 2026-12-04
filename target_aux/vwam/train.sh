#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

# Train one Video-WAM recipe from its config file.
#
#   bash vwam/train.sh vwam/configs/base_wam_robocasa.yaml
#   NPROC_PER_NODE=8 bash vwam/train.sh vwam/configs/base_wam_robocasa.yaml # same recipe on 8 GPUs
#   VWAM_DRY_RUN=1 bash vwam/train.sh vwam/configs/base_wam_fred_robocasa.yaml        # print the resolved run, no training
#   bash vwam/train.sh vwam/configs/base_wam_robodojo.yaml                  # the Base WAM (MoT) on RoboDojo
#
# A config names a benchmark (recipe.benchmark: robocasa, the default, robodojo or robotwin) and an arm of its launcher
# body, examples/_vwam_<benchmark>.sh, spells out every knob of that arm, and gives the run's plate and paths
# (paths.dataset fills the benchmark's root: ROBOCASA_GR00T_ROOT, ROBODOJO_ROOT or ROBOTWIN_ROOT). Each key fills its
# environment variable unless the caller already set it (so an exported path or plate wins, as in every launcher
# here); the launcher then refuses a knob that differs from the arm unless the run has its own name (run.name).
# Unknown keys, and keys that are not knobs of the config's benchmark, are refused, so a typo cannot be ignored.
set -euo pipefail
[ "$#" -eq 1 ] || { echo "usage: $0 <config.yaml>" >&2; exit 2; }
CONFIG="$1"
[ -f "$CONFIG" ] || { echo "config not found: $CONFIG" >&2; exit 2; }
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON:-}"
[ -n "$PY" ] || { [ -x "$ROOT/.venv/bin/python" ] && PY="$ROOT/.venv/bin/python" || PY=python3; }

# The parser is read into a variable first: bash 3.2 misparses a heredoc inside $(...).
read -r -d '' PARSE <<'PY' || true
import shlex, sys
import yaml

KEYS = {
    "recipe": {
        "arm": "VWAM_ARM", "init": "VWAM_INIT", "dropout": "VWAM_DROPOUT", "action_schedule": "VWAM_ACTION_SCHEDULE",
        "capture_sigma": "VWAM_CAPTURE_SIGMA", "capture_grad": "VWAM_CAPTURE_GRAD",
        "detach_kv": "VWAM_DETACH_KV", "history": "VWAM_HISTORY", "loss_over": "VWAM_LOSS_OVER",
        "fred_sd": "VWAM_FRED_SD", "fred_sd_layers": "VWAM_FRED_SD_LAYERS", "fred_sd_gamma": "VWAM_FRED_SD_GAMMA",
        "image_aug": "VWAM_IMAGE_AUG", "hue_on_gpu": "VWAM_HUE_ON_GPU",
        "jitter_on_gpu": "VWAM_JITTER_ON_GPU", "state_prefix": "VWAM_STATE_PREFIX",
        # options on top of the RoboDojo / RoboTwin arm (docs/vwam/recipes.md)
        "video_chunk_length": "VWAM_VIDEO_CHUNK_LENGTH", "action_visible_latents": "VWAM_ACTION_VISIBLE_LATENTS",
        "action_layers": "VWAM_ACTION_LAYERS", "critical_phase_sampling": "VWAM_CRITICAL_PHASE_SAMPLING",
        "task_balance": "VWAM_TASK_BALANCE", "seed": "VWAM_SEED",
    },
    "run": {
        "name": "RUN_NAME", "nproc_per_node": "NPROC_PER_NODE", "nnodes": "NNODES", "gbs": "GBS",
        "grad_accum": "GRAD_ACCUM", "max_iter": "MAX_ITER", "save_iter": "SAVE_ITER", "wandb": "VWAM_WANDB",
    },
    "paths": {
        "dataset": "ROBOCASA_GR00T_ROOT", "base_checkpoint": "BASE_CHECKPOINT_PATH", "wan_vae": "WAN_VAE_PATH",
        "output_root": "OUTPUT_ROOT",
    },
}
# The benchmark picks the launcher and the dataset root variable; the RoboCasa launcher has no knob for the recipe keys
# in NOT_ROBOCASA (RoboDojo / RoboTwin only; the RoboDojo launcher refuses those of them that are RoboDojo only).
DATASET_ROOT = {"robocasa": "ROBOCASA_GR00T_ROOT", "robodojo": "ROBODOJO_ROOT", "robotwin": "ROBOTWIN_ROOT"}
NOT_ROBOCASA = (
    "jitter_on_gpu", "state_prefix", "video_chunk_length", "action_visible_latents", "action_layers",
    "critical_phase_sampling", "task_balance", "seed",
)
path = sys.argv[1]
cfg = yaml.safe_load(open(path)) or {}
benchmark = (cfg.get("recipe") or {}).pop("benchmark", None) or "robocasa"
if benchmark not in DATASET_ROOT:
    sys.exit(f"{path}: recipe.benchmark must be one of {sorted(DATASET_ROOT)} (got {benchmark!r})")
KEYS["paths"]["dataset"] = DATASET_ROOT[benchmark]
unknown = [s for s in cfg if s not in KEYS]
unknown += [f"{s}.{k}" for s in KEYS for k in (cfg.get(s) or {}) if k not in KEYS[s]]
if unknown:
    sys.exit(f"{path}: unknown keys {unknown}")
not_robocasa = [k for k in NOT_ROBOCASA if k in (cfg.get("recipe") or {})]
if benchmark == "robocasa" and not_robocasa:
    sys.exit(f"{path}: recipe keys {not_robocasa} are RoboDojo / RoboTwin knobs, not RoboCasa ones")
print(f"BENCHMARK={benchmark}")
if not (cfg.get("recipe") or {}).get("arm"):
    sys.exit(f"{path}: recipe.arm is required")
for section, keys in KEYS.items():
    for key, var in keys.items():
        value = (cfg.get(section) or {}).get(key)
        if value is None or value == "":
            continue
        if isinstance(value, bool):
            sys.exit(f"{path}: {section}.{key} is a YAML boolean; write 0 or 1")
        if isinstance(value, list):
            value = "[" + ",".join(str(v) for v in value) + "]"
        # the caller's environment wins over the config
        print(f'[ -n "${{{var}:-}}" ] || export {var}={shlex.quote(str(value))}')
PY
ASSIGN="$("$PY" -c "$PARSE" "$CONFIG")"
eval "$ASSIGN"
echo ">>> config: $CONFIG"
cd "$ROOT"
# The launcher starts torchrun from PATH. With this repository's venv (the default above), its bin goes first, so the
# run uses the torch it was installed with and works without an activated venv.
if [ "$PY" = "$ROOT/.venv/bin/python" ] && [ -x "$ROOT/.venv/bin/torchrun" ]; then export PATH="$ROOT/.venv/bin:$PATH"; fi
exec bash "examples/launch_vwam_${BENCHMARK}.sh"
