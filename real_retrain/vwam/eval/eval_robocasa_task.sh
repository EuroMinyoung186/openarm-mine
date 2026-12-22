#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

# One RoboCasa kitchen task of FRED's public eval with a Video-WAM checkpoint as the policy.
#
#   FRED_ROOT=<FRED checkout> ROBOCASA_GR00T_META=<robocasa_mg_gr00t_300>/meta \
#     bash vwam/eval/eval_robocasa_task.sh <checkpoint dir> <output dir> <task>
#
# <checkpoint dir> = <eval-minimal run>/checkpoints/iter_XXXXXXXXX written by vwam/eval/export_eval_minimal.py
# (the run's config.yaml two levels up, EVAL_MINIMAL.json beside it: the EMA weights). The client side is FRED's
# public eval, unchanged: its rollout client, env seeds, 720-step episodes, 16-step action chunks, render check
# and success counting (FRED_ROOT/fred/eval/rollout_policy.py, fred/eval/render_check.py,
# run_scripts/eval/success_rates.py, the kitchen sim venv fred/eval/sim/robocasa/robocasa_kitchen_uv/.venv and
# FRED's root .venv). Only the server is this repository's: vwam/eval/serve_fred_policy.py in this repository's
# .venv. The serving defaults are the Video-WAM eval rule (EMA, joint sampler 1 step, CFG off);
# C3_SERVER_ARGS="--num-steps 4" serves the 4-step joint sampler.
#
# FRED's client resumes a task from the episodes already in <output dir>/<task>/. So that a resume never mixes two
# configurations, the task dir records what produced it (vwam_eval_provenance.txt: the checkpoint and the hashes of
# its manifest and config, the action layout, the server and wrapper flags, the VAE path, the episode settings, and
# both repositories' revision and uncommitted changes); anything different is refused, as is a task dir holding
# episodes without that record. Use another output dir for another configuration.
#
# Optional env: N_EPISODES (50), N_ENVS (1), PORT (5555; must be free), C3_SERVER_ARGS (extra server flags),
#   C3_WRAPPER_ARGS (serve_fred_policy.py's own flags), C3_VAE_PATH (this machine's Wan2.2_VAE.pth, see step 1).
set -euo pipefail
[ "$#" -eq 3 ] || { echo "usage: $0 <checkpoint dir> <output dir> <task>" >&2; exit 2; }
TASK="$3"
CKPT="$(cd "$1" && pwd)"
mkdir -p "$2"
OUT="$(cd "$2" && pwd)"
VWAM_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
: "${FRED_ROOT:?FRED_ROOT must be a FRED checkout (rollout client, sim venvs, success counting)}"
: "${ROBOCASA_GR00T_META:?ROBOCASA_GR00T_META must be robocasa_mg_gr00t_300/meta}"
FRED_ROOT="$(cd "$FRED_ROOT" && pwd)"
export FRED_ROOT
ROBOCASA_GR00T_META="$(cd "$ROBOCASA_GR00T_META" && pwd)"
# The checkpoint, its config, the action layout and the port come from this script's own arguments; an extra flag
# for any of them would be served without being recorded below. Each word is checked as the invocation splits it,
# and an abbreviation of a refused flag is refused too.
forbid_flags() {  # <name> <value> <flag>...
  local name="$1" value="$2" tok flag
  shift 2
  for tok in $value; do
    case "$tok" in --?*) ;; *) continue ;; esac
    tok="${tok%%=*}"
    for flag in "$@"; do
      [[ "$flag" == "$tok"* ]] && { echo "$name must not set $flag (got $tok): it comes from this script's own arguments" >&2; exit 2; }
    done
  done
  return 0
}
forbid_flags C3_SERVER_ARGS "${C3_SERVER_ARGS:-}" --checkpoint-path --config-file
forbid_flags C3_WRAPPER_ARGS "${C3_WRAPPER_ARGS:-}" --dataset-meta-dir --port --host
if [ -n "${C3_VAE_PATH:-}" ]; then
  [ -f "$C3_VAE_PATH" ] || { echo "C3_VAE_PATH=$C3_VAE_PATH not found" >&2; exit 1; }
  C3_VAE_PATH="$(cd "$(dirname "$C3_VAE_PATH")" && pwd)/$(basename "$C3_VAE_PATH")"
fi
PORT="${PORT:-5555}"
N_ENVS="${N_ENVS:-1}"
N_EPISODES="${N_EPISODES:-50}"
MAX_EPISODE_STEPS=720
SIM="$FRED_ROOT/fred/eval/sim/robocasa/robocasa_kitchen_uv/.venv/bin/python"
FRED_PY="$FRED_ROOT/.venv/bin/python"
VWAM_PY="$VWAM_ROOT/.venv/bin/python"
for f in "$SIM" "$FRED_PY" "$VWAM_PY"; do [ -x "$f" ] || { echo "missing interpreter $f" >&2; exit 1; }; done
TASK_DIR="$OUT/${TASK#*/}"
mkdir -p "$TASK_DIR"
port_open() { "$FRED_PY" -c "import socket, sys; sys.exit(socket.socket().connect_ex(('127.0.0.1', $PORT)))" 2>/dev/null; }
sha_of() { "$FRED_PY" -c 'import hashlib, os, sys; p = sys.argv[1]; print(hashlib.sha256(open(p, "rb").read()).hexdigest() if os.path.isfile(p) else "none")' "$1"; }
# revision + a hash of the uncommitted tracked changes, so that a resume after a code edit is refused too. Read-only
# git calls; safe.directory lets a checkout owned by another user (shared storage) be read.
git_state() {
  local rev dirty
  rev="$(git -c safe.directory='*' -C "$1" rev-parse HEAD)" || { echo "cannot read the git revision of $1" >&2; return 1; }
  dirty="$(git -c safe.directory='*' -C "$1" diff HEAD | "$FRED_PY" -c 'import hashlib, sys; print(hashlib.sha256(sys.stdin.buffer.read()).hexdigest()[:16])')" \
    || { echo "cannot read the uncommitted changes of $1" >&2; return 1; }
  echo "$rev dirty=$dirty"
}

# 0. provenance: a resume must continue the same configuration
RUN_DIR="$(cd "$CKPT/../.." && pwd)"
RUN_CONFIG="$RUN_DIR/config.yaml"
[ -f "$RUN_CONFIG" ] || { echo "no run config.yaml at $RUN_CONFIG" >&2; exit 1; }
[ -f "$RUN_DIR/EVAL_MINIMAL.json" ] || [[ " ${C3_WRAPPER_ARGS:-} " == *" --allow-raw-weights "* ]] \
  || { echo "$RUN_DIR has no EVAL_MINIMAL.json (export the EMA with vwam/eval/export_eval_minimal.py)" >&2; exit 1; }
# Each part is its own assignment, so that a failing helper stops the script instead of leaving a hole in the record.
MANIFEST_SHA="$(sha_of "$RUN_DIR/EVAL_MINIMAL.json")"
CONFIG_SHA="$(sha_of "$RUN_CONFIG")"
MODALITY_SHA="$(sha_of "$ROBOCASA_GR00T_META/modality.json")"
VWAM_STATE="$(git_state "$VWAM_ROOT")"
FRED_STATE="$(git_state "$FRED_ROOT")"
PROVENANCE="$(printf '%s\n' \
  "checkpoint=$CKPT" \
  "manifest_sha256=$MANIFEST_SHA" \
  "config_sha256=$CONFIG_SHA" \
  "meta=$ROBOCASA_GR00T_META modality_sha256=$MODALITY_SHA" \
  "server_args=${C3_SERVER_ARGS:-}" \
  "wrapper_args=${C3_WRAPPER_ARGS:-}" \
  "vae=${C3_VAE_PATH:-}" \
  "task=$TASK n_episodes=$N_EPISODES n_envs=$N_ENVS max_episode_steps=$MAX_EPISODE_STEPS n_action_steps=16" \
  "vwam=$VWAM_STATE" \
  "fred=$FRED_STATE")"
if [ -f "$TASK_DIR/vwam_eval_provenance.txt" ]; then
  [ "$(cat "$TASK_DIR/vwam_eval_provenance.txt")" = "$PROVENANCE" ] || {
    echo "$TASK_DIR was produced by another configuration; refusing to resume into it:" >&2
    diff <(cat "$TASK_DIR/vwam_eval_provenance.txt") <(echo "$PROVENANCE") >&2 || true
    exit 1
  }
elif compgen -G "$TASK_DIR/*.mp4" > /dev/null; then
  echo "$TASK_DIR already holds episodes of unknown origin (no vwam_eval_provenance.txt); use another output dir" >&2
  exit 1
else
  WRITE_PROVENANCE=1   # written once the server is up, so a first attempt that fails before any episode locks nothing
fi

# 0b. a finished task is not run again: all its episodes are present and its last render check ran (the marker), so
#     running the benchmark again does not re-roll the episodes that the render check kept after its last round.
# distinct episode ids below N_EPISODES that have a video, as FRED counts them (one id with two videos counts once)
episodes_present() {
  find "$TASK_DIR" -maxdepth 1 -name '*.mp4' | sed -nE 's/.*-episode_([0-9]+)-(success|failure)\.mp4$/\1/p' \
    | awk -v n="$N_EPISODES" '$1 < n' | sort -u | wc -l | tr -d ' '
}
DONE_MARK="$TASK_DIR/vwam_task_done.txt"
summary() { "$FRED_PY" "$FRED_ROOT/run_scripts/eval/success_rates.py" "$OUT" || echo "(summary over $OUT failed; this task's results are in $TASK_DIR)"; }
if [ -f "$DONE_MARK" ] && [ "$(episodes_present)" -ge "$N_EPISODES" ]; then
  echo "$TASK is complete ($(episodes_present) episodes, render check done); not run again"
  summary
  exit 0
fi
rm -f "$DONE_MARK"

# 1. policy server (this repository's venv; LD_LIBRARY_PATH cleared like the training jobs)
# The run's config.yaml carries the training machine's absolute paths. Serving reads one of them, the Wan2.2 VAE
# (tokenizer vae_path); C3_VAE_PATH points it at this machine's copy of the same file, in a per-task config copy.
# The new value is written as a double-quoted YAML scalar (JSON escaping), so no path character can end it early.
SERVE_CONFIG="$RUN_CONFIG"
if [ -n "${C3_VAE_PATH:-}" ]; then
  SERVE_CONFIG="$TASK_DIR/config.serve.yaml"
  "$VWAM_PY" - "$RUN_CONFIG" "$SERVE_CONFIG.tmp" "$C3_VAE_PATH" <<'PY'
import json, re, sys
src, dst, vae = sys.argv[1:4]
text, n = re.subn(r"(?m)^([ \t]*vae_path:).*$", lambda m: f"{m.group(1)} {json.dumps(vae)}", open(src).read())
assert n >= 1, f"no vae_path line in {src}"
open(dst, "w").write(text)
PY
  mv "$SERVE_CONFIG.tmp" "$SERVE_CONFIG"
fi
VAE="$("$VWAM_PY" - "$SERVE_CONFIG" <<'PY'
import re, sys
import yaml  # a dependency of the framework; reads the line the way its config loader will
for line in open(sys.argv[1]):
    if re.match(r"^[ \t]*vae_path:", line):
        print(yaml.safe_load(line.strip())["vae_path"])
        break
PY
)"
[ -f "$VAE" ] || { echo "VAE $VAE (from $SERVE_CONFIG) is not on this machine; set C3_VAE_PATH" >&2; exit 1; }
if port_open; then echo "port $PORT is already in use: another policy server would answer this task's rollouts" >&2; exit 1; fi
LD_LIBRARY_PATH= PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "$VWAM_PY" "$VWAM_ROOT/vwam/eval/serve_fred_policy.py" \
  --port "$PORT" --dataset-meta-dir "$ROBOCASA_GR00T_META" ${C3_WRAPPER_ARGS:-} -- \
  --checkpoint-path "$CKPT" --config-file "$SERVE_CONFIG" ${C3_SERVER_ARGS:-} > "$TASK_DIR/server.log" 2>&1 &
SERVER_PID=$!
CLIENT_PID=""
# on any exit (an error, Ctrl-C, a TERM from eval_robocasa.sh) the server and a running rollout client go too
trap 'kill $SERVER_PID ${CLIENT_PID:-} 2>/dev/null || true' EXIT
trap 'exit 130' INT TERM
# Ready = this server announced its port (serve_fred_policy.py prints it only after it has bound the port), it is
# still alive, and the port answers.
until grep -qE "ready on tcp://[^ ]*:${PORT}\$" "$TASK_DIR/server.log" 2>/dev/null && port_open; do
  kill -0 $SERVER_PID 2>/dev/null || { echo "server died, see $TASK_DIR/server.log" >&2; exit 1; }
  sleep 2
done
kill -0 $SERVER_PID 2>/dev/null || { echo "server died, see $TASK_DIR/server.log" >&2; exit 1; }
[ "${WRITE_PROVENANCE:-0}" = 1 ] && echo "$PROVENANCE" > "$TASK_DIR/vwam_eval_provenance.txt"

# 2. simulator client: <task dir>/ gets one mp4 per episode, simulation_results.csv, rollout.log (and server.log above).
#    The client waits on the server without a timeout, so a server that dies mid-episode would leave it waiting for
#    ever: the client runs in the background (its output goes to rollout.log) and is stopped as soon as the server is gone.
rollout() {
  local rc=0
  echo "rollout: $TASK_DIR/rollout.log"
  "$SIM" "$FRED_ROOT/fred/eval/rollout_policy.py" --env-name "$TASK" --policy-client-port "$PORT" --output-dir "$TASK_DIR" \
    --n-episodes "$N_EPISODES" --n-envs "$N_ENVS" --n-action-steps 16 --max-episode-steps "$MAX_EPISODE_STEPS" \
    >> "$TASK_DIR/rollout.log" 2>&1 &
  CLIENT_PID=$!
  while kill -0 "$CLIENT_PID" 2>/dev/null; do
    if ! kill -0 $SERVER_PID 2>/dev/null; then
      kill "$CLIENT_PID" 2>/dev/null || true
      wait "$CLIENT_PID" 2>/dev/null || true
      echo "server died during the rollout, see $TASK_DIR/server.log" >&2
      exit 1
    fi
    sleep 5
  done
  wait "$CLIENT_PID" || rc=$?
  CLIENT_PID=""
  [ "$rc" = 0 ] || { echo "rollout client exited with $rc, see $TASK_DIR/rollout.log" >&2; exit 1; }
  kill -0 $SERVER_PID 2>/dev/null || { echo "server died during the rollout, see $TASK_DIR/server.log" >&2; exit 1; }
}
: > "$TASK_DIR/rollout.log"
rollout

# 2b. render check (the kitchen's three-view recording is what the detector is calibrated on): episodes whose camera
#     images the renderer corrupted are moved to <task dir>/render_quarantine/round<k>/ and re-run with the same
#     seeds, up to 3 rounds (FRED's fred/eval/render_check.py)
for round in 1 2 3; do
  [ "$("$SIM" "$FRED_ROOT/fred/eval/render_check.py" "$TASK_DIR" --quarantine "$round")" -eq 0 ] && break
  rollout
done
"$SIM" "$FRED_ROOT/fred/eval/render_check.py" "$TASK_DIR" > /dev/null
if [ "$(episodes_present)" -ge "$N_EPISODES" ]; then
  echo "complete $(date -u +%FT%TZ): $(episodes_present) episodes, render check done" > "$DONE_MARK"
else
  echo "$TASK has $(episodes_present) of $N_EPISODES episodes after the rollout; run it again to finish" >&2
  exit 1
fi

# 3. success rate (FRED's counting over every task dir under <output dir>)
summary
