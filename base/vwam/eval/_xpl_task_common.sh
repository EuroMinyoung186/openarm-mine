# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.
# shellcheck shell=bash

# Sourced by the RoboDojo and RoboTwin 2.0 eval scripts: what both benchmarks share. A one-task script
# (eval_robodojo_task.sh, eval_robotwin_task.sh) sets CKPT (absolute), OUT (absolute), TASK, BENCH_DIR (the benchmark
# checkout), RESULT_DIR (where the benchmark writes this task's episodes under OUT), and the bench's serving constants
# STATS (normalizer_stats stem), FPS (the dataset fps), DOMAIN and EXEC, then calls
#   vwam_prepare "<bench provenance line>"   checks, the serving flags, the provenance record (resume rule)
#   vwam_serve                               the policy server, ready once its /info names this task's config; then
#                                            the provenance record of a new task dir
#   vwam_workspace <ws>                      the benchmark's cwd for this task: its checkout, eval_result -> OUT
#   vwam_client <log> <dir> <command>...     the simulator client in <dir>, stopped when the server dies and by the
#                                            watchdogs below (PROGRESS_RE: the bench's per-episode line, OOM_HINT,
#                                            OOM_STEP_DOWN)
# An every-task script (eval_robodojo.sh, eval_robotwin.sh) sets CKPT, OUT and TASK_LIST and calls
#   vwam_run_tasks <one-task script>         one worker per GPU of GPUS ("0"), worker w on port PORT + w
# Env read here: PORT (5555; must be free), C3_SERVER_ARGS (extra server flags), C3_VAE_PATH (this machine's
# Wan2.2_VAE.pth), XPL_PY (the adapter's python; default <checkout>/XPolicyLab/.venv/bin/python), CUDA_VISIBLE_DEVICES
# (one GPU id: the server, the adapter and the simulator all run on it), STALL_MIN (the stall watchdog's minutes),
# C3_VIDEO_THEN_ACTION (<V>:<A>, e.g. 2:10: the video-then-action sampler instead of the joint one; vwam_sampler).

VWAM_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VWAM_PY="$VWAM_ROOT/.venv/bin/python"
ADAPTER="$VWAM_ROOT/vwam/eval/xpl/Cosmos3"
PORT="${PORT:-5555}"
NUM_STEPS=10  # the joint sampler: video 10 + action 10 steps, UniPC at the training shift (no --shift)
GUIDANCE=1.0  # CFG off
# Several environments per GPU (docs/vwam/eval.md, "Several environments per GPU"): the defaults, in one place.
DEFAULT_NUM_ENVS=4   # RoboDojo: episodes at a time in the task's one simulator (NUM_ENVS); _random tasks run 1
DEFAULT_MAX_ENVS=5   # RoboDojo: a larger NUM_ENVS is refused (MAX_ENVS); the most measured next to the server on 48 GB
DEFAULT_WORKERS=1    # RoboTwin: simulator processes per task (WORKERS); 2 runs out of renderer memory on 48 GB
DEFAULT_STALL_MIN=45 # every bench: no progress line for this many minutes stops the task (STALL_MIN; 0: off)
DEFAULT_AUTO_ENVS=1  # RoboDojo: a GPU out-of-memory line at N > 1 envs resumes the task at N - 1 (AUTO_ENVS; 0: fails)
DEFAULT_ENVS_TABLE="$VWAM_ROOT/vwam/eval/robodojo_gpu_peak_mib.txt"  # RoboDojo: one-env peaks (ENVS_TABLE; empty: off)
DEFAULT_ENV_MIB_LIMIT=44600   # RoboDojo: a task starts at the most envs whose predicted peak stays at or under this
DEFAULT_ENV_MIB_PER_ENV=740   # RoboDojo: MiB each further env adds to the one-env peak (ENV_MIB_LIMIT, ENV_MIB_PER_ENV)
# The watchdogs' patterns in the simulator's output (vwam_client). A GPU out-of-memory line: Isaac Sim (RoboDojo) hangs
# after its Vulkan ERROR_OUT_OF_DEVICE_MEMORY, SAPIEN's denoiser (RoboTwin) degrades the renders without failing. A
# CUDA error the simulator's own restart does not catch: PhysX error 700 or a lost CUDA context leaves Isaac Sim alive
# but stepping nothing.
WATCH_OOM='ERROR_OUT_OF_DEVICE_MEMORY|OIDN Error: out of memory'
WATCH_CUDA='Cuda context manager error|failed! 700|failed with error 700'

die() { echo "$*" >&2; exit 1; }
# The sampler's server flags, SAMPLER_FLAGS: the joint sampler, NUM_STEPS steps for the video and the action; or, with
# C3_VIDEO_THEN_ACTION=<V>:<A>, the video V steps on the joint sampler (its UniPC grid at the training shift) and then
# the action A steps alone on the K/V of the last video step (the server's --action-after-video-steps; Euler on the
# grid of the run's shift_action). Only for a run trained with the independent action schedule (INDEPENDENT=true, from
# its config.yaml), whose action has a noise level of its own; the step counts are then the script's, not
# C3_SERVER_ARGS's.
vwam_sampler() {
  SAMPLER_FLAGS=(--num-steps "$NUM_STEPS")
  [ -n "${C3_VIDEO_THEN_ACTION:-}" ] || return 0
  [[ "$C3_VIDEO_THEN_ACTION" =~ ^([1-9][0-9]*):([1-9][0-9]*)$ ]] \
    || die "C3_VIDEO_THEN_ACTION=$C3_VIDEO_THEN_ACTION: <video steps>:<action steps>, e.g. 2:10"
  SAMPLER_FLAGS=(--num-steps "${BASH_REMATCH[1]}" --action-after-video-steps "${BASH_REMATCH[2]}")
  [ "$INDEPENDENT" = true ] \
    || die "C3_VIDEO_THEN_ACTION=$C3_VIDEO_THEN_ACTION needs a run trained with the independent action schedule (independent_action_schedule: true in its config.yaml)"
  forbid_flags C3_SERVER_ARGS "${C3_SERVER_ARGS:-}" --num-steps --action-after-video-steps --action-prefill-steps
}
# The checkpoint, its config and the port come from the script's own arguments; an extra flag for any of them would
# be served without being recorded. Each word is checked as the invocation splits it, abbreviations included.
forbid_flags() {  # <name> <value> <flag>...
  local name="$1" value="$2" tok flag
  shift 2
  for tok in $value; do
    case "$tok" in --?*) ;; *) continue ;; esac
    tok="${tok%%=*}"
    for flag in "$@"; do
      [[ "$flag" == "$tok"* ]] && die "$name must not set $flag (got $tok): it comes from this script's own arguments"
    done
  done
  return 0
}
port_open() { "$VWAM_PY" -c "import socket, sys; sys.exit(socket.socket().connect_ex(('127.0.0.1', $PORT)))" 2>/dev/null; }
# Stops each process and its descendants. Each process is stopped before its children are listed, so it cannot start
# another one while the tree is being taken down; it gets TERM and CONT once its children are gone. KILLED collects them.
kill_tree() {
  local p c
  for p in "$@"; do
    kill -STOP "$p" 2>/dev/null || continue
    KILLED+=("$p")
    for c in $(pgrep -P "$p"); do kill_tree "$c"; done
    kill -TERM "$p" 2>/dev/null || true
    kill -CONT "$p" 2>/dev/null || true
  done
}
sha_of() { "$VWAM_PY" -c 'import hashlib, os, sys; p = sys.argv[1]; print(hashlib.sha256(open(p, "rb").read()).hexdigest() if os.path.isfile(p) else "none")' "$1"; }
# revision + a hash of the uncommitted tracked changes, so that a resume after a code edit is refused too. Read-only
# git calls; safe.directory lets a checkout owned by another user (shared storage) be read.
git_state() {
  local rev dirty
  rev="$(git -c safe.directory='*' -C "$1" rev-parse HEAD)" || { echo "cannot read the git revision of $1" >&2; return 1; }
  dirty="$(git -c safe.directory='*' -C "$1" diff HEAD | "$VWAM_PY" -c 'import hashlib, sys; print(hashlib.sha256(sys.stdin.buffer.read()).hexdigest()[:16])')" \
    || { echo "cannot read the uncommitted changes of $1" >&2; return 1; }
  echo "$rev dirty=$dirty"
}

vwam_prepare() {  # <bench provenance line>
  [ -x "$VWAM_PY" ] || die "missing interpreter $VWAM_PY (this repository's venv)"
  XPL_PY="${XPL_PY:-$BENCH_DIR/XPolicyLab/.venv/bin/python}"
  [ -x "$XPL_PY" ] || die "XPL_PY=$XPL_PY is not executable (the adapter's python: a venv with XPolicyLab installed)"
  [ "$(cd -P "$BENCH_DIR/XPolicyLab/policy/Cosmos3" 2>/dev/null && pwd)" = "$(cd -P "$ADAPTER" && pwd)" ] \
    || die "$BENCH_DIR/XPolicyLab/policy/Cosmos3 is not this repository's adapter: ln -sfn $ADAPTER $BENCH_DIR/XPolicyLab/policy/Cosmos3"
  GPU="${CUDA_VISIBLE_DEVICES:-0}"
  [[ "$GPU" =~ ^[0-9]+$ ]] || die "CUDA_VISIBLE_DEVICES=$GPU: one GPU index per task (the simulator client selects it by index)"
  [[ "$EXEC" =~ ^[1-9][0-9]*$ ]] || die "C3_EXEC=$EXEC: the actions executed per chunk, a positive integer"
  STALL_MIN="${STALL_MIN:-$DEFAULT_STALL_MIN}"
  [[ "$STALL_MIN" =~ ^[0-9]+$ ]] || die "STALL_MIN=$STALL_MIN: whole minutes, 0 = off"
  forbid_flags C3_SERVER_ARGS "${C3_SERVER_ARGS:-}" --checkpoint-path --config-file --port --host
  if [ -n "${C3_VAE_PATH:-}" ]; then
    [ -f "$C3_VAE_PATH" ] || die "C3_VAE_PATH=$C3_VAE_PATH not found"
    C3_VAE_PATH="$(cd "$(dirname "$C3_VAE_PATH")" && pwd)/$(basename "$C3_VAE_PATH")"
  fi
  TASK_DIR="$OUT/$TASK"
  mkdir -p "$TASK_DIR"

  # The EMA copy of exactly this checkpoint (export_eval_minimal.py): served as net.*, the only weights the server loads.
  RUN_DIR="$(cd "$CKPT/../.." && pwd)"
  RUN_CONFIG="$RUN_DIR/config.yaml"
  [ -f "$RUN_CONFIG" ] || die "no run config.yaml at $RUN_CONFIG"
  WEIGHTS="$("$VWAM_PY" - "$RUN_DIR/EVAL_MINIMAL.json" "$(basename "$CKPT")" <<'PY'
import json, os, sys
path, it = sys.argv[1:3]
if not os.path.isfile(path):
    sys.exit(f"no {path}: export the EMA with vwam/eval/export_eval_minimal.py (the server would load the raw net.*)")
m = json.load(open(path))
if m.get("weights") != "ema" or m.get("iter") != it:
    sys.exit(f"{path} is for weights={m.get('weights')!r} iter={m.get('iter')!r}, not the EMA of {it}")
print(f"weights=ema as {m.get('written_as', '?')} from {m.get('source')}")
PY
)" || exit 1

  # What serving reads from the run's config.yaml, line by line (as serve_fred_policy.training_image_aug does): the
  # training image augmentation (the crop the adapter applies), whether the state prefix is on, the canvas, and whether
  # the action trained on its own noise level (vwam_sampler).
  local facts
  facts="$("$VWAM_PY" - "$RUN_CONFIG" <<'PY'
import re, sys
import yaml  # a dependency of the framework; reads each line the way its config loader will

vals = {}
for line in open(sys.argv[1]):
    m = re.match(r"^\s*(image_aug|state_prefix|canvas|canvas_layout|independent_action_schedule):(.*)$", line)
    if m:
        vals.setdefault(m.group(1), set()).add(yaml.safe_load(m.group(2)) if m.group(2).strip() else None)
for key, ok in (("image_aug", {None, "moderate_allview"}), ("canvas", {"stretch"}), ("canvas_layout", {"t320"})):
    got = vals.get(key, {None} if key == "image_aug" else set())
    if len(got) > 1 or not got <= ok:
        sys.exit(f"{sys.argv[1]}: {key}={sorted(map(str, got))}; the adapter serves {sorted(map(str, ok))} only")
aug = next(iter(vals.get("image_aug", {None})))
flags = ("true" if True in vals.get(k, set()) else "false" for k in ("state_prefix", "independent_action_schedule"))
print(aug or "none", *flags)
PY
)" || exit 1
  read -r IMAGE_AUG STATE_PREFIX INDEPENDENT <<< "$facts"
  vwam_sampler

  local ds="$VWAM_ROOT/cosmos_framework/data/generator/action/datasets/robodojo_lerobot_dataset.py"
  local ns="$VWAM_ROOT/cosmos_framework/data/generator/action/normalizer_stats"
  # The view sentence of the prompt: the RoboDojo loader's, which the RoboTwin loader inherits.
  local vd
  vd="$("$VWAM_PY" - "$ds" <<'PY'
import ast, sys
print(next(ast.literal_eval(n.value) for n in ast.parse(open(sys.argv[1]).read()).body
           if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "_VIEW_DESCRIPTION"))
PY
)" || die "no _VIEW_DESCRIPTION in $ds"
  for f in "$ns/${STATS}_stats.json" "$ns/${STATS}_state_stats.json"; do [ -f "$f" ] || die "missing $f"; done
  SERVER_FLAGS=(--action-normalization meanstd --action-stats-path "$ns/${STATS}_stats.json")
  # The state prefix exactly when the run trained with it: the server refuses a state-prefix run without the state
  # stats, and would serve an extra state token to a run without one.
  if [ "$STATE_PREFIX" = true ]; then
    SERVER_FLAGS+=(--state-stats-path "$ns/${STATS}_state_stats.json" --state-normalization meanstd)
  fi
  SERVER_FLAGS+=(--prompt-format json --viewpoint concat_view --view-description "$vd" --fps "$FPS"
    "${SAMPLER_FLAGS[@]}" --guidance "$GUIDANCE")

  # Provenance: a resume must continue the same configuration. Each part is its own assignment, so that a failing
  # helper stops the script instead of leaving a hole in the record.
  local manifest_sha config_sha vwam_state bench_state xpl_state
  manifest_sha="$(sha_of "$RUN_DIR/EVAL_MINIMAL.json")"
  config_sha="$(sha_of "$RUN_CONFIG")"
  vwam_state="$(git_state "$VWAM_ROOT")"
  bench_state="$(git_state "$BENCH_DIR")"
  xpl_state="$(git_state "$BENCH_DIR/XPolicyLab")"
  PROVENANCE="$(printf '%s\n' \
    "checkpoint=$CKPT" \
    "manifest_sha256=$manifest_sha" \
    "config_sha256=$config_sha" \
    "image_aug=$IMAGE_AUG state_prefix=$STATE_PREFIX" \
    "server_flags=${SERVER_FLAGS[*]}" \
    "server_args=${C3_SERVER_ARGS:-}" \
    "vae=${C3_VAE_PATH:-}" \
    "$1" \
    "vwam=$vwam_state" \
    "benchmark=$bench_state" \
    "xpolicylab=$xpl_state")"
  if [ -f "$TASK_DIR/vwam_eval_provenance.txt" ]; then
    [ "$(cat "$TASK_DIR/vwam_eval_provenance.txt")" = "$PROVENANCE" ] || {
      echo "$TASK_DIR was produced by another configuration; refusing to resume into it:" >&2
      diff <(cat "$TASK_DIR/vwam_eval_provenance.txt") <(echo "$PROVENANCE") >&2 || true
      exit 1
    }
  elif [ -e "$RESULT_DIR" ]; then
    die "$RESULT_DIR already holds episodes of unknown origin (no $TASK_DIR/vwam_eval_provenance.txt); use another output dir"
  else
    WRITE_PROVENANCE=1   # written once the server is up, so a first attempt that fails before any episode locks nothing
  fi
}

vwam_serve() {
  # The run's config.yaml carries the training machine's absolute paths; serving reads one of them, the Wan2.2 VAE
  # (tokenizer vae_path). The per-task copy points it at C3_VAE_PATH when set (a double-quoted YAML scalar, JSON
  # escaping, so no path character can end it early), and names this task's server in /info (config_file).
  SERVE_CONFIG="$TASK_DIR/config.serve.yaml"
  "$VWAM_PY" - "$RUN_CONFIG" "$SERVE_CONFIG.tmp" "${C3_VAE_PATH:-}" <<'PY'
import json, re, sys
src, dst, vae = sys.argv[1:4]
text = open(src).read()
if vae:
    text, n = re.subn(r"(?m)^([ \t]*vae_path:).*$", lambda m: f"{m.group(1)} {json.dumps(vae)}", text)
    assert n >= 1, f"no vae_path line in {src}"
open(dst, "w").write(text)
PY
  mv "$SERVE_CONFIG.tmp" "$SERVE_CONFIG"
  local vae
  vae="$("$VWAM_PY" - "$SERVE_CONFIG" <<'PY'
import re, sys
import yaml
for line in open(sys.argv[1]):
    if re.match(r"^[ \t]*vae_path:", line):
        print(yaml.safe_load(line.strip())["vae_path"])
        break
PY
)"
  [ -f "$vae" ] || die "VAE $vae (from $SERVE_CONFIG) is not on this machine; set C3_VAE_PATH"
  if port_open; then die "port $PORT is already in use: another server would answer this task's requests"; fi
  {
    echo "[COSMOS3-SERVE] $WEIGHTS"
    if [ "$IMAGE_AUG" = none ]; then echo "[COSMOS3-SERVE] image_aug=none: views served as captured"
    else echo "[COSMOS3-SERVE] image_aug=$IMAGE_AUG: centred 0.9-area crop on every view before the T-stack (the adapter's)"; fi
    cd "$VWAM_ROOT" && exec env LD_LIBRARY_PATH= PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES="$GPU" \
      "$VWAM_PY" -m cosmos_framework.scripts.action_policy_server_libero \
      --checkpoint-path "$CKPT" --config-file "$SERVE_CONFIG" --output-dir "$TASK_DIR/server_out" "${SERVER_FLAGS[@]}" \
      --host 127.0.0.1 --port "$PORT" ${C3_SERVER_ARGS:-}
  } > "$TASK_DIR/server.log" 2>&1 &
  SERVER_PID=$!
  CLIENT_PID=""
  # on any exit (an error, Ctrl-C, a TERM from the every-task script) the server and a running client go too
  trap 'kill $SERVER_PID 2>/dev/null || true; [ -z "${CLIENT_PID:-}" ] || kill_tree "$CLIENT_PID"' EXIT
  trap 'exit 130' INT TERM
  # Ready = this server answers /info with this task's config (the port was free before it started, and the config
  # copy is per task), and it is still alive.
  local rc
  while :; do
    kill -0 "$SERVER_PID" 2>/dev/null || die "server died, see $TASK_DIR/server.log"
    rc=0
    "$VWAM_PY" - "http://127.0.0.1:$PORT/info" "$SERVE_CONFIG" "$TASK_DIR/server_info.json" <<'PY' || rc=$?
import json, sys, urllib.request
url, config, out = sys.argv[1:4]
try:
    info = json.loads(urllib.request.urlopen(url, timeout=10).read())
except Exception:
    sys.exit(3)
if info.get("config_file") != config:
    sys.exit(f"{url} serves {info.get('config_file')}, not this task's {config}")
json.dump(info, open(out, "w"), indent=1)
PY
    case "$rc" in 0) break ;; 3) sleep 5 ;; *) exit 1 ;; esac
  done
  echo "server ready on port $PORT ($TASK_DIR/server_info.json)"
  if [ "${WRITE_PROVENANCE:-0}" = 1 ]; then echo "$PROVENANCE" > "$TASK_DIR/vwam_eval_provenance.txt"; fi
  export COSMOS3_URL="http://127.0.0.1:$PORT" COSMOS3_DOMAIN="$DOMAIN" COSMOS3_IMAGE_AUG="$IMAGE_AUG" \
    COSMOS3_EXEC_STEPS="$EXEC" COSMOS3_FIRST_CANVAS="$TASK_DIR/first_canvas.png"
}

vwam_workspace() {  # <ws>: every top-level entry of the checkout linked, eval_result -> OUT/eval_result
  local e
  mkdir -p "$1" "$OUT/eval_result"
  for e in "$BENCH_DIR"/*; do
    # a real directory stays: a batched RoboDojo workspace's own copy of an entry (eval_robodojo_task.sh)
    [ "${e##*/}" = eval_result ] || { [ -d "$1/${e##*/}" ] && [ ! -L "$1/${e##*/}" ]; } || ln -sfn "$e" "$1/${e##*/}"
  done
  ln -sfn "$OUT/eval_result" "$1/eval_result"
}

# The simulator client waits on the server without a timeout, so a server that dies mid-episode would leave it waiting
# for ever: the client runs in the background in <dir> (its output appended to <log>), and it is stopped, with every
# process it started, as soon as the server is gone. Three watchdogs stop it the same way, each failing the task with a
# FATAL line (also in <log>); running the task again resumes it:
#   - a GPU out-of-memory line (WATCH_OOM). The message names OOM_HINT (fewer environments); a _result.txt this
#     rollout wrote (RoboTwin's per-setting result) is renamed to _result.txt.gpu_oom, so the setting runs again.
#     With OOM_STEP_DOWN=1 (RoboDojo above one env, AUTO_ENVS) the task does not fail: once the stopped processes are
#     gone (up to 60 s, then KILL), so is their GPU memory, and vwam_client returns 1 with the line in CLIENT_OOM for
#     the caller to resume at fewer environments.
#   - a CUDA error line (WATCH_CUDA).
#   - no progress line (PROGRESS_RE, one per finished episode or round) for STALL_MIN minutes since the client started
#     or since the last one.
# The matching lines are appended to <task dir>/watchdog.log as they come, after a line naming the rollout. Returns the
# client's exit status.
stop_client() {  # [<log> <why>]: the client stopped with every process it started; with a reason, the task failed
  local p end=$(( SECONDS + 60 ))
  KILLED=()
  kill_tree "$CLIENT_PID"
  wait "$CLIENT_PID" 2>/dev/null || true
  CLIENT_PID=""
  if (( $# )); then echo "FATAL: $2" | tee -a "$1" >&2; exit 1; fi
  for p in ${KILLED[@]+"${KILLED[@]}"}; do
    while kill -0 "$p" 2>/dev/null && (( SECONDS < end )); do sleep 1; done
    kill -KILL "$p" 2>/dev/null || true
  done
}
client_oom() {  # <log> <line>: the rollout ran out of GPU memory; the task fails unless OOM_STEP_DOWN=1
  invalidate_results
  CLIENT_OOM="${2:0:200}"
  if [ "${OOM_STEP_DOWN:-0}" != 1 ]; then
    echo "FATAL: GPU out of memory in the simulator ($CLIENT_OOM): $OOM_HINT" | tee -a "$1" >&2
    exit 1
  fi
}
vwam_client() {  # <log> <dir> <command>...
  local log="$1" dir="$2" rc=0 watch="$TASK_DIR/.rollout_watch" lines=0 n since=$SECONDS line
  shift 2
  echo "rollout: $log"
  : > "$watch"
  echo "== $(date -u +%FT%TZ) rollout: $log" >> "$TASK_DIR/watchdog.log"
  CLIENT_OOM=""
  touch "$TASK_DIR/.rollout_start"
  ( set +e; cd "$dir" || exit 1
    "$@" 2>&1 | tee -a "$log" | grep --line-buffered -aE "$WATCH_OOM|$WATCH_CUDA|$PROGRESS_RE" \
      | tee -a "$TASK_DIR/watchdog.log" >> "$watch"
    exit "${PIPESTATUS[0]}" ) &
  CLIENT_PID=$!
  while kill -0 "$CLIENT_PID" 2>/dev/null; do
    kill -0 "$SERVER_PID" 2>/dev/null || stop_client "$log" "server died during the rollout, see $TASK_DIR/server.log"
    if line="$(grep -m1 -aE "$WATCH_OOM" "$watch")"; then
      stop_client
      client_oom "$log" "$line"
      return 1
    elif line="$(grep -m1 -aE "$WATCH_CUDA" "$watch")"; then
      stop_client "$log" "CUDA error in the simulator (${line:0:200}); run the task again to resume it"
    fi
    n="$(grep -caE "$PROGRESS_RE" "$watch")" || true
    (( n == lines )) || { lines=$n; since=$SECONDS; }
    if (( STALL_MIN > 0 && SECONDS - since >= STALL_MIN * 60 )); then
      line="$(grep -aE "$PROGRESS_RE" "$watch" | tail -1 | cut -c1-200)" || true
      stop_client "$log" "no progress line for $STALL_MIN min (STALL_MIN; the last: ${line:-none}); run the task again"
    fi
    sleep 5
  done
  wait "$CLIENT_PID" || rc=$?
  CLIENT_PID=""
  if line="$(grep -m1 -aE "$WATCH_OOM" "$watch")"; then  # printed in the client's last seconds
    client_oom "$log" "$line"
    return 1
  fi
  return "$rc"
}
invalidate_results() {  # a _result.txt this rollout wrote under RESULT_DIR is not counted
  local f
  [ -d "$RESULT_DIR" ] || return 0
  while IFS= read -r f; do
    mv "$f" "$f.gpu_oom" && echo "renamed $f -> $f.gpu_oom (rendered after a GPU out-of-memory line)" >&2
  done < <(find "$RESULT_DIR" -name _result.txt -newer "$TASK_DIR/.rollout_start")
}

vwam_run_tasks() {  # <one-task script>: worker w takes tasks w, w + n, w + 2n, ... on GPUS[w] and port PORT + w
  local script="$1" gpus pid w failed=0
  read -ra gpus <<< "${GPUS:-0}"
  (( ${#TASK_LIST[@]} > 0 )) || die "no tasks"
  (( ${#gpus[@]} > 0 )) || die "GPUS is empty"
  mkdir -p "$OUT/_logs"
  PIDS=()
  # Ctrl-C or a TERM stops every worker with its servers and simulators: background jobs of a script ignore SIGINT, and
  # without this they would keep their GPUs and ports and go on writing into the output dir.
  trap 'trap - INT TERM; echo "stopping all workers" >&2; kill_tree ${PIDS[@]+"${PIDS[@]}"}; exit 130' INT TERM
  for (( w = 0; w < ${#gpus[@]}; w++ )); do
    (
      rc=0
      for (( i = w; i < ${#TASK_LIST[@]}; i += ${#gpus[@]} )); do
        t="${TASK_LIST[$i]}"
        echo ">>> [gpu ${gpus[$w]}] $t"
        CUDA_VISIBLE_DEVICES="${gpus[$w]}" PORT=$(( PORT + w )) bash "$script" "$CKPT" "$OUT" "$t" > "$OUT/_logs/$t.log" 2>&1 \
          || { echo "!!! $t failed, see $OUT/_logs/$t.log"; rc=1; }
      done
      exit $rc
    ) &
    PIDS+=($!)
  done
  for pid in "${PIDS[@]}"; do wait "$pid" || failed=1; done
  return $failed
}

read_tasks() {  # <task list file>: TASK_LIST = TASKS="<task> ..." if set, else the file's lines (no blanks or comments)
  TASK_LIST=()
  if [ -n "${TASKS:-}" ]; then
    read -ra TASK_LIST <<< "$TASKS"
    return
  fi
  local line
  while IFS= read -r line; do
    case "$line" in ''|'#'*) ;; *) TASK_LIST+=("$line") ;; esac
  done < "$1"
}

# RoboDojo's env-count knobs, checked, the defaults from the DEFAULT_* block: NUM_ENVS, MAX_ENVS, AUTO_ENVS, ENVS_TABLE
# (set and empty: no table), ENV_MIB_LIMIT, ENV_MIB_PER_ENV
read_num_envs() {
  NUM_ENVS="${NUM_ENVS:-$DEFAULT_NUM_ENVS}" MAX_ENVS="${MAX_ENVS:-$DEFAULT_MAX_ENVS}"
  AUTO_ENVS="${AUTO_ENVS:-$DEFAULT_AUTO_ENVS}" ENVS_TABLE="${ENVS_TABLE-$DEFAULT_ENVS_TABLE}"
  ENV_MIB_LIMIT="${ENV_MIB_LIMIT:-$DEFAULT_ENV_MIB_LIMIT}" ENV_MIB_PER_ENV="${ENV_MIB_PER_ENV:-$DEFAULT_ENV_MIB_PER_ENV}"
  [[ "$NUM_ENVS" =~ ^[1-9][0-9]*$ ]] || die "NUM_ENVS=$NUM_ENVS: environments per GPU, a positive integer"
  [[ "$MAX_ENVS" =~ ^[1-9][0-9]*$ ]] || die "MAX_ENVS=$MAX_ENVS: a positive integer"
  (( NUM_ENVS <= MAX_ENVS )) || die "NUM_ENVS=$NUM_ENVS > MAX_ENVS=$MAX_ENVS: more environments than were measured to \
fit next to the policy server on a 48 GB GPU (docs/vwam/eval.md, \"Several environments per GPU\"); on a larger GPU \
raise MAX_ENVS as well"
  [[ "$AUTO_ENVS" =~ ^[01]$ ]] || die "AUTO_ENVS=$AUTO_ENVS: 1 (resume at one env fewer on GPU out-of-memory) or 0"
  [ -z "$ENVS_TABLE" ] || [ -f "$ENVS_TABLE" ] || die "ENVS_TABLE=$ENVS_TABLE not found (ENVS_TABLE= for no table)"
  [[ "$ENV_MIB_LIMIT" =~ ^[1-9][0-9]*$ ]] || die "ENV_MIB_LIMIT=$ENV_MIB_LIMIT: MiB, a positive integer"
  [[ "$ENV_MIB_PER_ENV" =~ ^[1-9][0-9]*$ ]] || die "ENV_MIB_PER_ENV=$ENV_MIB_PER_ENV: MiB, a positive integer"
  export NUM_ENVS MAX_ENVS AUTO_ENVS ENVS_TABLE ENV_MIB_LIMIT ENV_MIB_PER_ENV
}

# ENVS, the env count TASK starts at (RoboDojo): 1 for a _random task; else the largest N <= NUM_ENVS with
# peak + ENV_MIB_PER_ENV x (N - 1) <= ENV_MIB_LIMIT, peak = TASK's one-env peak in ENVS_TABLE (at least 1); NUM_ENVS for
# a task not in the table, or without one.
start_envs() {
  local peak
  ENVS=$NUM_ENVS
  case "$TASK" in *_random) ENVS=1; return 0 ;; esac
  [ -n "$ENVS_TABLE" ] || return 0
  peak="$(awk -v t="$TASK" '$1 == t { print $2; exit }' "$ENVS_TABLE")"
  [ -n "$peak" ] || { echo "$TASK is not in $ENVS_TABLE: NUM_ENVS=$NUM_ENVS environments"; return 0; }
  [[ "$peak" =~ ^[0-9]+$ ]] || die "$ENVS_TABLE: $TASK $peak: the one-env peak, an integer (MiB)"
  ENVS=$(( (ENV_MIB_LIMIT - peak) / ENV_MIB_PER_ENV + 1 ))
  ENVS=$(( ENVS < 1 ? 1 : ENVS > NUM_ENVS ? NUM_ENVS : ENVS ))
  echo "$TASK: $ENVS of NUM_ENVS=$NUM_ENVS environments (one-env peak $peak MiB in $ENVS_TABLE, + $ENV_MIB_PER_ENV MiB" \
    "per further env <= ENV_MIB_LIMIT=$ENV_MIB_LIMIT MiB)"
}

read_seeds() {  # SEED_LIST = the seeds of SEEDS ("0"; RoboDojo), each a non-negative integer
  read -ra SEED_LIST <<< "${SEEDS:-0}"
  (( ${#SEED_LIST[@]} > 0 )) || die "SEEDS is empty"
  local s
  for s in "${SEED_LIST[@]}"; do
    [[ "$s" =~ ^(0|[1-9][0-9]*)$ ]] || die "SEEDS=$SEEDS: space-separated non-negative integers"
  done
}
