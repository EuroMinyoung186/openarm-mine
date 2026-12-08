#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

# Every RoboCasa kitchen task of FRED's public eval with a Video-WAM checkpoint as the policy (FRED's
# run_scripts/eval/eval_fred.sh, for Video-WAM checkpoints).
#
#   FRED_ROOT=<FRED checkout> ROBOCASA_GR00T_META=<robocasa_mg_gr00t_300>/meta \
#     bash vwam/eval/eval_robocasa.sh <checkpoint dir> <output dir>
#
# <checkpoint dir> = <eval-minimal run>/checkpoints/iter_XXXXXXXXX (vwam/eval/export_eval_minimal.py). Each task runs
# through vwam/eval/eval_robocasa_task.sh (its own policy server, FRED's rollout client, render check, provenance
# record), so the serving defaults are the Video-WAM eval rule: EMA weights, joint sampler 1 step, CFG off, 50 episodes
# of 720 steps.
# Prints the success rate per task and the mean (also <output dir>/results.txt). Re-running on the same output dir
# resumes every task from its episodes.
#
# Optional env: TASKS="<task> ..." (a subset of vwam/eval/tasks_robocasa_kitchen.txt), GPUS="0 1 2 3" (one worker per
#   GPU, each on its own port PORT, PORT+1, ...; default "0"), PORT (5555), and everything eval_robocasa_task.sh reads
#   (N_EPISODES, N_ENVS, C3_SERVER_ARGS, C3_WRAPPER_ARGS, C3_VAE_PATH).
set -euo pipefail
[ "$#" -eq 2 ] || { echo "usage: $0 <checkpoint dir> <output dir>" >&2; exit 2; }
CKPT="$(cd "$1" && pwd)"
mkdir -p "$2"
OUT="$(cd "$2" && pwd)"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${FRED_ROOT:?FRED_ROOT must be a FRED checkout (rollout client, sim venvs, success counting)}"
: "${ROBOCASA_GR00T_META:?ROBOCASA_GR00T_META must be robocasa_mg_gr00t_300/meta}"
[ -x "$FRED_ROOT/.venv/bin/python" ] || { echo "no FRED venv at $FRED_ROOT/.venv (uv sync in the FRED checkout)" >&2; exit 1; }
PORT="${PORT:-5555}"
N_EPISODES="${N_EPISODES:-50}"
export N_EPISODES

if [ -n "${TASKS:-}" ]; then
  read -ra TASK_LIST <<< "$TASKS"
else
  TASK_LIST=()
  while IFS= read -r line; do
    case "$line" in ''|'#'*) ;; *) TASK_LIST+=("$line") ;; esac
  done < "$HERE/tasks_robocasa_kitchen.txt"
fi
read -ra GPU_LIST <<< "${GPUS:-0}"
(( ${#TASK_LIST[@]} > 0 )) || { echo "no tasks" >&2; exit 2; }
(( ${#GPU_LIST[@]} > 0 )) || { echo "GPUS is empty" >&2; exit 2; }

# Worker w takes tasks w, w + n, w + 2n, ... on GPU GPU_LIST[w] and port PORT + w, one task at a time.
LOG_DIR="$OUT/_logs"
mkdir -p "$LOG_DIR"
worker() {
  local w="$1" i task rc=0
  for (( i = w; i < ${#TASK_LIST[@]}; i += ${#GPU_LIST[@]} )); do
    task="${TASK_LIST[$i]}"
    echo ">>> [gpu ${GPU_LIST[$w]}] $task"
    CUDA_VISIBLE_DEVICES="${GPU_LIST[$w]}" PORT=$(( PORT + w )) \
      bash "$HERE/eval_robocasa_task.sh" "$CKPT" "$OUT" "$task" > "$LOG_DIR/${task#*/}.log" 2>&1 \
      || { echo "!!! $task failed, see $LOG_DIR/${task#*/}.log"; rc=1; }
  done
  return $rc
}
PIDS=()
# Ctrl-C or a TERM stops every worker with its servers and simulators: background jobs of a script ignore SIGINT, and
# without this they would keep their GPUs and ports and go on writing into the output dir.
# Each process is stopped before its children are listed, so a worker cannot start its next task while the tree is
# being taken down; it gets TERM and CONT once its children are gone.
kill_tree() {
  local p c
  for p in "$@"; do
    kill -STOP "$p" 2>/dev/null || continue
    for c in $(pgrep -P "$p"); do kill_tree "$c"; done
    kill -TERM "$p" 2>/dev/null || true
    kill -CONT "$p" 2>/dev/null || true
  done
}
trap 'trap - INT TERM; echo "stopping all workers" >&2; kill_tree ${PIDS[@]+"${PIDS[@]}"}; exit 130' INT TERM
for (( w = 0; w < ${#GPU_LIST[@]}; w++ )); do
  worker "$w" &
  PIDS+=($!)
done
FAILED=0
for pid in "${PIDS[@]}"; do wait "$pid" || FAILED=1; done

# FRED's counting (success / episodes per task, then the mean over tasks), and a line on what is incomplete. A task is
# complete when its episode videos are all there and its last render check ran (eval_robocasa_task.sh's marker): the CSV
# keeps the rows of episodes the render check moved away, so its row count can read complete while episodes are missing.
"$FRED_ROOT/.venv/bin/python" "$FRED_ROOT/run_scripts/eval/success_rates.py" "$OUT" | tee "$OUT/results.txt"
"$FRED_ROOT/.venv/bin/python" - "$OUT" "$N_EPISODES" "${TASK_LIST[@]}" <<'PY' | tee -a "$OUT/results.txt"
import pathlib, re, sys
out, n, tasks = pathlib.Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3:]
ep = re.compile(r"-episode_(\d+)-(?:success|failure)\.mp4$")
short = []
for t in tasks:
    d = out / t.split("/", 1)[-1]
    eps = {int(m.group(1)) for f in d.glob("*.mp4") if (m := ep.search(f.name))} if d.is_dir() else set()
    eps = {e for e in eps if e < n}  # the ids the task owes, as eval_robocasa_task.sh counts them
    marked = (d / "vwam_task_done.txt").is_file()
    if len(eps) < n or not marked:
        short.append(f"{d.name} {len(eps)}/{n}" + ("" if marked else " (render check not finished)"))
print(f"complete: {len(tasks) - len(short)}/{len(tasks)} tasks" + (f"; incomplete: {', '.join(short)}" if short else ""))
if short:
    print("the mean above is not final: it includes the incomplete tasks as they stand")
PY
exit $FAILED
