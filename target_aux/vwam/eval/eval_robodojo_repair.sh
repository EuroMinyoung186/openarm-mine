#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

# A RoboDojo evaluation to the end: every task evaluated, then layout repair until the marker is written.
#
#   ROBODOJO_CHECKOUT=<RoboDojo checkout> GPUS="0 1 2 3" \
#     bash vwam/eval/eval_robodojo_repair.sh <checkpoint dir> <output dir>
#
# The same arguments and env as eval_robodojo.sh (MODE, TASKS, SEEDS, GPUS, PORT and everything the one-task script
# reads). What it does, with vwam/eval/robodojo_layout_repair.py (docs/vwam/eval.md, "Layout repair"):
#   1. runs every task that is not finished yet (eval_robodojo.sh: a finished task starts nothing, an interrupted one
#      resumes), so the command can be the first one on a new output dir or the next one on a finished evaluation;
#   2. per seed, as long as a task needs it: `prepare` for each task the tool calls "repair" (a listed layout has no
#      record) or "fill" (the task holds fewer than its n episodes), `trim` for each "trim", then those tasks run again;
#      `zerofill` for each task the tool calls "zerofill": three fill rounds in a row gave no new episode, so the task
#      is closed at n, its missing slots as forced zero-score records (nothing to run);
#   3. `mark`: <output dir>/layout_clean.marker, once every task is closed ("ok" or "stuck"); then the summary
#      (<output dir>/results.txt).
# Every task ends with its n episodes, and nothing loops or waits for a person: a task whose run did not finish is named
# and left as it is (the script stops; run the same command again to resume it), and a task that cannot be filled is
# closed by the zero fill after its third empty fill round in a row.
#
# ONLY="<task> ..." (optional): this process runs and repairs only these tasks of the evaluation; the marker still
# covers the whole task list, so it is written by whichever process closes the last task. This is for one process per
# task (a cluster Job per task, each with its own GPU): give every process the same MODE / TASKS and its own ONLY.
#
# Exit: 0 when this process's tasks are closed (the marker may still wait for other processes' tasks), 1 otherwise.
set -euo pipefail
[ "$#" -eq 2 ] || { echo "usage: $0 <checkpoint dir> <output dir>" >&2; exit 2; }
CKPT="$(cd "$1" && pwd)"
mkdir -p "$2"
OUT="$(cd "$2" && pwd)"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${ROBODOJO_CHECKOUT:?ROBODOJO_CHECKOUT must be a RoboDojo checkout (Isaac Sim client, XPolicyLab, Assets)}"
MODE="${MODE:-compact}"
case "$MODE" in compact|full) ;; *) echo "MODE=$MODE: compact or full" >&2; exit 2 ;; esac
# shellcheck source=_xpl_task_common.sh
source "$HERE/_xpl_task_common.sh"
read_tasks "$HERE/tasks_robodojo_$MODE.txt"
read_seeds
export SEEDS="${SEED_LIST[*]}" MODE
ALL_TASKS=("${TASK_LIST[@]}")
if [ -n "${ONLY:-}" ]; then
  read -ra MINE <<< "$ONLY"
  for t in "${MINE[@]}"; do
    [[ " ${ALL_TASKS[*]} " == *" $t "* ]] || die "ONLY names $t, which is not a task of this evaluation (${#ALL_TASKS[@]} tasks)"
  done
else
  MINE=("${ALL_TASKS[@]}")
fi
# (EVAL_ROBODOJO and REPAIR_PY replace the every-task script and the interpreter in this script's own test)
REPAIR=("${REPAIR_PY:-$VWAM_PY}" "$HERE/robodojo_layout_repair.py")
EVAL_RUN="${EVAL_ROBODOJO:-$HERE/eval_robodojo.sh}"

status_of() {  # <seed>: STATUS[task] for this process's tasks
  local task st
  STATUS=()
  while read -r task st; do STATUS+=("$task=$st"); done < <("${REPAIR[@]}" status "$OUT" --seed "$1" "${MINE[@]}")
}
run_tasks() {  # <task>...: the every-task script on these tasks only (its exit code is read from the statuses after)
  echo "== $(date -u +%FT%TZ) running: $*"
  TASKS="$*" bash "$EVAL_RUN" "$CKPT" "$OUT" || true
}

for SEED in "${SEED_LIST[@]}"; do
  round=0
  while :; do
    status_of "$SEED"
    open=()
    for kv in "${STATUS[@]}"; do
      t="${kv%%=*}" st="${kv#*=}"
      case "$st" in
        ok|stuck) ;;
        trim) "${REPAIR[@]}" trim "$OUT" "$t" --seed "$SEED" --apply ;;
        repair|fill) "${REPAIR[@]}" prepare "$OUT" "$t" --seed "$SEED" --apply; open+=("$t") ;;
        none|running|repairing) open+=("$t") ;;  # not evaluated yet, or a run that did not finish: it resumes
        zerofill) "${REPAIR[@]}" zerofill "$OUT" "$t" --seed "$SEED" --apply ;;  # closed at n, nothing to run
        *) die "seed $SEED $t: unknown status $st" ;;
      esac
    done
    (( ${#open[@]} )) || break
    round=$(( round + 1 ))
    echo "== seed $SEED, pass $round: ${STATUS[*]}"
    run_tasks "${open[@]}"
    status_of "$SEED"
    unfinished=()
    for kv in "${STATUS[@]}"; do
      case "${kv#*=}" in none|running|repairing) [[ " ${open[*]} " == *" ${kv%%=*} "* ]] && unfinished+=("${kv%%=*}") ;; esac
    done
    if (( ${#unfinished[@]} )); then
      echo "seed $SEED: the run of ${unfinished[*]} did not finish (see $OUT/_logs/<task>.log); nothing is retried here," \
        "run the same command again to resume" >&2
      exit 1
    fi
  done
  echo "== seed $SEED: $("${REPAIR[@]}" scan "$OUT" --seed "$SEED" | tail -n 1)"
done

marked=1
for SEED in "${SEED_LIST[@]}"; do
  "${REPAIR[@]}" mark "$OUT" --seed "$SEED" "${ALL_TASKS[@]}" || marked=0
done
if (( marked )); then
  TASKS="${ALL_TASKS[*]}" bash "$EVAL_RUN" "$CKPT" "$OUT"  # every task is finished: this starts nothing and summarizes
  echo "complete: $OUT/layout_clean.marker, $OUT/results.txt"
else
  echo "this process's tasks are closed; the marker waits for the tasks named above (other processes, or run this command without ONLY)"
fi
