#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

# Every task of a RoboDojo run with a Video-WAM checkpoint as the policy, then the suite means.
#
#   ROBODOJO_CHECKOUT=<RoboDojo checkout> GPUS="0 1 2 3" bash vwam/eval/eval_robodojo.sh <checkpoint dir> <output dir>
#
# <checkpoint dir> = <eval-minimal run>/checkpoints/iter_XXXXXXXXX (vwam/eval/export_eval_minimal.py). MODE=compact
# (default) runs the 28 tasks of vwam/eval/tasks_robodojo_compact.txt (generalization standard, long-horizon,
# precision) and reports Gen-Std., Precision, Long-horizon and Avg.-3; MODE=full runs the 54 entries of
# tasks_robodojo_full.txt (the 42 tasks and the 12 _random siblings) and reports the six suites, Avg.-3 and Avg.
# Each task runs through vwam/eval/eval_robodojo_task.sh (its own policy server, RoboDojo's client through the
# XPolicyLab adapter, native episode counts, once per seed of SEEDS, the provenance record). The suite means come from
# RoboDojo's own summarizer (vwam/eval/summarize_results.py), per seed and, with several seeds, their mean (sample std);
# they are printed and written to <output dir>/results.txt with a line naming the tasks that do not have all their
# episodes yet. Each task's console output is in <output dir>/_logs/. Running again on the same output dir resumes every
# task. This repository's default setup is SEEDS=0 MODE=compact; RoboDojo's official protocol is SEEDS="0 1 2" MODE=full.
#
# Optional env: MODE (compact | full), SEEDS ("0"; space-separated, e.g. "0 1 2"), TASKS="<task> ..." (a subset of the
#   mode's list), GPUS ("0"; one worker per GPU, each on its own port PORT, PORT+1, ...), PORT (5555), and everything
#   eval_robodojo_task.sh reads (NUM_ENVS, MAX_ENVS, AUTO_ENVS, ENVS_TABLE, ENV_MIB_LIMIT, ENV_MIB_PER_ENV, STALL_MIN,
#   ROBODOJO_ENV, XPL_PY, C3_EXEC, C3_SERVER_ARGS, C3_VAE_PATH, C3_VIDEO_THEN_ACTION). Up to NUM_ENVS (4) environments
#   per GPU run at a time in each task's simulator, as many as the task's measured one-env peak leaves room for, one
#   fewer after a GPU out-of-memory line; the _random tasks 1 (docs/vwam/eval.md, "Several environments per GPU").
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
export SEEDS="${SEED_LIST[*]}"
read_num_envs
FAILED=0
vwam_run_tasks "$HERE/eval_robodojo_task.sh" || FAILED=1
"$VWAM_PY" "$HERE/summarize_results.py" robodojo "$ROBODOJO_CHECKOUT" "$OUT" "$MODE" "$SEEDS" "${TASK_LIST[@]}" \
  2> "$OUT/_logs/summarize.log" | tee "$OUT/results.txt"
exit $FAILED
