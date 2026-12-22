#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

# Every RoboTwin 2.0 task with a Video-WAM checkpoint as the policy, then the easy, hard and average success rates.
#
#   ROBOTWIN_CHECKOUT=<RoboTwin checkout> GPUS="0 1 2 3" bash vwam/eval/eval_robotwin.sh <checkpoint dir> <output dir>
#
# <checkpoint dir> = <eval-minimal run>/checkpoints/iter_XXXXXXXXX (vwam/eval/export_eval_minimal.py). Runs each task of
# vwam/eval/tasks_robotwin.txt (or TASKS="<task> ...") through vwam/eval/eval_robotwin_task.sh (its own policy server,
# RoboTwin's evaluator through the XPolicyLab adapter, easy then hard, TEST_NUM trials each: 25 by default, 100 for
# RoboTwin's official protocol; the provenance record).
# Then it prints each task's easy and hard success rate, Easy and Hard (their means over the tasks) and Avg. = (Easy +
# Hard) / 2 (vwam/eval/summarize_results.py), also to <output dir>/results.txt with a line naming the tasks that miss a
# setting. Each task's console output is in <output dir>/_logs/. Running again on the same output dir resumes every task.
#
# Optional env: TASKS, GPUS ("0"; one worker per GPU, each on its own port PORT, PORT+1, ...), PORT (5555), and
#   everything eval_robotwin_task.sh reads (RT_ENV, TEST_NUM, WORKERS, STALL_MIN, XPL_PY, C3_EXEC, C3_SERVER_ARGS,
#   C3_VAE_PATH). WORKERS (1) simulator processes per task share its GPU (docs/vwam/eval.md, "Several environments
#   per GPU").
set -euo pipefail
[ "$#" -eq 2 ] || { echo "usage: $0 <checkpoint dir> <output dir>" >&2; exit 2; }
CKPT="$(cd "$1" && pwd)"
mkdir -p "$2"
OUT="$(cd "$2" && pwd)"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${ROBOTWIN_CHECKOUT:?ROBOTWIN_CHECKOUT must be a RoboTwin 2.0 checkout (SAPIEN evaluator, XPolicyLab, assets)}"
# shellcheck source=_xpl_task_common.sh
source "$HERE/_xpl_task_common.sh"
read_tasks "$HERE/tasks_robotwin.txt"
FAILED=0
vwam_run_tasks "$HERE/eval_robotwin_task.sh" || FAILED=1
"$VWAM_PY" "$HERE/summarize_results.py" robotwin "$OUT" "${TASK_LIST[@]}" | tee "$OUT/results.txt"
exit $FAILED
