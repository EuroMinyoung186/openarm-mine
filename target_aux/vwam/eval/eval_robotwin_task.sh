#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

# One RoboTwin 2.0 task with a Video-WAM checkpoint as the policy: easy (demo_clean, seen instructions), then hard
# (demo_randomized, unseen instructions), TEST_NUM trials each: 25 by default (50 per task); RoboTwin's official
# protocol is TEST_NUM=100 (200 per task).
#
#   ROBOTWIN_CHECKOUT=<RoboTwin checkout> bash vwam/eval/eval_robotwin_task.sh <checkpoint dir> <output dir> <task>
#
# <checkpoint dir> = <eval-minimal run>/checkpoints/iter_XXXXXXXXX written by vwam/eval/export_eval_minimal.py. The
# client side is RoboTwin's, unchanged: its SAPIEN evaluator (scripts/eval_policy.sh -> eval_policy_xpolicylab.py), seed
# stream, expert check, step limits, instructions and result files. It drives the policy through XPolicyLab with this
# repository's adapter (vwam/eval/xpl/Cosmos3, linked as <checkout>/XPolicyLab/policy/Cosmos3), which executes 24
# actions of each 48-step chunk before it asks again. The server is cosmos_framework.scripts.action_policy_server_libero
# in this repository's .venv, one per task, serving the Video-WAM eval rule (EMA, joint sampler 10 steps at the training
# shift, CFG off) with the RoboTwin data contract (meanstd action stats, and the state stats for a state-prefix run; JSON
# prompt with the loader's view sentence; 15 fps; domain aloha_agilex).
#
# Out: <output dir>/eval_result/<task>/Cosmos3/<demo_clean|demo_randomized>/<iter>/<timestamp>/ (RoboTwin's
# _result.txt, its last line the success rate, and the episode videos) and <output dir>/<task>/: server.log,
# rollout_<setting>.log, server_info.json, first_canvas.png, vwam_eval_provenance.txt, vwam_done_<setting>.txt. RoboTwin's
# evaluator writes _result.txt after the setting's last trial, so a setting that has one is done and not run again (the
# marker says so), and an interrupted setting is run again from its first trial. As in eval_robocasa_task.sh, the
# provenance record (written once the server is up) refuses a resume under another configuration, and the client is
# stopped when the server dies.
#
# Several workers (docs/vwam/eval.md, "Several environments per GPU"): WORKERS > 1 runs RoboTwin's batch evaluator
# (--eval_batch true --num_workers WORKERS), WORKERS SAPIEN processes on this GPU, each its own client of the one
# adapter. Its trials are the first TEST_NUM expert-checked seeds in the order the workers finish them (up to
# WORKERS - 1 differ from one worker's), and it writes a result even when fewer trials finished: a setting whose
# "Final batch success rate" counts fewer than TEST_NUM trials has its _result.txt renamed (.incomplete) and fails.
# Default 1: on a 48 GB GPU next to the policy server two workers run out of the renderer's (OIDN) memory, which
# degrades the randomized renders without failing; the watchdog below stops such a setting and renames its result. The
# client is stopped on a GPU out-of-memory line, a CUDA error line, or no trial line for STALL_MIN minutes
# (_xpl_task_common.sh vwam_client); the setting then runs again from its first trial when the task is run again.
#
# Optional env: RT_ENV (RoboTwin's conda env, name or prefix; RoboTwin), TEST_NUM (25), WORKERS (1), STALL_MIN (45;
#   0 = off), XPL_PY (the adapter's python; <checkout>/XPolicyLab/.venv/bin/python), PORT (5555; must be free),
#   C3_EXEC (24), C3_SERVER_ARGS, C3_VAE_PATH, C3_VIDEO_THEN_ACTION (<V>:<A>; unset: the joint sampler),
#   CUDA_VISIBLE_DEVICES (one GPU index for the server, the adapter and the simulator; 0).
set -euo pipefail
[ "$#" -eq 3 ] || { echo "usage: $0 <checkpoint dir> <output dir> <task>" >&2; exit 2; }
CKPT="$(cd "$1" && pwd)"
mkdir -p "$2"
OUT="$(cd "$2" && pwd)"
TASK="$3"
: "${ROBOTWIN_CHECKOUT:?ROBOTWIN_CHECKOUT must be a RoboTwin 2.0 checkout (SAPIEN evaluator, XPolicyLab, assets)}"
BENCH_DIR="$(cd "$ROBOTWIN_CHECKOUT" && pwd)"
RT_ENV="${RT_ENV:-RoboTwin}"
TEST_NUM="${TEST_NUM:-25}"  # trials per setting; 100 = RoboTwin's official protocol
# ENV_CFG names XPolicyLab's 14-D action profile; RoboTwin's README pairs arx_x5 with its aloha-agilex layout (the
# simulated robot comes from the task config).
STATS=robotwin_lerobot FPS=15 DOMAIN=aloha_agilex EXEC="${C3_EXEC:-24}" ENV_CFG=arx_x5
RESULT_DIR="$OUT/eval_result/$TASK"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=_xpl_task_common.sh
source "$HERE/_xpl_task_common.sh"
[ -f "$BENCH_DIR/envs/$TASK.py" ] || die "no RoboTwin task $TASK ($BENCH_DIR/envs/$TASK.py)"
WORKERS="${WORKERS:-$DEFAULT_WORKERS}"
[[ "$WORKERS" =~ ^[1-9][0-9]*$ ]] || die "WORKERS=$WORKERS: simulator processes per task, a positive integer"
PROGRESS_RE='Success rate: |batch success: '  # RoboTwin's line after each trial (one worker | several)
if (( WORKERS > 1 )); then
  OOM_HINT="$WORKERS workers do not fit this GPU next to the policy server: run the task again with WORKERS=1"
else
  OOM_HINT="the simulator does not fit this GPU next to the policy server"
fi
SETTINGS=("demo_clean seen" "demo_randomized unseen")  # task_config instruction_type
rate() {  # success rate in % of the setting's finished run, or nothing
  "$VWAM_PY" -c 'import sys; sys.path.insert(0, sys.argv[1]); import summarize_results as s; r = s.robotwin_rate(*sys.argv[2:]); print("" if r is None else f"{r:.1f}")' \
    "$HERE" "$OUT" "$TASK" "$1"
}

# a setting is done once the evaluator wrote its _result.txt (after the last of its TEST_NUM trials); the marker says so
mark_done() {  # <task_config> <rate>
  echo "complete $(date -u +%FT%TZ): $TEST_NUM trials, success rate $2 %" > "$TASK_DIR/vwam_done_$1.txt"
}

# 0. checks and provenance
vwam_prepare "bench=robotwin task=$TASK settings=demo_clean/seen,demo_randomized/unseen test_num=$TEST_NUM exec=$EXEC env_cfg_type=$ENV_CFG domain=$DOMAIN fps=$FPS"
todo=()
for s in "${SETTINGS[@]}"; do
  r="$(rate "${s% *}")"
  if [ -z "$r" ]; then
    rm -f "$TASK_DIR/vwam_done_${s% *}.txt"
    todo+=("$s")
  elif [ ! -f "$TASK_DIR/vwam_done_${s% *}.txt" ]; then
    mark_done "${s% *}" "$r"
  fi
done
if (( ${#todo[@]} == 0 )); then echo "$TASK: complete, easy $(rate demo_clean) hard $(rate demo_randomized)"; exit 0; fi

# 1. policy server (this repository's venv)
vwam_serve
export COSMOS3_WORKERS="$WORKERS"  # the adapter keeps each worker's observation apart

# 2. simulator client, from a per-task workspace: RoboTwin writes eval_result/ under its working directory, so the
#    workspace links every entry of the checkout and points eval_result at <output dir>/eval_result
WS="$TASK_DIR/ws"
vwam_workspace "$WS"
rc_all=0
for s in "${todo[@]}"; do
  read -r tc it <<< "$s"
  printf '%s\n' --task_config "$tc" --instruction_type "$it" --test_num "$TEST_NUM" > "$TASK_DIR/eval_args_$tc.txt"
  # after deploy.yml's --eval_batch false in the evaluator's command line; its argparse keeps the last
  (( WORKERS == 1 )) || printf '%s\n' --eval_batch true --num_workers "$WORKERS" >> "$TASK_DIR/eval_args_$tc.txt"
  echo "== $(date -u +%FT%TZ) $TASK $tc ($it instructions), $TEST_NUM trials, gpu $GPU, $WORKERS worker(s)" \
    | tee -a "$TASK_DIR/rollout_$tc.log"
  rc=0
  vwam_client "$TASK_DIR/rollout_$tc.log" "$WS" env XPL_ROOT="$WS/XPolicyLab" \
    ROBOTWIN_EVAL_ARGS_FILE="$TASK_DIR/eval_args_$tc.txt" bash XPolicyLab/policy/Cosmos3/eval.sh RoboTwin "$TASK" \
    "$(basename "$CKPT")" "$ENV_CFG" joint 0 "$GPU" "$GPU" "$XPL_PY" "$RT_ENV" || rc=$?
  r="$(rate "$tc")"
  if (( WORKERS > 1 )) && [ -n "$r" ]; then
    n="$(sed -n 's|.*Final batch success rate: [0-9]*/\([0-9]*\) .*|\1|p' "$TASK_DIR/rollout_$tc.log" | tail -1)"
    if [ "$n" != "$TEST_NUM" ]; then
      for f in "$RESULT_DIR/Cosmos3/$tc"/*/*/_result.txt; do mv "$f" "$f.incomplete"; done
      echo "$TASK $tc: the batch evaluator finished ${n:-?} of $TEST_NUM trials; its result is not counted" >&2
      r=""
    fi
  fi
  echo "$TASK $tc: ${r:-no result} (client exit $rc)"
  if [ -n "$r" ]; then mark_done "$tc" "$r"; fi
  [ "$rc" = 0 ] && [ -n "$r" ] || rc_all=1
  kill -0 "$SERVER_PID" 2>/dev/null || die "the policy server is gone, see $TASK_DIR/server.log"
done
exit "$rc_all"
