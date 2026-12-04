#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

# One RoboDojo task with a Video-WAM checkpoint as the policy.
#
#   ROBODOJO_CHECKOUT=<RoboDojo checkout> bash vwam/eval/eval_robodojo_task.sh <checkpoint dir> <output dir> <task>
#
# <checkpoint dir> = <eval-minimal run>/checkpoints/iter_XXXXXXXXX written by vwam/eval/export_eval_minimal.py (the
# run's config.yaml two levels up, EVAL_MINIMAL.json beside it: the EMA weights). The client side is RoboDojo's,
# unchanged: its Isaac Sim client (scripts/eval_policy.sh, src/eval_client), env seeds, the task's native episode count
# (task/RoboDojo/config/_task.yml: 50, or 25 for each generalization standard / _random task) at each seed of SEEDS
# (default 0; one after another, on this task's GPU and server) and result files. It drives the policy through
# XPolicyLab with this repository's adapter (vwam/eval/xpl/Cosmos3, linked as <checkout>/XPolicyLab/policy/Cosmos3),
# which executes 10 actions of each 32-step chunk before it asks again. The server is
# cosmos_framework.scripts.action_policy_server_libero in this repository's .venv, one per task, serving the Video-WAM
# eval rule (EMA, joint sampler 10 steps at the training shift, CFG off; C3_VIDEO_THEN_ACTION=2:10 for a run trained
# with the independent action schedule: video 2 steps, then action 10) with the RoboDojo data contract (meanstd action
# stats, and the state stats for a state-prefix run; JSON prompt with the loader's view sentence; 25 fps; domain
# robodojo).
#
# Out: per seed S, <output dir>/eval_result/RoboDojo/<task>/Cosmos3/arx_x5/<S>_ckpt_name=<iter>,action_type=joint/
# seed<S>/ (RoboDojo's _result.json, one record per episode, and the camera videos); <output dir>/<task>/: server.log,
# rollout.log (the adapter and the simulator), server_info.json (/info), first_canvas.png (the first request's
# T-stack), vwam_eval_provenance.txt, vwam_task_done.txt. RoboDojo resumes each seed from its manifest (the run id is
# fixed per seed, seed<S>), so a seed with all its episodes is not run again, and a task with all its episodes at every
# seed starts nothing; the marker says so once every episode of every seed is there. A seed whose run used up RoboDojo's
# layout pool before its native number of episodes is finished with what it recorded (the marker says "layout pool
# exhausted", and the task is not run again from zero: docs/vwam/eval.md, "Layout repair"). As in eval_robocasa_task.sh, the
# provenance record (written once the server is up, the seed list included) refuses a resume under another
# configuration, and the client is stopped when the server dies.
#
# Several environments per GPU (docs/vwam/eval.md, "Several environments per GPU"): the simulator runs up to NUM_ENVS
# episodes at a time (default 4; a _random task always 1: its clutter takes GPU memory per env every round), the
# adapter serving them all. The task starts at the most envs its one-env peak in ENVS_TABLE leaves room for
# (_xpl_task_common.sh start_envs; NUM_ENVS for a task not listed). NUM_ENVS is not part of the provenance record, so a
# task resumes at any env count, its episodes indexed by layout either way: on a GPU out-of-memory line at N > 1 envs
# the client is stopped and the seed resumes at N - 1 envs in ws_envs<N-1>/ (AUTO_ENVS=1, the default; the step is
# logged here, in rollout.log and in watchdog.log), down to 1, where it fails as with AUTO_ENVS=0. The client is also
# stopped on a CUDA error line, or no "Success nums" line (one per round) for STALL_MIN minutes (_xpl_task_common.sh
# vwam_client); the task then fails and resumes when run again.
#
# Optional env: SEEDS ("0"; space-separated, e.g. "0 1 2"), NUM_ENVS (4), MAX_ENVS (5; a larger NUM_ENVS is
#   refused), AUTO_ENVS (1; 0 = fail on GPU out-of-memory), ENVS_TABLE (vwam/eval/robodojo_gpu_peak_mib.txt; empty =
#   none), ENV_MIB_LIMIT (44600), ENV_MIB_PER_ENV (740), STALL_MIN (45; 0 = off), ROBODOJO_ENV (RoboDojo's conda env,
#   name or prefix; RoboDojo), XPL_PY (the adapter's python; <checkout>/XPolicyLab/.venv/bin/python), PORT (5555; must
#   be free), C3_EXEC (10), C3_SERVER_ARGS, C3_VAE_PATH, C3_VIDEO_THEN_ACTION (<V>:<A>; unset: the joint sampler),
#   CUDA_VISIBLE_DEVICES (one GPU index for the server, the adapter and the simulator; 0).
set -euo pipefail
[ "$#" -eq 3 ] || { echo "usage: $0 <checkpoint dir> <output dir> <task>" >&2; exit 2; }
CKPT="$(cd "$1" && pwd)"
mkdir -p "$2"
OUT="$(cd "$2" && pwd)"
TASK="$3"
: "${ROBODOJO_CHECKOUT:?ROBODOJO_CHECKOUT must be a RoboDojo checkout (Isaac Sim client, XPolicyLab, Assets)}"
BENCH_DIR="$(cd "$ROBODOJO_CHECKOUT" && pwd)"
ROBODOJO_ENV="${ROBODOJO_ENV:-RoboDojo}"
STATS=robodojo_lerobot FPS=25 DOMAIN=robodojo EXEC="${C3_EXEC:-10}" ENV_CFG=arx_x5
RESULT_DIR="$OUT/eval_result/RoboDojo/$TASK"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=_xpl_task_common.sh
source "$HERE/_xpl_task_common.sh"
[ -f "$BENCH_DIR/task/RoboDojo/config/$TASK.yml" ] || die "no RoboDojo task $TASK ($BENCH_DIR/task/RoboDojo/config/$TASK.yml)"
[ -d "$BENCH_DIR/Assets/Robots" ] || die "no $BENCH_DIR/Assets/Robots: download the assets (scripts/init_assets.sh)"
read_seeds
read_num_envs
start_envs
PROGRESS_RE='Success nums: [0-9]'  # RoboDojo's line after each round of ENVS episodes
progress() {  # <seed>: "<episodes so far> <native count>"
  "$VWAM_PY" -c 'import sys; sys.path.insert(0, sys.argv[1]); import summarize_results as s; print(*s.robodojo_progress(*sys.argv[2:]))' \
    "$HERE" "$BENCH_DIR" "$OUT" "$TASK" "$1"
}
tally() {  # TALLY = "<so far>/<native>, ... episodes" over the seeds, PENDING = the seeds without all their episodes
  local s d w
  TALLY="" PENDING=""
  for s in "${SEED_LIST[@]}"; do
    read -r d w <<< "$(progress "$s")"
    TALLY+="${TALLY:+, }$d/$w"
    (( d >= w )) || PENDING+="${PENDING:+ }$s"
  done
  TALLY+=" episodes${SEED_LIST[1]+ (seeds ${SEED_LIST[*]})}"
}

# 0. checks and provenance
vwam_prepare "bench=robodojo task=$TASK seed=${SEED_LIST[*]} episodes=native exec=$EXEC env_cfg_type=$ENV_CFG domain=$DOMAIN fps=$FPS"
DONE_MARK="$TASK_DIR/vwam_task_done.txt"
mark_done() { echo "complete $(date -u +%FT%TZ): $TALLY" > "$DONE_MARK"; }
# The layout pool. RoboDojo replaces a layout it gives up by the next unused one, and ends the run ("No more seeds to
# run, exiting.") when none is left. A model whose episodes are given up often (play_tic_tac_toe with a policy that
# disturbs the opponent's moves) uses the pool up before the native number of episodes is recorded. RoboDojo then
# removes its resume manifest, so the same command again would start the seed from zero and end the same way. Such a
# task is finished with what it recorded: the done marker says so, and it is not run again until
# robodojo_layout_repair.py prepare has put it back into the resumable state (a manifest that names its records): a
# fill round, in which RoboDojo runs every layout without a record until the task holds its native count.
POOL_NOTE="layout pool exhausted"
has_manifest() { compgen -G "$OUT/eval_result/RoboDojo/$TASK/Cosmos3/*/*/_resume_seed*.json" > /dev/null; }
pool_exhausted() {  # <seed>, right after its client: no manifest left, and the log's last run header is followed by RoboDojo's line
  local hdr end
  compgen -G "$OUT/eval_result/RoboDojo/$TASK/Cosmos3/*/${1}_*/_resume_seed$1.json" > /dev/null && return 1
  hdr=$(grep -a -b -o "== [^ ]* $TASK seed $1: " "$TASK_DIR/rollout.log" 2>/dev/null | tail -n 1 | cut -d: -f1)
  end=$(grep -a -b -o "No more seeds to run" "$TASK_DIR/rollout.log" 2>/dev/null | tail -n 1 | cut -d: -f1)
  [ -n "$hdr" ] && [ -n "$end" ] && [ "$end" -gt "$hdr" ]
}
tally
if [ -z "$PENDING" ]; then
  echo "$TASK: complete, $TALLY; not run again"
  [ -f "$DONE_MARK" ] || mark_done
  exit 0
fi
if [ -f "$DONE_MARK" ] && grep -q "$POOL_NOTE" "$DONE_MARK" && ! has_manifest; then
  echo "$TASK: finished with its $POOL_NOTE ($TALLY); not run again from zero. Its missing layouts are run after"
  echo "  python vwam/eval/robodojo_layout_repair.py prepare $OUT $TASK --apply   (docs/vwam/eval.md, Layout repair)"
  exit 0
fi
rm -f "$DONE_MARK"

# 1. policy server (this repository's venv)
vwam_serve
# RoboDojo makes <output dir>/eval_result/RoboDojo/<task>/ itself, with the first video of the first round. When
# several one-task processes start on a new output dir at the same time on a shared filesystem, that makedirs can lose
# the race for the common parent (FileNotFoundError), and the round dies without a record: its layouts are skipped.
# The directory is made here, once the server is up and the provenance record exists, before any client.
mkdir -p "$RESULT_DIR" 2>/dev/null || { sleep 2; mkdir -p "$RESULT_DIR"; }

# 2. simulator client, from a per-task workspace: RoboDojo writes eval_result/ under its working directory, so the
#    workspace links every entry of the checkout and points eval_result at <output dir>/eval_result.
#    Several environments: RoboDojo's client takes num_envs from ./env_cfg/sim/<sim>.yml (scene.num_envs) and
#    eval_batch from <root>/XPolicyLab/policy/Cosmos3/deploy.yml, <root> = env/.. of the env package it imports
#    (src/eval_client/main.py; eval_batch false forces one env). Through links both would resolve to the checkout's
#    own files, so a workspace per env count holds real directories of links for env/, env_cfg/, env_cfg/sim/,
#    XPolicyLab/, XPolicyLab/policy/ and the adapter, with its own edited copies of the sim configs and deploy.yml.
#    Neither the checkout nor the adapter is changed.
mirror() {  # <dir> <copy>: <copy> becomes a real directory of links to every entry of <dir>
  rm -rf "$2"
  mkdir -p "$2"
  ( shopt -s dotglob nullglob; for e in "$1"/*; do ln -s "$e" "$2/${e##*/}"; done )
}
use_envs() {  # <n>: ENVS = n, what a GPU out-of-memory line then does (OOM_STEP_DOWN, OOM_HINT), and its workspace WS
  local d
  ENVS=$1
  OOM_STEP_DOWN=$(( ENVS > 1 && AUTO_ENVS ))
  if (( ENVS > 1 )); then
    OOM_HINT="$TASK at $ENVS environments does not fit this GPU next to the policy server: run it again with a smaller \
NUM_ENVS (it resumes; docs/vwam/eval.md lists what fits a 48 GB GPU per task)"
  else
    OOM_HINT="$TASK at 1 environment does not fit this GPU next to the policy server"
  fi
  WS="$TASK_DIR/ws"
  if (( ENVS == 1 )); then vwam_workspace "$WS"; return 0; fi
  WS="$TASK_DIR/ws_envs$ENVS"
  vwam_workspace "$WS"
  for d in env env_cfg env_cfg/sim XPolicyLab XPolicyLab/policy; do mirror "$BENCH_DIR/$d" "$WS/$d"; done
  mirror "$ADAPTER" "$WS/XPolicyLab/policy/Cosmos3"
  "$VWAM_PY" - "$WS" "$ENVS" <<'PY' | tee -a "$TASK_DIR/rollout.log"
import glob, os, sys
import yaml

ws, n = sys.argv[1], int(sys.argv[2])
edits = [(f, ("scene", "num_envs"), n) for f in sorted(glob.glob(f"{ws}/env_cfg/sim/*.yml"))]
edits.append((f"{ws}/XPolicyLab/policy/Cosmos3/deploy.yml", ("eval_batch",), True))
for path, keys, value in edits:
    data = yaml.safe_load(open(path))
    node = data
    for key in keys[:-1]:
        node = node[key]
    node[keys[-1]] = value
    os.unlink(path)  # the link to the checkout's file becomes this workspace's own copy
    with open(path, "w") as f:
        yaml.safe_dump(data, f, sort_keys=False)
    print(f"workspace {os.path.basename(ws)}: {os.path.relpath(path, ws)} {'.'.join(keys)} = {value}")
PY
}
use_envs "$ENVS"
export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PRIVACY_CONSENT=Y
rc_all=0 POOL_SEEDS=""
for SEED in $PENDING; do
  export ROBODOJO_RUN_ID="seed$SEED"  # fixed per seed: RoboDojo resumes the remaining episodes of this run id
  while :; do
    read -r DONE WANT <<< "$(progress "$SEED")"
    echo "== $(date -u +%FT%TZ) $TASK seed $SEED: $DONE/$WANT episodes so far, gpu $GPU, $ENVS env(s)" \
      | tee -a "$TASK_DIR/rollout.log"
    rc=0
    vwam_client "$TASK_DIR/rollout.log" "$WS" env XPL_ROOT="$WS/XPolicyLab" bash XPolicyLab/policy/Cosmos3/eval.sh \
      RoboDojo "$TASK" "$(basename "$CKPT")" "$ENV_CFG" joint "$SEED" "$GPU" "$GPU" "$XPL_PY" "$ROBODOJO_ENV" || rc=$?
    [ -n "$CLIENT_OOM" ] || break
    # out of GPU memory at ENVS > 1 (OOM_STEP_DOWN): the client is stopped; this seed resumes at one env fewer, the
    # following seeds run there too. The server normally outlives the simulator; it is started again if it did not.
    echo "OOM at $ENVS environments -> resuming at $(( ENVS - 1 )) ($CLIENT_OOM)" \
      | tee -a "$TASK_DIR/rollout.log" "$TASK_DIR/watchdog.log"
    use_envs $(( ENVS - 1 ))
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      mv "$TASK_DIR/server.log" "$TASK_DIR/server.died.log"
      echo "the policy server is gone too (see $TASK_DIR/server.died.log); starting it again"
      vwam_serve
    fi
  done
  read -r DONE WANT <<< "$(progress "$SEED")"
  echo "$TASK seed $SEED: $DONE/$WANT episodes (client exit $rc)"
  if (( DONE < WANT )) && pool_exhausted "$SEED"; then
    echo "$TASK seed $SEED: RoboDojo's layout pool is used up at $DONE/$WANT episodes; the seed keeps them"
    POOL_SEEDS+="${POOL_SEEDS:+ }$SEED"
  fi
  (( rc == 0 )) || rc_all=1
  kill -0 "$SERVER_PID" 2>/dev/null || { echo "the policy server is gone, see $TASK_DIR/server.log" >&2; break; }
done
tally
if [ -z "$PENDING" ]; then mark_done; fi
if [ -n "$PENDING" ] && [ "$PENDING" = "$POOL_SEEDS" ]; then
  # every seed that is short used its pool up: finished with what it has (see POOL_NOTE above)
  echo "complete $(date -u +%FT%TZ): $POOL_NOTE, $TALLY; the missing layouts are run after robodojo_layout_repair.py prepare" > "$DONE_MARK"
  echo "$TASK: $POOL_NOTE, $TALLY; marked finished. Next: python vwam/eval/robodojo_layout_repair.py prepare $OUT $TASK --apply"
  exit 0
fi
[ "$rc_all" = 0 ] && [ -z "$PENDING" ]
