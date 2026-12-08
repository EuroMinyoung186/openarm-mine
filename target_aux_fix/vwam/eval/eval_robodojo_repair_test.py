# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""eval_robodojo_repair.sh from a new output dir to the marker, with a fake every-task script in place of the simulator:
it writes what RoboDojo writes (its layout queue, records, resume manifest, the done marker of eval_robodojo_task.sh),
following a plan of the layouts each run of a task gives up."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
RUN = "0_ckpt_name=iter_000060000,action_type=joint"

FAKE_SIM = r'''
import json, os, sys
out, tasks = sys.argv[1], sys.argv[2:]
plan = json.load(open(os.path.join(out, "plan.json")))
calls = os.path.join(out, "calls.txt")
open(calls, "a").write(" ".join(tasks) + "\n")
for task in tasks:
    p = plan[task]
    tdir = os.path.join(out, task)
    cfg = os.path.join(out, "eval_result", "RoboDojo", task, "Cosmos3", "arx_x5", "''' + RUN + r'''")
    run = os.path.join(cfg, "seed0")
    if os.path.exists(os.path.join(tdir, "vwam_task_done.txt")):
        continue  # a finished task starts nothing
    os.makedirs(run, exist_ok=True); os.makedirs(tdir, exist_ok=True)
    counter = os.path.join(tdir, "runs.txt")
    k = int(open(counter).read()) if os.path.exists(counter) else 0
    open(counter, "w").write(str(k + 1))
    bad = p["bad"][min(k, len(p["bad"]) - 1)]
    man = os.path.join(cfg, "_resume_seed0.json")
    details, done, gone = {}, set(), set()
    if os.path.exists(man):
        m = json.load(open(man)); details = m["details"]; done = set(m["completed_layout_ids"]); gone = set(m["abandoned_layout_ids"])
    if bad == "crash":
        continue  # the run dies: no done marker, the manifest (if any) stays
    for lid in range(p["pool"]):
        if len(details) >= p["n"]:
            break
        if lid in done or lid in gone or lid in bad:
            continue
        e = len(details)
        details[str(e)] = {"layout_id": lid, "success": lid % 2 == 0, "score": 1.0 if lid % 2 == 0 else 0.5}
        open(os.path.join(run, f"episode_{e:07d}_cam_head.mp4"), "w").write(str(lid))
    json.dump({"success_rate": 0.5, "eval_time": len(details), "score": 75.0, "details": details}, open(os.path.join(run, "_result.json"), "w"))
    if os.path.exists(man):
        os.remove(man)
    d, n = len(details), p["n"]
    note = "" if d >= n else "layout pool exhausted, "
    open(os.path.join(tdir, "vwam_task_done.txt"), "w").write(f"complete 2026-11-22T00:00:00Z: {note}{d}/{n} episodes\n")
'''


def drive(tmp_path: Path, plan: dict, **env: str) -> subprocess.CompletedProcess:
    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    (out / "plan.json").write_text(json.dumps(plan))
    (tmp_path / "fake_sim.py").write_text(FAKE_SIM)
    fake = tmp_path / "fake_eval.sh"
    fake.write_text(f'#!/usr/bin/env bash\nexec "{sys.executable}" "{tmp_path}/fake_sim.py" "$2" $TASKS\n')
    (tmp_path / "ckpt").mkdir(exist_ok=True)
    e = {"PATH": os.environ["PATH"], "ROBODOJO_CHECKOUT": str(tmp_path), "EVAL_ROBODOJO": str(fake), "REPAIR_PY": sys.executable,
         "TASKS": " ".join(plan), **env}
    return subprocess.run(["bash", str(HERE / "eval_robodojo_repair.sh"), str(tmp_path / "ckpt"), str(out)], env=e,
                          capture_output=True, text=True, timeout=300)


def ids(tmp_path: Path, task: str) -> list[int]:
    res = tmp_path / "out" / "eval_result" / "RoboDojo" / task / "Cosmos3" / "arx_x5" / RUN / "seed0" / "_result.json"
    return sorted(int(v["layout_id"]) for v in json.loads(res.read_text())["details"].values())


PLAN = {
    "stack_bowls": {"n": 25, "pool": 40, "bad": [[]]},
    # the stability check rejects 9, 10, 39, 49 (excluded) and, in the first run only, 21
    "fill_egg_holder": {"n": 50, "pool": 60, "bad": [[9, 10, 21, 39, 49], []]},
    # an opponent task: 31 of the 75 layouts given up in the first run (44 episodes), fewer in each later run
    "play_tic_tac_toe": {"n": 50, "pool": 75, "bad": [list(range(0, 48, 3)) + list(range(50, 75, 2)) + [51, 73], list(range(0, 48, 6)), [0], []]},
}


def test_from_a_new_output_dir_to_the_marker(tmp_path):
    r = drive(tmp_path, PLAN)
    assert r.returncode == 0, r.stdout + r.stderr
    assert ids(tmp_path, "stack_bowls") == list(range(25))
    assert ids(tmp_path, "fill_egg_holder") == [i for i in range(54) if i not in (9, 10, 39, 49)]
    assert ids(tmp_path, "play_tic_tac_toe") == list(range(50))  # filled to 50 first, then every listed layout came back
    marker = (tmp_path / "out" / "layout_clean.marker").read_text()
    assert "tasks=3 task_set=subset(fill_egg_holder+play_tic_tac_toe+stack_bowls) episodes=125 recorded=125 " in marker
    assert "layout_mismatch=0" in marker and "partial_tasks=play_tic_tac_toe(listed:50,replacement:0,pool,fill:1) " in marker
    assert "complete:" in r.stdout and "fill round 1" in r.stdout
    calls = (tmp_path / "out" / "calls.txt").read_text().splitlines()
    # first every task; then the two that need a round; then tic-tac-toe alone until it is clean; last the summary call
    assert calls[0].split() == list(PLAN) and "stack_bowls" not in " ".join(calls[1:-1]) and calls[-1].split() == list(PLAN)
    assert not list((tmp_path / "out").glob("**/_resume_seed0.json"))


def test_one_process_per_task_marks_when_the_last_task_closes(tmp_path):
    a = drive(tmp_path, PLAN, ONLY="stack_bowls")
    assert a.returncode == 0 and "the marker waits" in a.stdout and not (tmp_path / "out" / "layout_clean.marker").exists()
    assert not (tmp_path / "out" / "play_tic_tac_toe").exists()  # this process never ran another process's task
    b = drive(tmp_path, PLAN, ONLY="fill_egg_holder play_tic_tac_toe")
    assert b.returncode == 0, b.stdout + b.stderr
    assert "tasks=3 task_set=subset(" in (tmp_path / "out" / "layout_clean.marker").read_text()
    assert drive(tmp_path, PLAN, ONLY="push_T").returncode != 0  # not a task of this evaluation


def test_a_run_that_does_not_finish_stops_the_script_and_is_not_retried(tmp_path):
    plan = {"stack_bowls": {"n": 25, "pool": 40, "bad": [[3], "crash", []]}}
    r = drive(tmp_path, plan)
    assert r.returncode == 1 and "did not finish" in r.stderr
    assert (tmp_path / "out" / "calls.txt").read_text().splitlines() == ["stack_bowls", "stack_bowls"]  # first run + one repair run
    assert not (tmp_path / "out" / "layout_clean.marker").exists()
    r = drive(tmp_path, plan)  # the same command again resumes it
    assert r.returncode == 0 and ids(tmp_path, "stack_bowls") == list(range(25))


def test_a_task_that_cannot_be_filled_is_closed_at_n_with_forced_zeros(tmp_path):
    # 25 episodes in the first run (the odd listed layouts: 0.5 each); after that no scene ever gives one
    plan = {"play_tic_tac_toe": {"n": 50, "pool": 60, "bad": [list(range(0, 50, 2)) + list(range(50, 60)), list(range(60))]}}
    r = drive(tmp_path, plan)
    assert r.returncode == 0, r.stdout + r.stderr
    # the first run, exactly three fill rounds, then the zero fill (nothing to run) and the summary call
    assert len((tmp_path / "out" / "calls.txt").read_text().splitlines()) == 5
    warns = [ln for ln in r.stdout.splitlines() if ln.startswith("WARN ")]
    assert len(warns) == 1 and "25/50 episodes after 3 fill rounds" in warns[0] and "25 forced zero-score episodes" in warns[0]
    res = tmp_path / "out" / "eval_result" / "RoboDojo" / "play_tic_tac_toe" / "Cosmos3" / "arx_x5" / RUN / "seed0" / "_result.json"
    d = json.loads(res.read_text())
    assert ids(tmp_path, "play_tic_tac_toe") == list(range(50)) and sum(1 for v in d["details"].values() if v.get("forced_zero")) == 25
    assert d["eval_time"] == 50 and d["score"] == 25.0 and d["success_rate"] == 0.0  # 25 x 0.5 over 50 episodes
    marker = (tmp_path / "out" / "layout_clean.marker").read_text()
    assert "episodes=50 recorded=50 " in marker and "forced_zero=play_tic_tac_toe:25" in marker and "complete:" in r.stdout
    again = drive(tmp_path, plan)  # a closed evaluation: the same command starts nothing but the summary
    assert again.returncode == 0 and len((tmp_path / "out" / "calls.txt").read_text().splitlines()) == 6


def test_a_task_that_gives_episodes_again_after_two_empty_fill_rounds_gets_no_forced_zero(tmp_path):
    plan = {"play_tic_tac_toe": {"n": 50, "pool": 60, "bad": [list(range(0, 50, 2)) + list(range(50, 60)), list(range(60)), list(range(60)), []]}}
    r = drive(tmp_path, plan)
    assert r.returncode == 0, r.stdout + r.stderr
    assert len((tmp_path / "out" / "calls.txt").read_text().splitlines()) == 5  # the first run, three fill rounds, the summary
    assert ids(tmp_path, "play_tic_tac_toe") == list(range(50)) and "WARN " not in r.stdout
    marker = (tmp_path / "out" / "layout_clean.marker").read_text()
    assert "partial_tasks=play_tic_tac_toe(listed:50,replacement:0,pool,fill:3) " in marker and "forced_zero=none" in marker


def test_the_task_script_makes_the_result_dir_after_the_server_and_before_any_client():
    """RoboDojo's own makedirs for the first video raced when several task processes started on a new output dir (the
    first round died without a record). eval_robodojo_task.sh makes the directory itself: after vwam_serve, which
    writes the provenance record (a result dir without that record is refused as of unknown origin), and before the
    first client. The same line, run by several processes at once on one new output dir, must not fail."""
    text = (HERE / "eval_robodojo_task.sh").read_text()
    line = 'mkdir -p "$RESULT_DIR" 2>/dev/null || { sleep 2; mkdir -p "$RESULT_DIR"; }'
    assert text.count(line) == 1
    assert text.index("\nvwam_serve\n") < text.index(line) < text.index('\nuse_envs "$ENVS"\n') < text.index("vwam_client ")
    assert text.index('vwam_prepare "bench=robodojo') < text.index(line)


def test_many_processes_can_make_their_result_dirs_on_a_new_output_dir_at_once(tmp_path):
    line = 'mkdir -p "$RESULT_DIR" 2>/dev/null || { sleep 2; mkdir -p "$RESULT_DIR"; }'
    script = f'set -euo pipefail; for t in $(seq 1 40); do ( RESULT_DIR="{tmp_path}/out/eval_result/RoboDojo/task_$t"; {line} ) & done; wait'
    r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    assert len(list((tmp_path / "out" / "eval_result" / "RoboDojo").iterdir())) == 40
