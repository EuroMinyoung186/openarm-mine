# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""_xpl_task_common.sh in bash: the env count a RoboDojo task starts at (start_envs, the per-task peak table), the
sampler's server flags (vwam_sampler) and what vwam_client does on a GPU out-of-memory line, with a fake simulator client
and no server."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
COMMON = HERE / "_xpl_task_common.sh"
TABLE = HERE / "robodojo_gpu_peak_mib.txt"


def bash(script: str, **env: str) -> subprocess.CompletedProcess:
    clean = {"PATH": os.environ["PATH"], **env}  # none of the knobs of the calling shell
    return subprocess.run(["bash", "-c", f"set -euo pipefail; source {COMMON}; {script}"], env=clean,
                          capture_output=True, text=True, timeout=120)


def envs(task: str, **env: str) -> int:
    r = bash(f"TASK={task}; read_num_envs; start_envs; echo ENVS=$ENVS", **env)
    assert r.returncode == 0, r.stderr
    return int(r.stdout.split("ENVS=")[-1])


def test_start_envs():
    assert envs("push_T") == 4                       # 41,497 MiB: room for 4
    assert envs("classify_objects") == 3             # 42,871 MiB
    assert envs("pour_by_language") == 2             # 43,281 MiB
    assert envs("pick_from_conveyor_by_image") == 1  # 43,893 MiB
    assert envs("stack_bowls_random") == 1           # _random: 1 whatever the table says
    assert envs("not_in_the_table") == 4             # NUM_ENVS
    assert envs("push_T", NUM_ENVS="2") == 2         # NUM_ENVS stays the upper bound
    assert envs("classify_objects", ENVS_TABLE="") == 4
    assert envs("pick_from_conveyor_by_image", ENV_MIB_LIMIT="46000") == 3
    assert envs("classify_objects", ENV_MIB_PER_ENV="500") == 4
    r = bash("TASK=push_T; read_num_envs", ENVS_TABLE="/nonexistent/table.txt")
    assert r.returncode != 0 and "ENVS_TABLE" in r.stderr
    r = bash("TASK=push_T; read_num_envs", AUTO_ENVS="2")
    assert r.returncode != 0 and "AUTO_ENVS" in r.stderr


def sampler(**env: str) -> subprocess.CompletedProcess:
    return bash('INDEPENDENT="${INDEPENDENT:-false}"; vwam_sampler; echo "FLAGS=${SAMPLER_FLAGS[*]}"', **env)


def test_sampler_flags():
    assert "FLAGS=--num-steps 10\n" in sampler().stdout  # the joint sampler, whatever the run trained with
    assert "FLAGS=--num-steps 10\n" in sampler(INDEPENDENT="true").stdout
    r = sampler(C3_VIDEO_THEN_ACTION="2:10", INDEPENDENT="true")
    assert r.returncode == 0 and "FLAGS=--num-steps 2 --action-after-video-steps 10\n" in r.stdout, r.stderr
    for value, independent, args, message in (
        ("2:10", "false", "", "needs a run trained with the independent action schedule"),
        ("2", "true", "", "<video steps>:<action steps>"),
        ("0:10", "true", "", "<video steps>:<action steps>"),
        ("2:10", "true", "--num-steps 4", "must not set --num-steps"),
        ("2:10", "true", "--action-pref 1", "must not set --action-prefill-steps"),
    ):
        r = sampler(C3_VIDEO_THEN_ACTION=value, INDEPENDENT=independent, C3_SERVER_ARGS=args)
        assert r.returncode != 0 and message in r.stderr, (value, r.stderr)


def test_table_covers_every_task():
    tasks = {ln.strip() for ln in open(HERE / "tasks_robodojo_full.txt") if ln.strip() and not ln.startswith("#")}
    rows = [ln.split() for ln in open(TABLE) if ln.strip() and not ln.startswith("#")]
    assert all(len(r) == 2 and r[1].isdigit() for r in rows)
    assert {r[0] for r in rows} == tasks


CLIENT = "printf 'Success nums: 1, Fail nums: 3\\n[omni.gpu] VkResult: ERROR_OUT_OF_DEVICE_MEMORY\\n'; exec sleep 300"


def oom_run(tmp_path: Path, step_down: int) -> subprocess.CompletedProcess:
    script = f"""
TASK_DIR={tmp_path}; RESULT_DIR={tmp_path}/results; SERVER_PID=$$; STALL_MIN=0
PROGRESS_RE='Success nums: [0-9]'; OOM_HINT='try fewer'; OOM_STEP_DOWN={step_down}
rc=0
vwam_client {tmp_path}/rollout.log {tmp_path} bash -c "{CLIENT}" || rc=$?
echo "rc=$rc oom=$CLIENT_OOM killed=${{KILLED[*]}}"
for p in "${{KILLED[@]}}"; do ! kill -0 "$p" 2>/dev/null || echo "alive $p"; done
"""
    return bash(script)


def test_client_oom_steps_down(tmp_path):
    r = oom_run(tmp_path, 1)
    assert r.returncode == 0, r.stderr
    assert "rc=1 oom=[omni.gpu] VkResult: ERROR_OUT_OF_DEVICE_MEMORY" in r.stdout
    assert "alive" not in r.stdout                     # the fake simulator is gone
    assert "FATAL" not in r.stderr
    watch = (tmp_path / "watchdog.log").read_text().splitlines()
    assert watch[0].startswith("== ") and watch[1:] == ["Success nums: 1, Fail nums: 3",
                                                         "[omni.gpu] VkResult: ERROR_OUT_OF_DEVICE_MEMORY"]


def test_client_oom_fails_without_step_down(tmp_path):
    r = oom_run(tmp_path, 0)
    assert r.returncode == 1
    assert "FATAL: GPU out of memory in the simulator ([omni.gpu] VkResult: ERROR_OUT_OF_DEVICE_MEMORY): try fewer" \
        in r.stderr
    assert "FATAL: GPU out of memory" in (tmp_path / "rollout.log").read_text()
