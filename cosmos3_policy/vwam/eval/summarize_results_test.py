# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""summarize_results.py on result trees laid out as the benchmarks write them. The RoboDojo test runs RoboDojo's own
summarizer, so it needs a RoboDojo checkout in ROBODOJO_CHECKOUT and is skipped without one."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import summarize_results as sr  # noqa: E402


def test_robotwin(tmp_path, capsys):
    for task, rates in (("adjust_bottle", (0.5, 0.25)), ("click_bell", (1.0, None))):
        for setting, rate in zip(("demo_clean", "demo_randomized"), rates):
            if rate is not None:
                d = tmp_path / "eval_result" / task / "Cosmos3" / setting / "iter_000060000" / "2026-01-01_00-00-00_000000"
                d.mkdir(parents=True)
                (d / "_result.txt").write_text(f"Timestamp: x\n\nInstruction Type: seen\n\n{rate}")
    sr.robotwin(str(tmp_path), ["adjust_bottle", "click_bell"])
    out = capsys.readouterr().out
    assert "Easy     75.00" in out and "Hard     25.00" in out and "Avg.     50.00" in out
    assert "complete: 1/2 tasks; incomplete: click_bell no hard" in out


@pytest.mark.skipif(not os.environ.get("ROBODOJO_CHECKOUT"), reason="needs a RoboDojo checkout (ROBODOJO_CHECKOUT)")
def test_robodojo_compact(tmp_path, capsys):
    # every third episode a success (score 1), the others score 0.25: 9/25 (36 %, score 52 %) on a generalization
    # task, 17/50 (34 %, score 50.5 %) on the others
    tasks = ["stack_bowls", "fill_pen_holder", "fasten_screws"]
    for task in tasks:
        n = sr.robodojo_native(os.environ["ROBODOJO_CHECKOUT"], task)
        d = tmp_path / "eval_result" / "RoboDojo" / task / "Cosmos3" / "arx_x5" / "0_ckpt_name=iter_000060000,action_type=joint" / "seed0"
        d.mkdir(parents=True)
        details = {str(i): {"success": i % 3 == 0, "score": 1.0 if i % 3 == 0 else 0.25} for i in range(n)}
        (d / "_result.json").write_text(json.dumps({"details": details}))
    sr.robodojo(os.environ["ROBODOJO_CHECKOUT"], str(tmp_path), "compact", tasks + ["insert_key"])
    out = capsys.readouterr().out
    assert "Gen-Std.         36.00   52.00" in out
    assert "Precision        34.00   50.50" in out and "Long-horizon     34.00   50.50" in out
    assert "Avg.-3           34.40   50.80" in out  # (0.5 * 36 + 34 + 34) / 2.5
    assert "complete: 3/4 tasks; incomplete: insert_key 0/50" in out
    assert (tmp_path / "eval_result" / "RoboDojo" / "_summary.md").is_file()


@pytest.mark.skipif(not os.environ.get("ROBODOJO_CHECKOUT"), reason="needs a RoboDojo checkout (ROBODOJO_CHECKOUT)")
def test_robodojo_seeds(tmp_path, capsys):
    # seed x: episode i a success (score 1) when i % 5 <= x, else score 0: 20 / 40 / 60 % at seeds 0 / 1 / 2 on every
    # task, so every task and suite is 40 (sample std 20)
    tasks = ["stack_bowls", "fill_pen_holder", "fasten_screws"]
    for task in tasks:
        n = sr.robodojo_native(os.environ["ROBODOJO_CHECKOUT"], task)
        for x in (0, 1, 2):
            d = tmp_path / "eval_result" / "RoboDojo" / task / "Cosmos3" / "arx_x5" / f"{x}_ckpt_name=iter_000060000,action_type=joint" / f"seed{x}"
            d.mkdir(parents=True)
            details = {str(i): {"success": i % 5 <= x, "score": float(i % 5 <= x)} for i in range(n)}
            (d / "_result.json").write_text(json.dumps({"details": details}))
    sr.robodojo(os.environ["ROBODOJO_CHECKOUT"], str(tmp_path), "compact", tasks + ["insert_key"], [0, 1, 2])
    out = capsys.readouterr().out
    assert "seeds 0 1 2, Cosmos3" in out
    assert f"{'stack_bowls':40s} {'75/75':>9s}    20.0    20.0    40.0    40.0    60.0    60.0   40.0 (20.0)   40.0 (20.0)" in out
    assert "Avg.-3           20.00   20.00   40.00   40.00   60.00   60.00   40.00 (20.00)   40.00 (20.00)" in out
    assert "complete: 3/4 tasks; incomplete: insert_key 0/150" in out
