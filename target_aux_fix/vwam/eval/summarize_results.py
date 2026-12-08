# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""Suite means of a RoboDojo or RoboTwin 2.0 eval (vwam/eval/eval_robodojo.sh, eval_robotwin.sh), printed for
results.txt with a "complete: N/M tasks" line.

    python summarize_results.py robodojo <RoboDojo checkout> <output dir> <compact|full> "<seed> ..." <task>...
    python summarize_results.py robotwin <output dir> <task>...

RoboDojo: RoboDojo's own summarizer (``scripts/internal/summarize_result.py`` of the checkout, imported, its rules
unchanged: the latest run of each task and seed, its first 50 episodes, or 25 for a generalization standard /
``_random`` task) over ``<output dir>/eval_result/RoboDojo`` at the given seeds (``EXPECTED_SEEDS``; the eval scripts
pass ``SEEDS``, default 0); it also writes its tables to ``_summary.md`` there. Suites:

    Gen-Std. / Gen-Rand.   the 12 generalization tasks, their 25-episode standard / _random halves
    Precision, Long-horizon, Memory, Open   the 50-episode tasks of each dimension
    Avg.                   RoboDojo's overall mean: the five dimensions, generalization = standard + _random (full only)
    Avg.-3                 (0.5 Gen-Std. + Precision + Long-horizon) / 2.5: the overall mean restricted to the suites the
                           compact task list covers (the standard half is half of the generalization dimension)

A suite averages its tasks that have all their episodes at a seed; success rate and score (RoboDojo's partial credit)
in %. With several seeds every task and suite gets its per-seed values, then their mean (std) over the seeds, std the
sample std, once every seed has a value (``_summary.md`` shows RoboDojo's mean ±population std).
The compact list (vwam/eval/tasks_robodojo_compact.txt) has no _random task, so each generalization task is paired
with its _random sibling whether that one ran or not, and its 25 standard episodes count as the standard half.

RoboTwin 2.0: per task the easy (demo_clean, seen instructions) and hard (demo_randomized, unseen instructions)
success rate, the last line of the evaluator's latest ``_result.txt`` under ``<output dir>/eval_result/<task>/Cosmos3``,
their means over the tasks, and Avg. = (easy + hard) / 2.
"""

from __future__ import annotations

import contextlib
import glob
import json
import os
from pathlib import Path
import statistics
import sys

POLICY = "Cosmos3"


def robodojo_native(checkout: str, task: str) -> int:
    """The task's native episode count, as the client reads it (``utils/pipeline_utils.process_config``)."""
    import yaml

    cfg = yaml.safe_load(open(Path(checkout) / "task" / "RoboDojo" / "config" / "_task.yml"))
    return int(((cfg.get("tasks") or {}).get(task) or {}).get("eval_nums", (cfg.get("common") or {}).get("eval_nums", 50)))


def robodojo_progress(checkout: str, out: str, task: str, seed) -> tuple[int, int]:
    """(episodes in the task's latest run at this seed so far, native count)."""
    runs = glob.glob(os.path.join(out, "eval_result", "RoboDojo", task, POLICY, "*", f"{seed}_*", "*", "_result.json"))
    done = 0
    if runs:
        details = json.load(open(max(runs, key=lambda p: Path(p).parent.name))).get("details") or {}
        done = sum(1 for k in details if str(k).lstrip("-").isdigit())
    return done, robodojo_native(checkout, task)


def _official(checkout: str, root: str, seeds: list[int]):
    """RoboDojo's summarize_result module, pointed at ``root``, at these seeds."""
    sys.path.insert(0, str(Path(checkout) / "scripts" / "internal"))
    import summarize_result as s

    s.ROOT, s.OUTPUT_MD = root, os.path.join(root, "_summary.md")
    s.EXPECTED_SEEDS = list(seeds)
    s.TOTAL_REQUIRED = len(s.ALL_TASKS) * len(seeds)
    s.discover_random_tasks = lambda: {t: t + "_random" for t in s.GENERALIZATION_TASKS}
    return s


def _head(seeds: list[int], digits: int) -> str:
    """The value columns: SR and score, per seed (SR<seed>, score<seed>) and then their mean (std) when several."""
    if len(seeds) == 1:
        return f"{'SR':>7s} {'score':>7s}"
    w = 11 + 2 * digits
    return " ".join(f"{f'SR{x}':>7s} {f'score{x}':>7s}" for x in seeds) + f" {'SR':>{w}s} {'score':>{w}s}"


def _values(per_seed: list, digits: int, blank: str) -> str:
    """(SR, score) of each seed (``blank`` for a seed without one), then, with several seeds, the mean (sample std) of
    each over the seeds once every seed has one."""
    cells = [f"{v[0]:7.{digits}f} {v[1]:7.{digits}f}" if v else blank for v in per_seed]
    if len(per_seed) > 1:
        w = 11 + 2 * digits
        for i in range(2):
            x = [v[i] for v in per_seed if v]
            full = len(x) == len(per_seed)
            cell = f"{statistics.mean(x):.{digits}f} ({statistics.stdev(x):.{digits}f})" if full else "-"
            cells.append(f"{cell:>{w}s}")
    return " ".join(cells)


def robodojo(checkout: str, out: str, mode: str, tasks: list[str], seeds: tuple[int, ...] | list[int] = (0,)) -> None:
    seeds = list(seeds)
    root = os.path.join(out, "eval_result", "RoboDojo")
    d, gs, suites = {}, {}, {}
    if os.path.isdir(root):
        s = _official(checkout, root, seeds)
        got = {}
        write = s.write_markdown
        s.write_markdown = lambda data, gen: (got.update(d=data, g=gen), write(data, gen))
        with contextlib.redirect_stdout(sys.stderr):  # its progress and video-check lines go to the log
            s.main()
        d, gs = got["d"].get(POLICY, {}), got["g"].get(POLICY, {})

        def at(seed):  # the suites at one seed, by RoboDojo's per-seed rules: (sr, score) or None
            def dim(k):
                return s.dimension_seed_value(d, s.DIMENSIONS[k], seed)

            v = {
                "Gen-Std.": s.gen_half_seed_value(gs, "base", seed),
                "Gen-Rand.": s.gen_half_seed_value(gs, "random", seed),
                "Precision": dim("Precision"),
                "Long-horizon": dim("Long-Horizon"),
                "Memory": dim("Memory"),
                "Open": dim("Open"),
                "Avg.": s.overall_seed_value(d, seed),
            }
            g, p, lh = v["Gen-Std."], v["Precision"], v["Long-horizon"]
            v["Avg.-3"] = tuple((0.5 * g[i] + p[i] + lh[i]) / 2.5 for i in range(2)) if g and p and lh else None
            return v

        per = [at(x) for x in seeds]
        suites = {k: [v[k] for v in per] for k in per[0]}

    many = len(seeds) > 1
    print(f"RoboDojo ({mode}: {len(tasks)} tasks), seed{'s' if many else ''} {' '.join(map(str, seeds))}, {POLICY}; "
          "success rate and score in %" + ("; per seed, then mean (sample std) over the seeds" if many else ""))
    print(f"{'task':40s} {'episodes':>9s} {_head(seeds, 1)}")
    dash = f"{'-':>7s} {'-':>7s}"
    short = []
    for t in tasks:
        done = want = 0
        for x in seeds:
            n, m = robodojo_progress(checkout, out, t, x)
            done, want = done + n, want + m
        if done < want:
            short.append(f"{t} {done}/{want}")
        # the summarizer's per-task values: a generalization task by its half, the others by their 50 episodes
        if t.endswith("_random"):
            v = [gs.get(t.removesuffix("_random"), {}).get(x, {}).get("random") for x in seeds]
        elif t in gs:
            v = [gs[t].get(x, {}).get("base") for x in seeds]
        else:
            v = [d.get(t, {}).get(x) for x in seeds]
        print(f"{t:40s} {f'{done}/{want}':>9s} " + (_values(v, 1, dash if many else "") if any(v) else ""))
    rows = ("Gen-Std.", "Precision", "Long-horizon", "Avg.-3")
    if mode == "full":
        rows = ("Gen-Std.", "Gen-Rand.", "Precision", "Long-horizon", "Memory", "Open", "Avg.-3", "Avg.")
    print(f"\n{'suite':14s} {_head(seeds, 2)}")
    for k in rows:
        print(f"{k:14s} " + _values(suites.get(k, [None] * len(seeds)), 2, dash))
    _complete(tasks, short)


def robotwin_rate(out: str, task: str, task_config: str) -> float | None:
    """Success rate in % of the task's latest finished run of one setting, or None."""
    runs = glob.glob(os.path.join(out, "eval_result", task, POLICY, task_config, "*", "*", "_result.txt"))
    if not runs:
        return None
    return 100.0 * float(open(max(runs, key=lambda p: Path(p).parent.name)).read().strip().splitlines()[-1])


def robotwin(out: str, tasks: list[str]) -> None:
    print(f"RoboTwin 2.0 ({len(tasks)} tasks), {POLICY}; success rate in %, easy = demo_clean / seen, hard = demo_randomized / unseen")
    print(f"{'task':32s} {'easy':>7s} {'hard':>7s}")
    easy, hard, short = [], [], []
    for t in tasks:
        e, h = robotwin_rate(out, t, "demo_clean"), robotwin_rate(out, t, "demo_randomized")
        easy += [e] if e is not None else []
        hard += [h] if h is not None else []
        if e is None or h is None:
            short.append(t + "".join(f" no {n}" for n, v in (("easy", e), ("hard", h)) if v is None))
        print(f"{t:32s} " + " ".join(f"{v:7.1f}" if v is not None else f"{'-':>7s}" for v in (e, h)))
    em = sum(easy) / len(easy) if easy else None
    hm = sum(hard) / len(hard) if hard else None
    print()
    for k, v in (("Easy", em), ("Hard", hm), ("Avg.", (em + hm) / 2 if easy and hard else None)):
        print(f"{k:6s} " + (f"{v:7.2f}" if v is not None else f"{'-':>7s}"))
    _complete(tasks, short)


def _complete(tasks: list[str], short: list[str]) -> None:
    print(f"complete: {len(tasks) - len(short)}/{len(tasks)} tasks" + (f"; incomplete: {', '.join(short)}" if short else ""))


if __name__ == "__main__":
    a = sys.argv[1:]
    seeds = a[4].split() if len(a) >= 6 else []
    if seeds and a[0] == "robodojo" and a[3] in ("compact", "full") and all(x.isdigit() for x in seeds):
        robodojo(a[1], a[2], a[3], a[5:], [int(x) for x in seeds])
    elif len(a) >= 3 and a[0] == "robotwin":
        robotwin(a[1], a[2:])
    else:
        sys.exit(__doc__.split("\n\n")[1])
