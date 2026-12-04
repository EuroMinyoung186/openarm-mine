# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""robodojo_layout_repair.py on result trees laid out as eval_robodojo_task.sh writes them (no simulator: the resumed
run is played by the test, which adds the records RoboDojo would add)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import robodojo_layout_repair as lr  # noqa: E402

EXCLUDE = {"fill_egg_holder": [9, 39, 49]}
RUN = "0_ckpt_name=iter_000060000,action_type=joint"


def make_task(out: Path, task: str, layouts: list[int]) -> Path:
    """A finished task whose episodes ran on `layouts`, in that order."""
    run = out / "eval_result" / "RoboDojo" / task / "Cosmos3" / "arx_x5" / RUN / "seed0"
    run.mkdir(parents=True)
    details = {str(e): {"layout_id": lid, "success": lid % 7 == 0, "score": 1.0 if lid % 7 == 0 else 0.25} for e, lid in enumerate(layouts)}
    (run / "_result.json").write_text(json.dumps({"success_rate": 0.0, "eval_time": len(layouts), "score": 0.0, "details": details}))
    for e, lid in enumerate(layouts):
        (run / f"episode_{e:07d}_cam_head_fail.mp4").write_text(str(lid))
    (out / task).mkdir(parents=True, exist_ok=True)
    (out / task / "vwam_task_done.txt").write_text("complete")
    (out / task / "rollout.log").write_text("Success nums: 1, Fail nums: 2, Unstable nums: 3\n")
    return run


def resume(out: Path, task: str, run: Path, layouts: list[int]) -> list[int]:
    """What a resumed run does: RoboDojo's queue (the manifest's missing layouts in order, then the next unused ids)
    until the task holds n records; `layouts` are the ids that produce a record, any other queued id is given up."""
    cfg = run.parent
    manifest = json.loads((cfg / "_resume_seed0.json").read_text())
    res = json.loads((run / "_result.json").read_text())
    n = json.loads((cfg / "layout_repair_state.json").read_text())["n"]
    done, gone = set(manifest["completed_layout_ids"]), set(manifest["abandoned_layout_ids"])
    ran, lid = [], 0
    while len(res["details"]) < n:
        if lid not in done and lid not in gone:
            if lid in layouts or lid >= n:  # a layout past the native range always records in this test
                e = len(res["details"])
                res["details"][str(e)] = {"layout_id": lid, "success": False, "score": 0.5}
                (run / f"episode_{e:07d}_cam_head_fail.mp4").write_text(str(lid))
                ran.append(lid)
        lid += 1
    (run / "_result.json").write_text(json.dumps(res))
    (cfg / "_resume_seed0.json").unlink()
    (out / task / "vwam_task_done.txt").write_text("complete")
    return ran


def ids_of(run: Path) -> list[int]:
    return sorted(int(v["layout_id"]) for v in json.loads((run / "_result.json").read_text())["details"].values())


def test_fixed_list():
    assert lr.fixed_list(5, []) == [0, 1, 2, 3, 4]
    assert lr.fixed_list(5, [1, 4, 9]) == [0, 2, 3, 5, 6]
    assert lr.load_exclude(None) == {"fill_egg_holder": [9, 10, 39, 49]} and lr.protocol_of(None) == "v2.1"
    v2 = str(Path(lr.HERE) / "robodojo_layout_exclude_v2.json")
    assert lr.load_exclude(v2) == EXCLUDE and lr.protocol_of(v2) == "v2"
    # the v2.1 list of fill_egg_holder is what a v2 evaluation holds when its layout 10 stayed stuck (53 replaced it)
    assert lr.fixed_list(50, [9, 10, 39, 49]) == sorted(set(lr.fixed_list(50, [9, 39, 49])) - {10} | {53})


def test_repair_brings_the_listed_layouts_back(tmp_path, capsys):
    out = tmp_path / "cell"
    # 50 episodes; the stability check skipped 9, 39, 49 (excluded for everyone) and 21 (not excluded): 0..53 without them
    ran = [i for i in range(54) if i not in (9, 21, 39, 49)]
    run = make_task(out, "fill_egg_holder", ran)
    make_task(out, "stack_bowls", list(range(25)))
    r = lr.scan_task(str(out), "fill_egg_holder", 0, EXCLUDE, 5)
    assert (r["status"], r["n"], r["targets"], r["extra"]) == ("repair", 50, [21], [53])
    assert lr.scan_task(str(out), "stack_bowls", 0, EXCLUDE, 5)["status"] == "ok"
    assert not lr.mark(str(out), 0, EXCLUDE, 5, [])  # a repair is pending

    lr.prepare(str(out), "fill_egg_holder", 0, EXCLUDE, 5, apply=False)
    assert ids_of(run) == sorted(ran) and (out / "fill_egg_holder" / "vwam_task_done.txt").exists()  # dry run

    lr.prepare(str(out), "fill_egg_holder", 0, EXCLUDE, 5, apply=True)
    manifest = json.loads((run.parent / "_resume_seed0.json").read_text())
    assert manifest["abandoned_layout_ids"] == [9, 39, 49] and len(manifest["completed_layout_ids"]) == 49
    assert manifest["save_dir"] == f"eval_result/RoboDojo/fill_egg_holder/Cosmos3/arx_x5/{RUN}/seed0"
    assert 53 not in ids_of(run) and len(ids_of(run)) == 49
    assert sorted(p.name for p in run.glob("episode_*")) == [f"episode_{e:07d}_cam_head_fail.mp4" for e in range(49)]
    quarantine = next((run / "_quarantine_layout").iterdir())
    assert [p.read_text() for p in quarantine.glob("episode_*")] == ["53"]  # the replacement, moved, not deleted
    assert not (out / "fill_egg_holder" / "vwam_task_done.txt").exists()
    assert lr.scan_task(str(out), "fill_egg_holder", 0, EXCLUDE, 5)["status"] == "repairing"
    with pytest.raises(SystemExit):
        lr.prepare(str(out), "fill_egg_holder", 0, EXCLUDE, 5, apply=True)  # not finished

    assert resume(out, "fill_egg_holder", run, layouts=[21]) == [21]
    r = lr.scan_task(str(out), "fill_egg_holder", 0, EXCLUDE, 5)
    assert (r["status"], r["targets"], r["extra"]) == ("ok", [], [])
    assert ids_of(run) == lr.fixed_list(50, [9, 39, 49])
    assert lr.mark(str(out), 0, EXCLUDE, 5, ["fill_egg_holder", "stack_bowls"])
    marker = (out / "layout_clean.marker").read_text()
    assert f"protocol={lr.PROTOCOL} seed=0" in marker and "tasks=2 task_set=subset(fill_egg_holder+stack_bowls) episodes=75 recorded=75 repaired_layouts=1 repair_tries=1 layout_mismatch=0 partial_tasks=none" in marker
    assert "excluded=fill_egg_holder:9+39+49 not_repaired=none" in marker


def test_a_layout_that_never_records_ends_stuck_and_is_counted(tmp_path):
    out = tmp_path / "cell"
    run = make_task(out, "organize_table", [i for i in range(51) if i != 16])  # 16 skipped, 50 ran instead
    for rnd in (1, 2):
        assert lr.scan_task(str(out), "organize_table", 0, EXCLUDE, 2)["status"] == "repair"
        lr.prepare(str(out), "organize_table", 0, EXCLUDE, 2, apply=True)
        assert resume(out, "organize_table", run, layouts=[]) == [50]  # 16 is given up again, 50 replaces it again
    r = lr.scan_task(str(out), "organize_table", 0, EXCLUDE, 2)
    assert (r["status"], r["targets"], r["extra"], r["round"]) == ("stuck", [16], [50], 2)
    with pytest.raises(SystemExit):
        lr.prepare(str(out), "organize_table", 0, EXCLUDE, 2, apply=True)
    assert lr.mark(str(out), 0, EXCLUDE, 2, [])  # the cell is complete; the marker says what differs
    marker = (out / "layout_clean.marker").read_text()
    assert "repaired_layouts=0 repair_tries=2 layout_mismatch=1" in marker and "not_repaired=organize_table(16)" in marker
    assert "episodes=50 recorded=50 " in marker and "partial_tasks=organize_table(listed:49,replacement:1) " in marker
    assert len(ids_of(run)) == 50


def test_trim_moves_records_outside_the_list_aside(tmp_path):
    out = tmp_path / "cell"
    run = make_task(out, "make_toast", [i for i in range(26) if i != 6])  # 6 skipped
    lr.prepare(str(out), "make_toast", 0, EXCLUDE, 5, apply=True)
    resume(out, "make_toast", run, layouts=[6])
    # a second replacement record left behind by an earlier tool: every listed layout plus one more
    res = json.loads((run / "_result.json").read_text())
    res["details"]["25"] = {"layout_id": 26, "success": False, "score": 0.0}
    (run / "_result.json").write_text(json.dumps(res))
    (run / "episode_0000025_cam_head_fail.mp4").write_text("26")
    r = lr.scan_task(str(out), "make_toast", 0, EXCLUDE, 5)
    assert (r["status"], r["extra"]) == ("trim", [26])
    lr.trim(str(out), "make_toast", 0, EXCLUDE, 5, apply=True)
    assert ids_of(run) == list(range(25)) and lr.scan_task(str(out), "make_toast", 0, EXCLUDE, 5)["status"] == "ok"


def test_mark_waits_for_every_listed_task(tmp_path):
    out = tmp_path / "cell"
    make_task(out, "stack_bowls", list(range(25)))
    assert not lr.mark(str(out), 0, EXCLUDE, 5, ["stack_bowls", "push_T"])  # push_T has no result yet
    assert lr.mark(str(out), 0, EXCLUDE, 5, ["stack_bowls"])
    assert lr.main(["scan", str(out)]) == 0


def resume_with_pool(out: Path, task: str, run: Path, records: set[int], pool: int) -> list[int]:
    """A resumed run with RoboDojo's finite layout pool (ids 0..pool-1): the queue is every id that is neither recorded
    nor abandoned, in order; an id in `records` gives an episode, any other is given up. The run ends at n episodes or
    when the pool is used up; eval_robodojo_task.sh then writes the done marker (pool exhausted: with the count)."""
    cfg = run.parent
    manifest = json.loads((cfg / "_resume_seed0.json").read_text())
    res = json.loads((run / "_result.json").read_text())
    n = json.loads((cfg / "layout_repair_state.json").read_text())["n"]
    done, gone = set(manifest["completed_layout_ids"]), set(manifest["abandoned_layout_ids"])
    ran = []
    for lid in range(pool):
        if len(res["details"]) >= n:
            break
        if lid in done or lid in gone or lid not in records:
            continue
        e = len(res["details"])
        res["details"][str(e)] = {"layout_id": lid, "success": False, "score": 0.5}
        (run / f"episode_{e:07d}_cam_head_fail.mp4").write_text(str(lid))
        ran.append(lid)
    (run / "_result.json").write_text(json.dumps(res))
    (cfg / "_resume_seed0.json").unlink()
    d = len(res["details"])
    (out / task / "vwam_task_done.txt").write_text(
        f"complete 2026-11-22T00:00:00Z: {d}/{n} episodes\n" if d >= n
        else f"complete 2026-11-22T00:00:00Z: layout pool exhausted, {d}/{n} episodes; run robodojo_layout_repair.py prepare\n")
    return ran


def test_the_marker_names_what_it_covers_and_status_is_one_line_per_task(tmp_path, capsys):
    compact = [ln.strip() for ln in (Path(lr.HERE) / "tasks_robodojo_compact.txt").read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    assert lr.task_set_of(compact) == "compact" and lr.task_set_of(compact[:-1]).startswith("subset(")
    assert lr.task_set_of(["stack_bowls", "make_toast"]) == "subset(make_toast+stack_bowls)"
    out = tmp_path / "cell"
    make_task(out, "stack_bowls", list(range(25)))
    make_task(out, "make_toast", [i for i in range(26) if i != 6])  # 6 skipped
    lr.status(str(out), 0, EXCLUDE, 5, ["stack_bowls", "make_toast", "push_T"])
    assert capsys.readouterr().out.split() == ["stack_bowls", "ok", "make_toast", "repair", "push_T", "none"]
    lr.prepare(str(out), "make_toast", 0, EXCLUDE, 5, apply=True)
    assert lr.main(["status", str(out), "make_toast", "--exclude-file", str(Path(lr.HERE) / "robodojo_layout_exclude_v2.json")]) == 0
    assert "make_toast repairing" in capsys.readouterr().out
    assert lr.main(["status", str(out), "--seed", "0", "stack_bowls", "make_toast"]) == 0  # an option between the positionals
    assert capsys.readouterr().out.split() == ["stack_bowls", "ok", "make_toast", "repairing"]


def test_native_count_comes_from_the_done_marker(tmp_path):
    m = tmp_path / "vwam_task_done.txt"
    m.write_text("complete 2026-11-22T00:00:00Z: layout pool exhausted, 46/50 episodes; ...\n")
    assert lr.native_from_marker(str(m), 0) == 50
    m.write_text("complete 2026-11-22T00:00:00Z: 25/25, 21/25 episodes (seeds 0 3)\n")
    assert (lr.native_from_marker(str(m), 0), lr.native_from_marker(str(m), 3), lr.native_from_marker(str(m), 1)) == (25, 25, None)
    m.write_text("complete\n")
    assert lr.native_from_marker(str(m), 0) is None and lr.native_from_marker(str(tmp_path / "absent"), 0) is None


def test_a_task_whose_layout_pool_ran_out_is_filled_to_n_then_repaired(tmp_path, capsys):
    out = tmp_path / "cell"
    # 75 layouts in the pool, 30 of them given up in the first run (16 of the listed 0..49): 45 episodes, not 50
    given_up = set(range(0, 48, 3)) | set(range(50, 75, 2)) | {73}
    first = [i for i in range(75) if i not in given_up]
    assert len(first) == 45 and len(given_up & set(range(50))) == 16
    run = make_task(out, "play_tic_tac_toe", first)
    (out / "play_tic_tac_toe" / "vwam_task_done.txt").write_text(
        "complete 2026-11-22T00:00:00Z: layout pool exhausted, 45/50 episodes; run robodojo_layout_repair.py prepare\n")
    r = lr.scan_task(str(out), "play_tic_tac_toe", 0, EXCLUDE, 5)
    assert (r["status"], r["n"], r["targets"], len(r["extra"])) == ("fill", 50, sorted(given_up & set(range(50))), 11)
    assert not lr.mark(str(out), 0, EXCLUDE, 5, [])  # a task short of n is never closed
    # fill round 1: nothing is moved aside, the manifest names all 45 records (the 11 replacements too)
    lr.prepare(str(out), "play_tic_tac_toe", 0, EXCLUDE, 5, apply=True)
    assert "fill round 1" in capsys.readouterr().out and not (run / "_quarantine_layout").exists()
    assert ids_of(run) == sorted(first) and len(list(run.glob("episode_*"))) == 45
    manifest = json.loads((run.parent / "_resume_seed0.json").read_text())
    assert manifest["completed_layout_ids"] == sorted(first) and manifest["success_nums"] + manifest["fail_nums"] == 45
    state = json.loads((run.parent / "layout_repair_state.json").read_text())
    h = state["history"][-1]
    assert (state["n"], state["round"], h["kind"], h["fill_round"], h["records_before"], h["quarantined"]) == (50, 0, "fill", 1, 45, [])
    assert lr.scan_task(str(out), "play_tic_tac_toe", 0, EXCLUDE, 5)["status"] == "repairing"
    # the run goes through every layout without a record, listed ones first; 3 of them record, then the pool is dry again
    listed_missing = sorted(given_up & set(range(50)))
    assert resume_with_pool(out, "play_tic_tac_toe", run, records=set(listed_missing[:2]) | {50}, pool=75) == listed_missing[:2] + [50]
    r = lr.scan_task(str(out), "play_tic_tac_toe", 0, EXCLUDE, 5)
    assert (r["status"], r["records"], r["fills"], lr.fill_stalled(r["state"], r["records"]), r["round"]) == ("fill", 48, 1, 0, 0)
    # fill round 2 reaches 50 with two more listed layouts: from here on an ordinary task with 12 replacements
    lr.prepare(str(out), "play_tic_tac_toe", 0, EXCLUDE, 5, apply=True)
    assert resume_with_pool(out, "play_tic_tac_toe", run, records=set(range(75)), pool=75) == listed_missing[2:4]
    r = lr.scan_task(str(out), "play_tic_tac_toe", 0, EXCLUDE, 5)
    assert (r["status"], r["records"], len(r["targets"]), len(r["extra"]), r["round"]) == ("repair", 50, 12, 12, 0)
    lr.prepare(str(out), "play_tic_tac_toe", 0, EXCLUDE, 5, apply=True)  # repair round 1: the 12 replacements go aside
    assert len(ids_of(run)) == 38 and len(list((run / "_quarantine_layout").glob("round1_*/episode_*"))) == 12
    resume_with_pool(out, "play_tic_tac_toe", run, records=set(range(75)), pool=75)
    r = lr.scan_task(str(out), "play_tic_tac_toe", 0, EXCLUDE, 5)
    assert (r["status"], ids_of(run), r["round"], r["fills"]) == ("ok", list(range(50)), 1, 2)
    assert lr.mark(str(out), 0, EXCLUDE, 5, [])
    marker = (out / "layout_clean.marker").read_text()
    assert "episodes=50 recorded=50 repaired_layouts=16 repair_tries=42 layout_mismatch=0" in marker and "not_repaired=none" in marker
    assert "partial_tasks=play_tic_tac_toe(listed:50,replacement:0,pool,fill:2) " in marker


def _pool_exhausted_task(out: Path, layouts: list[int]) -> Path:
    run = make_task(out, "play_tic_tac_toe", layouts)
    (out / "play_tic_tac_toe" / "vwam_task_done.txt").write_text(
        f"complete 2026-11-22T00:00:00Z: layout pool exhausted, {len(layouts)}/50 episodes\n")
    return run


def _fill_round(out: Path, run: Path, add: list[int], pool: int = 60) -> None:
    lr.prepare(str(out), "play_tic_tac_toe", 0, EXCLUDE, 1, apply=True)
    assert resume_with_pool(out, "play_tic_tac_toe", run, records=set(add), pool=pool) == add


def test_three_fill_rounds_in_a_row_without_a_record_close_the_task_at_n_with_forced_zeros(tmp_path, capsys):
    out = tmp_path / "cell"
    # 25 real episodes (the odd listed layouts); the 25 even listed layouts and every spare one never give an episode
    real = [i for i in range(50) if i % 2]
    run = _pool_exhausted_task(out, real)
    before = json.loads((run / "_result.json").read_text())["details"]
    real_score = sum(v["score"] for v in before.values())
    for k in (1, 2, 3):  # max_round = 1 here: it does not limit fill rounds
        r = lr.scan_task(str(out), "play_tic_tac_toe", 0, EXCLUDE, 1)
        assert (r["status"], r["fills"], lr.fill_stalled(r["state"], r["records"])) == ("fill", k - 1, k - 1)  # not before the third
        _fill_round(out, run, [])
    r = lr.scan_task(str(out), "play_tic_tac_toe", 0, EXCLUDE, 1)
    assert (r["status"], r["records"], r["fills"], lr.fill_stalled(r["state"], r["records"])) == ("zerofill", 25, 3, 3)
    assert not lr.mark(str(out), 0, EXCLUDE, 1, []) and not (out / "layout_clean.marker").exists()  # never closed short of n
    with pytest.raises(SystemExit):
        lr.prepare(str(out), "play_tic_tac_toe", 0, EXCLUDE, 1, apply=True)  # no fourth fill round: nothing to run
    capsys.readouterr()
    lr.zerofill(str(out), "play_tic_tac_toe", 0, EXCLUDE, 1, apply=False)  # a dry run changes nothing
    assert len(ids_of(run)) == 25
    lr.zerofill(str(out), "play_tic_tac_toe", 0, EXCLUDE, 1, apply=True)
    text = capsys.readouterr().out
    assert "WARN cell play_tic_tac_toe: 25/50 episodes after 3 fill rounds, the last 3 in a row added none: closed at 50 with 25 forced zero-score episodes" in text
    # the task holds n: the 25 real records as they were, then 25 forced ones on the listed layouts without an episode
    res = json.loads((run / "_result.json").read_text())
    det = res["details"]
    assert len(det) == 50 and {k: det[k] for k in before} == before and len(list(run.glob("episode_*"))) == 25
    forced = [det[str(i)] for i in range(25, 50)]
    assert [v["layout_id"] for v in forced] == list(range(0, 50, 2))
    assert all(v["forced_zero"] is True and v["success"] is False and v["score"] == 0.0 and "no valid episode in 3 fill rounds" in v["reason"] for v in forced)
    # the score is over n: sum(real scores) / 50, and so is the success rate
    assert res["eval_time"] == 50 and res["score"] == pytest.approx(real_score / 50 * 100)
    assert res["success_rate"] == pytest.approx(sum(1 for v in before.values() if v["success"]) / 50)
    kept = list((run / "_forced_zero").glob("*/_result.json"))
    assert len(kept) == 1 and len(json.loads(kept[0].read_text())["details"]) == 25  # the result file from before is kept
    assert "forced zero" in (out / "play_tic_tac_toe" / "vwam_task_done.txt").read_text()
    # closed: every listed layout holds a record (real or forced), and the marker names the forced ones
    r = lr.scan_task(str(out), "play_tic_tac_toe", 0, EXCLUDE, 1)
    assert (r["status"], r["records"], r["forced"], ids_of(run)) == ("ok", 50, 25, list(range(50)))
    assert lr.mark(str(out), 0, EXCLUDE, 1, [])
    marker = (out / "layout_clean.marker").read_text()
    assert "episodes=50 recorded=50 repaired_layouts=0 " in marker and "layout_mismatch=0 " in marker
    assert "partial_tasks=play_tic_tac_toe(listed:50,replacement:0,pool,fill:3,forced:25) " in marker
    assert marker.rstrip().endswith("not_repaired=none forced_zero=play_tic_tac_toe:25")
    assert lr.marked_protocol(str(out), 0) == lr.PROTOCOL and lr.main(["scan", str(out)]) == 0


def test_forced_zeros_never_push_a_real_replacement_record_aside(tmp_path):
    out = tmp_path / "cell"
    # 20 listed layouts and 10 replacements (50..59) recorded: 30 real episodes, 30 listed layouts without one
    run = _pool_exhausted_task(out, list(range(1, 40, 2)) + list(range(50, 60)))
    before = json.loads((run / "_result.json").read_text())["details"]
    for _ in range(3):
        _fill_round(out, run, [])
    lr.zerofill(str(out), "play_tic_tac_toe", 0, EXCLUDE, 5, apply=True)
    res = json.loads((run / "_result.json").read_text())
    missing = [i for i in range(50) if i not in range(1, 40, 2)]
    assert [v["layout_id"] for v in res["details"].values() if v.get("forced_zero")] == missing[:20]  # in id order
    assert res["score"] == pytest.approx(sum(v["score"] for v in before.values()) / 50 * 100)
    # max_round 5 and round 0, yet no repair round: the 10 replacements stay, the 10 listed layouts they stand for are named
    r = lr.scan_task(str(out), "play_tic_tac_toe", 0, EXCLUDE, 5)
    assert (r["status"], r["records"], r["forced"], r["targets"], r["round"]) == ("stuck", 50, 20, missing[20:], 0)
    with pytest.raises(SystemExit):
        lr.prepare(str(out), "play_tic_tac_toe", 0, EXCLUDE, 5, apply=True)
    assert lr.mark(str(out), 0, EXCLUDE, 5, []) and not (run / "_quarantine_layout").exists()
    marker = (out / "layout_clean.marker").read_text()
    assert "recorded=50 " in marker and "layout_mismatch=10 " in marker and "forced_zero=play_tic_tac_toe:20" in marker
    assert "partial_tasks=play_tic_tac_toe(listed:40,replacement:10,pool,fill:3,forced:20) " in marker


def test_a_task_that_records_again_before_the_third_empty_round_gets_no_forced_zero(tmp_path):
    out = tmp_path / "cell"
    run = _pool_exhausted_task(out, [i for i in range(50) if i % 2])
    # two empty fill rounds, one that adds a record (the count of empty rounds in a row starts again), two more empty ones
    for k, add in enumerate(([], [], [0], [], []), 1):
        assert lr.scan_task(str(out), "play_tic_tac_toe", 0, EXCLUDE, 1)["status"] == "fill"
        _fill_round(out, run, add)
    r = lr.scan_task(str(out), "play_tic_tac_toe", 0, EXCLUDE, 1)
    assert (r["status"], r["records"], r["fills"], lr.fill_stalled(r["state"], r["records"])) == ("fill", 26, 5, 2)
    with pytest.raises(SystemExit):
        lr.zerofill(str(out), "play_tic_tac_toe", 0, EXCLUDE, 1, apply=True)  # not a zerofill task
    _fill_round(out, run, list(range(2, 50, 2)))  # the scenes record: the task holds its 50 listed layouts
    r = lr.scan_task(str(out), "play_tic_tac_toe", 0, EXCLUDE, 1)
    assert (r["status"], ids_of(run), r["fills"], r["forced"]) == ("ok", list(range(50)), 6, 0)
    assert lr.mark(str(out), 0, EXCLUDE, 1, [])
    marker = (out / "layout_clean.marker").read_text()
    assert "partial_tasks=play_tic_tac_toe(listed:50,replacement:0,pool,fill:6) " in marker and marker.rstrip().endswith("forced_zero=none")
    assert not (run / "_forced_zero").exists()


def test_a_marked_evaluation_keeps_the_list_it_was_marked_under(tmp_path, capsys, monkeypatch):
    out = tmp_path / "cell"
    v2 = str(Path(lr.HERE) / "robodojo_layout_exclude_v2.json")
    # finished under v2 with layout 10 recorded: 0..52 without 9, 39, 49
    run = make_task(out, "fill_egg_holder", lr.fixed_list(50, [9, 39, 49]))
    monkeypatch.setattr(lr, "PROTOCOL", "v2")
    assert lr.main(["mark", str(out), "--exclude-file", v2]) == 0
    assert "protocol=v2 seed=0" in (out / "layout_clean.marker").read_text()
    capsys.readouterr()
    # the shipped list (v2.1) would call layout 53 missing and 10 a record outside the list: every command is refused
    for cmd in (["scan", str(out)], ["prepare", str(out), "fill_egg_holder", "--apply"], ["mark", str(out)]):
        assert lr.main(cmd) == 2
    assert "is marked protocol=v2" in capsys.readouterr().out and ids_of(run) == lr.fixed_list(50, [9, 39, 49])
    assert lr.main(["scan", str(out), "--exclude-file", v2]) == 0 and "repair=0" in capsys.readouterr().out
    # an evaluation without a marker is read with the shipped list: the same records are one repair round away from v2.1
    (out / "layout_clean.marker").unlink()
    assert lr.main(["scan", str(out)]) == 0
    assert "fill_egg_holder repair n=50 targets=[53]" in capsys.readouterr().out
