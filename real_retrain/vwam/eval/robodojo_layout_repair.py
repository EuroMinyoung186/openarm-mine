# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""RoboDojo layout repair: every model is evaluated on the same layouts (docs/vwam/eval.md, "Layout repair").

A RoboDojo task of n episodes reads fixed layout files in order (Eval_Layout/.../<task>_<i>.json), layouts 0..n-1.
When the simulator gives a layout up it takes the next unused one (n, n+1, ...), so the task still ends with n
episodes, on a different set. A layout is given up when
  - the physics engine breaks an environment ("[PhysX] broken envs=.. -> abandon seeds=[..]"),
  - a round dies without a record (e.g. the policy server ran out of memory),
  - RoboDojo's stability check after a reset rejects the scene ("Unstable envs: [..]"), or
  - a task declares the episode invalid (make_kong, play_tic_tac_toe: mark_env_unstable).
Two evaluations of the same checkpoint then differ in which scenes they ran, and so do two models.

The rule (protocol v2; v2.1 is the same rule with one more excluded layout):
  fixed list  a task's layouts are the first n ids of 0, 1, 2, ... that are not in the exclude list
              (robodojo_layout_exclude.json: layouts the stability check rejects in practically every run, left out
              for every model). The file names its protocol ("_protocol": v2.1 = v2 + fill_egg_holder 10); the marker
              carries that name, and an evaluation marked under another name is refused, so a finished evaluation is
              never re-repaired against a newer list (its own list: --exclude-file robodojo_layout_exclude_v2.json).
  targets     every listed layout without a record, whatever gave it up. `prepare` puts the finished task back into
              RoboDojo's resumable state: one replacement record per target (the records outside the list with the
              largest layout ids) is moved to seed<S>/_quarantine_layout/ with its videos, the kept records are
              renumbered, _result.json and RoboDojo's resume manifest are written for that state, the task's done
              marker is renamed. Running the task again (eval_robodojo_task.sh) resumes it: RoboDojo's queue starts
              with the targets, and never runs an excluded layout (the manifest's abandoned_layout_ids).
  retry cap   --max-round rounds per task (5). After that the task is "stuck": its replacement records stay, and the
              marker counts them (layout_mismatch=<n>, not_repaired=<task(ids)>).
  marker      episodes=<the nominal count, n summed> recorded=<the episodes the evaluation holds>, and
              partial_tasks=<task(listed:<a>,replacement:<b>[,pool][,fill:<k>][,forced:<z>])> for every task left stuck or
              that went through a pool-exhausted round: its records on the fixed list / outside it (forced records
              are on the fixed list). forced_zero=<task>:<z>[,...] (none: no forced record in the evaluation).
  trim        a task that holds every listed layout plus records outside the list: those are moved aside.
  count first a run can use up RoboDojo's layout pool before n episodes are recorded, when a model's episodes are
              given up faster than the pool has spare layouts (play_tic_tac_toe with a policy that disturbs the
              opponent's moves). RoboDojo then ends the run ("No more seeds to run") and eval_robodojo_task.sh marks
              the task finished with what it recorded ("layout pool exhausted, <d>/<n> episodes"). Such a task is
              "fill": it is never closed short of n (no ok / stuck, so no marker). `prepare` starts a fill round:
              nothing is moved aside, the manifest names every record the task holds, and RoboDojo runs every layout
              without a record (the missing listed ones first, then the other pool scenes) until the task holds n
              or the pool is used up again. Fill rounds are not counted in --max-round. Once the task holds n, the
              repair rounds above go on under their cap.
  zero fill   the count has no exception, and nothing waits for a person. --fill-stall (3) fill rounds in a row
              without a new record mean that every scene without an episode was tried three times and none gave a
              valid one: the task is "zerofill", and `zerofill` closes it AT n. The n - recorded missing slots become
              forced records with score 0 and success false ("forced_zero": true, with the reason), on the listed
              layouts that still have no episode, in id order; _result.json is rewritten over n records, so the
              task's score is sum(real scores) / n. No real record is touched (the result file from before is kept
              in seed<S>/_forced_zero/). The task is closed from then on (no repair round moves a real replacement
              record aside for a scene that gave nothing): "ok", or "stuck" if listed scenes are still held by
              replacements. This is the one place where the scoring is not RoboDojo's: RoboDojo drops an invalid
              (Unstable) episode from the score, and only here the slots it could never fill count as 0. The marker
              names it (forced_zero=<task>:<count>, and partial_tasks ...,forced:<count>).
Nothing is deleted. `mark` writes <output dir>/layout_clean.marker once every task is done and nothing is pending.

    python vwam/eval/robodojo_layout_repair.py scan <output dir>
    python vwam/eval/robodojo_layout_repair.py status <output dir> [<task> ...]          # "<task> <status>" per line
    python vwam/eval/robodojo_layout_repair.py prepare <output dir> <task> [--apply]     # then run the task again
    python vwam/eval/robodojo_layout_repair.py trim <output dir> <task> [--apply]
    python vwam/eval/robodojo_layout_repair.py zerofill <output dir> <task> [--apply]    # a "zerofill" task: closed at n
    python vwam/eval/robodojo_layout_repair.py mark <output dir> [<task> ...]

Options (every command): --seed S (0), --exclude-file F (robodojo_layout_exclude.json next to this file),
--max-round N (5), --fill-stall K (3). State: <result dir>/<seed dir>/../layout_repair_state.json (the task's episode count n, the round,
the history with every quarantined record).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import sys
import time

FILL_STALL = 3  # fill rounds in a row without a new record before a task is closed at n with forced zeros (--fill-stall)
PROTOCOL = "v2.1"  # the name of the shipped exclude list; main() takes it from the exclude file in use ("_protocol")
POLICY, CONFIG = "Cosmos3", "arx_x5"  # where eval_robodojo_task.sh puts a task's episodes
HERE = os.path.dirname(os.path.abspath(__file__))


def load_exclude(path: str | None) -> dict[str, list[int]]:
    """{task: [layout ids left out for every model]} from the exclude file (keys starting with "_" are comments)."""
    with open(path or os.path.join(HERE, "robodojo_layout_exclude.json")) as f:
        data = json.load(f)
    return {k: sorted(int(i) for i in v) for k, v in data.items() if not k.startswith("_")}


def protocol_of(path: str | None) -> str:
    """The protocol name of an exclude file ("_protocol"; a file without one is the v2 list)."""
    with open(path or os.path.join(HERE, "robodojo_layout_exclude.json")) as f:
        return str(json.load(f).get("_protocol", "v2"))


def marked_protocol(out: str, seed: int) -> str | None:
    """The protocol an evaluation was marked under at this seed (layout_clean.marker), None when it has no marker."""
    try:
        with open(os.path.join(out, "layout_clean.marker")) as f:
            for ln in f:
                m = re.search(r"protocol=(\S+)", ln)
                if m and f" seed={seed} " in ln:
                    return m.group(1)
    except OSError:
        pass
    return None


def fixed_list(n: int, exclude: list[int]) -> list[int]:
    """The task's layouts: the first n ids that are not excluded."""
    ex, out, i = set(exclude), [], 0
    while len(out) < n:
        if i not in ex:
            out.append(i)
        i += 1
    return out


def task_paths(out: str, task: str, seed: int) -> dict | None:
    runs = glob.glob(f"{glob.escape(out)}/eval_result/RoboDojo/{task}/{POLICY}/{CONFIG}/{seed}_*/seed{seed}/_result.json")
    if len(runs) != 1:
        return None
    run_dir = os.path.dirname(runs[0])
    cfg_dir = os.path.dirname(run_dir)
    return {"res": runs[0], "run_dir": run_dir, "cfg_dir": cfg_dir,
            "manifest": os.path.join(cfg_dir, f"_resume_seed{seed}.json"),
            "state": os.path.join(cfg_dir, "layout_repair_state.json"),
            "done": os.path.join(out, task, "vwam_task_done.txt"),
            "log": os.path.join(out, task, "rollout.log")}


def physx_abandoned(log_path: str) -> set[int]:
    """Layout ids the client abandoned for a physics-engine fault, from the task's rollout log (reporting only)."""
    try:
        with open(log_path, errors="replace") as f:
            log = f.read().replace("\r", "\n")
    except OSError:
        return set()
    ids: set[int] = set()
    for m in re.finditer(r"abandon seeds=\[([0-9, ]*)\]", log):
        ids |= {int(x) for x in m.group(1).split(",") if x.strip()}
    return ids


def native_from_marker(path: str, seed: int) -> int | None:
    """The task's native episode count at this seed, from the done marker eval_robodojo_task.sh writes
    ("complete <time>: [layout pool exhausted, ]<d>/<n>[, <d>/<n> ...] episodes[ (seeds a b ...)]"); None if absent."""
    try:
        with open(path) as f:
            line = f.readline()
    except OSError:
        return None
    pairs = re.findall(r"(\d+)/(\d+)", line)
    seeds = re.search(r"\(seeds ([0-9 ]+)\)", line)
    order = [int(x) for x in seeds.group(1).split()] if seeds else [seed]
    if seed in order and order.index(seed) < len(pairs):
        return int(pairs[order.index(seed)][1])
    return None


def fill_stalled(state: dict, records: int) -> int:
    """How many fill rounds in a row, up to now, added no record (the trailing "fill" entries of the history; the
    records after a round are the next entry's records_before, or the records the task holds now)."""
    c, after = 0, records
    for h in reversed(state["history"]):
        if h.get("kind") != "fill" or after > h.get("records_before", -1):
            break
        c += 1
        after = h["records_before"]
    return c


def scan_task(out: str, task: str, seed: int, exclude: dict[str, list[int]], max_round: int) -> dict | None:
    p = task_paths(out, task, seed)
    if p is None:
        return None
    with open(p["res"]) as f:
        det = {int(k): v for k, v in (json.load(f).get("details") or {}).items()}
    ids = [int(v["layout_id"]) for v in det.values()]
    done = os.path.exists(p["done"])
    state = {"round": 0, "history": []}
    if os.path.exists(p["state"]):
        with open(p["state"]) as f:
            state = json.load(f)
    r = {"task": task, "records": len(ids), "done": done, "round": state["round"], "paths": p, "det": det, "state": state,
         "exclude": exclude.get(task, []), "missing": [], "targets": [], "extra": [], "physx": []}
    if not done:
        r.update(status="repairing" if state["history"] else "running", n=state.get("n"))
        return r
    # a finished task that was never prepared holds its native episode count, unless its layout pool ran out first:
    # the done marker then names the native count next to the smaller number of records
    n = int(state.get("n") or max(len(ids), native_from_marker(p["done"], seed) or 0))
    want, have = set(fixed_list(n, r["exclude"])), set(ids)
    missing, extra = sorted(want - have), sorted(have - want)
    fills = sum(1 for h in state["history"] if h.get("kind") == "fill")
    forced = sum(1 for v in det.values() if v.get("forced_zero"))
    if len(ids) < n:
        # count first, without exception: a task short of n records (its layout pool ran out) is never closed short and
        # never left open. It gets fill rounds, which max_round does not limit, until it holds n; after FILL_STALL fill
        # rounds in a row without a new record it is closed at n with forced zero-score records ("zerofill")
        status = "zerofill" if fill_stalled(state, len(ids)) >= FILL_STALL else "fill"
    elif missing:
        # a task closed with forced records gets no repair round: its scenes were tried in every fill round, and a round
        # would move real replacement records aside for scenes that gave nothing
        status = "repair" if state["round"] < max_round and not forced else "stuck"
    else:
        status = "trim" if extra else "ok"
    r.update(status=status, n=n, fills=fills, forced=forced, fixed=sorted(want), missing=missing, targets=missing, extra=extra,
             physx=sorted(set(missing) & physx_abandoned(p["log"])))
    return r


def tasks_of(out: str, seed: int) -> list[str]:
    pat = f"{glob.escape(out)}/eval_result/RoboDojo/*/{POLICY}/{CONFIG}/{seed}_*/seed{seed}/_result.json"
    return sorted({p.split("/RoboDojo/")[1].split("/")[0] for p in glob.glob(pat)})


def scan(out: str, seed: int, exclude: dict[str, list[int]], max_round: int) -> None:
    name = os.path.basename(out)
    count = {"done": 0, "repair": 0, "repairing": 0, "trim": 0, "stuck": 0, "fill": 0, "zerofill": 0}
    for task in tasks_of(out, seed):
        r = scan_task(out, task, seed, exclude, max_round)
        if r is None:
            continue
        count["done"] += r["done"]
        if r["status"] in count:
            count[r["status"]] += 1
        if r["status"] == "repairing":
            print(f"TASK {name} {task} repairing round={r['round']}")
        elif r["status"] in ("fill", "zerofill"):
            print(f"TASK {name} {task} {r['status']} n={r['n']} records={r['records']} targets={r['targets']} extra={r['extra']} "
                  f"exclude={r['exclude']} fill_rounds={r['fills']} stalled={fill_stalled(r['state'], r['records'])} round={r['round']}")
        elif r["status"] not in ("ok", "running") or r["round"]:
            print(f"TASK {name} {task} {r['status']} n={r['n']} targets={r['targets']} physx={r['physx']} "
                  f"extra={r['extra']} exclude={r['exclude']} round={r['round']}")
    marker = os.path.exists(os.path.join(out, "layout_clean.marker"))
    print(f"CELL {name} seed={seed} " + " ".join(f"{k}={v}" for k, v in count.items()) + f" marker={int(marker)}")


def status(out: str, seed: int, exclude: dict[str, list[int]], max_round: int, tasks: list[str]) -> None:
    """One line per named task, "<task> <status>", for scripts (eval_robodojo_repair.sh): none (no result file yet),
    running, repairing, ok, repair, fill, zerofill, trim or stuck."""
    for task in tasks or tasks_of(out, seed):
        r = scan_task(out, task, seed, exclude, max_round)
        print(task, r["status"] if r else "none")


def task_set_of(tasks: list[str]) -> str:
    """What a marker covers: "compact" or "full" when the tasks are exactly one of this repository's two task lists,
    else "subset(<task>+<task>...)", so that a marker over a few tasks is never read as a whole evaluation."""
    for mode in ("compact", "full"):
        try:
            with open(os.path.join(HERE, f"tasks_robodojo_{mode}.txt")) as f:
                names = {ln.strip() for ln in f if ln.strip() and not ln.startswith("#")}
        except OSError:
            continue
        if set(tasks) == names:
            return mode
    return "subset(" + "+".join(sorted(tasks)) + ")"


def _move_records(run_dir: str, keys: list[int], dest: str) -> int:
    moved = 0
    for k in keys:
        for f in glob.glob(os.path.join(glob.escape(run_dir), f"episode_{k:07d}_*")) + glob.glob(os.path.join(glob.escape(run_dir), f"episode_{k:07d}.*")):
            shutil.move(f, os.path.join(dest, os.path.basename(f)))
            moved += 1
    return moved


def _renumber(run_dir: str, keep: list[int], q: str) -> None:
    for i, k in enumerate(keep):  # ascending: index i is free (an earlier record moved down, or a quarantined one)
        if i == k:
            continue
        for f in glob.glob(os.path.join(glob.escape(run_dir), f"episode_{k:07d}_*")) + glob.glob(os.path.join(glob.escape(run_dir), f"episode_{k:07d}.*")):
            tgt = os.path.join(run_dir, os.path.basename(f).replace(f"episode_{k:07d}", f"episode_{i:07d}", 1))
            if os.path.exists(tgt):
                sys.exit(f"STOPPED: {tgt} exists (records untouched; see {q})")
            os.rename(f, tgt)


def _write(path: str, obj: dict) -> None:
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(path + ".tmp", path)


def _result_of(new_det: dict[int, dict]) -> tuple[dict, int, float]:
    m = len(new_det)
    succ = sum(1 for v in new_det.values() if v.get("success"))
    total = sum(float(v.get("score") or 0.0) for v in new_det.values())
    return ({"success_rate": succ / m, "eval_time": m, "score": total / m * 100,
             "details": {str(i): v for i, v in new_det.items()}}, succ, total)


def _set_aside_cell_files(out: str, tag: str) -> None:
    for f in ("layout_clean.marker", "results.txt"):
        if os.path.exists(os.path.join(out, f)):
            os.rename(os.path.join(out, f), os.path.join(out, f"{f}.{tag}"))


def prepare(out: str, task: str, seed: int, exclude: dict[str, list[int]], max_round: int, apply: bool) -> None:
    r = scan_task(out, task, seed, exclude, max_round)
    if r is None:
        sys.exit("REFUSED: no single result file")
    p = r["paths"]
    if not r["done"]:
        sys.exit("REFUSED: the task is not finished")
    if os.path.exists(p["manifest"]):
        sys.exit(f"REFUSED: a resume manifest exists ({p['manifest']})")
    if r["status"] == "zerofill":
        sys.exit(f"REFUSED: status zerofill ({r['records']}/{r['n']} episodes, {FILL_STALL} fill rounds in a row added none): "
                 f"close it with `zerofill {task} --apply`, there is nothing to run")
    if r["status"] not in ("repair", "fill"):
        sys.exit(f"REFUSED: status {r['status']} (targets {r['targets']}, round {r['round']})")
    det, n, targets = r["det"], r["n"], r["targets"]
    if len({int(v["layout_id"]) for v in det.values()}) != len(det):
        sys.exit("REFUSED: a layout appears twice")
    if r["status"] == "fill":
        return _prepare_fill(out, task, seed, r, apply)
    inlist = set(r["fixed"])
    extra_keys = sorted((k for k, v in det.items() if int(v["layout_id"]) not in inlist), key=lambda k: int(det[k]["layout_id"]))
    if len(extra_keys) < len(targets):  # cannot happen: a repair round starts from n records (fewer is "fill")
        sys.exit(f"REFUSED: {len(targets)} targets but {len(extra_keys)} replacement episodes")
    drop = sorted(extra_keys[len(extra_keys) - len(targets):])  # the replacements with the largest layout ids
    keep = sorted(k for k in det if k not in drop)
    new_det = {i: det[k] for i, k in enumerate(keep)}
    rnd = r["round"] + 1
    print(f"{os.path.basename(out)} {task}: round {rnd}, n={n}, targets {targets} (physics {r['physx']}), excluded {r['exclude']}, "
          f"quarantined replacements {[(det[k]['layout_id'], det[k].get('success'), det[k].get('score')) for k in drop]}")
    if not apply:
        print("  dry run: nothing changed")
        return
    ts = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    q = os.path.join(p["run_dir"], "_quarantine_layout", f"round{rnd}_{ts}")
    os.makedirs(q)
    shutil.copy2(p["res"], os.path.join(q, "_result.json"))
    shutil.copy2(p["done"], os.path.join(q, "vwam_task_done.txt"))
    _move_records(p["run_dir"], drop, q)
    _renumber(p["run_dir"], keep, q)
    with open(p["res"]) as f:
        d0 = json.load(f)
    result, succ, total = _result_of(new_det)
    m = len(new_det)
    manifest = {"run_id": f"seed{seed}", "save_dir": os.path.join(os.path.relpath(p["cfg_dir"], out), f"seed{seed}"),
                "task_name": task, "policy_name": POLICY, "config_name": CONFIG, "eval_seed": seed,
                "additional_info": os.path.basename(p["cfg_dir"]).split("_", 1)[1],
                "success_nums": succ, "fail_nums": m - succ, "unstable_nums": 0, "total_score": total,
                "completed_layout_ids": sorted(int(v["layout_id"]) for v in new_det.values()),
                "abandoned_layout_ids": sorted(r["exclude"]),
                "details": {str(i): v for i, v in new_det.items()}, "restart_count": 0}
    state = r["state"]
    state.update(n=n, round=rnd, protocol=PROTOCOL)
    state["history"].append({"at": ts, "round": rnd, "targets": targets, "physx": r["physx"], "excluded": r["exclude"],
                             "quarantined": [det[k] for k in drop], "score_before": d0.get("score"),
                             "success_rate_before": d0.get("success_rate"), "quarantine": q})
    _write(p["res"], result)
    _write(p["manifest"], manifest)
    _write(p["state"], state)
    os.rename(p["done"], os.path.join(out, task, f"vwam_task_done.pre_repair_{ts}.txt"))
    _set_aside_cell_files(out, f"pre_repair_{ts}")
    print(f"  applied: the task reads {m}/{n} episodes and resumes with layouts {targets}; quarantine {q}")


def _prepare_fill(out: str, task: str, seed: int, r: dict, apply: bool) -> None:
    """A fill round: the finished task holds fewer than n records because its layout pool ran out. Nothing is moved
    aside: RoboDojo runs every layout that is neither recorded nor excluded (seed_manager.init_eval: all layout files
    minus the manifest's completed and abandoned ids, in id order), so the manifest names every record the task holds
    and the resumed run goes through the scenes without a record, the missing fixed-list ones first (they have the
    smallest ids), then the other pool scenes, until the task holds n or the pool is used up again."""
    p, det, n = r["paths"], r["det"], r["n"]
    k, m = r["fills"] + 1, len(r["det"])
    if sorted(det) != list(range(m)):
        sys.exit("REFUSED: the record keys are not 0..m-1")
    print(f"{os.path.basename(out)} {task}: fill round {k} (repair round {r['round']}), n={n}, records {m}: "
          f"{m - len(r['extra'])} on the fixed list + {len(r['extra'])} replacements, missing listed {r['targets']}, "
          f"excluded {r['exclude']}; nothing is quarantined, the run resumes with every layout without a record")
    if not apply:
        print("  dry run: nothing changed")
        return
    ts = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    with open(p["res"]) as f:
        d0 = json.load(f)
    _, succ, total = _result_of(det)
    manifest = {"run_id": f"seed{seed}", "save_dir": os.path.join(os.path.relpath(p["cfg_dir"], out), f"seed{seed}"),
                "task_name": task, "policy_name": POLICY, "config_name": CONFIG, "eval_seed": seed,
                "additional_info": os.path.basename(p["cfg_dir"]).split("_", 1)[1],
                "success_nums": succ, "fail_nums": m - succ, "unstable_nums": 0, "total_score": total,
                "completed_layout_ids": sorted(int(v["layout_id"]) for v in det.values()),
                "abandoned_layout_ids": sorted(r["exclude"]),
                "details": {str(i): det[i] for i in sorted(det)}, "restart_count": 0}
    state = r["state"]
    state.update(n=n, protocol=PROTOCOL)
    state["history"].append({"at": ts, "round": r["round"], "kind": "fill", "fill_round": k, "targets": r["targets"],
                             "physx": [], "excluded": r["exclude"], "quarantined": [], "pool_exhausted": True,
                             "records_before": m, "score_before": d0.get("score"),
                             "success_rate_before": d0.get("success_rate")})
    _write(p["manifest"], manifest)
    _write(p["state"], state)
    os.rename(p["done"], os.path.join(out, task, f"vwam_task_done.pre_fill_{ts}.txt"))
    _set_aside_cell_files(out, f"pre_fill_{ts}")
    print(f"  applied: the task reads {m}/{n} episodes and resumes (fill round {k}) with every layout without a record, "
          f"the missing listed ones first: {r['targets']}")


def zerofill(out: str, task: str, seed: int, exclude: dict[str, list[int]], max_round: int, apply: bool) -> None:
    """Close a "zerofill" task at n: FILL_STALL fill rounds in a row added no record, so every scene without an episode
    was tried that many times and none gave a valid one. The n - recorded missing slots become forced records (score 0,
    success false, "forced_zero": true, the reason), on the listed layouts without an episode in id order (then, if those
    ran out, the next unrecorded ids), and _result.json is rewritten over n records: the task's score is
    sum(real scores) / n. No real record changes; the result file from before is copied to seed<S>/_forced_zero/."""
    r = scan_task(out, task, seed, exclude, max_round)
    if r is None or r["status"] != "zerofill":
        sys.exit(f"REFUSED: not a zerofill (status {r and r['status']})")
    p, det, n = r["paths"], r["det"], r["n"]
    if os.path.exists(p["manifest"]):
        sys.exit(f"REFUSED: a resume manifest exists ({p['manifest']})")
    m = len(det)
    if sorted(det) != list(range(m)):
        sys.exit("REFUSED: the record keys are not 0..m-1")
    have, ex = {int(v["layout_id"]) for v in det.values()}, set(r["exclude"])
    if len(have) != m:
        sys.exit("REFUSED: a layout appears twice")
    pick, i = [lid for lid in r["fixed"] if lid not in have][: n - m], max(r["fixed"]) + 1
    while len(pick) < n - m:  # (cannot happen: a task short of n misses at least n - m listed layouts)
        if i not in have and i not in ex:
            pick.append(i)
        i += 1
    empty = fill_stalled(r["state"], m)
    reason = f"no valid episode in {empty} fill rounds in a row (every scene without an episode was run again each time)"
    print(f"WARN {os.path.basename(out)} {task}: {m}/{n} episodes after {r['fills']} fill rounds, the last {empty} in a row added "
          f"none: closed at {n} with {n - m} forced zero-score episodes on layouts {pick}")
    if not apply:
        print("  dry run: nothing changed")
        return
    ts = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    keep = os.path.join(p["run_dir"], "_forced_zero", ts)
    os.makedirs(keep)
    shutil.copy2(p["res"], os.path.join(keep, "_result.json"))
    shutil.copy2(p["done"], os.path.join(keep, "vwam_task_done.txt"))
    with open(p["res"]) as f:
        d0 = json.load(f)
    new_det = {k: det[k] for k in sorted(det)}
    for j, lid in enumerate(pick):
        new_det[m + j] = {"layout_id": lid, "success": False, "score": 0.0, "forced_zero": True, "reason": reason}
    state = r["state"]
    state.update(n=n, protocol=PROTOCOL)
    state["history"].append({"at": ts, "round": r["round"], "kind": "forced_zero", "targets": [], "layouts": pick,
                             "count": n - m, "records_before": m, "empty_fill_rounds": empty, "reason": reason,
                             "score_before": d0.get("score"), "success_rate_before": d0.get("success_rate"), "kept": keep})
    result = _result_of(new_det)[0]
    _write(p["res"], result)
    _write(p["state"], state)
    with open(p["done"], "a") as f:
        f.write(f"forced zero {ts}: {n - m} of {n} episodes are forced zero-score records (layouts {pick}); {reason}\n")
    _set_aside_cell_files(out, f"pre_zerofill_{ts}")
    print(f"  applied: the task reads {n}/{n} episodes, {n - m} of them forced zeros; score {d0.get('score')} over {m} -> "
          f"{result['score']} over {n}; the result file from before is in {keep}")


def trim(out: str, task: str, seed: int, exclude: dict[str, list[int]], max_round: int, apply: bool) -> None:
    r = scan_task(out, task, seed, exclude, max_round)
    if r is None or r["status"] != "trim":
        sys.exit(f"REFUSED: not a trim (status {r and r['status']})")
    p, det = r["paths"], r["det"]
    if os.path.exists(p["manifest"]):
        sys.exit("REFUSED: a resume manifest exists")
    inlist = set(r["fixed"])
    drop = sorted(k for k, v in det.items() if int(v["layout_id"]) not in inlist)
    keep = sorted(k for k in det if k not in drop)
    new_det = {i: det[k] for i, k in enumerate(keep)}
    print(f"{os.path.basename(out)} {task}: {len(det)} records -> {len(new_det)}; records outside the list "
          f"{[(det[k]['layout_id'], det[k].get('success'), det[k].get('score')) for k in drop]}")
    if not apply:
        print("  dry run: nothing changed")
        return
    ts = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    q = os.path.join(p["run_dir"], "_quarantine_layout", f"outside_list_{ts}")
    os.makedirs(q)
    shutil.copy2(p["res"], os.path.join(q, "_result.json"))
    shutil.copy2(p["done"], os.path.join(q, "vwam_task_done.txt"))
    _move_records(p["run_dir"], drop, q)
    _renumber(p["run_dir"], keep, q)
    with open(p["res"]) as f:
        d0 = json.load(f)
    state = r["state"]
    state.update(n=r["n"], protocol=PROTOCOL)
    state["history"].append({"at": ts, "round": state["round"], "kind": "outside_list", "targets": [],
                             "quarantined": [det[k] for k in drop], "score_before": d0.get("score"),
                             "success_rate_before": d0.get("success_rate"), "quarantine": q})
    _write(p["res"], _result_of(new_det)[0])
    _write(p["state"], state)
    _set_aside_cell_files(out, f"pre_trim_{ts}")
    print(f"  applied: {len(drop)} records outside the list quarantined; the task reads {len(new_det)}/{r['n']}; quarantine {q}")


def mark(out: str, seed: int, exclude: dict[str, list[int]], max_round: int, tasks: list[str]) -> bool:
    name = os.path.basename(out)
    tasks = tasks or tasks_of(out, seed)
    rows = [(t, scan_task(out, t, seed, exclude, max_round)) for t in tasks]
    absent = [t for t, r in rows if r is None or not r["done"]]
    if absent or not rows:
        print(f"NOT CLEAN {name}: not finished: {absent or 'no task'}")
        return False
    left = [t for t, r in rows if r["status"] in ("repair", "trim", "fill")]
    zero = [f"{t}({r['records']}/{r['n']})" for t, r in rows if r["status"] == "zerofill"]
    if left or zero:
        print(f"NOT CLEAN {name}: " + "; ".join(x for x in (f"repair or trim pending for {left}" if left else "",
                                                           f"zero fill pending for {zero}" if zero else "") if x))
        return False
    rs = [r for _, r in rows]
    stuck = [f"{r['task']}({'+'.join(str(i) for i in r['targets'])})" for r in rs if r["status"] == "stuck"]
    tried = [t for r in rs for h in r["state"]["history"] for t in h["targets"]]
    # (a layout that was a target of an earlier round and is excluded now was not repaired: it left the list)
    # (nor was a layout that holds a forced zero-score record: no episode came back for it)
    fixed = sum(len({t for h in r["state"]["history"] for t in h["targets"]} - set(r["targets"]) - set(r["exclude"])
                    - {int(v["layout_id"]) for v in r["det"].values() if v.get("forced_zero")}) for r in rs)
    # recorded: the episodes the evaluation really holds (episodes is the nominal count). partial_tasks: every task left
    # stuck or that went through a pool-exhausted round, with its records on the fixed list / outside it
    partial = []
    for r in rs:
        pool = any(h.get("pool_exhausted") for h in r["state"]["history"])
        if r["status"] == "stuck" or pool or r["forced"]:
            listed = sum(1 for v in r["det"].values() if int(v["layout_id"]) in set(r["fixed"]))
            nf = sum(1 for h in r["state"]["history"] if h.get("kind") == "fill")
            partial.append(f"{r['task']}(listed:{listed},replacement:{r['records'] - listed}{',pool' if pool else ''}"
                           f"{f',fill:{nf}' if nf else ''}{',forced:' + str(r['forced']) if r['forced'] else ''})")
    forced = ",".join(f"{r['task']}:{r['forced']}" for r in rs if r["forced"])
    excl = ";".join(f"{t}:{'+'.join(str(i) for i in ids)}" for t, ids in sorted(exclude.items()) if ids and t in tasks)
    line = (f"layout-repair protocol={PROTOCOL} seed={seed} verified {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} "
            f"tasks={len(rs)} task_set={task_set_of(tasks)} episodes={sum(r['n'] for r in rs)} recorded={sum(r['records'] for r in rs)} "
            f"repaired_layouts={fixed} repair_tries={len(tried)} "
            f"layout_mismatch={sum(len(r['targets']) for r in rs if r['status'] == 'stuck')} "
            f"partial_tasks={','.join(partial) or 'none'} excluded={excl or 'none'} "
            f"not_repaired={','.join(stuck) or 'none'} forced_zero={forced or 'none'}")
    path = os.path.join(out, "layout_clean.marker")
    lines = []
    if os.path.exists(path):
        with open(path) as f:
            lines = [ln.rstrip("\n") for ln in f if f" seed={seed} " not in ln and ln.strip()]
    with open(path + ".tmp", "w") as f:
        f.write("\n".join(lines + [line]) + "\n")
    os.replace(path + ".tmp", path)
    print(f"CLEAN {name}: {line}")
    return True


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("command", choices=("scan", "status", "prepare", "trim", "zerofill", "mark"))
    ap.add_argument("out", help="the eval output dir (the one given to eval_robodojo.sh / eval_robodojo_task.sh)")
    ap.add_argument("tasks", nargs="*", help="prepare / trim / zerofill: the task; status: the tasks to report; mark: the tasks the evaluation consists of (default: all found)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exclude-file", default=None)
    ap.add_argument("--max-round", type=int, default=5)
    ap.add_argument("--fill-stall", type=int, default=3, help="fill rounds in a row without a new record before a task is closed at n with forced zero-score records")
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_intermixed_args(argv)  # options anywhere: "mark <out> --seed 1 <task> ..." too
    out = a.out.rstrip("/")
    exclude = load_exclude(a.exclude_file)
    global PROTOCOL, FILL_STALL
    PROTOCOL, FILL_STALL = protocol_of(a.exclude_file), a.fill_stall
    # An evaluation that is marked keeps the list it was marked under: with another list its finished tasks would show
    # new missing layouts and be repaired again (nothing is retroactive). Its own list is passed with --exclude-file.
    was = marked_protocol(out, a.seed)
    if was and was != PROTOCOL:
        print(f"REFUSED: {os.path.basename(out)} is marked protocol={was} at seed {a.seed} and this exclude list is {PROTOCOL}; "
              f"an evaluation keeps the list it was marked under (--exclude-file, e.g. vwam/eval/robodojo_layout_exclude_{was}.json)")
        return 2
    if a.command == "scan":
        scan(out, a.seed, exclude, a.max_round)
    elif a.command == "status":
        status(out, a.seed, exclude, a.max_round, a.tasks)
    elif a.command in ("prepare", "trim", "zerofill"):
        if len(a.tasks) != 1:
            ap.error(f"{a.command} takes one task")
        {"prepare": prepare, "trim": trim, "zerofill": zerofill}[a.command](out, a.tasks[0], a.seed, exclude, a.max_round, a.apply)
    else:
        return 0 if mark(out, a.seed, exclude, a.max_round, a.tasks) else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
