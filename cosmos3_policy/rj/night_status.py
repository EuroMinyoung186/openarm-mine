"""Overnight status of the six RLDX-2 OpenArm runs (2026-11-23, user "낼 아침에 볼 수 있게 사이트 만들어 둬").
Run on a Slurm worker (system python3, no extra packages); prints one JSON to stdout:
  runs:    per run (Slurm + MLXP) job / pod state and the rank-0 iteration log (iter, loss, s/iter, wall time)
  render:  sim robot render progress per set (videos / episodes)
  jobs:    my Slurm jobs (id, name, partition, state, time, node / reason)
"""
import glob
import json
import os
import re
import subprocess
import time

V = "/rlwrld-unified-checkpoints/minyoung/vwam"
KUBECTL = os.path.expanduser("~/.local/bin/kubectl")
NS, DATA_POD = "p-rlwrld", "minyoung-flux3a-data"
CUTOFF = "20261122T182000Z"   # 03:20 KST: logs before it are the dead / stale-prompt starts
CUTOFF_RUN = {"oa_sim_rgbcur_b64_60k": "20261122T180000Z", "oa_sim_v3_rgbcur_b64_60k": "20261122T180000Z"}  # Slurm 359617/359619 started 03:08
RUNS = [  # label, data, where, run name, Slurm job id ("" = MLXP)
    ("rgb only", "sim", "Slurm", "oa_sim_norender_b64_60k", "360342"),
    ("rgb only", "sim+v3", "Slurm", "oa_sim_v3_norender_b64_60k", "360288"),
    ("rgb current + render", "sim", "Slurm A100", "oa_sim_rgbcur_b64_60k", "359617"),
    ("rgb current + render", "sim+v3", "Slurm A100", "oa_sim_v3_rgbcur_b64_60k", "359619"),
    ("rgb only", "sim", "MLXP", "oa_sim_norender_b64_60k", ""),
    ("rgb only", "sim+v3", "MLXP", "oa_sim_v3_norender_b64_60k", ""),
    ("rgb + render", "sim", "MLXP", "oa_sim_ours_b64_60k", ""),
    ("rgb + render", "sim+v3", "MLXP", "oa_sim_v3_ours_b64_60k", ""),
    ("rgb current + render", "sim", "MLXP", "oa_sim_rgbcur_b64_60k", ""),
    ("rgb current + render", "sim+v3", "MLXP", "oa_sim_v3_rgbcur_b64_60k", ""),
]
IT = re.compile(r"^\[(\d\d-\d\d \d\d:\d\d:\d\d)\|.*\[RANK 0\] Iteration (\d+):.*Loss: ([\d.naninf]+) \| Time: ([\d.]+)s")
IT2 = re.compile(r"^\[(\d\d-\d\d \d\d:\d\d:\d\d)\|.*iter_speed\.py.*\[RANK 0\] (\d+) : iter_speed ([\d.]+) seconds per iteration \| Loss: ([\d.naninf]+)")
ERR = re.compile(r"Traceback|Error|error:|OutOfMemory|NCCL WARN|Killed")


def sh(cmd, timeout=120):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout).stdout
    except Exception as e:  # noqa: BLE001
        return f"__ERR__ {e}"


def parse(lines):
    pts, errs = [], []
    for ln in lines:
        m = IT.match(ln)
        if m:
            try:
                pts.append((int(m.group(2)), float(m.group(3)), float(m.group(4)), m.group(1)))
            except ValueError:
                pass
            continue
        m = IT2.match(ln)
        if m:
            try:
                pts.append((int(m.group(2)), float(m.group(4)), float(m.group(3)), m.group(1)))
            except ValueError:
                pass
        elif ERR.search(ln) and "error_file" not in ln and "errors.html" not in ln:
            errs.append(ln.strip()[:300])
    return pts, errs[-6:]


def thin(pts, n=400):
    if len(pts) <= n:
        return pts
    step = len(pts) / n
    return [pts[int(i * step)] for i in range(n)] + [pts[-1]]


def latest_log(root, run):
    fs = [f for f in glob.glob(f"{root}/logs/{run}_2*.log") if os.path.basename(f)[len(run) + 1:][:16] >= CUTOFF_RUN.get(run, CUTOFF)]
    return max(fs, key=os.path.getmtime) if fs else None


out = {"time": time.strftime("%Y-%m-%d %H:%M:%S KST"), "runs": [], "render": [], "jobs": []}
# Slurm job states
ids = ",".join(r[4] for r in RUNS if r[4])
sq = {l.split("|")[0]: l.split("|") for l in sh(f"squeue -h -j {ids} -o '%i|%T|%M|%N|%R' 2>/dev/null").splitlines() if "|" in l}
sa = {l.split("|")[0]: l.split("|") for l in sh(f"sacct -X -n -P -j {ids} -o JobID,State,Elapsed,NodeList 2>/dev/null").splitlines()}
# MLXP: pods + rank-0 iteration lines of each run's newest log (one exec)
pods = sh(f"{KUBECTL} get pods -n {NS} --no-headers 2>/dev/null | grep minyoung-rldx2")
mlxp_logs = sh(f"""{KUBECTL} exec -n {NS} {DATA_POD} -- sh -c 'cd {'/data' + V}/rj_runs_mlxp/logs 2>/dev/null || exit 0
for r in {" ".join(sorted({r[3] for r in RUNS if r[2] == "MLXP"}))}; do f=$(ls -t ${{r}}_2*.log 2>/dev/null | head -1); [ -n "$f" ] || continue
echo "##RUN $r $f"; grep -E "RANK 0\\] Iteration|iter_speed|Traceback|Error|OutOfMemory" $f | tail -70000; done'""", timeout=240)
mx, cur = {}, None
for ln in mlxp_logs.splitlines():
    if ln.startswith("##RUN "):
        cur = ln.split()[1]
        mx[cur] = []
    elif cur:
        mx[cur].append(ln)
for label, data, where, run, jid in RUNS:
    r = dict(label=label, data=data, where=where, run=run, job=jid)
    if where.startswith("Slurm"):
        q = sq.get(jid)
        a = sa.get(jid)
        r["state"] = q[1] if q else (a[1] if a else "?")
        r["elapsed"] = q[2] if q else (a[2] if a else "")
        r["node"] = (q[3] or q[4]) if q else (a[3] if a else "")
        f = latest_log(f"{V}/rj_runs", run)
        lines = open(f, errors="ignore").read().splitlines() if f else []
        r["log"] = os.path.basename(f) if f else ""
    else:
        name = "minyoung-rldx2-" + run.replace("_b64_60k", "").replace("_", "-").replace("-norender", "-norender")
        pl = [l.split() for l in pods.splitlines() if l.startswith(name + "-")]
        r["pod"] = name
        r["state"] = pl[-1][2] if pl else "no pod yet"
        r["elapsed"] = pl[-1][4] if pl else ""
        lines = mx.get(run, [])
    pts, errs = parse(lines)
    r["points"] = thin(pts)
    r["n_points"] = len(pts)
    r["errors"] = errs
    if pts:
        last = pts[-1]
        tail = [p[2] for p in pts[-20:] if p[0] > 10]
        sec = sorted(tail)[len(tail) // 2] if tail else last[2]
        r.update(iter=last[0], loss=last[1], s_per_iter=sec, last_time=last[3],
                 eta_h=round((60000 - last[0]) * sec / 3600, 1),
                 loss_avg=round(sum(p[1] for p in pts[-20:]) / len(pts[-20:]), 3))
    out["runs"].append(r)
# render progress
sets = open(f"{V}/openarm_index/oa_sim_sets.txt").read().split()
for d in sets:
    try:
        n = json.load(open(f"{d}/lerobot/meta/info.json"))["total_episodes"]
    except Exception:  # noqa: BLE001
        n = -1
    k = sum(len(os.listdir(p)) for p in glob.glob(f"{d}/render_an/videos/chunk-*/observation.images.render_an"))
    out["render"].append(dict(set=d.split("openarm_sim_data/")[-1], done=k, total=n))
for l in sh("squeue -u minyoung -h -o '%i|%j|%P|%T|%M|%R' 2>/dev/null").splitlines():
    p = l.split("|")
    if len(p) == 6 and "JobHeldUser" not in p[5]:
        out["jobs"].append(dict(id=p[0], name=p[1][:70], part=p[2], state=p[3], time=p[4], where=p[5]))
out["held"] = sum(1 for l in sh("squeue -u minyoung -h -t PD -o '%i|%R' 2>/dev/null").splitlines() if "JobHeldUser" in l)
print(json.dumps(out))
