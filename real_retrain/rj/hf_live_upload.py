"""rj 12-04 (user "실시간으로 huggingface에 올려" + "최신걸로 실시간"): watch the running RLDX-2 OpenArm runs and upload each
run's newest saved checkpoint (a multiple of 10k, model/.metadata present, <= latest_checkpoint.txt) to Hugging Face as
soon as it appears. Layout as before: slurm/<run>/config.yaml + checkpoints/iter_<N>/model (DCP, no optim). Staging =
hard links, one dir per repo (upload_large_folder skips what is on the Hub). After each upload the README's run table
is rebuilt from the Hub listing, so earlier uploads stay listed. Older iters already on the Hub are kept.
    python hf_live_upload.py            (loops; poll every 10 min)
"""
import glob
import os
import re
import shutil
import time

import huggingface_hub as h

V = "/rlwrld-unified-checkpoints/minyoung/vwam"
ROOT = f"{V}/rj_runs/cosmos3_action_expert/action_expert"
GH = "https://github.com/EuroMinyoung186/openarm-mine"
REPOS = {
    "Eurong2/rldx2-openarm-augonly1203": {
        "stage": f"{V}/hf_stage_augonly1203", "globs": ["oa_augonly1203_v3_norender_*_60k", "oa_augonly1203_v3_oursie_rel_b32_60k", "oa_augonly1203_v3_oursie_tgt*fix_*_60k"],  # rj 12-05: not the pre-fix tgt runs (head never trained)
        "index": "oa_augonly1203",
        "title": "RLDX-2 OpenArm policies (centre-bin position augmentation + real v3)",
        "data": "simulated pick-and-place episodes made by position augmentation only (v4 augmentation: source demos "
                "replayed with the object start moved over the whole desk, bin at the centre spot), at most 15 per "
                "1 cm x 1 cm start cell, plus the 348 real teleoperation episodes (openarm_teleop_v3); 2,467 episodes."},
    "Eurong2/rldx2-openarm-type3k1201b": {
        "stage": f"{V}/hf_stage_type3k_live", "globs": [],  # rj 12-05 user "type 3k는 지워": nothing more from type3k,
        "index": "oa_type3k1201b",
        "title": "RLDX-2 OpenArm policies (type3k1201b data)",
        "data": "26,094 simulated OpenArm episodes (type3k1201b: 3 task types x ~3,000 per object); runs with `_v3` also "
                "use the 348 real teleoperation episodes (openarm_teleop_v3)."},
}


def describe(run):
    s = []
    s.append("rgb + robot render" if "_oursie_" in run else "current rgb + robot render" if "_rgbcurie_" in run
             else "rgb only" if "_norender_" in run else "")
    if "type3k1201bg" in run:
        s.append("grey render background")
    m = re.search(r"_tgt(corners|centre|mask)(?:fix)?_", run)
    if m:
        s.append(f"target-aux head `{m.group(1)}` (serve from `target_aux/` with OA_TARGET_AUX=1 OA_TARGET_MODE={m.group(1)})")
    if "_async_" in run:
        s.append("render timestep async")
    if "_v3_" in run or run.startswith("oa_augonly1203_v3"):
        s.append("sim + real v3")
    return ", ".join(x for x in s if x)


def newest(rd):
    try:
        latest = int(open(f"{rd}/checkpoints/latest_checkpoint.txt").read().strip().split("_")[-1])
    except Exception:
        return None
    its = []
    for cd in glob.glob(f"{rd}/checkpoints/iter_*"):
        it = int(cd.rsplit("_", 1)[-1])
        if it % 10000 == 0 and it <= latest and os.path.isfile(f"{cd}/model/.metadata"):
            its.append(it)
    return max(its) if its else None


def readme(repo, cfg, api):
    files = [f for f in api.list_repo_files(repo) if f.endswith("/model/.metadata")]
    runs = {}
    for f in files:
        p = f.split("/")
        runs.setdefault(f"{p[0]}/{p[1]}", []).append(int(p[3].split("_")[-1]))
    rows = "\n".join(f"| `{r}` | {describe(r.split('/')[-1])} | {', '.join(f'{i // 1000}k' for i in sorted(v))} |"
                     for r, v in sorted(runs.items()))
    return f"""---
tags: [robotics, openarm, rldx-2]
---
# {cfg['title']}

RLDX-2 (release 2026-11, Cosmos3-Nano backbone) fine-tuned as an OpenArm bimanual policy (28-D joint commands,
32 steps at 20 Hz), 60k steps at batch 32. Checkpoints of the runs still training are added here as they are saved
(every 10k, the newest one).

Training data: {cfg['data']}

## Runs

| path | policy input | checkpoints |
|---|---|---|
{rows}

## Image augmentation used in training

rgb only, train split only, one draw per clip: a 0.9-area crop at a random position resized back and brightness /
contrast / saturation each scaled by U(0.8, 1.2) (`OA_RGB_AUG=crop_weak`, the code default, not in config.yaml). The
policy server takes the centre 0.9 crop itself: send the full camera image.

## Layout

```
<slurm|mlxp>/<run>/config.yaml                            training config
<slurm|mlxp>/<run>/checkpoints/iter_<N>/model/            DCP weights (.metadata + __*_0.distcp)
openarm_index/{cfg['index']}*                             episode index the runs were trained on
```

## Code and serving

Code: {GH} (`base/` for the plain runs, `target_aux/` for the target-aux runs).

```
.venv/bin/python rj/policy_server_openarm.py <run dir> <iter> <port> [num_steps=4] [guidance=3.0]
#   POST /act {{"items": [{{"rgb": <b64 png>, "state": [28], "caption": str, "render": <b64 png, render runs only>}}]}}
#   -> {{"actions": [[[28] x 32], ...]}}
# target-aux runs: OA_TARGET_AUX=1 OA_TARGET_MODE=<corners|centre|mask> before the command, from target_aux/
```

`<run dir>` is a downloaded run folder; its config.yaml holds cluster paths (base checkpoint, VAE, `OA_INDEX`).

_Last updated {time.strftime('%Y-%m-%d %H:%M KST')}._
"""


def round_(api):
    for repo, cfg in REPOS.items():
        st = cfg["stage"]
        new = []
        for g in cfg["globs"]:
            for rd in sorted(glob.glob(f"{ROOT}/{g}")):
                run = os.path.basename(rd)
                it = newest(rd)
                if it is None or os.path.exists(f"{st}/.done_{run}_{it}"):
                    continue
                dst = f"{st}/slurm/{run}/checkpoints/iter_{it:09d}/model"
                os.makedirs(dst, exist_ok=True)
                for f in os.listdir(f"{rd}/checkpoints/iter_{it:09d}/model"):
                    if not os.path.exists(f"{dst}/{f}"):
                        os.link(f"{rd}/checkpoints/iter_{it:09d}/model/{f}", f"{dst}/{f}")
                shutil.copy2(f"{rd}/config.yaml", f"{st}/slurm/{run}/config.yaml")
                new.append((run, it))
        if not new:
            continue
        os.makedirs(f"{st}/openarm_index", exist_ok=True)
        for f in glob.glob(f"{V}/openarm_index/{cfg['index']}*"):
            shutil.copy2(f, f"{st}/openarm_index/{os.path.basename(f)}")
        # upload only this round's runs (+ index): the staging dir may also hold runs uploaded earlier
        t0 = time.time()
        print(f"[hf-live] {repo} uploading {new}", flush=True)
        for run, it in new:
            api.upload_large_folder(repo_id=repo, repo_type="model", folder_path=st, num_workers=8, print_report_every=600,
                                    allow_patterns=[f"slurm/{run}/config.yaml", f"slurm/{run}/checkpoints/iter_{it:09d}/model/*",
                                                    f"openarm_index/{cfg['index']}*"])
            open(f"{st}/.done_{run}_{it}", "w").write(time.strftime("%F %T"))
            print(f"[hf-live] HF_LIVE_UPLOADED {repo} {run} {it} {time.time() - t0:.0f}s {time.strftime('%F %T')}", flush=True)
        open(f"{st}/README.md", "w").write(readme(repo, cfg, api))
        api.upload_file(path_or_fileobj=f"{st}/README.md", path_in_repo="README.md", repo_id=repo,
                        commit_message="README: run table from the Hub listing")


api = h.HfApi()
print(f"[hf-live] start {time.strftime('%F %T')} account {api.whoami()['name']}", flush=True)
for repo, cfg in REPOS.items():   # what is already on the Hub counts as done (no re-upload)
    os.makedirs(cfg["stage"], exist_ok=True)
    for f in api.list_repo_files(repo):
        p = f.split("/")
        if f.endswith("/model/.metadata") and p[0] == "slurm":
            open(f"{cfg['stage']}/.done_{p[1]}_{int(p[3].split('_')[-1])}", "a").close()
while True:
    try:
        round_(api)
    except Exception as e:  # noqa: BLE001
        print(f"[hf-live] round failed: {type(e).__name__}: {e} {time.strftime('%F %T')}", flush=True)
    time.sleep(600)
