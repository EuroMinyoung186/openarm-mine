"""rj13 12-15 (user "학습 다 돌아간거 huggingface 올려줘"): upload the finished sim + real-rollout retrain runs (60k
checkpoint model weights + config) to Eurong2/rldx2-openarm-retrain1213 (public, like the other OpenArm repos).
Staging = hard links in hf_stage_r1213; upload_large_folder skips what is already on the Hub, so a rerun resumes.
Runs without iter_000060000/model/.metadata are skipped (e.g. one still training).
    nice -n 19 .venv/bin/python -u rj/hf_r1213_upload.py [run ...]
"""
import os
import shutil
import sys
import time

import huggingface_hub as h

V = "/rlwrld-unified-checkpoints/minyoung/vwam"
ROOT = f"{V}/rj_runs/cosmos3_action_expert/action_expert"
REPO = "Eurong2/rldx2-openarm-retrain1213"
ST = f"{V}/hf_stage_r1213"
IT = 60000
GH = "https://github.com/EuroMinyoung186/openarm-mine"
SIM = "7,412 simulated pick-and-place episodes (oa_v5sq20, head fixed at pitch 1.126 rad)"
ROLL = "131 real OpenArm rollouts of the sim-only policies (12-13, all failures), 10 % of the sampled windows"
# run: (policy input, how the rollouts are used, index)
RUNS = {
    "oa_v5sq20r1213a_norender_rel_b32_60k": ("rgb only", "rollouts with their own executed actions", "oa_v5sq20r1213a"),
    "oa_v5sq20r1213a_oursie_rel_b32_60k": ("rgb + robot render", "rollouts with their own executed actions", "oa_v5sq20r1213a"),
    "oa_v5sq20r1213q_norender_rel_b32_60k": ("rgb only", "rollouts with Qwen3-VL-8B re-written instructions + their actions", "oa_v5sq20r1213q"),
    "oa_v5sq20r1213q_oursie_rel_b32_60k": ("rgb + robot render", "rollouts with Qwen3-VL-8B re-written instructions + their actions", "oa_v5sq20r1213q"),
    "oa_v5sq20r1213v_oursie_rel_b32_60k": ("rgb + robot render", "rollouts as video only (forward dynamics, no action loss)", "oa_v5sq20r1213v"),
}
SEL = sys.argv[1:] or list(RUNS)


def ready(run):
    return os.path.isfile(f"{ROOT}/{run}/checkpoints/iter_{IT:09d}/model/.metadata")


def readme(done):
    rows = "\n".join(f"| `slurm/{r}` | {a} | {u} | `openarm_index/{i}.json` |" for r, (a, u, i) in RUNS.items() if r in done)
    return f"""---
tags: [robotics, openarm, rldx-2]
---
# RLDX-2 OpenArm policies retrained with real rollouts (sim + 12-13 rollouts)

RLDX-2 (release 2026-11, Cosmos3-Nano backbone) trained from the base checkpoint as an OpenArm bimanual policy (28-D
joint commands, 32 steps at 20 Hz), 60k steps at batch 32, on {SIM} plus {ROLL}. Same recipe as the sim-only runs in
`Eurong2/rldx2-openarm-simonly`. Only the 60k model weights of each run are stored (no optimizer state).

## Runs

| path | policy input | rollouts used as | episode index |
|---|---|---|---|
{rows}

## Layout

```
slurm/<run>/config.yaml                            training config
slurm/<run>/checkpoints/iter_000060000/model/      DCP weights (.metadata + __*_0.distcp)
openarm_index/                                     episode indexes (+ hand arrays, Qwen captions)
```

## Code and serving

Code: {GH}.

```
.venv/bin/python rj/policy_server_openarm.py <run dir> 60000 <port> [num_steps=4] [guidance=3.0]
```

`<run dir>` is a downloaded run folder; its config.yaml holds cluster paths (base checkpoint, VAE, `OA_INDEX`).

_Last updated {time.strftime('%Y-%m-%d %H:%M KST')}._
"""


api = h.HfApi()
print(f"[hf-r1213] start {time.strftime('%F %T')} account {api.whoami()['name']} runs {SEL}", flush=True)
api.create_repo(REPO, repo_type="model", private=False, exist_ok=True)
os.makedirs(f"{ST}/openarm_index", exist_ok=True)
for i in sorted({RUNS[r][2] for r in SEL}):
    for f in (f"{i}.json", f"{i}_hand.npz"):
        shutil.copy2(f"{V}/openarm_index/{f}", f"{ST}/openarm_index/{f}")
cap = f"{V}/rj_eval/qwen_relabel_1213/captions_q.json"
if os.path.isfile(cap):
    shutil.copy2(cap, f"{ST}/openarm_index/captions_q_1213.json")
t0, done = time.time(), []
for run in SEL:
    if not ready(run):
        print(f"[hf-r1213] skip {run}: no 60k model yet", flush=True)
        continue
    src = f"{ROOT}/{run}/checkpoints/iter_{IT:09d}/model"
    dst = f"{ST}/slurm/{run}/checkpoints/iter_{IT:09d}/model"
    os.makedirs(dst, exist_ok=True)
    for f in os.listdir(src):
        if not os.path.exists(f"{dst}/{f}"):
            os.link(f"{src}/{f}", f"{dst}/{f}")
    shutil.copy2(f"{ROOT}/{run}/config.yaml", f"{ST}/slurm/{run}/config.yaml")
    if not os.path.exists(f"{ST}/.done_{run}"):
        print(f"[hf-r1213] uploading {run} {time.strftime('%F %T')}", flush=True)
        api.upload_large_folder(repo_id=REPO, repo_type="model", folder_path=ST, num_workers=8, print_report_every=600,
                                allow_patterns=[f"slurm/{run}/config.yaml", f"slurm/{run}/checkpoints/iter_{IT:09d}/model/*",
                                                "openarm_index/*"])
        open(f"{ST}/.done_{run}", "w").write(time.strftime("%F %T"))
        print(f"[hf-r1213] HF_UPLOADED {run} {time.time() - t0:.0f}s {time.strftime('%F %T')}", flush=True)
    done.append(run)
done = [r for r in RUNS if os.path.exists(f"{ST}/.done_{r}")]
open(f"{ST}/README.md", "w").write(readme(done))
api.upload_file(path_or_fileobj=f"{ST}/README.md", path_in_repo="README.md", repo_id=REPO, commit_message="README")
print(f"[hf-r1213] ALL_DONE {done} {time.time() - t0:.0f}s {time.strftime('%F %T')}", flush=True)
