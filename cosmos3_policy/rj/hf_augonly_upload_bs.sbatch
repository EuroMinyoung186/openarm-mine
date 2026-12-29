#!/bin/bash
#SBATCH --requeue
#SBATCH --exclude=worker-node100,worker-node1000
# rj 12-04 (user "지금 60k 학습 돈거 일단 hugging face에 올려주라"): the finished aug-only run(s) -> HF Eurong2/rldx2-openarm-augonly1203
# (public, as Eurong2/rldx2-openarm-type3k1201b). Same layout as rj/hf_type3k_upload_bs.sbatch: <slurm>/<run>/config.yaml +
# checkpoints/iter_<N>/model (DCP, no optim) + openarm_index/oa_augonly1203* + README. Staging = hard links
# (vwam/hf_stage_augonly1203), upload_large_folder resumes. One pass: runs matching RUNS (default the rgb-only one), iter ITERS;
# waits (10 min polls, up to WAIT_H hours) until every requested iter is saved (12-04 user "50k도 나오면 올려줘 rgb+render").
# Only one upload job per staging dir at a time (chain later ones with afterany).
#   ./rj/hf_augonly_upload_bs.sbatch [runs glob=oa_augonly1203_v3_norender_rel_b32_60k] [iters=60000]
set -uo pipefail
mkdir -p -- "${CODE_OUTPUT_DIR:-/tmp}"
unset HF_HOME
export HF_TOKEN_PATH=/sjw_alinlab/home/minyoung/.cache/huggingface/token HF_HUB_DISABLE_PROGRESS_BARS=1
PY=/sjw_alinlab/home/minyoung/miniforge3/bin/python
V=/rlwrld-unified-checkpoints/minyoung/vwam
export HF_REPO=${HF_REPO:-Eurong2/rldx2-openarm-augonly1203} HF_STAGE=$V/hf_stage_augonly1203
export RUNS_GLOB=${1:-oa_augonly1203_v3_norender_rel_b32_60k} ITERS=${2:-60000}
R=$V/rj_runs/cosmos3_action_expert/action_expert
for i in $(seq 1 $((${WAIT_H:-12} * 6))); do
  miss=0
  for rd in $R/$RUNS_GLOB; do for it in ${ITERS//,/ }; do
    d=$rd/checkpoints/iter_$(printf %09d $it)
    L=$(cat $rd/checkpoints/latest_checkpoint.txt 2>/dev/null | grep -o "[0-9]*$" | sed "s/^0*//")
    { [ -f $d/model/.metadata ] && [ "${L:-0}" -ge $it ]; } || miss=1
  done; done
  [ $miss = 0 ] && break
  echo "waiting for $RUNS_GLOB $ITERS $(date -Is)"; sleep 600
done
mkdir -p $HF_STAGE
echo "hf_augonly_upload start $(hostname) $(date -Is) repo $HF_REPO runs $RUNS_GLOB iters $ITERS"
nice -n 19 ionice -c3 $PY -u - <<'PYEOF'
import glob, os, shutil, time
import huggingface_hub as h
V = "/rlwrld-unified-checkpoints/minyoung/vwam"
ST, REPO = os.environ["HF_STAGE"], os.environ["HF_REPO"]
iters = [int(x) for x in os.environ["ITERS"].split(",")]
root = f"{V}/rj_runs/cosmos3_action_expert/action_expert"
staged = {}
for rd in sorted(glob.glob(f"{root}/{os.environ['RUNS_GLOB']}")):
    run = os.path.basename(rd)
    latest = int(open(f"{rd}/checkpoints/latest_checkpoint.txt").read().strip().split("_")[-1])
    its = []
    for it in iters:
        cd = f"{rd}/checkpoints/iter_{it:09d}"
        if it > latest or not os.path.isfile(f"{cd}/model/.metadata"):
            print(f"skip {run} {it}: not saved", flush=True)
            continue
        dst = f"{ST}/slurm/{run}/checkpoints/iter_{it:09d}/model"
        os.makedirs(dst, exist_ok=True)
        for f in os.listdir(f"{cd}/model"):
            if not os.path.exists(f"{dst}/{f}"):
                os.link(f"{cd}/model/{f}", f"{dst}/{f}")
        its.append(it)
    if its:
        shutil.copy2(f"{rd}/config.yaml", f"{ST}/slurm/{run}/config.yaml")
        staged[run] = its
os.makedirs(f"{ST}/openarm_index", exist_ok=True)
for f in glob.glob(f"{V}/openarm_index/oa_augonly1203*"):
    shutil.copy2(f, f"{ST}/openarm_index/{os.path.basename(f)}")
desc = {"norender": "rgb only", "oursie": "rgb + robot render (grey background, rgb blocked from action)"}
rows = []
for run, its in sorted(staged.items()):
    var = next((k for k in desc if f"_{k}_" in run), "")
    rows.append(f"| `slurm/{run}` | {desc.get(var, var)} | {', '.join(f'{i // 1000}k' for i in its)} |")
rows = "\n".join(rows)
open(f"{ST}/README.md", "w").write(f"""---
tags: [robotics, openarm, rldx-2]
---
# RLDX-2 OpenArm policies (centre-bin position augmentation + real v3)

RLDX-2 (release 2026-11, Cosmos3-Nano backbone) fine-tuned as an OpenArm bimanual policy (28-D joint commands,
32 steps at 20 Hz), 60k steps at batch 32.

Training data (index `oa_augonly1203_v3`): simulated pick-and-place episodes made by position augmentation only
(source demos replayed with the object start moved over the whole desk, bin at the centre spot; no type3k
episodes), at most 15 episodes per 1 cm x 1 cm start cell, plus the 348 real teleoperation episodes
(openarm_teleop_v3).

## Runs

| path | policy input | checkpoints |
|---|---|---|
{rows}

## Layout

```
slurm/<run>/config.yaml                                   training config
slurm/<run>/checkpoints/iter_000060000/model/             DCP weights (.metadata + __*_0.distcp)
openarm_index/oa_augonly1203*                             episode index the runs were trained on
```

Only the model weights are uploaded (no optimizer state).

## Serving

From the RLDX-2-VWAM tree used for training:

```
python rj/policy_server_openarm.py <run dir> <iter> <port> [num_steps=4] [guidance=3.0]
#   POST /act {{"items": [{{"rgb": <b64 png>, "state": [28], "caption": str, "render": <b64 png, render runs only>}}]}}
#   -> {{"actions": [[[28] x 32], ...]}}
```

`<run dir>` is a downloaded `slurm/<run>` folder. Its config.yaml holds cluster paths (Cosmos3-Nano base checkpoint,
Wan2.2 VAE, `OA_INDEX`); point them at local copies. The index files are in `openarm_index/`.

_Last updated {time.strftime('%Y-%m-%d %H:%M KST')}._
""")
print("staged:", staged, flush=True)
if not staged:
    raise SystemExit("nothing staged")
api = h.HfApi()
print("hf account:", api.whoami()["name"], flush=True)
api.create_repo(REPO, repo_type="model", private=False, exist_ok=True)
t0 = time.time()
api.upload_large_folder(repo_id=REPO, repo_type="model", folder_path=ST, num_workers=8, print_report_every=300)
print(f"HF_UPLOAD_DONE https://huggingface.co/{REPO} {time.time() - t0:.0f}s {time.strftime('%F %T')}", flush=True)
PYEOF
