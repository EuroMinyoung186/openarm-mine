#!/bin/bash
#SBATCH --requeue
# rj 12-01 23:30 (user "내일 바로 실험 돌릴거라 real로 huggingface에 해줘" -> "10k 단위로 올려 전부", "지금 1만 + 새로 나올 때마다",
# "Eurong2, public"): every type3k1201b RLDX-2 OpenArm run (Slurm rj_runs + MLXP rj_runs_mlxp, incl. grey "bg" and async
# runs once they save) -> HF Eurong2/rldx2-openarm-type3k1201b, each saved 10k checkpoint as it appears.
#   uploaded per run: config.yaml + checkpoints/iter_<N>/model (DCP, what rj/policy_server_openarm.py loads; optim not).
#   staging dir = hard links (no extra space), upload_large_folder resumes / skips files already on the Hub.
#   MLXP checkpoints come to Slurm with rj/mlxp_pull_bs.sbatch (data pod dd, MLXP = train only), then upload.
# Loops until walltime: stage -> upload -> pull one new MLXP iter -> (sleep 10 min if nothing new).
set -uo pipefail
mkdir -p -- "${CODE_OUTPUT_DIR:-/tmp}"
export PATH="/sjw_alinlab/home/minyoung/.local/bin:$PATH"
unset HF_HOME
export HF_TOKEN_PATH=/sjw_alinlab/home/minyoung/.cache/huggingface/token HF_HUB_DISABLE_PROGRESS_BARS=1
PY=/sjw_alinlab/home/minyoung/miniforge3/bin/python
V=/rlwrld-unified-checkpoints/minyoung/vwam
PULL=$V/vwam_rj2/rj/mlxp_pull_bs.sbatch
MR=$V/rj_runs_mlxp/cosmos3_action_expert/action_expert
SRC_M=/data/rlwrld-unified-checkpoints/minyoung/vwam/rj_runs_mlxp/cosmos3_action_expert/action_expert
export HF_REPO=${HF_REPO:-Eurong2/rldx2-openarm-type3k1201b} HF_STAGE=$V/hf_stage_type3k1201b
mkdir -p $HF_STAGE

stage_upload() {
$PY -u - <<'PYEOF'
import glob, os, re, shutil, time
import huggingface_hub as h
V = "/rlwrld-unified-checkpoints/minyoung/vwam"
ST, REPO = os.environ["HF_STAGE"], os.environ["HF_REPO"]
roots = {"slurm": f"{V}/rj_runs/cosmos3_action_expert/action_expert",
         "mlxp": f"{V}/rj_runs_mlxp/cosmos3_action_expert/action_expert"}
staged = {}
for cl, root in roots.items():
    for rd in sorted(glob.glob(f"{root}/oa_type3k1201b*")):
        run = os.path.basename(rd)
        cfg = f"{rd}/config.yaml"
        if not os.path.isfile(cfg):
            continue
        if cl == "slurm":
            try:
                latest = int(open(f"{rd}/checkpoints/latest_checkpoint.txt").read().strip().split("_")[-1])
            except Exception:
                continue
        its = []
        for cd in sorted(glob.glob(f"{rd}/checkpoints/iter_*")):
            it = int(cd.rsplit("_", 1)[-1])
            if it % 10000:
                continue
            ok = os.path.isfile(f"{cd}/model/.metadata") and (
                it <= latest if cl == "slurm" else os.path.isfile(f"{rd}/.pulled_{it}"))
            if not ok:
                continue
            dst = f"{ST}/{cl}/{run}/checkpoints/{os.path.basename(cd)}/model"
            os.makedirs(dst, exist_ok=True)
            for f in os.listdir(f"{cd}/model"):
                if not os.path.exists(f"{dst}/{f}"):
                    os.link(f"{cd}/model/{f}", f"{dst}/{f}")
            its.append(it)
        if its:
            os.makedirs(f"{ST}/{cl}/{run}", exist_ok=True)
            shutil.copy2(cfg, f"{ST}/{cl}/{run}/config.yaml")
            staged[(cl, run)] = its
os.makedirs(f"{ST}/openarm_index", exist_ok=True)
for f in glob.glob(f"{V}/openarm_index/oa_type3k1201b*"):
    d = f"{ST}/openarm_index/{os.path.basename(f)}"
    if not os.path.exists(d) or os.path.getmtime(f) > os.path.getmtime(d):
        shutil.copy2(f, d)


def describe(run):
    m = re.match(r"oa_type3k1201b(g?)(_v3)?_(norender|oursie|rgbcurie)(_async)?_rel", run)
    if not m:
        return "", ""
    g, v3, var, asy = m.groups()
    data = "sim + real v3 teleop" if v3 else "sim only"
    inp = {"norender": "rgb only", "oursie": "rgb + robot render (rgb blocked from action)",
           "rgbcurie": "current rgb frame + robot render"}[var]
    if var != "norender":
        inp += ", grey render background" if g else ", black render background"
    if asy:
        inp += ", render timestep async"
    return data, inp


rows = "\n".join(f"| `{cl}/{run}` | {describe(run)[0]} | {describe(run)[1]} | {', '.join(f'{i // 1000}k' for i in its)} |"
                 for (cl, run), its in sorted(staged.items(), key=lambda kv: (kv[0][1], kv[0][0])))
open(f"{ST}/README.md", "w").write(f"""---
tags: [robotics, openarm, rldx-2]
---
# RLDX-2 OpenArm policies (type3k1201b data)

RLDX-2 (release 2026-11, Cosmos3-Nano backbone, 7.67B parameters) fine-tuned as an OpenArm bimanual policy
(28-D joint commands, 32 steps at 20 Hz). Each run trains for 60k steps at batch 32. A checkpoint is added
here every 10k steps while training runs.

Training data: 26,094 simulated OpenArm episodes (type3k1201b: 3 task types x ~3,000 per object). Runs marked
"sim + real v3 teleop" also use the 348 real teleoperation episodes (openarm_teleop_v3). For the real robot,
use those runs.

## Runs

| path | data | policy input | checkpoints |
|---|---|---|---|
{rows}

## Layout

```
<slurm|mlxp>/<run>/config.yaml                                  training config
<slurm|mlxp>/<run>/checkpoints/iter_000010000/model/            DCP weights (.metadata + __*_0.distcp)
openarm_index/oa_type3k1201b*.json, *_hand.npz, *_sets.txt       episode index the runs were trained on
```

Only the model weights are uploaded (no optimizer state). `slurm/` and `mlxp/` name the cluster a run trained on.

## Serving

From the RLDX-2-VWAM tree used for training:

```
python rj/policy_server_openarm.py <run dir> <iter> <port> [num_steps=4] [guidance=3.0]
#   POST /act {{"items": [{{"rgb": <b64 png>, "state": [28], "caption": str, "render": <b64 png, render runs only>}}]}}
#   -> {{"actions": [[[28] x 32], ...]}}
```

`<run dir>` is a downloaded `<slurm|mlxp>/<run>` folder. Its config.yaml holds cluster paths: the Cosmos3-Nano
base checkpoint, the Wan2.2 VAE, and `OA_INDEX`. Point them at local copies; the index files are in `openarm_index/`.

_Last updated {time.strftime('%Y-%m-%d %H:%M KST')}._
""")
print("staged:", {f"{c}/{r}": its for (c, r), its in staged.items()}, flush=True)
if not staged:
    print("nothing to upload yet", flush=True)
    raise SystemExit(0)
api = h.HfApi()
print("hf account:", api.whoami()["name"], flush=True)
api.create_repo(REPO, repo_type="model", private=False, exist_ok=True)
t0 = time.time()
api.upload_large_folder(repo_id=REPO, repo_type="model", folder_path=ST, num_workers=8, print_report_every=600)
print(f"HF_UPLOAD_ROUND_DONE {REPO} {time.time() - t0:.0f}s {time.strftime('%F %T')}", flush=True)
PYEOF
}

echo "hf_type3k_upload start $(hostname) $(date -Is) repo $HF_REPO stage $HF_STAGE"
while true; do
  stage_upload || echo "upload round failed rc=$? $(date -Is) (retry next round)"
  pulled=0
  # MLXP: complete saves (<= latest_checkpoint.txt, .metadata present), oldest first, one per round
  while read -r run itd L; do
    [ -n "$L" ] || continue
    it=$((10#${itd#iter_})); l=$((10#${L#iter_}))
    [ $it -le $l ] && [ $((it % 10000)) = 0 ] || continue
    [ -f $MR/$run/.pulled_$it ] && continue
    echo "pull MLXP $run $it $(date -Is)"
    bash $PULL $run $it && pulled=1
    break
  done < <(kubectl exec -n p-rlwrld minyoung-flux3a-data -- sh -c "cd $SRC_M 2>/dev/null && for r in oa_type3k1201b*; do L=\$(cat \$r/checkpoints/latest_checkpoint.txt 2>/dev/null | tr -d ' \n'); for d in \$r/checkpoints/iter_*; do [ -f \$d/model/.metadata ] && echo \"\$r \${d##*/} \$L\"; done; done" 2>/dev/null | sort -k2,2)
  [ $pulled = 1 ] || sleep 600
done
