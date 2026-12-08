# RLDX-2 Video-WAM Internal Repo

> **Branch of the 2026-11 release without its longer future video** (`suhyeok/release-2026-11-no-long-video`).
> It is [`release/2026-11`](https://github.com/RLWRLD/RLDX-2-VWAM/tree/release/2026-11) with one component taken out,
> "Longer future video, read in part", and nothing else. Its recipe is
> [`vwam/configs/release_2026_11_no_long_video_robodojo.yaml`](./vwam/configs/release_2026_11_no_long_video_robodojo.yaml).
> Do not add other components, options or experiments here: new work goes to your own branch (`<username>/<topic>`).

## Reference setup (`main`)

The Base WAM (MoT) on RoboDojo, [`vwam/configs/base_wam_robodojo.yaml`](./vwam/configs/base_wam_robodojo.yaml):

| | |
|---|---|
| Backbone | Cosmos3-Nano video diffusion model |
| Action expert | one-way MoT ActionDiT, 36 layers × 1024 (0.85B), reads the K/V of all 36 backbone layers; trained from scratch |
| Clip | 3 views on a 320×256 canvas; 1 conditioning latent + 2 future latents (9 frames, every 4th frame) |
| Action | 32 absolute joint actions (14-D, 25 Hz); the joint state as one clean row before them |
| Noise | video and action share one noise level; both losses train the backbone |
| Data sampler | every window of every episode equally likely |
| Plate | global batch 64 × 60K steps |
| Inference | joint sampler, 10 steps for video and action |

## Components of this recipe (the 2026-11 release without the longer future video)

The recipe is [`vwam/configs/release_2026_11_no_long_video_robodojo.yaml`](./vwam/configs/release_2026_11_no_long_video_robodojo.yaml):
the 2026-11 release's components on the reference except the longer future video, so the clip stays the reference's
9 frames (1 conditioning + 2 future latents) and the action reads all of it. The rows are the 2026-11 release's
measurements: RoboDojo, 28 tasks, 60K EMA checkpoint, one training run per row, each row that component alone on the
reference. Score = (0.5 × Generalization + Precision + Long-horizon) / 2.5. Training cost = H200-hours of the whole
run. Inference = seconds per policy call on one L40S.

| Component | What it changes | Score | Training cost | Inference |
|---|---|---|---|---|
| Reference | | 13.03 | 37 (×1.00) | 0.77 s (×1.00) |
| 30-layer ActionDiT | 30 layers on the first 30 backbone layers (0.70B) | 14.62 (+1.59) | 37 (×1.00) | 0.74 s (×0.96) |
| Independent action noise, no action gradient to the backbone | the action draws its own noise level; the action loss trains the ActionDiT only | 14.82 (+1.79) | 37 (×1.00) | 0.77 s (×1.00) |
| Video-then-action sampler (with the row above) | 2 video steps, then 10 action steps | 15.79 (+2.76) | unchanged | 0.47 s (×0.61) |
| Critical-phase and task-balanced sampling (training-data sampler) | windows around gripper open / close are drawn more often; tasks are weighted equally | 15.49 (+2.46) | 37 (×1.00) | 0.78 s (×1.01) |
| **This recipe: all of the above** | | not trained yet | **37 (×1.00)**, from the rows above (not measured) | not measured |

Taken out of the 2026-11 release: "Longer future video, read in part" (4 future latents instead of 2; the action
reads only the first 3 latents of the clip), alone on the reference 17.66 (+4.63), 62 H200-hours (×1.68), 0.82 s
(×1.06). The release with it, `release/2026-11`: 18.36 (+5.33), 64 (×1.73), 0.47 s (×0.61). Its recipe,
`vwam/configs/release_2026_11_robodojo.yaml`, stays in the tree as the one this recipe is cut from (its tests and
`docs/vwam/recipes.md` refer to it); it is not this branch's recipe.

We post-train the Cosmos3-Nano video diffusion model with an action expert connected as a Mixture of Transformers
(MoT), turning it into a video world action model (Video-WAM). The benchmarks and their status are listed under
[Benchmarks and evaluation](#benchmarks-and-evaluation).

## Recipes

| Recipe | Config | What it is |
|---|---|---|
| Base WAM (MoT), RoboCasa | [`vwam/configs/base_wam_robocasa.yaml`](./vwam/configs/base_wam_robocasa.yaml) | the baseline: the upstream action-expert recipe, its ActionDiT trained from scratch, + FRED's image augmentation |
| Base WAM + FRED, RoboCasa | [`vwam/configs/base_wam_fred_robocasa.yaml`](./vwam/configs/base_wam_fred_robocasa.yaml) | FRED on top of the Base WAM (MoT) |
| Base WAM (MoT), RoboDojo | [`vwam/configs/base_wam_robodojo.yaml`](./vwam/configs/base_wam_robodojo.yaml) | the Base WAM (MoT) trained on RoboDojo |
| Base WAM (MoT), RoboTwin 2.0 | [`vwam/configs/base_wam_robotwin.yaml`](./vwam/configs/base_wam_robotwin.yaml) | the Base WAM (MoT) trained on RoboTwin 2.0 |
| 2026-11 release without the longer future video, RoboDojo (this branch's recipe) | [`vwam/configs/release_2026_11_no_long_video_robodojo.yaml`](./vwam/configs/release_2026_11_no_long_video_robodojo.yaml) | the Base WAM (MoT) on RoboDojo with the 2026-11 release's components except the longer future video: the reference's 9-frame clip, read whole |

The two RoboCasa recipes differ only in FRED (a history latent and self-distillation). The four Base WAM recipes share the Base WAM
(MoT) model, initialization, objective, noise schedule, optimizer and plate (global batch 64 × 60K); each benchmark
has its own data:

| | RoboCasa | RoboDojo | RoboTwin 2.0 |
|---|---|---|---|
| Views | 3, stacked on 384×256 | 3, on a 320×256 canvas | 3, on a 320×256 canvas |
| Clip | 9 frames (13 with FRED) | 9 frames | 9 frames |
| Action chunk · video stride | 16 · 2 | 32 · 4 | 48 · 6 |
| Joint state | – | clean row before the actions | clean row before the actions |
| Peak LR (f_max) | 0.4 | 1.0 | 1.0 |
| Checkpoint every | 10K | 15K | 15K |
| Augmentation | `moderate_allview` | `color_jitter` (or `moderate_allview`) | `color_jitter` (or `moderate_allview`) |

`moderate_allview` is FRED's augmentation; `color_jitter` is InternW0-Delta's colour jitter, the RoboDojo and RoboTwin
2.0 default (`VWAM_IMAGE_AUG=moderate_allview` trains them with FRED's instead). Every setting and where the code sets
it: [`docs/vwam/recipes.md`](./docs/vwam/recipes.md).

## Training cost (RoboCasa)

One run at 64 × 60K; training time = measured s/it × 60K. Base WAM (MoT) on NAVER: measured on this repository
(augmentation on); the other rows: earlier Cosmos3 runs of the same model and plate (augmentation off).

<table>
  <thead>
    <tr>
      <th>Recipe</th><th>Trainable params</th><th>GPUs</th><th>Cluster</th><th>Per GPU × GA</th><th>s/it</th>
      <th>Training time</th>
      <th>GPU-hours</th><th>Peak memory (GiB)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="3"><b>Base WAM (MoT)</b></td><td rowspan="3" align="center">7.8B</td>
      <td>H200 × 4</td><td>NAVER</td><td align="center">16 × 1</td>
      <td align="center">1.01</td><td align="center">16.8 h</td><td align="center">67</td>
      <td align="center">57.1</td>
    </tr>
    <tr>
      <td rowspan="2">H100 × 8</td><td>KAKAO</td><td rowspan="2" align="center">8 × 1</td>
      <td align="center">0.76</td><td align="center">12.7 h</td><td align="center">101</td>
      <td rowspan="2" align="center">33.0</td>
    </tr>
    <tr>
      <td>SKT</td><td align="center">0.93</td><td align="center">15.5 h</td><td align="center">124</td>
    </tr>
    <tr>
      <td rowspan="2"><b>Base WAM + FRED</b></td><td rowspan="2" align="center">8.3B</td>
      <td>H200 × 4</td><td>NAVER</td><td align="center">16 × 1</td>
      <td align="center">2.12 – 2.17</td><td align="center">35.3 – 36.2 h</td><td align="center">141 – 145</td>
      <td align="center">84.9</td>
    </tr>
    <tr>
      <td>H100 × 8</td><td>SKT</td><td align="center">8 × 1</td>
      <td align="center">1.70</td><td align="center">28.3 h</td><td align="center">227</td>
      <td align="center">59.1</td>
    </tr>
  </tbody>
</table>

- Trainable params: gen tower 6.97B + action expert 0.84B (+ 36 SD heads 0.51B with FRED); the understanding tower
  and the vision encoder are frozen.
- GPU-hours = GPUs × training time (H100 and H200 hours differ). Peak memory: per GPU,
  `torch.cuda.max_memory_allocated`.
- Selective activation checkpointing, no gradient accumulation. FRED ≈ 2× the time per step and 1.5× the memory
  ([why](./docs/vwam/cost.md)).
- These rows predate the throughput patches below.

## Training throughput

The training step is about 2× faster than on this repository's first release, with the same training: every change
gives the same values, or the same computation checked numerically, or only changes allocation, placement or logging.
Base WAM (MoT) on RoboDojo, 64 × 60K, H100 × 4 (SKT, 16 × 1):

| | s/it | Training time | GPU-hours | Peak memory (GB) |
|---|---|---|---|---|
| Before (`6930cb8`) | 1.31 – 1.50 | 21.8 – 25.0 h | 87 – 100 | – |
| After | 0.72 | 12.7 h | 51 | 63 allocated, 76 reserved |

Every change, its effect, how to turn it off and how it was checked: [`docs/vwam/throughput.md`](./docs/vwam/throughput.md).

## Getting started

### Requirements

- Linux, NVIDIA GPUs with a driver for CUDA 12.8, and [uv](https://docs.astral.sh/uv/).
- Training: 4× H200 or 8× H100.
- Eval: one GPU per worker; RoboDojo and RoboTwin 2.0 also need `conda` for their simulators. 48 GB is enough for one
  environment per task; RoboDojo runs 4 by default with batched requests (1.8x the one-environment throughput at the same scores on a 48 GB GPU; the per-task memory table says which tasks fit more)
  ([Several environments per GPU](./docs/vwam/eval.md#several-environments-per-gpu)).

### Install

```bash
git clone git@github.com:RLWRLD/RLDX-2-VWAM.git && cd RLDX-2-VWAM
C3_UV_ALLOW_MUTATE=1 ./uv-safe.sh sync --all-extras --group=cu128-train
export LD_LIBRARY_PATH=
```

Run every command from the repository root, with `LD_LIBRARY_PATH` cleared as above. Use `./uv-safe.sh` instead of
`uv` here: a plain `uv sync` installs the CUDA 13 build, which imports but fails on the GPU.

### Download the model and data

```bash
# Cosmos3-Nano base model, from the Hugging Face Hub, converted for training
.venv/bin/python -m cosmos_framework.scripts.convert_model_to_dcp \
    -o examples/checkpoints/Cosmos3-Nano --checkpoint-path Cosmos3-Nano
# Wan2.2 VAE
uvx hf@latest download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth --local-dir examples/checkpoints/wan22_vae
# RoboCasa GR00T-300: the 24 kitchen tasks, 300 demonstrations each (LeRobot v2.0)
uvx hf@latest download kimtaey/robocasa_mg_gr00t_300 --repo-type dataset --local-dir <dataset dir>
export ROBOCASA_GR00T_ROOT=<dataset dir>
# RoboDojo: the LeRobot v3.0 export, 35 tasks (about 120 GB)
uvx hf@latest download RoboDojo-Benchmark/RoboDojo --repo-type dataset \
    --include 'data/RoboDojo_lerobot_v30_video/*' --local-dir <RoboDojo data dir>
export ROBODOJO_ROOT=<RoboDojo data dir>/data/RoboDojo_lerobot_v30_video
# RoboTwin 2.0: the LeRobot v3.0 export, 50 tasks (4.1 GB)
uvx hf@latest download TianxingChen/RoboTwin2.0 lerobot_dataset/RoboTwin_lerobot_v30.zip \
    --repo-type dataset --local-dir <RoboTwin data dir>
unzip <RoboTwin data dir>/lerobot_dataset/RoboTwin_lerobot_v30.zip -d <RoboTwin data dir>
export ROBOTWIN_ROOT=<RoboTwin data dir>/RoboTwin_lerobot_v30
```

Some episode videos of the RoboDojo and RoboTwin 2.0 exports are one or two frames shorter than their rows; the
loaders repeat the file's last frame for those rows.

### Train

```bash
bash vwam/train.sh vwam/configs/base_wam_robocasa.yaml                    # 4× H200
NPROC_PER_NODE=8 bash vwam/train.sh vwam/configs/base_wam_robocasa.yaml   # 8× H100, same global batch (64)
bash vwam/train.sh vwam/configs/base_wam_fred_robocasa.yaml               # Base WAM + FRED
bash vwam/train.sh vwam/configs/base_wam_robodojo.yaml                    # RoboDojo, 4× H200
NPROC_PER_NODE=8 bash vwam/train.sh vwam/configs/base_wam_robodojo.yaml   # RoboDojo, 8× H100
bash vwam/train.sh vwam/configs/base_wam_robotwin.yaml                    # RoboTwin 2.0, 4× H200
NPROC_PER_NODE=8 bash vwam/train.sh vwam/configs/base_wam_robotwin.yaml   # RoboTwin 2.0, 8× H100
```

- Checkpoints: `outputs/train/cosmos3_action_expert/action_expert/<run name>/checkpoints/`, run name
  `vwam_<benchmark>_<recipe>_scratch_b64_60k` (e.g. `vwam_robocasa_base_wam_fred_scratch_b64_60k`).
- The same command again resumes from the latest checkpoint; `VWAM_DRY_RUN=1` prints the resolved run, no training.
- Environment variables override the config (`MAX_ITER`, `GRAD_ACCUM`, `OUTPUT_ROOT`, ...); a changed recipe knob
  also needs `RUN_NAME=<name>` ([knobs](./docs/vwam/recipes.md#knobs)).
- Upstream plate (RoboCasa): `GBS=256 MAX_ITER=16000 SAVE_ITER=4000`, plus `GRAD_ACCUM=2` for Base WAM + FRED
  (H200 ×4 only).
- W&B is on when you are logged in; `VWAM_WANDB=disabled` turns it off.

## Benchmarks and evaluation

| Benchmark | Status | Evaluation |
|---|---|---|
| [RoboCasa](#robocasa) (24 kitchen tasks) | supported | FRED's evaluation settings and rollout client |
| [RoboDojo](#robodojo) (42 tasks + 12 random variants) | supported | RoboDojo's Isaac Sim client through XPolicyLab, and its summarizer; default compact (28 tasks) at seed 0, official every task at seeds 0 1 2 |
| [RoboTwin 2.0](#robotwin-20) (50 tasks) | supported | RoboTwin 2.0's SAPIEN evaluator through XPolicyLab; default 25 easy + 25 hard trials per task, official 100 + 100 |
| Bench2Dex | coming soon | – |

### RoboCasa

24 kitchen tasks × 50 episodes, FRED's evaluation settings. Full protocol:
[`docs/vwam/eval.md`](./docs/vwam/eval.md#robocasa).

#### Setup

Once, the evaluation client (FRED's rollout client and its RoboCasa simulator):

```bash
git clone https://github.com/suhyeok-jang/FRED.git <FRED dir> && cd <FRED dir>
uv sync --python 3.10
bash fred/eval/sim/robocasa/setup_robocasa.sh kitchen
```

#### Evaluate a checkpoint

From this repository:

```bash
RUN=outputs/train/cosmos3_action_expert/action_expert/vwam_robocasa_base_wam_scratch_b64_60k   # or ..._base_wam_fred_scratch_b64_60k
EVAL=outputs/eval_minimal/robocasa_base_wam_60k
# 1. Export the EMA weights for serving (CPU only, about 35 GiB of RAM)
.venv/bin/python vwam/eval/export_eval_minimal.py $RUN/checkpoints/iter_000060000 $EVAL
# 2. Run all 24 tasks × 50 episodes, one worker per GPU
FRED_ROOT=<FRED dir> ROBOCASA_GR00T_META=$ROBOCASA_GR00T_ROOT/meta GPUS="0 1 2 3" \
    bash vwam/eval/eval_robocasa.sh $EVAL/checkpoints/iter_000060000 outputs/eval/robocasa_base_wam_60k
```

- `results.txt` in the output dir: per-task success rate and the mean. Running again resumes.
- `TASKS="<task> ..."`: a subset; `C3_SERVER_ARGS="--num-steps 4"`: 4 sampling steps; one task:
  [`docs/vwam/eval.md`](./docs/vwam/eval.md).

#### Results

| Recipe | ActionDiT init | Augmentation | Checkpoint | Success rate (%) |
|---|---|---|---|---|
| Base WAM (MoT) | scratch | `moderate_allview` | 60K | coming soon |
| Base WAM + FRED | scratch | `moderate_allview` | 60K | coming soon |
| Base WAM (MoT) | gen-tower warm start | `moderate_allview` | 60K | 62.8 |
| Base WAM (MoT) | gen-tower warm start | `none` | 60K | 56.6 |

Warm-start rows: `VWAM_INIT=interp_from_gen` (`none` = `VWAM_IMAGE_AUG=none`). Evaluation: EMA weights, joint sampler
at 1 step, `--shift 5.0` (at 1 step practically the same policy as the training shift 3), mean over the 24 tasks.

### RoboDojo

RoboDojo's Isaac Sim client through XPolicyLab and RoboDojo's summarizer, native episode counts. Training uses
the full dataset (35 tasks, 100 demonstrations each). For models trained without the (long-horizon) reasoning
capabilities that the memory and open suites require, `MODE=compact` (the default) evaluates the generalization
standard, precision and long-horizon suites only (28 tasks, all with training demonstrations); `MODE=full` switches to
the whole evaluation, the 42 tasks of the five suites plus the 12 `_random` variants, in which 7 of the 8 open tasks have
no training demonstrations and are evaluated zero-shot. This repository's default setup is `SEEDS=0 MODE=compact`;
RoboDojo's official protocol is `SEEDS="0 1 2" MODE=full`, every task at 3 seeds × its native episodes (150 trials per
task, 75 per generalization task and per `_random` variant). Full protocol:
[`docs/vwam/eval.md`](./docs/vwam/eval.md#robodojo).

#### Setup

Once: a RoboDojo checkout (conda env, assets), an XPolicyLab venv and the link to this repository's adapter:

```bash
git clone --recurse-submodules https://github.com/RoboDojo-Benchmark/RoboDojo.git <RoboDojo dir> && cd <RoboDojo dir>
git checkout ee67a14 && git submodule update --init XPolicyLab
bash scripts/install.sh --install && bash scripts/init_assets.sh && python3 utils/update_embodiment_config_path.py
uv venv --python 3.11 XPolicyLab/.venv && uv pip install --python XPolicyLab/.venv/bin/python -e XPolicyLab
ln -s <this repository>/vwam/eval/xpl/Cosmos3 XPolicyLab/policy/Cosmos3
```

#### Evaluate a checkpoint

From this repository:

```bash
RUN=outputs/train/cosmos3_action_expert/action_expert/vwam_robodojo_base_wam_scratch_b64_60k
EVAL=outputs/eval_minimal/robodojo_base_wam_60k
# 1. Export the EMA weights for serving (CPU only, about 35 GiB of RAM)
.venv/bin/python vwam/eval/export_eval_minimal.py $RUN/checkpoints/iter_000060000 $EVAL
# 2. Run the compact list at seed 0 (official: SEEDS="0 1 2" MODE=full), one worker per GPU
ROBODOJO_CHECKOUT=<RoboDojo dir> SEEDS=0 MODE=compact GPUS="0 1 2 3" \
    bash vwam/eval/eval_robodojo.sh $EVAL/checkpoints/iter_000060000 outputs/eval/robodojo_base_wam_60k
```

- `results.txt` in the output dir: per-task success rate and score and the suite means, per seed and, with several
  seeds, their mean (std). Running again resumes; `TASKS="<task> ..."` runs a subset.
- Each task's simulator runs up to `NUM_ENVS=4` episodes at a time (`_random` tasks 1), as many as the task's measured
  peak leaves room for on a 48 GB GPU, and resumes at one fewer after a GPU out-of-memory line (`AUTO_ENVS=0`: fails
  instead); `NUM_ENVS=1` runs one. The per-task table, the knobs and the watchdogs:
  [Several environments per GPU](./docs/vwam/eval.md#several-environments-per-gpu).

#### Results

| Recipe | ActionDiT init | Augmentation | Checkpoint | Gen-Std. (%) | Precision (%) | Long-horizon (%) | Avg.-3 (%) |
|---|---|---|---|---|---|---|---|
| Base WAM (MoT) | scratch | `color_jitter` | 60K | coming soon | coming soon | coming soon | coming soon |

Compact list; EMA weights, joint sampler at 10 steps, 10 of each 32-action chunk executed. Avg.-3 = (0.5 Gen-Std. +
Precision + Long-horizon) / 2.5.

### RoboTwin 2.0

RoboTwin 2.0's SAPIEN evaluator through XPolicyLab: 50 tasks, each easy (`demo_clean`, seen instructions) and hard
(`demo_randomized`, unseen instructions). This repository's default is 50 trials per task (25 easy + 25 hard); RoboTwin's
official protocol is 200 (100 + 100), `TEST_NUM=100`. Full protocol:
[`docs/vwam/eval.md`](./docs/vwam/eval.md#robotwin-20).

#### Setup

Once: a RoboTwin checkout at the evaluated commit (conda env, assets), and the XPolicyLab venv and adapter link as for
RoboDojo:

```bash
git clone --recurse-submodules https://github.com/RoboTwin-Platform/RoboTwin.git <RoboTwin dir> && cd <RoboTwin dir>
git checkout ea8b211 && git submodule update --init XPolicyLab
conda create -n RoboTwin python=3.10 -y && conda activate RoboTwin
bash scripts/_install.sh && git submodule update --init XPolicyLab   # _install.sh moves XPolicyLab: back to the pin
bash scripts/_download_assets.sh
uv venv --python 3.11 XPolicyLab/.venv && uv pip install --python XPolicyLab/.venv/bin/python -e XPolicyLab
ln -s <this repository>/vwam/eval/xpl/Cosmos3 XPolicyLab/policy/Cosmos3
```

#### Evaluate a checkpoint

From this repository:

```bash
RUN=outputs/train/cosmos3_action_expert/action_expert/vwam_robotwin_base_wam_scratch_b64_60k
EVAL=outputs/eval_minimal/robotwin_base_wam_60k
# 1. Export the EMA weights for serving (CPU only, about 35 GiB of RAM)
.venv/bin/python vwam/eval/export_eval_minimal.py $RUN/checkpoints/iter_000060000 $EVAL
# 2. Run all 50 tasks, easy then hard, 25 trials each (official: TEST_NUM=100), one worker per GPU
ROBOTWIN_CHECKOUT=<RoboTwin dir> TEST_NUM=25 GPUS="0 1 2 3" \
    bash vwam/eval/eval_robotwin.sh $EVAL/checkpoints/iter_000060000 outputs/eval/robotwin_base_wam_60k
```

- `results.txt` in the output dir: per-task easy and hard success rates and their means. Running again resumes;
  `TASKS="<task> ..."` runs a subset.
- One simulator process per task (`WORKERS=1`); two do not fit a 48 GB GPU next to the policy server
  ([Several environments per GPU](./docs/vwam/eval.md#several-environments-per-gpu)).

#### Results

| Recipe | ActionDiT init | Augmentation | Checkpoint | Easy (%) | Hard (%) | Avg. (%) |
|---|---|---|---|---|---|---|
| Base WAM (MoT) | scratch | `color_jitter` | 60K | coming soon | coming soon | coming soon |

50 tasks; EMA weights, joint sampler at 10 steps, 24 of each 48-action chunk executed. Avg. = (Easy + Hard) / 2.

## Repository layout

| Path | Contents |
|---|---|
| `vwam/train.sh`, `vwam/configs/` | the training entry point, one config per recipe: two on RoboCasa, two on RoboDojo, one on RoboTwin 2.0 |
| `vwam/eval/` | the EMA export; RoboCasa eval: the policy server, the eval scripts and the task list; RoboDojo and RoboTwin 2.0 eval: the XPolicyLab adapter (`xpl/Cosmos3/`), the eval scripts, the task lists and the summarizer |
| `examples/` | one launcher per benchmark, its recipe definitions (`_vwam_robocasa.sh`, `_vwam_robodojo.sh`, `_vwam_robotwin.sh`) and its TOML |
| `docs/vwam/` | `recipes.md` (every setting and knob, and the comparison with FRED's code), `eval.md` (the eval of each benchmark), `cost.md` (why FRED costs more) and `throughput.md` (the training-speed changes and their switches) |
| `cosmos_framework/` | the Cosmos3 framework, with the action expert |

## Acknowledgements and license

- `cosmos_framework/`: NVIDIA's [Cosmos-Framework](https://github.com/NVIDIA/cosmos-framework) (Cosmos3) with an action
  expert added; snapshot and every change: [`UPSTREAM.md`](./UPSTREAM.md).
- Gen-tower warm start (`VWAM_INIT=interp_from_gen`): [Fast-WAM](https://arxiv.org/abs/2603.16666)
  ([code](https://github.com/yuantianyuan01/FastWAM)).
- FRED's history, self-distillation and image augmentation, and the RoboCasa eval settings and rollout client:
  [FRED](https://github.com/suhyeok-jang/FRED).
- [RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo) and
  [RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin): evaluators run unchanged (RoboDojo numbers from its
  own summarizer); training data = their [LeRobot](https://github.com/huggingface/lerobot) v3.0 exports
  ([RoboDojo](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo),
  [RoboTwin 2.0](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0)).
- `vwam/eval/xpl/Cosmos3/`: follows [XPolicyLab](https://github.com/XPolicyLab/XPolicyLab)'s `demo_policy`; its
  episode loop (`deploy.py`) is that policy's, unchanged (Apache-2.0).
- RoboDojo data contract (action horizon, video stride, proprioceptive state):
  [OpenWAM](https://github.com/OpenWAM-Official/OpenWAM) and
  [InternW0-Delta](https://github.com/InternRobotics/InternW0-Delta); `color_jitter` replicates InternW0-Delta's.
- License: `LICENSE`, `NOTICE` and `ATTRIBUTIONS.md`.
