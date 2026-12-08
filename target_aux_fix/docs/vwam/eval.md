# Video-WAM eval

One section per benchmark: [RoboCasa](#robocasa), [RoboDojo](#robodojo), [RoboTwin 2.0](#robotwin-20). All three serve the
EMA weights of an eval-minimal copy (RoboCasa, step 1) with this repository's policy server. RoboDojo and RoboTwin 2.0
can run several environments per GPU: [Several environments per GPU](#several-environments-per-gpu).

## RoboCasa

The rule every Video-WAM RoboCasa number follows:

| | |
|---|---|
| Weights | EMA (`net_ema`), served from an eval-minimal copy |
| Sampler | joint, 1 step: video 1 + action 1, one backbone forward (UniPC at the training shift, 3 at 256) |
| CFG | off (guidance 1.0) |
| Precision | bf16 |
| Benchmark | RoboCasa with FRED's evaluation settings: the 24 kitchen tasks in `vwam/eval/tasks_robocasa_kitchen.txt` × 50 episodes (1 env), 720 steps per episode, 16-step action chunks, render check |
| Score | success rate per task, then the mean over the 24 tasks |

The 4-step joint sampler (video 4 + action 4) is the only other mode the two recipes are served with:
`C3_SERVER_ARGS="--num-steps 4"`.

### Setup (once)

The client side is FRED's evaluation code, unchanged: its rollout client, env seeds, render check and success counting.
It needs a FRED checkout with FRED's own venv and its RoboCasa kitchen simulator venv:

```bash
git clone https://github.com/suhyeok-jang/FRED.git <FRED dir> && cd <FRED dir>
uv sync --python 3.10                                    # <FRED dir>/.venv
bash fred/eval/sim/robocasa/setup_robocasa.sh kitchen    # fred/eval/sim/robocasa/robocasa_kitchen_uv/.venv
```

The server side is `vwam/eval/serve_fred_policy.py` in this repository's `.venv`. It wraps
`cosmos_framework.scripts.action_policy_server_libero` behind FRED's policy protocol and needs the dataset's `meta/`
directory (`ROBOCASA_GR00T_META`) for the action layout.

### 1. EMA copy

Given the run's `config.yaml`, the policy server loads a checkpoint's `net.*` (the training weights) and never
its `net_ema.*`. `vwam/eval/export_eval_minimal.py` writes the EMA under the `net.*` names, in the serving
dtype, with a manifest (`EVAL_MINIMAL.json`, written last). The server refuses a checkpoint unless that manifest
says `weights=ema` for that checkpoint's iteration. One destination holds one exported checkpoint: the exporter
refuses the training run itself and any destination that already has a manifest, and moves an unpublished model
dir aside only with `--replace-unpublished`.

```bash
# repository root, the repository's venv; no GPU, ~35 GiB of RAM (the bf16 output plus one 4 GiB read)
LD_LIBRARY_PATH= .venv/bin/python vwam/eval/export_eval_minimal.py \
    <run>/checkpoints/iter_000060000 <eval-minimal run dir>
```

### 2. Every task

```bash
FRED_ROOT=<FRED dir> ROBOCASA_GR00T_META=<robocasa_mg_gr00t_300>/meta GPUS="0 1 2 3" \
  bash vwam/eval/eval_robocasa.sh <eval-minimal run dir>/checkpoints/iter_000060000 <output dir>
```

`vwam/eval/eval_robocasa.sh` is FRED's `run_scripts/eval/eval_fred.sh` for Video-WAM checkpoints. It runs each task of
`vwam/eval/tasks_robocasa_kitchen.txt` (or `TASKS="<task> ..."`) through the one-task script below. `GPUS` gives one
worker per GPU, and each worker serves on its own port (`PORT`, `PORT+1`, ...). Then it writes FRED's count to
`<output dir>/results.txt` (success rate per task, the mean over tasks) together with a line naming the tasks that do
not have all their episodes yet. Each task's console output is in `<output dir>/_logs/`. Running again on the same
output dir resumes every task. Ctrl-C or a TERM stops every worker with its servers and simulators.

### 3. One task

```bash
FRED_ROOT=<FRED dir> ROBOCASA_GR00T_META=<robocasa_mg_gr00t_300>/meta \
  bash vwam/eval/eval_robocasa_task.sh <eval-minimal run dir>/checkpoints/iter_000060000 <output dir> \
  robocasa_panda_omron/CloseDrawer_PandaOmron_Env
```

One GPU per task. `<output dir>/<task>/` gets one mp4 per episode, `simulation_results.csv`, `rollout.log` and
`server.log`. FRED's `success_rates.py` then counts every task under `<output dir>`. If the run's `config.yaml`
names a VAE path from another machine, set `C3_VAE_PATH` to this machine's `Wan2.2_VAE.pth`.

FRED's client resumes a task from the episodes already in its directory. So that a resume never mixes two
configurations, the script records what produced a task directory in `vwam_eval_provenance.txt`:
- the checkpoint, and the hashes of its manifest and config;
- the action layout (`modality.json`);
- the server and wrapper flags, and the VAE path;
- the episode settings;
- both repositories' revision and uncommitted changes.

It refuses to resume under any other configuration, or into a directory that holds episodes without that record. The
record is written once the server is up, so a first attempt that fails before any episode locks nothing. A task whose
episodes are all present and whose last render check ran (`vwam_task_done.txt`) is not run again. Use one output
directory per checkpoint and setting. The checkpoint, config, metadata dir and port come only from the script's own
arguments and env; `C3_SERVER_ARGS` / `C3_WRAPPER_ARGS` may not set them. `PORT` must be free, and the rollout starts
only after this task's own server has bound the port and said so; the rollout client is stopped when the server dies.

Check in `server.log` that the run was served as intended:

- `[COSMOS3-SERVE] weights=ema as net.* from <source checkpoint>`
- `Using sampler: UniPC (shift=3.0, num_steps=1)`
- `[COSMOS3-SERVE] coupling=MoT action expert history_frames=<0 for the Base WAM (MoT), 4 for Base WAM + FRED>`

### Serving rules

- Both recipes train with a shared schedule (the action sigma is the video sigma), so they are served with the
  joint sampler only: every action step reads the K/V of the same step's video forward.
- The server's action-only paths (`--action-prefill-steps`, `--action-after-video-steps`) integrate the action
  against a cached K/V. They are for checkpoints trained with `independent_action_schedule=True`, not for these
  recipes.
- The padded action dims (`>= raw_action_dim`; RoboCasa: 12 real of 64) are 0 in every path of the MoT action
  expert: training input and loss, the joint sampler, and both action-only loops, at the initial noise and at every
  step (`UPSTREAM.md`, P6). The dit4dit action head (`coupling="dit4dit"`, not used by these recipes) is the
  exception: it noises all 64 dims in training and in serving alike and masks only its loss.
- A checkpoint trained with FRED's image augmentation (both recipes; the run's config.yaml says
  `image_aug: moderate_allview`) is served the way FRED serves one: every view gets a centred crop of 0.9 of its area,
  resized back, before the T-stack (`image_aug.apply_cosmos_image_aug_eval`). `server.log` says which:
  `[COSMOS3-SERVE] image_aug=...`. A checkpoint trained without it is served with the views as captured.
- History checkpoints need the past frames: the server declares them in its modality config and refuses a
  request that lacks them, instead of repeating the current frame.
- The three camera views are composed into the training T-stack with the training's bilinear resize; the result
  is rounded to uint8 where training truncates, so an interpolated side-view pixel can differ by one level. It is
  kept so that numbers stay comparable with every earlier eval served the same way.

## RoboDojo

The rule every Video-WAM RoboDojo number follows:

| | |
|---|---|
| Weights | EMA (`net_ema`), served from an eval-minimal copy |
| Sampler | joint, 10 steps: video 10 + action 10 (UniPC at the training shift, 3 at 256). This branch's recipe (the 2026-11 release without the longer future video), like the release's: video 2, then action 10 ([below](#this-branchs-recipe-video-then-action)) |
| CFG | off (guidance 1.0) |
| Precision | bf16 |
| Actions | 10 of each 32-step chunk executed, then the next request from the newest observation |
| Benchmark | RoboDojo's Isaac Sim client through XPolicyLab: each seed of `SEEDS` (default `0`), each task's native episode count per seed (50; 25 for each generalization task and each `_random` sibling), one server per task running up to `NUM_ENVS` episodes at a time (default 4; fewer where the task's measured one-environment peak needs it, and one fewer after a GPU out-of-memory line; `_random` tasks 1; [Several environments per GPU](#several-environments-per-gpu)). Compact (the default): the 28 tasks in `vwam/eval/tasks_robodojo_compact.txt`, the generalization (standard), long-horizon and precision suites. Full: the 54 entries in `vwam/eval/tasks_robodojo_full.txt`, the 42 tasks and the 12 `_random` siblings |
| Score | RoboDojo's summarizer: success rate and score per task, each suite the mean over its tasks. Compact: Gen-Std. (the 25 standard episodes of the 12 generalization tasks), Precision, Long-horizon and Avg.-3 = (0.5 Gen-Std. + Precision + Long-horizon) / 2.5. Full adds Gen-Rand. (their 25 `_random` episodes), Memory, Open and Avg., RoboDojo's overall mean over its five dimensions. With several seeds: per seed, then their mean (sample std) |

Avg.-3 is RoboDojo's overall mean restricted to the suites the compact list covers: the standard half counts as half of
the generalization dimension. RoboDojo ranks policies by success rate; the score is its partial credit per episode.
This repository's default setup is `SEEDS=0 MODE=compact`; RoboDojo's official protocol is `SEEDS="0 1 2" MODE=full`,
every task at 3 seeds × its native episodes (150 trials per task, 75 per generalization task and per `_random` variant).

### Setup (once)

The client side is RoboDojo's evaluation code, unchanged: its Isaac Sim client, seeds, episode counts, result files and
summarizer (the scripts follow RoboDojo `ee67a14`, XPolicyLab `432f82b`). It needs a RoboDojo checkout with its
XPolicyLab submodule, RoboDojo's conda env, its assets, `conda` on the `PATH` (XPolicyLab's client scripts activate the
env), and a small venv for the adapter:

```bash
git clone --recurse-submodules https://github.com/RoboDojo-Benchmark/RoboDojo.git <RoboDojo dir> && cd <RoboDojo dir>
git checkout ee67a14 && git submodule update --init XPolicyLab
bash scripts/install.sh --install                  # conda env RoboDojo: Isaac Sim 5.1, Isaac Lab 2.3
bash scripts/init_assets.sh                        # Assets/ (Robots, Object, Material, Eval_Layout)
python3 utils/update_embodiment_config_path.py     # this checkout's Assets path into the robot configs
uv venv --python 3.11 XPolicyLab/.venv && uv pip install --python XPolicyLab/.venv/bin/python -e XPolicyLab
ln -s <this repository>/vwam/eval/xpl/Cosmos3 XPolicyLab/policy/Cosmos3
```

The adapter, `vwam/eval/xpl/Cosmos3/`, is an XPolicyLab policy directory (`model.py`, `deploy.py`, `deploy.yml`,
`eval.sh` and its two setup scripts). It runs in the XPolicyLab venv (`XPL_PY`, default
`<RoboDojo dir>/XPolicyLab/.venv/bin/python`) with numpy only: it builds each request itself and sends it over HTTP to
the policy server. The policy server is `cosmos_framework.scripts.action_policy_server_libero` in this repository's
`.venv`, one per task. XPolicyLab imports the adapter from the checkout's own tree, so the link above is required; the
scripts refuse to run when it points elsewhere.

### 1. EMA copy

As for RoboCasa (step 1), from the RoboDojo run:

```bash
LD_LIBRARY_PATH= .venv/bin/python vwam/eval/export_eval_minimal.py \
    <run>/checkpoints/iter_000060000 <eval-minimal run dir>
```

### 2. Every task

```bash
ROBODOJO_CHECKOUT=<RoboDojo dir> GPUS="0 1 2 3" \
  bash vwam/eval/eval_robodojo.sh <eval-minimal run dir>/checkpoints/iter_000060000 <output dir>
```

For numbers that are compared across models use `vwam/eval/eval_robodojo_repair.sh` with the same arguments instead:
it runs this step and then [layout repair](#4-layout-repair-the-same-scenes-for-every-model).

`MODE=compact` (the default) or `MODE=full` picks the task list; `TASKS="<task> ..."` runs a subset of it. `SEEDS`
(default `0`, e.g. `"0 1 2"`) picks the seeds. Each task runs through the one-task script below, once per seed. `GPUS`
gives one worker per GPU, and each worker serves on its own port (`PORT`, `PORT+1`, ...). Then
`vwam/eval/summarize_results.py` runs RoboDojo's summarizer over the output dir and writes `<output dir>/results.txt`:
per task the episodes run (over the seeds), the success rate and the score, then the suite means of the mode, each per
seed and, with several seeds, their mean (sample std), and a line naming the tasks that do not have all their episodes
yet. RoboDojo's own tables go to `<output dir>/eval_result/RoboDojo/_summary.md`. Each task's console output is in
`<output dir>/_logs/`. Running again on the same output dir resumes every task. Ctrl-C or a TERM stops every worker
with its servers and simulators.

### 3. One task

```bash
ROBODOJO_CHECKOUT=<RoboDojo dir> \
  bash vwam/eval/eval_robodojo_task.sh <eval-minimal run dir>/checkpoints/iter_000060000 <output dir> stack_bowls
```

One GPU per task (`CUDA_VISIBLE_DEVICES`, one index): the policy server, the adapter and the simulator run on it, the
simulator with up to `NUM_ENVS` episodes at a time ([Several environments per GPU](#several-environments-per-gpu)). The
episodes go where RoboDojo puts them, under `<output dir>/eval_result/RoboDojo/<task>/Cosmos3/arx_x5/`, in
`<seed>_ckpt_name=<iter>,action_type=joint/seed<seed>/` for each seed of `SEEDS`, run one after another
(`_result.json` and the camera videos). RoboDojo writes `eval_result/`
under its working directory, so the client runs in `<output dir>/<task>/ws/` (`ws_envs<N>/` with N environments), a
directory of links to the checkout whose `eval_result` points at `<output dir>/eval_result`. `<output dir>/<task>/` also gets `server.log`, `rollout.log`
(the adapter and the simulator), `server_info.json` (the server's `/info`) and `first_canvas.png` (the first request's
T-stack). If the run's `config.yaml` names a VAE path from another machine, set `C3_VAE_PATH` to this machine's
`Wan2.2_VAE.pth`.
`ROBODOJO_ENV` names RoboDojo's conda env (default `RoboDojo`).

RoboDojo resumes each seed from its own manifest (the run id is fixed per seed, `seed<seed>`); a seed with all its
episodes is not run again, and a task with all its episodes at every seed starts no server
(`<output dir>/<task>/vwam_task_done.txt` records it). So that a resume never mixes two configurations, the script
records what produced a task in `<output dir>/<task>/vwam_eval_provenance.txt` once the server is up, as the RoboCasa
script does: the checkpoint and the hashes of its manifest and config, the training image augmentation and state prefix
read from that config, the server flags, the VAE path, the task settings (the seeds included: a resume needs the same
`SEEDS`), and the revision and uncommitted changes of this repository, the RoboDojo checkout and its XPolicyLab. It
refuses to resume under any other configuration, or into a task that holds episodes without that record. The
checkpoint, config and port come only from the script's own arguments and env; `C3_SERVER_ARGS` may not set them.
`PORT` must be free, and the rollout starts only after this task's own server answers `/info` with this task's config;
the client runs in the background (its output in `rollout.log`) and is stopped, with every process it started, when the
server dies, and by the [watchdogs](#watchdogs) on a GPU out-of-memory line, a CUDA error line or a stall. After a
GPU out-of-memory line at more than one environment the task resumes by itself at one environment fewer.

Check in `server.log` that the run was served as intended:

- `[COSMOS3-SERVE] weights=ema as net.* from <source checkpoint>`
- `[COSMOS3-SERVE] image_aug=none: views served as captured` (the recipe's colour jitter acts in training only; a
  `VWAM_IMAGE_AUG=moderate_allview` run: `image_aug=moderate_allview: centred 0.9-area crop on every view before the
  T-stack (the adapter's)`)
- `[action-server] state-prefix ENABLED: dim=14 normalization=meanstd stats=<...>/robodojo_lerobot_state_stats.json`
- `[SERVE-SHIFT] video grid shift 3 from the training shift of bucket '256'; ...`
- `Using sampler: UniPC (shift=3.0, num_steps=10)`

and in `rollout.log` the adapter's line: `[Cosmos3] server ...: domain=robodojo chunk=32 exec=10 state_prefix=True
num_steps=10 guidance=1.0 shift_video=3.0 fps=25 json_prompt=True image_aug=none: ...`.

### 4. Layout repair: the same scenes for every model

**Why.** A RoboDojo episode is not a random scene. A task of n episodes reads fixed layout files in order
(`Eval_Layout/.../<task>_<i>.json`, i = 0, 1, 2, ...). When the simulator cannot use a layout it takes the next unused
one without saying so, and the task still ends with n episodes, on a different set of scenes. That happens when

- RoboDojo's stability check at the start of a scene rejects it (`Unstable envs: [..]` in `rollout.log`: the objects
  did not come to rest);
- a task with an opponent declares the episode invalid: in `play_tic_tac_toe` and `make_kong` a scripted second arm
  makes its own moves, and when one of them fails (often because the policy's arm is in the way) RoboDojo drops the
  episode as *Unstable*. It is not counted as a failure; another scene takes its place;
- the physics engine breaks an environment (`[PhysX] broken envs=.. -> abandon seeds=[..]`), or a round dies without a
  record.

Two models are then scored on different scenes. Over 50 finished compact evaluations, 5 of the 28 tasks skipped
layouts and an evaluation differed from the plain list by 9.7 scenes on average (of 1,100).

**What you get.**

1. *Every task holds its n episodes* (50; 25 for a generalization task). Always: an evaluation is not marked before.
2. *As many of them as possible are the task's fixed list*: the first n layout ids that are not in
   `vwam/eval/robodojo_layout_exclude.json`. Best effort: at most 5 rounds per task (`--max-round`); what is still
   missing after that is named in the marker.
3. *Nothing is deleted.* An episode that is replaced is moved, with its videos, to
   `<output dir>/eval_result/RoboDojo/<task>/Cosmos3/arx_x5/<seed>_.../seed<seed>/_quarantine_layout/`.

What it costs: on one finished evaluation 15 scenes were missing (1 in `deposit_coin`, 4 in `fill_egg_holder`, 10 in
`play_tic_tac_toe`), all 15 got their episode in the first round, in 69 minutes on one L40S.

**Run it.** One command, with the arguments and env of step 2. It can be the first command on a new output dir (it
evaluates every task first) or the next one on a finished evaluation:

```bash
ROBODOJO_CHECKOUT=<RoboDojo dir> GPUS="0 1 2 3" \
  bash vwam/eval/eval_robodojo_repair.sh <eval-minimal run dir>/checkpoints/iter_000060000 <output dir>
```

The evaluation is complete when `<output dir>/layout_clean.marker` exists; `results.txt` is written right after it.
This is the standard way to finish a RoboDojo evaluation: a number is reported only from an output dir that has the
marker.
Every task ends with its n episodes, and nothing loops or waits for a person: when a task's run does not finish the
script names the task and exits 1 (the same command again resumes it), and a task that cannot be filled is closed at
n by the zero fill (below). With one process per task (one cluster job and
GPU per task), give every process the same `MODE` / `TASKS` and its own `ONLY="<task>"`: each one repairs its own
task, and the marker, which covers the whole task list, is written by the process that closes the last task.

The same by hand:

```bash
python vwam/eval/robodojo_layout_repair.py scan <output dir>                      # read only: one line per task that needs something
python vwam/eval/robodojo_layout_repair.py prepare <output dir> <task> --apply    # a task that scan calls "repair" or "fill"
bash vwam/eval/eval_robodojo_task.sh <checkpoint dir> <output dir> <task>         # it resumes with the scenes it lacks
#   ... these three lines again until scan shows no "repair" and no "fill"
python vwam/eval/robodojo_layout_repair.py mark <output dir> $(grep -v '^#' vwam/eval/tasks_robodojo_compact.txt)
bash vwam/eval/eval_robodojo.sh <checkpoint dir> <output dir>                     # starts nothing, writes results.txt
```

`prepare` without `--apply` only prints what it would do. With several seeds pass `--seed S` and repair each seed; the
marker holds one line per seed. `mark` takes the task list of the evaluation (any subset you evaluated).

**What `scan` (and `status <output dir> [<task> ...]`, one `<task> <status>` line each) says.**

| Status | The task | What to do |
|---|---|---|
| `ok` (no `TASK` line) | holds exactly its fixed list | nothing |
| `repair` | holds n episodes, some on replacement scenes | `prepare --apply`, run the task again |
| `fill` | holds fewer than n episodes: it ran out of scenes (below) | `prepare --apply`, run the task again, as often as it takes |
| `repairing` | is prepared and its run has not finished | run the task again (it resumes) |
| `trim` | holds its fixed list and extra episodes | `robodojo_layout_repair.py trim <output dir> <task> --apply` |
| `stuck` | holds n episodes; some listed scenes gave no episode in 5 rounds, their replacements stay | nothing: it is closed, the marker names the scenes |
| `zerofill` | holds fewer than n, and 3 fill rounds in a row added none | `robodojo_layout_repair.py zerofill <output dir> <task> --apply`: closed at n, nothing to run (below) |

`prepare` on a `repair` task moves one replacement episode per missing scene aside, rewrites `_result.json` without
them and writes RoboDojo's resume manifest, so the next run starts with the missing scenes; the excluded layouts are
the manifest's `abandoned_layout_ids` and are never run. The run resumes under the task's own provenance record.

**Running out of scenes (`fill`).** RoboDojo ends a run (`No more seeds to run, exiting.`) when it has no unused
layout left: `play_tic_tac_toe` has 75 layouts for 50 episodes. A policy whose episodes are dropped faster than that
(measured: 26 to 37 of 75, 40 to 49 episodes recorded) leaves the task short. `eval_robodojo_task.sh` then finishes the
task with what it recorded (`vwam_task_done.txt`: `complete <time>: layout pool exhausted, 46/50 episodes; ...`) and
does not start it from zero again. `prepare` on such a task moves nothing aside: RoboDojo runs every layout that is
neither recorded nor excluded, so the resumed run goes through the scenes without an episode, the missing listed ones
first, until the task holds n. These fill rounds are not counted in the 5 rounds. Once the task holds n it is an
ordinary `repair` task.

**The count has no exception (`zerofill`).** A task is never closed short of n (50; 25 for a generalization task) and
never left open. When 3 fill rounds in a row add no episode, every scene without an episode has been run three more
times and none gave a valid one; the task is then closed at n:

- the n − recorded missing slots become forced records with score 0 and success false, marked `"forced_zero": true`
  with the reason, on the listed layouts that still have no episode, in id order;
- `_result.json` is rewritten over n records, so the task's score is the sum of its real scores divided by n (the
  summary reads that file); no real record changes, and the file from before is kept in `seed<S>/_forced_zero/<time>/`;
- the task is closed from then on: `ok`, or `stuck` when listed scenes are still held by replacement episodes (no
  repair round moves a real replacement aside for a scene that gave nothing);
- one line is printed, and the marker names the task (`forced_zero=<task>:<count>`, `partial_tasks ...,forced:<count>`):

```
WARN <output dir name> play_tic_tac_toe: 25/50 episodes after 3 fill rounds, the last 3 in a row added none: closed at 50 with 25 forced zero-score episodes on layouts [0, 2, ...]
```

This is the one place where the scoring is not RoboDojo's: RoboDojo drops an invalid (Unstable) episode from the
score, and only in this terminal case the slots that could never be filled count as 0. No evaluation so far has had
even one empty fill round (the worst case measured reached n in its first fill round), so no existing number changes.

**The marker.**

```
layout-repair protocol=v2.1 seed=0 verified 2026-11-22T14:13:37Z tasks=28 task_set=compact episodes=1100 recorded=1100 repaired_layouts=21 repair_tries=40 layout_mismatch=10 partial_tasks=play_tic_tac_toe(listed:40,replacement:10,pool,fill:3) excluded=fill_egg_holder:9+10+39+49 not_repaired=play_tic_tac_toe(18+20+22+23+33+34+42+43+46+49)
```

| Field | |
|---|---|
| `protocol` | the name of the exclude list in use |
| `tasks`, `task_set` | how many tasks, and which: `compact`, `full` or `subset(<task>+...)` |
| `episodes`, `recorded` | the nominal count (n summed) and the episodes held (forced zero-score records included); equal in every marker |
| `repaired_layouts`, `repair_tries` | listed scenes that got their episode in a later round, and the scenes run again |
| `layout_mismatch`, `not_repaired` | listed scenes without an episode after the last round (0 and `none`: every task holds exactly its fixed list) |
| `partial_tasks` | each task that is `stuck` or needed fill rounds: its episodes on the fixed list / on replacement scenes, `pool`, the fill rounds and the forced zero-score records (`forced:<count>`) |
| `forced_zero` | `<task>:<count>` for each task closed by the zero fill; `none` in every marker so far (a marker written before this field has none either) |
| `excluded` | the excluded layouts |

Two numbers are on the same scenes when both evaluations have a marker with `layout_mismatch=0` and the same
`protocol`; with a mismatch, compare on the scenes both recorded.

**The exclude list.** `vwam/eval/robodojo_layout_exclude.json` holds layouts that the stability check rejects for
practically every model, so that no evaluation spends its rounds on them: `fill_egg_holder` 9, 39, 49 (no episode in
48, 48 and 50 of 50 evaluations) and 10 (rejected in the first run and in all 5 rounds in 8 of 11 evaluations). To
add one, measure first: over finished evaluations of several models, count how often the layout ends in
`not_repaired`; add it only when that is nearly always, and never for a layout that fails for one model family (that
is the model, not the scene). A new list is a new set of scenes: give it a new `"_protocol"` name and keep the previous
list as its own file. Every command refuses an output dir whose marker names another protocol than the list in use,
so a finished evaluation is never repaired again against a newer list (`--exclude-file` selects its list).

**Limits.**

- Measured on the 28 tasks of the compact list (generalization standard, precision, long-horizon). The other tasks of
  the full list and the `_random` tasks were not surveyed: their exclude list and pool sizes are unknown.
- RoboDojo's scoring is not changed, with the one exception of the zero fill above: a dropped (Unstable) episode is
  not a failure, here or anywhere else in this repository. A policy that disturbs the opponent is therefore scored on its valid attempts only, and the fill rounds
  give it more attempts (measured for one model: counting the dropped episodes of its first run as zero would lower
  its `play_tic_tac_toe` score from 52 to 38 and its Avg.-3 by 0.7). So for the two tasks with an opponent
  (`play_tic_tac_toe`, `make_kong`), when two models are compared, the number of episodes dropped in each one's first
  run (the last `Unstable nums:` of the first run in the task's `rollout.log`) is read next to the score.
- A number evaluated before this procedure is on a slightly different set of scenes (9.7 of 1,100 on average; on one
  evaluation the repair moved Avg.-3 by 0.09). Such numbers are kept as they are and are not re-evaluated; when one of
  them is compared with a marked evaluation, the comparison is made on the scenes both recorded.
- It makes two evaluations run the same scenes; it does not make them equal (the policy's sampling and the simulator
  are not deterministic).
- A task closed by the zero fill is scored partly on forced zeros, which RoboDojo itself would not count: read
  `forced_zero` in the marker before comparing that task between two models.
- Only seed 0 has been exercised.

**Compatibility with existing markers.** A marker with `protocol=v2` was written with the exclude list of
`vwam/eval/robodojo_layout_exclude_v2.json` (without `fill_egg_holder` 10) and has no `task_set`, `recorded` or
`partial_tasks`; pass that file with `--exclude-file` to scan such an evaluation. Its `fill_egg_holder` list shares 49
or all 50 scenes with the current one (50 when its layout 10 ended in `not_repaired`). A marker with `protocol=v1.1`
comes from an earlier tool outside this repository that repaired physics faults and lost rounds only.

### This branch's recipe: video then action

A run of this branch's recipe, `vwam/configs/release_2026_11_no_long_video_robodojo.yaml` (the 2026-11 release without
the longer future video), trained the action on its own noise level (the independent action schedule), as a run of the
2026-11 release recipe it is cut from (`vwam/configs/release_2026_11_robodojo.yaml`) did, so either is served with the
video-then-action sampler: the video 2 steps on the joint sampler, then the
action 10 steps alone on the K/V of the last video step. Every step, argument and env above stays the same; add
`C3_VIDEO_THEN_ACTION=2:10`:

```bash
C3_VIDEO_THEN_ACTION=2:10 ROBODOJO_CHECKOUT=<RoboDojo dir> GPUS="0 1 2 3" \
  bash vwam/eval/eval_robodojo_repair.sh <eval-minimal run dir>/checkpoints/iter_000060000 <output dir>
```

- The server gets `--num-steps 2 --action-after-video-steps 10` in place of `--num-steps 10`. The video steps are the
  joint sampler's UniPC steps at the training shift (3 at 256); the ActionDiT is not computed during them, and its 10
  steps then integrate from fresh seeded noise on the grid of the run's own `shift_action` (5), Euler, as in training
  under the independent schedule. The clip (9 frames for this branch's recipe, 17 for the release's), the visibility
  window (none for this branch's recipe) and the 30 blocks come with the run's config.yaml.
- The script refuses it for a run whose config.yaml does not say `independent_action_schedule: true`, and refuses
  `--num-steps`, `--action-after-video-steps` and `--action-prefill-steps` in `C3_SERVER_ARGS` with it. The flags are in
  the provenance record, so a task is never resumed under the other sampler.
- `server.log` says `[SERVE-SHIFT] video grid shift 3 from the training shift of bucket '256'; action-only grid shift 5
  from the training shift_action (independent action schedule)` and `[action-server] action-after-video: video on the
  JOINT sampler for --num-steps=2 ...`; `rollout.log`'s adapter line says `num_steps=2`.
- The RoboTwin 2.0 scripts take the same variable, for a RoboTwin run trained with the independent schedule.

### Serving rules

- The RoboCasa rules on the joint sampler, the action-only paths and the padded action dims hold here too (RoboDojo:
  14 real of 64).
- The request is the training contract of `robodojo_lerobot_dataset.py`: the three 640x480 views in the `t320` T-stack
  (the head view 256x192 on top, the left and right wrists 128x128 underneath, 320x256), the JSON prompt with the
  loader's view sentence at the dataset's 25 fps, domain `robodojo`. The adapter composes the T-stack in numpy
  (`cosmos3_io.py`) with the training's bilinear resize and its truncation to uint8; against the torch path a pixel
  can differ by one level (`cosmos3_io_test.py` measures it).
- A checkpoint trained with FRED's image augmentation (the run's config.yaml says `image_aug: moderate_allview`;
  `VWAM_IMAGE_AUG=moderate_allview`) is served the way FRED serves one: every view gets a centred crop of 0.9 of its
  area, resized back, before the T-stack (`image_aug.apply_cosmos_image_aug_eval`). The adapter has no torch, so it
  computes the crop in numpy with the same bilinear taps; against the torch function at most 6 values of a 640x480 or
  320x240 view differ, by one level. A checkpoint trained without it (no `image_aug`, or `image_color_jitter`, the
  recipes' default, which acts in training only) is served with the views as captured. `server.log` and the provenance
  record say which.
- A run trained with `state_prefix: true` (both recipes) is served with the state stats, and `/info` says
  `state_prefix`: the adapter sends the raw 14-D joint state with every request (left arm 6, left gripper, right arm 6,
  right gripper, the order of the dataset's `observation.state`), and the server normalizes it into the clean prefix
  row. A run trained without it is served without the stats, and the adapter sends no state.
- The video clip of a request is the training clip: the server takes its length from `video_chunk_length` in the run's
  config.yaml (the action chunk when the key is absent), so a run trained with a longer future video
  (`VWAM_VIDEO_CHUNK_LENGTH=64`) is served with its 17-frame clip, the current frame repeated in every frame slot as
  for the 9-frame one. `--video-chunk-length` is a guard: the server refuses to start unless it equals that value.
- The server returns the denormalized 32 × 14 absolute-joint chunk; the adapter hands the first 10 to RoboDojo's loop,
  one per env step, and the next request starts from the newest observation. With several environments each one's
  request is built as for one, and the server samples it as it would alone ([Several environments per
  GPU](#several-environments-per-gpu)).

## RoboTwin 2.0

The rule every Video-WAM RoboTwin 2.0 number follows:

| | |
|---|---|
| Weights | EMA (`net_ema`), served from an eval-minimal copy |
| Sampler | joint, 10 steps: video 10 + action 10 (UniPC at the training shift, 3 at 256) |
| CFG | off (guidance 1.0) |
| Precision | bf16 |
| Actions | 24 of each 48-step chunk executed, then the next request from the newest observation |
| Benchmark | RoboTwin 2.0's evaluator (`ea8b211`) through XPolicyLab: the 50 tasks in `vwam/eval/tasks_robotwin.txt`, easy = `demo_clean` with seen instructions, hard = `demo_randomized` with unseen instructions, `TEST_NUM` trials each (RoboTwin's expert-checked seeds from 100000), one server and one simulator process per task (`WORKERS=1`) |
| Score | success rate per task and setting; Easy and Hard are the means over the 50 tasks, Avg. = (Easy + Hard) / 2 |

This repository's default is 50 trials per task (`TEST_NUM=25`: 25 easy + 25 hard); RoboTwin's official protocol is 200
(100 + 100), `TEST_NUM=100`.

### Setup (once)

The client side is RoboTwin's evaluation code, unchanged: its SAPIEN evaluator, seed stream, expert check, step limits,
instructions and result files. It needs a RoboTwin checkout at `ea8b211` with its XPolicyLab submodule (`fa431ec`), its
conda env, its assets, `conda` on the `PATH`, and the adapter's venv and link as for RoboDojo:

```bash
git clone --recurse-submodules https://github.com/RoboTwin-Platform/RoboTwin.git <RoboTwin dir> && cd <RoboTwin dir>
git checkout ea8b211 && git submodule update --init XPolicyLab
conda create -n RoboTwin python=3.10 -y && conda activate RoboTwin
bash scripts/_install.sh                  # its requirements (NumPy 1.26.4: SAPIEN needs the 1.x ABI), patches, XPolicyLab
git submodule update --init XPolicyLab    # _install.sh moves XPolicyLab to its latest main: back to the pinned commit
bash scripts/_download_assets.sh          # assets/ (about 15 GB) and the embodiment config paths
uv venv --python 3.11 XPolicyLab/.venv && uv pip install --python XPolicyLab/.venv/bin/python -e XPolicyLab
ln -s <this repository>/vwam/eval/xpl/Cosmos3 XPolicyLab/policy/Cosmos3
```

### 1. EMA copy

As for RoboCasa (step 1), from the RoboTwin run.

### 2. Every task

```bash
ROBOTWIN_CHECKOUT=<RoboTwin dir> GPUS="0 1 2 3" \
  bash vwam/eval/eval_robotwin.sh <eval-minimal run dir>/checkpoints/iter_000060000 <output dir>
```

Each task of `vwam/eval/tasks_robotwin.txt` (or `TASKS="<task> ..."`) runs through the one-task script below, one
worker per GPU, each on its own port. `<output dir>/results.txt` gets each task's easy and hard success rate, Easy, Hard
and Avg., and a line naming the tasks that miss a setting. Each task's console output is in `<output dir>/_logs/`.
Running again on the same output dir resumes every task. Ctrl-C or a TERM stops every worker with its servers and
simulators.

### 3. One task

```bash
ROBOTWIN_CHECKOUT=<RoboTwin dir> \
  bash vwam/eval/eval_robotwin_task.sh <eval-minimal run dir>/checkpoints/iter_000060000 <output dir> adjust_bottle
```

One GPU per task, as for RoboDojo. The task runs easy then hard, `TEST_NUM` trials each (default 25; official 100);
`RT_ENV` names RoboTwin's conda env (default `RoboTwin`). `WORKERS` (default 1) runs RoboTwin's batch evaluator with
that many simulator processes ([Several environments per GPU](#several-environments-per-gpu)). Each setting's result goes where RoboTwin puts it,
`<output dir>/eval_result/<task>/Cosmos3/<demo_clean|demo_randomized>/<iter>/<timestamp>/` (`_result.txt`, its last
line the success rate, and the episode videos), from a per-task working directory as for RoboDojo. RoboTwin writes
`_result.txt` after a setting's last trial: a setting that has one is not run again (`vwam_done_<setting>.txt` in
`<output dir>/<task>/` records it), and an interrupted setting runs again from its first trial. `<output dir>/<task>/`
gets `server.log`, `rollout_<setting>.log`, `server_info.json`, `first_canvas.png` and the provenance record, with the
same rules as for RoboDojo (the RoboTwin checkout and its XPolicyLab in place of RoboDojo's).

`server.log` shows the same lines as for RoboDojo, with `robotwin_lerobot_state_stats.json`; the adapter's line in
`rollout_<setting>.log` reads `domain=aloha_agilex chunk=48 exec=24 ... fps=15`.

### Serving rules

- The RoboDojo rules hold, with RoboTwin's numbers: the RoboTwin loader inherits the RoboDojo contract (the `t320`
  T-stack, the view sentence, the 14-D absolute joints and the state prefix) with its own stats
  (`robotwin_lerobot_stats.json`, `robotwin_lerobot_state_stats.json`), 15 fps and domain `aloha_agilex`. The
  evaluator renders the views at the dataset's 320x240: the head view is resized 1.25x down and the wrists are
  stretched to 128x128, as in training.
- The crop and the state prefix follow the run's config.yaml as for RoboDojo.
- The server returns the 48 × 14 chunk; the adapter hands the first 24 to RoboTwin's loop. XPolicyLab's action profile
  is `arx_x5`, which RoboTwin pairs with its aloha-agilex layout (14-D, two 6-joint arms and two grippers); the
  simulated robot comes from the task config.

## Several environments per GPU

A task's policy server holds the GPU memory of one model but is idle while the simulator renders, and at one environment
per GPU the simulator takes most of a task's time. Both benchmarks can therefore run several environments against the
task's one server:

- **RoboDojo**, `NUM_ENVS`: the task's one Isaac Sim instance runs `NUM_ENVS` episodes at a time (RoboDojo's batched
  loop: a round of `NUM_ENVS` layouts, all reset together, a finished env waiting for the round to end). `_random`
  tasks always run one: their clutter takes GPU memory per environment at every round. A task starts at as many as its
  measured one-environment peak leaves room for ([RoboDojo on a 48 GB GPU](#robodojo-on-a-48-gb-gpu)) and runs one
  fewer after each GPU out-of-memory line ([Watchdogs](#watchdogs)).
- **RoboTwin 2.0**, `WORKERS`: RoboTwin's batch evaluator runs `WORKERS` SAPIEN processes on the task's GPU, each its own
  client of the adapter.

The adapter builds every environment's request exactly as it does for one (the same T-stack, state and prompt) and
sends one `/predict` per environment, one after another, or all of them in one `/predict_batch` when the server's
`/info` says `predict_batch`. This repository's server does (`UPSTREAM.md`, P11): it samples each item of a batch as
`/predict` samples a request, with its own seed from the per-request stream, its own noise generators and the same
shifts.

### Knobs and defaults

| Env | Default | |
|---|---|---|
| `NUM_ENVS` | 4 | RoboDojo: episodes at a time per task; `_random` tasks 1; `NUM_ENVS=1` is the one-env path |
| `MAX_ENVS` | 5 | RoboDojo: a larger `NUM_ENVS` is refused (the most measured next to the server on a 48 GB GPU); raise it on a larger GPU |
| `AUTO_ENVS` | 1 | RoboDojo: on a GPU out-of-memory line at N > 1 environments the task resumes at N - 1, down to 1; 0 = the task fails, to be run again with a smaller `NUM_ENVS` |
| `ENVS_TABLE` | `vwam/eval/robodojo_gpu_peak_mib.txt` | RoboDojo: each task's measured one-environment peak; a task starts at the most environments up to `NUM_ENVS` that the rule below allows, a task not in the table at `NUM_ENVS`; empty = no table |
| `ENV_MIB_LIMIT` | 44600 | RoboDojo: the predicted peak (MiB) a task's starting env count must stay at or under; raise it on a larger GPU |
| `ENV_MIB_PER_ENV` | 740 | RoboDojo: the MiB each further environment adds to the one-environment peak in that prediction |
| `WORKERS` | 1 | RoboTwin 2.0: simulator processes per task; 2 does not fit a 48 GB GPU (below) |
| `STALL_MIN` | 45 | both: minutes without a progress line before the watchdog stops a task; 0 = off |
| `COSMOS3_PREDICT_BATCH` | 1 | the adapter: 0 = one `/predict` per environment even when the server offers `/predict_batch` |

The script defaults are set in one place, the block at the top of `vwam/eval/_xpl_task_common.sh` (`DEFAULT_NUM_ENVS`,
`DEFAULT_MAX_ENVS`, `DEFAULT_WORKERS`, `DEFAULT_STALL_MIN`, `DEFAULT_AUTO_ENVS`, `DEFAULT_ENVS_TABLE`,
`DEFAULT_ENV_MIB_LIMIT`, `DEFAULT_ENV_MIB_PER_ENV`).

### Measured

Measured on 2026-11-03 on 48 GB L40S GPUs (one GPU per task; the policy server and the simulator share it), with the
RoboDojo and RoboTwin 2.0 reference checkpoints served by the 10-step joint sampler. Every configuration ran the same
episodes with the same seeds. "Agreement" is the share of episodes whose outcome matches a one-environment run of the same
episode; two one-environment runs of the same task agree on only 0.91 (RoboDojo) / 0.81 (RoboTwin) of their episodes, so
a configuration whose agreement sits at that level is indistinguishable from the one-environment protocol.

RoboDojo: `put_bottles_into_dustbin`, `insert_tubes` (seed 0), `stack_bowls`, `fold_clothes` (seeds 0 and 1); 50
episodes per task and configuration, 200 in all.

| Configuration | Episodes per hour (per task, pooled) | Speed-up | GPU-hours per episode | Success (200 episodes) | Agreement with the two one-env runs | Peak GPU memory |
|---|---|---|---|---|---|---|
| 1 environment (reference, run twice) | 20.9 / 20.9 | 1.00 | 0.048 | 0.170 / 0.165 | 0.91 (between the two runs) | 41.5-42.7 GB |
| 4 environments, one `/predict` per environment | 28.5 | 1.36 | 0.035 | 0.140 | 0.87 / 0.88 | 43.3-43.7 GB |
| 4 environments, `/predict_batch` | 37.4 | 1.79 | 0.027 | 0.165 | 0.89 / 0.90 | 43.5-44.0 GB |
| 6 environments, `/predict_batch` | 39.2 | 1.88 | 0.026 | 0.175 | 0.91 / 0.89 | 44.6-45.2 GB |

Per task the picture is the same: on `put_bottles_into_dustbin`, the only task of the four with a success rate far from
zero, the two one-environment runs scored 0.64 and 0.58 (agreement 0.70) and the batched 4- and 6-environment runs
0.58 and 0.62 (agreement 0.66-0.76 with either run); the serial 4-environment run scored 0.50 (agreement 0.54 / 0.64).
Batched requests cost about 0.6 GB of GPU memory per extra environment next to the 41.5-42.7 GB of the one-environment
cells; the sixth environment buys 5 % over four at 45 GB, inside 1 GB of the card, so four is the default and six is
only for tasks whose one-environment peak leaves the room (table below).

RoboTwin 2.0: `adjust_bottle`, `turn_switch`, 25 trials per setting (clean and randomized), the same seeds.

| Configuration | Trials per hour (per task) | Success (100 trials) | Agreement with the two one-worker runs | Peak GPU memory | Outcome |
|---|---|---|---|---|---|
| 1 worker (reference, run twice) | 66.5 / 68.1 | 0.53 / 0.54 | 0.81 (between the two runs) | 41.5 GB | complete |
| 2 workers | 116-146 while running | (0.73 on the surviving trials) | 0.73-0.76 | 44.7-45.5 GB | both tasks stopped by the OOM watchdog in the randomized setting: SAPIEN's denoiser (OIDN) ran out of memory, which degrades the renders without a simulator error, so the surviving trials are not comparable |

So the defaults are four RoboDojo environments with batched requests (one `/predict` per environment when the server
has no `/predict_batch`) and one RoboTwin worker.

Per configuration: the wall-clock time of a task, the GPU-hours per episode (one GPU per task), the success rate (and
RoboDojo's score) against the one-environment reference, and the share of episodes whose outcome agrees with a
one-environment rerun of the same task (two one-environment runs agree on only part of their episodes, so this is the
noise floor the comparison is read against).

### What stays the same

- RoboDojo: the episodes are the task's layouts in RoboDojo's order, recorded by layout index in `_result.json`
  whatever the env count; RoboDojo's summarizer reads them as before. `NUM_ENVS` is not part of the provenance record, so a task stopped
  at one env count resumes at another.
- RoboTwin 2.0 with `WORKERS` > 1: the trials are the first `TEST_NUM` expert-checked seeds in the order the workers
  finish them, so up to `WORKERS - 1` of them differ from one worker's. The batch evaluator writes `_result.txt` even
  when fewer trials finished; the task script then renames it `_result.txt.incomplete` and fails the setting.

### RoboDojo: how the env count reaches the simulator

RoboDojo's client reads `num_envs` from `./env_cfg/sim/<sim>.yml` (`scene.num_envs`) in its working directory and
`eval_batch` from `<root>/XPolicyLab/policy/Cosmos3/deploy.yml`, `<root>` being the parent of the `env` package it
imports; `eval_batch: false` forces one env. With N > 1 environments the task runs in `<output dir>/<task>/ws_envs<N>/`,
whose `env/`, `env_cfg/`, `env_cfg/sim/`, `XPolicyLab/`, `XPolicyLab/policy/` and adapter directory are real
directories of links with their own copies of the sim configs (`num_envs: <N>`) and of `deploy.yml` (`eval_batch:
true`); `rollout.log` names both edits. The checkout and the adapter's own `deploy.yml` (`eval_batch: false`) are not
changed.

### RoboDojo on a 48 GB GPU

The task's policy server and its simulator share the GPU. With one env, the GPU's peak memory (`nvidia-smi
memory.used`) was 41.5 to 44.3 GB per task on a 48 GB L40S (46,068 MiB visible): the largest reading over seven
checkpoints of one model size, which agreed within 0.5 GB. Each further env adds 0.52 to 0.73 GB. Past the GPU's memory
Isaac Sim logs Vulkan `ERROR_OUT_OF_DEVICE_MEMORY` and then hangs. On the tasks other than `_random`, readings up to
44,669 MiB never ran out of memory, while `pour_by_language` at 3 envs (44,761 MiB predicted) did, twice. The `_random`
tasks allocate per round: `arrange_largest_number_random` hung at 2 envs (44,450 MiB read) while `stack_bowls_random`
lasted at 3 (45,137 MiB), so no margin holds for them. The rule:

    envs(task) = the largest N <= NUM_ENVS with  peak_1env(task) + 740 MiB x (N - 1) <= 44,600 MiB;  _random tasks: 1

44,600 MiB sits under the highest reading that never ran out of memory (44,669 MiB) and under the first that did
(44,761 MiB); a task that runs out of memory all the same resumes at one environment fewer by itself
([Watchdogs](#watchdogs)). The task script applies the rule: it reads `peak_1env` from
`vwam/eval/robodojo_gpu_peak_mib.txt` (`ENVS_TABLE`; the same numbers as the table below) and picks each task's count
itself, so one call over the whole list runs every task at its own count; a task not in the file starts at
`NUM_ENVS`. `ENV_MIB_LIMIT` and `ENV_MIB_PER_ENV` are the rule's two numbers, and `ENVS_TABLE=` (empty) turns it off.
Each task's log names its count and the peak it came from.

With the default `NUM_ENVS=4` that gives, for the compact list: 4 envs for 23 tasks and 3 for 5 (`build_tower
classify_objects fill_egg_holder fold_clothes pour_liquid_into_cup`). The other tasks of the full list: 4 envs
`align_blocks classify_objects_by_language cover_blocks press_by_number stack_blocks_by_language store_tools_in_toolbox
swap_T swap_blocks`; 3 envs `general_pickup imitate_sorting_sequence solve_equation`; 2 envs
`match_and_pick_from_conveyor pour_by_language`; 1 env `pick_from_conveyor_by_image` and the 12 `_random` tasks.

<details>
<summary>Per-task one-env peak on a 48 GB L40S, and the envs that fit</summary>

| Task | Peak, 1 env (MiB) | Envs | Compact list |
|---|---|---|---|
| `align_blocks` | 41,497 | 4 |  |
| `arrange_largest_number` | 42,181 | 4 | yes |
| `build_tower` | 42,469 | 3 | yes |
| `classify_objects` | 42,871 | 3 | yes |
| `classify_objects_by_language` | 42,318 | 4 |  |
| `cover_blocks` | 41,841 | 4 |  |
| `deposit_coin` | 41,941 | 4 | yes |
| `fasten_screws` | 42,157 | 4 | yes |
| `fill_egg_holder` | 42,570 | 3 | yes |
| `fill_pen_holder` | 41,637 | 4 | yes |
| `fold_clothes` | 42,975 | 3 | yes |
| `general_pickup` | 42,835 | 3 |  |
| `hang_mugs` | 41,854 | 4 | yes |
| `imitate_sorting_sequence` | 42,566 | 3 |  |
| `insert_key` | 42,007 | 4 | yes |
| `insert_tubes` | 41,891 | 4 | yes |
| `make_kong` | 41,650 | 4 | yes |
| `make_toast` | 42,046 | 4 | yes |
| `match_and_pick_from_conveyor` | 43,583 | 2 |  |
| `organize_table` | 42,273 | 4 | yes |
| `pack_objects_into_box` | 42,287 | 4 | yes |
| `pick_from_conveyor_by_image` | 43,893 | 1 |  |
| `play_Xylophone` | 41,688 | 4 | yes |
| `play_stacking_toy` | 42,111 | 4 | yes |
| `play_tic_tac_toe` | 41,611 | 4 | yes |
| `plug_in_charger` | 41,951 | 4 | yes |
| `pour_balls_into_vase` | 42,109 | 4 | yes |
| `pour_by_language` | 43,281 | 2 |  |
| `pour_liquid_into_cup` | 42,933 | 3 | yes |
| `press_by_number` | 41,702 | 4 |  |
| `push_T` | 41,499 | 4 | yes |
| `put_bottles_into_dustbin` | 42,115 | 4 | yes |
| `solve_equation` | 42,597 | 3 |  |
| `sort_nesting_dolls_by_size` | 42,290 | 4 | yes |
| `stack_blocks` | 41,559 | 4 | yes |
| `stack_blocks_by_language` | 41,546 | 4 |  |
| `stack_bowls` | 41,807 | 4 | yes |
| `store_laptop_and_headphones` | 42,348 | 4 | yes |
| `store_tools_in_toolbox` | 42,127 | 4 |  |
| `swap_T` | 41,506 | 4 |  |
| `swap_blocks` | 41,651 | 4 |  |
| `sweep_blocks` | 41,899 | 4 | yes |
| `arrange_largest_number_random` | 44,028 | 1 |  |
| `fold_clothes_random` | 44,302 | 1 |  |
| `hang_mugs_random` | 43,815 | 1 |  |
| `make_toast_random` | 42,972 | 1 |  |
| `pack_objects_into_box_random` | 43,299 | 1 |  |
| `pour_liquid_into_cup_random` | 44,023 | 1 |  |
| `push_T_random` | 43,053 | 1 |  |
| `sort_nesting_dolls_by_size_random` | 43,858 | 1 |  |
| `stack_blocks_random` | 43,683 | 1 |  |
| `stack_bowls_random` | 42,988 | 1 |  |
| `store_laptop_and_headphones_random` | 43,186 | 1 |  |
| `sweep_blocks_random` | 42,926 | 1 |  |

</details>

On a GPU with more memory raise `ENV_MIB_LIMIT` with it (or set `ENVS_TABLE=`), and `MAX_ENVS` to go past 5.

### RoboTwin 2.0 on a 48 GB GPU

Keep `WORKERS=1`. A second SAPIEN process lifts the GPU past what the renderer's denoiser has left: SAPIEN logs `OIDN
Error: out of memory` in `demo_randomized` and goes on with degraded renders, exiting 0 with a far lower success rate.
The watchdog below stops such a setting and renames any result it wrote; on a larger GPU `WORKERS=2` runs the batch
evaluator.

### Watchdogs

`vwam_client` (`vwam/eval/_xpl_task_common.sh`) appends three kinds of simulator lines to
`<output dir>/<task>/watchdog.log`, after a line naming each rollout, and stops the client, with every process it
started, on any of them. The task fails with a `FATAL` line in its log and in `rollout*.log`, and running it again
resumes it, except after a RoboDojo GPU out-of-memory line at more than one environment, which the task script handles
itself (below).

| Watchdog | Line | Why | What to do |
|---|---|---|---|
| GPU out of memory | `ERROR_OUT_OF_DEVICE_MEMORY`, `OIDN Error: out of memory` | Isaac Sim hangs after it; SAPIEN's renders degrade without an error | RoboDojo at N > 1 environments: nothing; the script waits for the stopped processes to exit (60 s, then KILL), logs `OOM at <N> environments -> resuming at <N-1>` in the task's log, `rollout.log` and `watchdog.log`, and resumes the seed from its finished episodes at N - 1 environments in `ws_envs<N-1>/` (the server is started again only if it died; later seeds stay at N - 1). At 1 environment, or with `AUTO_ENVS=0`, the task fails; run it again with a smaller `NUM_ENVS`. RoboTwin: `WORKERS=1`. A `_result.txt` written by that rollout is renamed `_result.txt.gpu_oom` |
| CUDA error | `Cuda context manager error`, `failed! 700`, `failed with error 700` | a PhysX CUDA error that RoboDojo's own restart does not catch leaves Isaac Sim alive and stepping nothing | run the task again |
| Stall | no progress line for `STALL_MIN` minutes from the client's start or the last one (RoboDojo `Success nums:` per round, RoboTwin `Success rate:` / `batch success:` per trial) | a wedged simulator otherwise holds its GPU until the job's time limit | run the task again; raise `STALL_MIN` for a task whose rounds are slower |
