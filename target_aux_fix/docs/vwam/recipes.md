# Video-WAM recipes

Every Video-WAM run trains a Cosmos3-Nano video model together with a MoT action expert on one of three benchmarks:
RoboCasa GR00T-300 (`robocasa_mg_gr00t_300`), RoboDojo and RoboTwin 2.0. Each benchmark has a launcher body that
defines its recipes as *arms*: `examples/_vwam_robocasa.sh` the Base WAM (MoT) and Base WAM + FRED,
`examples/_vwam_robodojo.sh` the Base WAM (MoT) on RoboDojo, and `examples/_vwam_robotwin.sh` the same arm on RoboTwin
(it sets RoboTwin's data and runs the RoboDojo body). A run is one arm, optionally changed knob by knob, and every run
is a set of overrides on its benchmark's TOML in `examples/toml/sft_config/`
(`action_expert_robocasa_gr00t_latent2_sharedsched_4gpu_b256_16k.toml`,
`action_expert_robodojo_h32_latent2_sharedsched_4gpu_b64_60k.toml`,
`action_expert_robotwin_h48_latent2_sharedsched_4gpu_b64_60k.toml`).
`VWAM_DRY_RUN=1` prints the resolved arm, knobs and overrides without training.

| Recipe | Config | What it is |
|---|---|---|
| Base WAM (MoT), RoboCasa | `vwam/configs/base_wam_robocasa.yaml` | the upstream fork's shared-schedule action-expert run + FRED's image augmentation, on RoboCasa |
| Base WAM + FRED, RoboCasa | `vwam/configs/base_wam_fred_robocasa.yaml` | FRED on top of the Base WAM (MoT), on RoboCasa |
| Base WAM (MoT), RoboDojo | `vwam/configs/base_wam_robodojo.yaml` | the Base WAM (MoT) on RoboDojo's 35 tasks, with RoboDojo's data contract (state prefix included) |
| Base WAM (MoT), RoboTwin 2.0 | `vwam/configs/base_wam_robotwin.yaml` | the RoboDojo recipe on RoboTwin 2.0's 50 tasks, with a 48-action chunk |
| 2026-11 release without the longer future video, RoboDojo (this branch's recipe) | `vwam/configs/release_2026_11_no_long_video_robodojo.yaml` | the RoboDojo Base WAM (MoT) with the shallower ActionDiT and the two sampling [options](#options-on-the-robodojo-arm), the independent action schedule and the detached action K/V; the longer future video and its visibility window stay off, so the clip is the reference's 9 frames, read whole |

```bash
# from the repository root; ROBOCASA_GR00T_ROOT=<robocasa_mg_gr00t_300>
bash vwam/train.sh vwam/configs/base_wam_robocasa.yaml                    # 4 x H200
NPROC_PER_NODE=8 bash vwam/train.sh vwam/configs/base_wam_robocasa.yaml   # 8 x H100, the same global batch
VWAM_ACTION_SCHEDULE=independent RUN_NAME=<name> bash vwam/train.sh vwam/configs/base_wam_robocasa.yaml   # a knob changed
# ROBODOJO_ROOT=<RoboDojo_lerobot_v30_video>, ROBOTWIN_ROOT=<RoboTwin_lerobot_v30>
bash vwam/train.sh vwam/configs/base_wam_robodojo.yaml
bash vwam/train.sh vwam/configs/base_wam_robotwin.yaml
```

A config file names a benchmark (`recipe.benchmark`: `robocasa`, the default, `robodojo` or `robotwin`) and an arm,
spells out every knob of that arm, and gives the plate and paths; `paths.dataset` fills the benchmark's root
(`ROBOCASA_GR00T_ROOT`, `ROBODOJO_ROOT` or `ROBOTWIN_ROOT`). `vwam/train.sh` sets each key's environment variable unless
the caller already set it, and refuses unknown keys and keys that are not knobs of the config's benchmark. It then
runs `examples/launch_vwam_<benchmark>.sh`.

The Cosmos3-Nano base checkpoint and the Wan2.2 VAE are expected under `examples/checkpoints/`
(`BASE_CHECKPOINT_PATH`, `WAN_VAE_PATH` to override; how to fetch them: the README, Download the model and data).
Checkpoints and logs go under `OUTPUT_ROOT` (default `outputs/train`), at
`<OUTPUT_ROOT>/cosmos3_action_expert/action_expert/<RUN_NAME>/`; running the same `RUN_NAME` again resumes from its
latest checkpoint.

## Base WAM (MoT) on RoboCasa

The Base WAM (MoT) is the upstream fork's RoboCasa shared-schedule action-expert setup with three changes, all shared by
the two recipes: the ActionDiT trained from scratch in place of the fork's warm start from the gen tower, FRED's image
augmentation, and the plate, global batch 64 × 60K in place of the fork's 256 × 16K.
Each setting, and where the code sets it:

| Setting | Value | Set in |
|---|---|---|
| Backbone | Cosmos3-Nano-16B: Qwen3-VL-8B based, gen and und towers (15.75B parameters) | `configs/base/experiment/sft/models/nano_model_config.py`; base checkpoint `examples/checkpoints/Cosmos3-Nano` |
| Action model | MoT, every layer: 36 ActionDiT blocks, each reading the K/V of the matching backbone layer (gen and und) | `action_expert_robocasa_gr00t_nano.py`: `num_layers=36`, `layer_mapping="identity"`, `cross_kv_source="gen_und"`, `block_attention="fused"` |
| Size | 0.85B: hidden 1024, FFN 4096, 32 heads (842,616,832 parameters) | same file |
| Init | from scratch: the ActionDiT starts from its own random initialization. `VWAM_INIT=interp_from_gen` warm-starts it from the gen tower instead, once the base checkpoint is loaded, as in [Fast-WAM](https://arxiv.org/abs/2603.16666) ([code](https://github.com/yuantianyuan01/FastWAM), `scripts/preprocess_action_dit_backbone.py`) | `init="scratch"`; warm start: `action_expert/interp_init.py`, `action_expert/model.py` `load_pretrained_model_if_needed` |
| Dropout | none | `dropout=0.0` builds no dropout module |
| Attention | one-way coupling (video → action): the action tokens read the backbone's video and text K/V and the backbone never reads the action tokens; attention inside the action chunk is full, not causally masked | `coupling="one_way"` |
| Batch × iterations | 64 × 60K (4 ranks × 16 × GA 1), saved every 10K; the upstream run was 256 × 16K | launcher (`scheduler.cycle_lengths` follows the run length); TOML `[trainer]` |
| Objective | video and action flow matching, both into the backbone; 10 · L_video + 10 · L_action | `train_backbone=True`, `detach_backbone_kv=False`, `loss_scale=10`, `action_loss_weight=10` |
| Noise schedule | waver (shift 3 at the 256 bucket) for the video; the action tokens use the video's sigma | `train_time_video_distribution="waver"`, `shift={"256": 3, ...}`; `independent_action_schedule=False` |
| Augmentation | FRED's moderate regime: a 0.9-area crop at a random position resized back, a rotation U(−5°, 5°), brightness / contrast / saturation U(0.8, 1.2) and hue U(−0.05, 0.05). One draw per clip, shared by all three views (the wrist included) and every frame (history included), applied before the T-stack, except the hue step, the last one, which runs on the GPU after the T-stack and the resize (`VWAM_HUE_ON_GPU=1`: same factor on every view; mean difference 0.03 of a uint8 level from hue on each view, on a real episode). Training only; serving gives such a checkpoint the deterministic counterpart, a centred 0.9-area crop on every view (docs/vwam/eval.md) | `VWAM_IMAGE_AUG=moderate_allview`; `data/generator/action/image_aug.py`, `robocasa_gr00t_lerobot_dataset.py` |

Other settings, all upstream's: learning rate 5e-5 × f_max 0.4 (backbone peak 2e-5; the ActionDiT runs at
×5, peak 1e-4), 500 warmup steps, linear decay to 0 at the last iteration; FusedAdam (0.9, 0.99), weight decay
0.05, gradient clip 1.0; power EMA (rate 0.1); bf16 compute; selective activation checkpointing; `torch.compile`.
Data: 16 actions at the native rate against every 2nd frame, a 9-frame clip = 3 latents (1 conditioning,
2 future); the three RoboCasa views are stacked into one 384×256 frame (wrist on top, the two side views halved
below); actions are mean/std normalized and padded to 64 dims (12 real); text dropout 0.1; no proprioceptive
state.

The upstream fork evaluated this setup with its own harness, which serves a checkpoint's training weights rather than
the EMA (and used CFG 3.0 at 4 steps). Its numbers are not comparable with numbers under the Video-WAM eval rule
(`docs/vwam/eval.md`).

## Base WAM + FRED on RoboCasa

Everything in the Base WAM (MoT), FRED's augmentation and the plate included, plus FRED's two model components,
history and self-distillation, one view per clip as in FRED. Nothing else changes: the dry runs of `base_wam` and
`base_wam_fred` differ only in the overrides and env of the rows below.

| Part | Setting | Knob; set in |
|---|---|---|
| History | one clean past latent in front of the clip: 13 frames, latents {−8}, {−6..0} and 2 future | `VWAM_HISTORY=1`; `ROBOCASA_GR00T_NUM_HISTORY_VIDEO_LATENTS=1`, `encode_exact_durations=[13]` |
| Loss mean | each loss is a mean over its noisy frames: the clean history latent stays out of the video loss's denominator. The upstream mean runs over every frame with the conditioning ones at zero, which weighs the video loss (future latents) / (all latents) of a mean over the future latents: 2/3 without history, 2/4 with one history latent, 2 / (3 + H) with H | `VWAM_LOSS_OVER=noisy`, the default of any run with history (`all` without); `rectified_flow_training_config.normalize_loss_by_active=True`. `VWAM_LOSS_OVER=all` (with a `RUN_NAME`) is the upstream mean, which the runs with history trained before 2026-11-20 used |
| Student | the live net, in a separate forward whose future latents are a noise draw ε of its own (sigma 1), gradient on | `VWAM_FRED_SD=1`; `action_expert/network.py`; ε: `action_expert/model.py` `_add_noise_to_input` |
| Teacher | net_ema, future latents (1 − 0.25) · x0 + 0.25 · ε (the same ε), no gradient, bf16 autocast | `network.py`; `fred_sd_teacher_sigma=0.25` |
| Heads and loss | per distilled layer: student MLP in → 2048 → 2048 → 256, L2-normalized, weight-normalized 256 → 4096 prototypes; teacher head = EMA of the student head (0.996), fp32; centering momentum 0.9; temperatures 0.1 (student), 0.04 (teacher); cross-entropy per future token (MIM only, no pooled term) | `action_expert/fred_selfdistill.py` |
| Layers | the future tokens of all 36 backbone layers; the loss is the mean over layers | `VWAM_FRED_SD_LAYERS`; `fred_sd_layers` |
| Weight | γ = 0.1 on the layer-mean loss. Cosmos3 scales its losses by 10, so SD : video stays 0.01 : 1 as in FRED | `VWAM_FRED_SD_GAMMA`; `fred_sd_gamma` |
| Optimizer | the student heads train at ×5 like the ActionDiT; the teacher heads are buffers | `lr_multipliers["fred_sd_student"]`, `optimizer.keys_to_select` |

### Against FRED's public code

The self-distillation is a port of FRED's `fred/model/modules/self_distill.py` and of the SD loss in
`fred/model/wam/fred_model.py`. The augmentation is a port of `fred/data/image_augmentations.py`.

Both run three forwards per training step:
1. Video flow matching at the scheduler's σ, with noise of its own. Here the MoT action expert reads this forward's K/V.
2. The SD student at σ = 1: the future latents are pure noise ε.
3. The SD teacher (the EMA model) at σ = 0.25: the future latents are 0.75 · x0 + 0.25 · ε, with the student's ε.

Component by component:

| FRED component | FRED (public code, Wan2.2-5B) | This repo, `fred` arm | |
|---|---|---|---|
| Views per clip | one | one | same |
| History | 9 frames of history and current + 16 future at the native rate, every 2nd kept: 13 frames; indices past the episode start clamp to its first frame | 13 frames: latents {−8}, {−6..0}, 2 future; same clamping | same |
| SD student | the σ = 1 extraction forward (future = ε), with gradient | a σ = 1 forward of the live net (future = ε), with gradient | same |
| SD noise | the student (σ = 1) and the teacher (σ = 0.25) share one ε, drawn apart from the video flow-matching noise | the same, from a generator of its own (the training RNG stream is untouched) | same |
| SD teacher | the EMA video model, future = 0.75 · x0 + 0.25 · ε with the student's ε, no gradient, bf16 autocast | net_ema, the same forcing and ε, no gradient, bf16 autocast | same |
| Heads, loss | MLP → 2048 → 2048 → 256, L2-normalised, weight-normalised 4096 prototypes; teacher head = EMA 0.996 (fp32); centering 0.9; τ 0.1 / 0.04; cross-entropy per future token | the same | same |
| Center and head EMA under GA | once per optimizer step | once per optimizer step | same |
| SD weight | γ = 0.01 | 0.1 on Cosmos3's ×10 losses, i.e. 0.01 | same |
| Augmentation | 0.9-area crop, rotation ±5°, b/c/s ±0.2, hue ±0.05; one draw per clip, every view; serving: centred 0.9-area crop | the same, with the same draw order | same |
| SD layers | one: layer 18 of 30 | all 36 backbone layers, loss averaged (this port's choice); one layer: `VWAM_FRED_SD_LAYERS="[21]"` | differs |
| Teacher EMA schedule | β = min(1 − step^(−3/4), 0.9999) (≈ 0.9997 at 60K) | the backbone's own power EMA, σ_rel 0.1: β = (1 − 1/(t+1))^7.94 (≈ 0.9999 at 60K) | differs |

The model underneath is the Base WAM (MoT), not FRED's model. These differences come with the base model and are not
FRED components:
- Backbone: Cosmos3-Nano instead of Wan2.2-5B.
- Action model: an ActionDiT reads the K/V of all 36 layers of the training forward, and the action loss reaches the
  backbone. FRED's DiT-B head instead reads the detached layer-18 features of the σ = 1 forward, with 4 action
  timesteps per sample.
- State: FRED's head also reads the robot state (the five RoboCasa state keys, through a state encoder). Neither the
  Base WAM (MoT) nor this repo feeds any state, in training or in serving.
- Video schedule: waver, shift 3, instead of shift 5.
- Optimizer and schedule: the Cosmos3 recipe's.

Two knobs move the action model toward FRED's head on those axes. `VWAM_CAPTURE_SIGMA=1.0` makes the expert read
the K/V of a separate σ = 1 forward, and `VWAM_DETACH_KV=1` keeps the action loss out of the backbone.

As in FRED's own setup, the augmentation belongs to the baseline: both recipes train with it, so the two differ only
in history and self-distillation. `VWAM_IMAGE_AUG=none` (with a `RUN_NAME`) trains without it. The earlier Cosmos3 MoT
runs are the Base WAM (MoT) with `VWAM_DROPOUT=0.2 VWAM_IMAGE_AUG=none` plus their own knobs and
plate, and the upstream run itself is the Base WAM (MoT) with `VWAM_INIT=interp_from_gen VWAM_IMAGE_AUG=none GBS=256
MAX_ITER=16000 SAVE_ITER=4000`.

Results: [RoboCasa results](../../README.md#results) in the README.

## Base WAM (MoT) on RoboDojo

The Base WAM (MoT) trained on RoboDojo: the model, its initialization, the objective, the noise schedule, the optimizer
and the EMA of the RoboCasa Base WAM (MoT), with RoboDojo's data contract. The contract follows the two public RoboDojo
implementations, OpenWAM and InternW0-Delta, in action horizon, video stride and proprioceptive state. The data
contract, the learning rate, the plate and the augmentation (InternW0-Delta's colour jitter) are those of the earlier
Cosmos3 RoboDojo runs; the ActionDiT trains from scratch, as in every Base WAM (MoT).

Data: the LeRobot v3.0 export `data/RoboDojo_lerobot_v30_video` of the Hugging Face dataset
`RoboDojo-Benchmark/RoboDojo` (about 120 GB):

```bash
uvx hf@latest download RoboDojo-Benchmark/RoboDojo --repo-type dataset \
    --include 'data/RoboDojo_lerobot_v30_video/*' --local-dir <dir>
export ROBODOJO_ROOT=<dir>/data/RoboDojo_lerobot_v30_video
```

The public exports have episodes whose video is one or two frames shorter than their rows. The loader repeats the
video file's last frame for the rows past it, where LeRobot's decode would fail; every other row decodes as before
(`_decode_views` in `robodojo_lerobot_dataset.py`, the RoboTwin loader included).

| Setting | Value | Set in |
|---|---|---|
| Model and training | the RoboCasa Base WAM (MoT): backbone, MoT ActionDiT (36 × 1024, from scratch, no dropout), one-way coupling, 10 · L_video + 10 · L_action into the backbone, waver shift 3 with the action on the video's sigma, FusedAdam, power EMA, bf16, selective activation checkpointing, `torch.compile` | `action_expert_robodojo_nano.py` (the model block of `action_expert_robocasa_gr00t_nano.py`, `init="scratch"`) |
| Data | 35 tasks, 3,500 episodes, 1,856,102 frames at 25 fps, AV1 video; split by episode, 1% held out (`val_ratio=0.01`, seed 0): 3,465 training episodes, about 1.73M windows | `robodojo_lerobot_dataset.py`; `split="train"` in the experiment |
| Actions | 14-D absolute joint targets, left arm first: 6 joints and a gripper in [0, 1] per arm; mean/std normalized, padded to 64 dims; domain `robodojo` (22) | `normalizer_stats/robodojo_lerobot_stats.json`, `domain_utils.py` |
| Temporal layout | 32 actions at 25 Hz (1.28 s) against every 4th frame: a 9-frame clip = 3 latents (1 conditioning, 2 future), FPS modulation on. OpenWAM: 33 frames at video stride 4; InternW0-Delta: 33 frames at action-video ratio 4 | launcher: `ROBODOJO_CHUNK_LENGTH=32`, `ROBODOJO_ACTION_VIDEO_FREQ_RATIO=4`, `encode_exact_durations=[9]`, `enable_fps_modulation=True` |
| State | the conditioning frame's 14-D `observation.state`, mean/std normalized against its own stats, prepended as one clean row of the action stream: no noise, no loss. Both references feed proprioceptive state (InternW0-Delta a proprio input, OpenWAM its unified state map) | `VWAM_STATE_PREFIX=1` (`ROBODOJO_STATE_PREFIX`); `history_action` in `robodojo_lerobot_dataset.py`; `robodojo_lerobot_state_stats.json` |
| Views and canvas | `cam_high`, `cam_left_wrist`, `cam_right_wrist`, 640×480 each: the head view at 256×192 (its native 4:3) over the two wrists at 128×128 = a 320×256 canvas (`t320`). That is the 256 tier's 3,4 bucket at scale 1.0: no resize, no padding, 80 tokens per latent | launcher: `ROBODOJO_CANVAS_LAYOUT=t320`, `ROBODOJO_CANVAS=stretch`, `ROBODOJO_RESOLUTION=256` |
| Augmentation | InternW0-Delta's colour jitter, photometric only: brightness, contrast and saturation U(0.7, 1.3), gamma U(0.85, 1.15); one draw per sample, shared by all three views and every frame; applied on the GPU to each tile of the composed canvas (`VWAM_JITTER_ON_GPU=1`, `jitter_on_gpu: 1`, also the experiment's default on this canvas). Training split only; served with the views as captured. `VWAM_IMAGE_AUG=moderate_allview` trains with FRED's moderate regime instead, as in the RoboCasa recipe (hue on the GPU with `VWAM_HUE_ON_GPU=1`; served with a centred 0.9-area crop) | `VWAM_IMAGE_AUG=color_jitter` (`ROBODOJO_IMAGE_AUG`); `REFERENCE_COLOR_JITTER` in `robodojo_lerobot_dataset.py`; `color_jitter.py`; `image_aug_on_gpu` in `action_expert_robodojo_nano.py` |
| Text | the episode's task instruction (one of its ` \| `-separated variants per sample), JSON prompt with the view description, text dropout 0.1 | `action_expert_robodojo_nano.py` |
| Learning rate | 5e-5 × f_max 1.0: backbone peak 5e-5, ActionDiT ×5, peak 2.5e-4; 500 warmup steps, linear decay to 0 at the last iteration | TOML `[scheduler]`; `lr_multipliers` |
| Batch × iterations | 64 × 60K (4 ranks × 16 × GA 1; H100 ×8: 8 per rank), saved every 15K: 3.84M clips, about 2.2 passes over the windows | launcher; TOML `[trainer]`, `[checkpoint]` |
| Decoding | torchcodec (`ROBODOJO_VIDEO_BACKEND=pyav` decodes the same AV1 files with PyAV) | launcher; `video_backend` |

What differs from the RoboCasa Base WAM (MoT):
- Views and canvas: three 640×480 views on the 320×256 `t320` canvas, which is a bucket, instead of RoboCasa's
  384×256 stack, which the bucket stage shrinks 0.75× and pads to the 9,16 bucket's 320×192.
- Chunk and ratio: 32 actions against every 4th frame instead of 16 against every 2nd; the clip is 9 frames in both.
- State: the conditioning frame's joint state as a clean action row. The RoboCasa recipes feed no state.
- Learning rate: f_max 1.0 instead of 0.4, so a peak 2.5 times higher. RoboCasa's 0.4 matches the upstream fork's
  reference run; the RoboDojo recipe was run at 1.0 and is kept as it was run.
- Checkpoints every 15K instead of 10K.
- Augmentation: InternW0-Delta's colour jitter (`color_jitter`) in place of FRED's `moderate_allview`, the
  augmentation the RoboDojo and RoboTwin results here, like the earlier Cosmos3 checkpoints, were trained with:
  brightness, contrast and saturation U(0.7, 1.3), gamma U(0.85, 1.15), one draw per sample shared by every view and
  frame, in InternW0-Delta's fixed order (contrast about each frame's mean, BT.601 saturation, gamma last), training
  split only (`REFERENCE_COLOR_JITTER`, `color_jitter.py`). It is photometric only, so serving has no counterpart and
  shows the views as captured. `VWAM_JITTER_ON_GPU=1` (the default, as in the experiment on this canvas) leaves it to
  the model, which jitters each tile of the composed canvas on the GPU, so the contrast mean stays per view: on
  4 × A100 with 12 vCPUs per GPU (without the loader CPU fix, `UPSTREAM.md` P9), 2.95 s/it against 5.42 with the
  jitter applied to each view before the tile resize in the loader workers (`VWAM_JITTER_ON_GPU=0`).
  `VWAM_IMAGE_AUG=moderate_allview` (with a `RUN_NAME`) trains with FRED's augmentation instead, as in the RoboCasa
  recipe, and is served with its centred 0.9-area crop. The two augmentations are exclusive: the loader refuses both
  together, and `VWAM_IMAGE_AUG=none` trains with neither.
- A held-out 1% of the episodes, which the RoboCasa recipes do not hold out.

FRED's history and self-distillation have no RoboDojo recipe yet: the launcher refuses `VWAM_HISTORY` and
`VWAM_FRED_SD`. Evaluation: `docs/vwam/eval.md`.

## Base WAM (MoT) on RoboTwin 2.0

The RoboDojo recipe on RoboTwin 2.0's data, with a 48-action chunk. Every model, optimizer, augmentation and plate
setting is the RoboDojo one: `action_expert_robotwin_nano.py` is a copy of `action_expert_robodojo_nano.py` with
another dataset, `RoboTwinLeRobotDataset` is the RoboDojo loader with RoboTwin's domain and stats, and
`examples/_vwam_robotwin.sh` sets RoboTwin's data facts and runs `examples/_vwam_robodojo.sh`. The earlier Cosmos3
RoboTwin runs warm-started the ActionDiT from the gen tower; here it trains from scratch, as in every Base WAM (MoT)
(`VWAM_INIT=interp_from_gen` gives the warm start).

Data: the LeRobot v3.0 export `lerobot_dataset/RoboTwin_lerobot_v30.zip` of the Hugging Face dataset
`TianxingChen/RoboTwin2.0` (4.1 GB):

```bash
uvx hf@latest download TianxingChen/RoboTwin2.0 lerobot_dataset/RoboTwin_lerobot_v30.zip \
    --repo-type dataset --local-dir <dir>
unzip <dir>/lerobot_dataset/RoboTwin_lerobot_v30.zip -d <dir>
export ROBOTWIN_ROOT=<dir>/RoboTwin_lerobot_v30
```

As on RoboDojo, some episode videos are one or two frames short (`cam_high`: 625 of 2,500 episodes); the loader
repeats the file's last frame for the rows past it.

| Setting | Value | Set in |
|---|---|---|
| Data | 50 tasks × 50 `demo_clean` episodes (AgileX Aloha), 548,893 frames at 15 fps, AV1 video, 2,411 instruction strings; 1% of the episodes held out: 2,475 training episodes, about 425K windows | `robotwin_lerobot_dataset.py` |
| Actions and state | 14-D absolute joint targets, left arm first (6 joints and a gripper per arm), the RoboDojo layout; mean/std normalized against RoboTwin's own stats; the conditioning frame's state prefixed as on RoboDojo; domain `aloha_agilex` (18) | `normalizer_stats/robotwin_lerobot_{,state_}stats.json` |
| Temporal layout | 48 actions at 15 Hz (3.2 s) against every 6th frame (0.4 s apart): the RoboDojo 9-frame clip, so the same vision tokens per clip, with 48 action rows (49 with the state) | launcher: `ROBOTWIN_CHUNK_LENGTH=48`, `ROBOTWIN_ACTION_VIDEO_FREQ_RATIO=6`, `encode_exact_durations=[9]` |
| Views and canvas | the same camera keys at 320×240: head 256×192 (0.8×, 4:3) over two 128×128 wrists, the RoboDojo `t320` canvas | launcher: `ROBOTWIN_CANVAS_LAYOUT=t320` |
| Batch × iterations | 64 × 60K, saved every 15K: about 9.0 passes over the windows | as RoboDojo |

The colour jitter uses the RoboDojo amounts. InternW0-Delta's own RoboTwin recipe uses other amounts
(0.2, 0.2, 0.25, gamma 0.1) and adds camera and illumination jitter; the recipe here keeps the RoboDojo values, so the
two benchmarks train with the same augmentation. Evaluation: `docs/vwam/eval.md`.

## Options on the RoboDojo arm

Each option is off by default, so `vwam/configs/base_wam_robodojo.yaml` trains the reference as before, and each can be
switched on alone (with a `RUN_NAME`); a dry run's knob summary lists an option only when it is set. The options marked
RoboDojo only are refused on RoboTwin 2.0, whose experiment does not read them. This branch's recipe,
`vwam/configs/release_2026_11_no_long_video_robodojo.yaml` (the 2026-11 release without its longer future video),
switches on the shallower ActionDiT and the two sampling options, together with two knobs of the arm: the independent
action schedule (`VWAM_ACTION_SCHEDULE=independent`: the action draws its own sigma, logit-normal at shift 5) and the
detached action K/V (`VWAM_DETACH_KV=1`: the action loss trains the ActionDiT only). It leaves the longer future video
and the visibility window off, so its clip is the reference's 9 frames, read whole. It is served with the
video-then-action sampler (`docs/vwam/eval.md`). The 2026-11 release recipe it is cut from,
`vwam/configs/release_2026_11_robodojo.yaml`, switches on every option, the longer future video and the visibility
window included; it is not this branch's recipe.

| Option | What it does | Knob; what it sets | Code |
|---|---|---|---|
| Longer future video | the clip covers n native steps instead of the action chunk's 32: at n = 64, every 4th frame over 64 steps, a 17-frame clip of 1 conditioning and 4 future latents, against the same 32 actions, state row and windows. Clip rows past the episode end repeat its last frame. The policy server builds the same clip, from `video_chunk_length` in the run's config.yaml | `VWAM_VIDEO_CHUNK_LENGTH=64` (RoboDojo only); `ROBODOJO_VIDEO_CHUNK_LENGTH`, `encode_exact_durations=[17]` | `robodojo_lerobot_dataset.py` (`video_chunk_length`, `clip_frame_indices`); `action_policy_server_libero.py` (`_resolve_video_chunk_length`) |
| Action visibility window | the ActionDiT reads only the first n latents of the clip, the conditioning latent included: with the 64-step video and n = 3, the conditioning latent and the two latents of its own action chunk. The later latents are still denoised and trained by the video loss; they are only left out of the K/V the expert reads (the text is not). Training (plain and interleaved forward) and every serving path build the expert's capture through one helper, and the key rides config.yaml to the server | `VWAM_ACTION_VISIBLE_LATENTS=3`; `model.config.action_expert.visible_video_latents` | `action_expert/kv_capture.py` (`hidden_video_latent_index`, `KVCaptureMemoryState(hidden_index)`); `action_expert/network.py` (`_new_capture`) |
| Shallower ActionDiT | n blocks instead of 36, block j reading the K/V of backbone layer j: at n = 30 the ActionDiT reads the first 30 backbone layers, and the deepest 6 go unread (the backbone still runs them for the video). 704.2M parameters at 30 against 842.6M at 36 (11,840,512 + 23,077,120 per block). The capture keeps only the layers a block reads | `VWAM_ACTION_LAYERS=30`; `model.config.action_expert.num_layers` | `action_expert/config.py` (`num_backbone_layers`); `KVCaptureMemoryState(layers)` |
| Critical-phase sampling | windows around each gripper's open / close transitions are drawn more often. A transition is a run of motion in the raw aperture (3-frame median, steps ≥ 0.002, runs merged across ≤ 3 still frames) that changes it by ≥ 0.10 between flat plateaus (≤ 0.025 over 3 frames); a window's score is its share of transition frames, mapped to a mean-1 density over all windows (floor 0.5, cap 3). It falls back to the plain stream when the weighting would lower the share of windows with a transition in their first 10 actions, the part of the chunk the evaluation executes before it replans | `VWAM_CRITICAL_PHASE_SAMPLING=1` (RoboDojo only); `ROBODOJO_CRITICAL_PHASE=1`, the dataset's `critical_phase` | `data/generator/action/critical_phase.py`; `robodojo_lerobot_dataset.py` (`_init_sampling_weights`) |
| Task-balanced sampling | every task's episode blocks are repeated by weight mean(W) / W_t (W_t: the task's windows), so every task gets the same expected number of windows. With the critical phase the weight multiplies the window density, so a task's share then also follows its transitions | `VWAM_TASK_BALANCE=uniform` (RoboDojo only); `ROBODOJO_TASK_BALANCE`, the dataset's `task_balance` | `critical_phase.py` (`task_block_weights`) |

Neither sampling option changes a sample, the model or serving. The stream (`action_sft_dataset.py`
`ActionIterableShuffleDataset`, `critical_phase.epoch_block_indices`) keeps the block order and the shards of the plain
one; each episode block is streamed floor(w) + Bernoulli(frac(w)) times, w = its task weight × its mean density, each
pass drawing the block's windows from the density, so a window's expected draws are task weight × density. The draws
come from the stream's seed (the resume salt included); with both options off the stream is the plain one index for
index.

## Knobs

A knob replaces its arm's value. A run that changes any knob from its arm must set `RUN_NAME`; the launcher refuses to
name it after the arm. Together the knobs cover every setting the earlier Cosmos3 MoT experiments varied, so each of
those runs is the Base WAM (MoT) with knobs set. One thing differs: the self-distillation runs among them reused the
video flow-matching noise for the SD pair, and this repo always draws that noise separately, as FRED does.

| Knob | Values | What it sets | RoboCasa: Base WAM (MoT) / Base WAM + FRED | RoboDojo, RoboTwin: Base WAM (MoT) |
|---|---|---|---|---|
| `VWAM_INIT` | `scratch`, `interp_from_gen` | `model.config.action_expert.init` | `scratch` | `scratch` |
| `VWAM_DROPOUT` | number | `model.config.action_expert.dropout` (expert blocks; 0 builds no module) | 0.0 | 0.0 |
| `VWAM_ACTION_SCHEDULE` | `shared`, `independent` | `model.config.rectified_flow_training_config.independent_action_schedule`; `independent` draws the action sigma on its own (logit-normal, shift 5), which K/V-cache serving needs | `shared` | `shared` |
| `VWAM_CAPTURE_SIGMA` | `none`, `1.0` | `model.config.action_expert.capture_sigma_future=1.0`: the expert reads the K/V of a separate σ = 1 forward | `none` | `none` |
| `VWAM_CAPTURE_GRAD` | `0`, `1` | `model.config.action_expert.capture_grad=True` (with `VWAM_CAPTURE_SIGMA=1.0`): that σ = 1 forward runs with grad, so the action loss also trains the backbone through its K/V; 0 runs it under no_grad | 0 | 0 |
| `VWAM_DETACH_KV` | `0`, `1` | `model.config.action_expert.detach_backbone_kv=True`: the action loss trains the expert only | 0 | 0 |
| `VWAM_HISTORY` | latent count | `ROBOCASA_GR00T_NUM_HISTORY_VIDEO_LATENTS`; clip of 4 × H + 9 frames | 0 / 1 | 0 (anything else is refused) |
| `VWAM_FRED_SD` | `0`, `1` | `model.config.action_expert.fred_sd_*`, `optimizer.keys_to_select`, `checkpoint.keys_to_skip_loading` | 0 / 1 | 0 (anything else is refused) |
| `VWAM_FRED_SD_LAYERS` | `[i,j,...]` | `fred_sd_layers` | all 36 | refused |
| `VWAM_FRED_SD_GAMMA` | number | `fred_sd_gamma` | 0.1 | refused |
| `VWAM_IMAGE_AUG` | `none`, `moderate_allview`; `color_jitter` (RoboDojo, RoboTwin) | RoboCasa: dataset `image_aug`. RoboDojo, RoboTwin: `ROBODOJO_IMAGE_AUG` / `ROBOTWIN_IMAGE_AUG`, which the experiment turns into the dataset's `image_aug` (FRED's augmentation) or `image_color_jitter` (InternW0-Delta's colour jitter) | `moderate_allview` / `moderate_allview` | `color_jitter` |
| `VWAM_HUE_ON_GPU` | `0`, `1` | with `moderate_allview`: `model.config.action_expert.image_aug_hue_on_gpu` (and the dataset's, which follows it): the augmentation's hue step runs on the GPU, on the composed and resized frames, instead of on each view in the loader workers | 1 / 1 | 1 |
| `VWAM_JITTER_ON_GPU` | `0`, `1` | with `color_jitter`: `model.config.action_expert.image_color_jitter_on_gpu` (and the dataset's): the colour jitter runs on the GPU, on each tile of the composed canvas, instead of on each view in the loader workers | – | 1 |
| `VWAM_STATE_PREFIX` | `0`, `1` | `ROBODOJO_STATE_PREFIX` / `ROBOTWIN_STATE_PREFIX`: the conditioning frame's joint state as one clean action row; 0 trains without state, and serving must then send none | – | 1 |
| `VWAM_VIDEO_CHUNK_LENGTH` | steps: at least the action chunk, divisible by the video stride, on a 4n+1-frame clip | `ROBODOJO_VIDEO_CHUNK_LENGTH`, the dataset's `video_chunk_length`, and `encode_exact_durations` ([Options](#options-on-the-robodojo-arm)) | – | 32, the action chunk (RoboTwin: refused) |
| `VWAM_ACTION_VISIBLE_LATENTS` | `all`, or n below the clip's latent count | `model.config.action_expert.visible_video_latents` | – | `all` |
| `VWAM_ACTION_LAYERS` | 1 to 36 | `model.config.action_expert.num_layers`: the ActionDiT's blocks, block j reading backbone layer j | – | 36 |
| `VWAM_CRITICAL_PHASE_SAMPLING` | `0`, `1` | `ROBODOJO_CRITICAL_PHASE`, the dataset's `critical_phase` | – | 0 (RoboTwin: refused) |
| `VWAM_TASK_BALANCE` | `off`, `uniform` | `ROBODOJO_TASK_BALANCE`, the dataset's `task_balance` | – | `off` (RoboTwin: refused) |
| `VWAM_SEED` | integer, 0 to 999,999,999 | `trainer.seed` (each rank seeds the ActionDiT's init, the noise and timestep draws and its loader workers' augmentation from it + its rank) and the dataset's `episode_shuffle_seed` (the episode order and the sampling options' draws), only when they differ from the experiment's 42; the train/val split, the normalization stats and the task list do not follow it | – | 42 |

Run settings: `NPROC_PER_NODE` (4), `NNODES` (1), `GBS` (64), `GRAD_ACCUM` (1), `MAX_ITER` (60000), `SAVE_ITER`
(10000 on RoboCasa, 15000 on RoboDojo and RoboTwin), `RUN_NAME`, `OUTPUT_ROOT`, `VWAM_WANDB` (`auto`: online with
`WANDB_API_KEY` or a `~/.netrc` login whose server answers, otherwise disabled), `EXTRA_TAIL_OVERRIDES` (appended last;
a run that uses it must set `RUN_NAME`, and `job.name` comes from `RUN_NAME` only). RoboDojo and RoboTwin also read
`ROBODOJO_VIDEO_BACKEND` / `ROBOTWIN_VIDEO_BACKEND` (`torchcodec`, or `pyav`) and `ROBODOJO_TASKS` (a comma-separated
subset of the 35 RoboDojo tasks; a run that sets it must set `RUN_NAME`).

## Plates

GBS = ranks × per-rank clips × GA; the launcher derives the per-rank count.

| Runs | GBS | Iterations, save | Plates |
|---|---|---|---|
| Base WAM (MoT) and Base WAM + FRED (the recipes) | 64 | 60K, 10K | H200 ×4: 16 clips × GA 1; H100 ×8: 8 × 1. History and self-distillation need no accumulation at this batch: the earlier Cosmos3 runs trained them at 16 per rank on 4 GPUs |
| Base WAM (MoT) at the upstream plate | 256 | 16K, 4K | H200 ×4: 64 × 1; H100 ×8: 32 × 1 (~52 GB peak) |
| Base WAM + FRED at the upstream plate | 256 | 16K, 4K | H200 ×4: 32 × 2. H100 ×8 at 16 × 2 failed at the first checkpoint save (NCCL error; GA 1 had peaked at 78 GB of 80), so this plate is H200-only |
| Base WAM (MoT) on RoboDojo and on RoboTwin 2.0 (the recipes) | 64 | 60K, 15K | H200 ×4: 16 clips × GA 1; H100 ×8: 8 × 1 |
| 2026-11 release without the longer future video on RoboDojo (this branch's recipe) | 64 | 60K, 15K | H200 ×4: 16 clips × GA 1 (the recipe's plate; not run yet) |

## Launcher guards and known limitations

- The launchers pin `ROBOCASA_GR00T_RESOLUTION=256` and the run's history setting, and refuse a conflicting
  inherited value; with `NNODES` set, the per-rank batch is derived from all `NPROC_PER_NODE x NNODES` ranks so
  the global batch stays `GBS`.
- The RoboDojo and RoboTwin launchers pin, in the same way, the temporal layout (`<B>_CHUNK_LENGTH`,
  `<B>_ACTION_VIDEO_FREQ_RATIO`, with `<B>` = `ROBODOJO` or `ROBOTWIN`), the canvas (`<B>_RESOLUTION=256`,
  `<B>_CANVAS=stretch`, `<B>_CANVAS_LAYOUT=t320`), RoboDojo's `ROBODOJO_ACTION_SPACE=joint14`, and the variables of
  the state and augmentation knobs (`<B>_STATE_PREFIX`, `<B>_IMAGE_AUG`). They refuse the FRED arm and FRED's knobs.
  An option's variable (`ROBODOJO_VIDEO_CHUNK_LENGTH`, `ROBODOJO_CRITICAL_PHASE`, `ROBODOJO_TASK_BALANCE`) is pinned
  while the option is on; while it is off, an inherited value other than the off one is refused and nothing is
  exported.
- The RoboDojo and RoboTwin loaders seek each window's frames in the AV1 videos (they have no decode-once path), and
  a window whose frames still fail to decode is replaced by a random other window, up to 8 times, with a warning in
  the log.
- Each attempt writes its own log (`<OUTPUT_ROOT>/logs/<RUN_NAME>_<UTC time>.log`), so a resumed run keeps the logs
  of its earlier attempts.
- Resuming restores the model, optimizer, EMA and FRED state but not the data stream (upstream behaviour). So that
  a preempted and resumed run does not replay the start of its stream, the launcher exports the iteration it resumes
  from as `VWAM_RESUME_ITER`, and the stream (`action_sft_dataset.py`, shuffle blocks of one episode each, on every
  benchmark) then uses another episode order and other augmentation draws. A fresh start streams exactly as before.
  The stream after a resume is not the one an uninterrupted run would have seen, so note the resumes next to the
  result.
- Knobs that would change nothing are refused: `VWAM_FRED_SD_LAYERS` / `VWAM_FRED_SD_GAMMA` without `VWAM_FRED_SD=1`,
  and `VWAM_DETACH_KV=1` with `VWAM_CAPTURE_SIGMA=1.0`; on RoboDojo and RoboTwin 2.0 also `VWAM_HUE_ON_GPU` changed
  while `VWAM_IMAGE_AUG` is not `moderate_allview`, and `VWAM_JITTER_ON_GPU` changed while it is not `color_jitter`.
  Numeric knobs compare as numbers (`0` equals `0.0`).
