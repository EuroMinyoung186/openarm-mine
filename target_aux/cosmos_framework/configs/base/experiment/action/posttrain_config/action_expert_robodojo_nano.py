# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""``action_expert_robodojo_nano`` — external action-expert (option B) RoboDojo 35-task
bimanual recipe.

The model block is ``action_expert_robocasa_gr00t_nano``'s (``ActionExpertMoTModel``: the
inline action pathway replaced by an external ~0.84B ActionDiT reading the backbone's
per-layer K/V, coupling="one_way"), with the ActionDiT trained from scratch and no FRED
self-distillation keys. The data is the RoboDojo LeRobot v3.0 export
(``RoboDojo_lerobot_v30_video``) through ``RoboDojoLeRobotDataset``: 14D absolute
dual-arm joint actions, the three 640x480 views in the 320x256 ``t320`` T stack, an
env-driven temporal layout (``ROBODOJO_CHUNK_LENGTH`` / ``ROBODOJO_ACTION_VIDEO_FREQ_RATIO``).

The Video-WAM launcher (``examples/_vwam_robodojo.sh``) pins the layout and the canvas,
and injects what the structured ``[model]`` TOML forbids: the shared schedule
(``independent_action_schedule=False``; ``shift_action=5`` is then inert),
``enable_fps_modulation`` and ``encode_exact_durations``.

STATE PREFIX. ``ROBODOJO_STATE_PREFIX`` defaults to 1: the conditioning frame's absolute
joint state is prepended as one clean row of the action stream (no noise, no loss), as
both public RoboDojo implementations feed proprioceptive state. A state-prefixed
checkpoint must be served with the state.

AUGMENTATION. ``ROBODOJO_IMAGE_AUG`` picks one of two alternative training
augmentations: ``color_jitter`` (InternW0-Delta's, :data:`REFERENCE_COLOR_JITTER`; default)
or ``moderate_allview`` (FRED's, the RoboCasa recipes' one), or ``none``. Each
has a GPU switch on the model, which the dataset reads too (one override sets both):
``image_aug_hue_on_gpu`` and ``image_color_jitter_on_gpu``. The picked augmentation's
switch is on here (:func:`image_aug_on_gpu`: its costly step runs in the training step on
the GPU instead of in the loader workers), the colour jitter's only on the recipe canvas;
``=False`` on either keeps it in the workers.

FUTURE VIDEO (off unless set; the launcher's ``VWAM_VIDEO_CHUNK_LENGTH``). ``ROBODOJO_VIDEO_CHUNK_LENGTH`` (default: the
action chunk) is the dataset's ``video_chunk_length``, the native steps the video clip covers: 64 at ratio 4 = 17 frames
= 1 conditioning + 4 future latents, while the action chunk, the state prefix row and the windows per episode stay as
they are (clip rows past the episode end repeat its last frame). It lands in config.yaml, from which the server
rebuilds the same clip. ``model.config.action_expert.visible_video_latents`` (default None = all; the launcher's
``VWAM_ACTION_VISIBLE_LATENTS``) lets the action read only each clip's first N latents; it rides config.yaml to the
server too.

TRAINING-STREAM OPTIONS (off unless set; the launcher's ``VWAM_CRITICAL_PHASE_SAMPLING`` / ``VWAM_TASK_BALANCE``).
``ROBODOJO_CRITICAL_PHASE=1`` weights the window stream toward gripper open / close transitions, and
``ROBODOJO_TASK_BALANCE=uniform`` repeats episode blocks so that every task gets equal expected windows
(``cosmos_framework/data/generator/action/critical_phase.py``). Unset, the dataset arguments are off.

THROUGHPUT PATCHES (UPSTREAM.md, "Throughput patches"). The experiment turns on the ones that are config keys:
batched VAE encode (``model.config.vae_encode_batch_size=16``), the und K/V cache
(``model.config.cache_frozen_und_kv=True``) and heuristic cuDNN plans (``trainer.cudnn.benchmark=False``); each
override restores the previous behaviour. The others are on in code; UPSTREAM.md lists the environment switch of
those that have one.
"""

import copy
import os

from hydra.core.config_store import ConfigStore

from cosmos_framework.configs.base.experiment.sft.models.nano_model_config import NANO_MODEL_CONFIG
from cosmos_framework.data.generator.action.datasets.action_sft_dataset import (
    get_action_robodojo_sft_dataset,
)
from cosmos_framework.data.generator.action.datasets.robodojo_lerobot_dataset import (
    REFERENCE_COLOR_JITTER,
)
from cosmos_framework.data.generator.joint_dataloader import (
    PackingDataLoader,
    RankPartitionedDataLoader,
)
from cosmos_framework.utils.lazy_config import LazyCall as L
from cosmos_framework.utils.lazy_config import LazyDict

cs = ConfigStore.instance()

# Action horizon. 32 matches the RoboDojo reference contract on both sides:
# OpenWAM (configs/dataloader/robodojo.yaml num_frames 33 -> horizon 32) and
# InternW0-Delta (configs/data/robodojo.yaml num_frames 33), and the InternW0 sim
# evaluator asks for action_horizon 32 at replan_steps 10, action_hz 25.
_CHUNK_LENGTH = int(os.environ.get("ROBODOJO_CHUNK_LENGTH", "32"))
# Video subsampling: all chunk_length actions stay at the native rate, every Nth VIDEO
# frame is kept, giving a chunk_length // N + 1 frame clip. 4 matches both references
# (InternW0 action_video_freq_ratio 4, OpenWAM video_stride 4): chunk 32 / ratio 4 =>
# 9-frame clip => 3 latents (1 cond + 2 future). The sparser clip is realigned to real
# time by per-modality FPS (the dataset emits conditioning_fps = fps / ratio,
# conditioning_fps_action = fps), which needs enable_fps_modulation=True and a matching
# encode_exact_durations; the launcher injects both.
_ACTION_VIDEO_FREQ_RATIO = int(os.environ.get("ROBODOJO_ACTION_VIDEO_FREQ_RATIO", "4"))
# "joint14" (RoboDojo_lerobot_v30_video, 14D absolute joint) or "ee16"
# (RoboDojo_ee_lerobot_v30_video, 16D per-arm pos + quat wxyz + gripper). The root must
# match: the loader checks meta/info.json's action shape against the space.
_ACTION_SPACE = os.environ.get("ROBODOJO_ACTION_SPACE", "joint14")
_RESOLUTION = os.environ.get("ROBODOJO_RESOLUTION", "256")
# "stretch" (default) resamples each view to its tile; "letterbox" pads instead. Under t320
# the head tile is 4:3 like the source, so the two differ only on the square wrist tiles.
_CANVAS = os.environ.get("ROBODOJO_CANVAS", "stretch")
# "t320" (320h x 256w: head 256x192 native 4:3, wrists 128x128) lands on the tier-256
# "3,4" bucket at scale 1.0 -- no downscale, no reflection padding, 80 vision tokens per
# latent. "t384" is the RoboCasa / InternW0 384x256 canvas, which the bucket stage
# shrinks 0.75x to 288x192 and pads to 320x192 (56% of the pixels).
_CANVAS_LAYOUT = os.environ.get("ROBODOJO_CANVAS_LAYOUT", "t320")
# torchcodec decodes this AV1 corpus faster than pyav (median 137 vs 165 ms for a 3-view
# 9-frame sample, warm) and showed no per-decoder memory growth on torchcodec 0.10.0.
_VIDEO_BACKEND = os.environ.get("ROBODOJO_VIDEO_BACKEND", "torchcodec")
_STATE_PREFIX = bool(int(os.environ.get("ROBODOJO_STATE_PREFIX", "1")))
# Task subset: comma-separated names from robodojo_lerobot_dataset.ROBODOJO_TASK_NAMES.
# Unset or empty = all 35 tasks; unknown names raise when the dataset is built.
_TASKS = [t.strip() for t in os.environ.get("ROBODOJO_TASKS", "").split(",") if t.strip()] or None
# Video horizon in native steps (VWAM_VIDEO_CHUNK_LENGTH); unset = the action chunk, the plain clip.
_VIDEO_CHUNK_LENGTH = int(os.environ.get("ROBODOJO_VIDEO_CHUNK_LENGTH", "") or _CHUNK_LENGTH)
# Training-stream options (VWAM_CRITICAL_PHASE_SAMPLING, VWAM_TASK_BALANCE): the critical-phase window density (0 | 1)
# and the task balance (off | uniform, which the dataset validates); unset = off.
_CRITICAL_PHASE = os.environ.get("ROBODOJO_CRITICAL_PHASE", "") or "0"
if _CRITICAL_PHASE not in ("0", "1"):
    raise ValueError(f"ROBODOJO_CRITICAL_PHASE={_CRITICAL_PHASE!r}; expected 0 or 1")
_TASK_BALANCE = os.environ.get("ROBODOJO_TASK_BALANCE", "") or None

_IMAGE_AUG_CHOICES = ("moderate_allview", "color_jitter", "none")


def _image_aug(env_name: str) -> str:
    """The augmentation named by ``env_name`` (default ``color_jitter``)."""
    value = os.environ.get(env_name, "color_jitter")
    if value not in _IMAGE_AUG_CHOICES:
        raise ValueError(f"{env_name}={value!r}; expected one of {_IMAGE_AUG_CHOICES}")
    return value


def image_aug_kwargs(env_name: str) -> dict:
    """The dataset's ``image_aug`` / ``image_color_jitter`` for the augmentation named by ``env_name``
    (default ``color_jitter``): InternW0-Delta's colour jitter, FRED's, or none."""
    value = _image_aug(env_name)
    return dict(
        image_aug="moderate_allview" if value == "moderate_allview" else None,
        image_color_jitter=REFERENCE_COLOR_JITTER if value == "color_jitter" else None,
    )


def image_aug_on_gpu(env_name: str, canvas: str, canvas_layout: str, resolution: str) -> dict:
    """The model's GPU switches for the augmentation named by ``env_name``: the picked one's costly step runs on the
    GPU, in the training step, and the other switch stays off. ``moderate_allview``: its hue step, on the composed
    frames (any canvas). ``color_jitter``: the whole jitter, per canvas tile, which needs every tile to reach the model
    unscaled and unpadded; so only on the recipe canvas (``stretch``, ``t320`` at 256, a bucket at scale 1.0), and in
    the loader workers on any other. Same draws on either path: one factor set per clip, shared by every view and
    frame."""
    value = _image_aug(env_name)
    recipe_canvas = (canvas, canvas_layout, str(resolution)) == ("stretch", "t320", "256")
    return dict(
        image_aug_hue_on_gpu=value == "moderate_allview",
        image_color_jitter_on_gpu=value == "color_jitter" and recipe_canvas,
    )


def _action_expert_robodojo_nano_model_config() -> dict:
    cfg = copy.deepcopy(NANO_MODEL_CONFIG)  # action_gen=True, max_action_dim=64
    cfg["max_num_tokens_after_packing"] = 74000
    cfg["activation_checkpointing"]["mode"] = "selective"
    cfg["diffusion_expert_config"]["load_weights_from_pretrained"] = False
    cfg["rectified_flow_training_config"]["loss_scale"] = 10.0
    cfg["rectified_flow_training_config"]["image_loss_scale"] = None
    cfg["tokenizer"]["encode_exact_durations"] = [17, 61, 73]  # match Cosmos3 base (do NOT reduce)
    # Throughput patches (UPSTREAM.md), each overridable on the command line:
    # G2: encode up to 16 same-shape clips per VAE call (and AOT-compile that batch); 1 = one call per clip.
    cfg["vae_encode_batch_size"] = 16
    # Y1: the optimizer below trains only the gen tower, heads and the ActionDiT (keys_to_select), so the und tower
    # and embed_tokens are frozen: a step whose prompts were all seen takes the und K/V from the und K/V cache.
    cfg["cache_frozen_und_kv"] = True
    # The RoboDojo prompt carries the window's idle-frame count ("k out of 32."), so the dataset has 308 distinct
    # prompts (35 tasks x idle counts), ~164 und rows each at 147,456 B/row: ~7.45 GB of tables per rank. With a
    # smaller cap the rarer prompts are never stored, and every step that draws one runs the full und forward on that
    # rank while the other ranks wait in the next layer's all-gather. 8 GB holds them all.
    cfg["cache_frozen_und_kv_max_gb"] = 8.0

    # ── action-expert deltas (identical to action_expert_robocasa_gr00t_nano) ───────
    cfg["rectified_flow_training_config"]["independent_action_schedule"] = True
    cfg["rectified_flow_training_config"]["shift_action"] = 5
    # Every key a plain-path hydra override may set is listed at its ActionExpertConfig default (hydra composes
    # plain-path overrides only for keys that exist here), as in action_expert_robocasa_gr00t_nano.
    cfg["action_expert"] = dict(
        hidden_size=1024,
        num_layers=36,
        intermediate_size=4096,
        timestep_conditioning="adaln_zero",
        modulation_granularity="per_token",
        cross_kv_source="gen_und",
        layer_mapping="identity",
        constant_backbone_layer=21,  # read only when layer_mapping="constant"
        num_attention_heads=32,
        modulation_source="shared",
        block_attention="fused",
        # The Video-WAM Base WAM (MoT) trains the ActionDiT from its own random initialization; interp_from_gen
        # warm-starts it from the gen tower once the base checkpoint is loaded (fresh start only).
        init="scratch",
        coupling="one_way",
        train_backbone=True,
        detach_backbone_kv=False,
        # None = the capture rides the video-training forward at whatever sigma the scheduler drew; 1.0 = a separate
        # extraction forward with the future latents replaced by pure noise, which is what serving does every time.
        capture_sigma_future=None,
        # False = that extraction forward runs under no_grad; True = with grad (the action loss reaches the backbone).
        capture_grad=False,
        # None = the action reads every video latent of the clip; N = only the first N (VWAM_ACTION_VISIBLE_LATENTS).
        visible_video_latents=None,
        dit4dit_feature_layer=21,
        dit4dit_feature_layers=None,
        dit4dit_extract_early_exit=False,
        dit4dit_cross_kv_source="gen_only",
        dit4dit_cross_kv_stage="hidden",
        dit4dit_head=None,
        dropout=0.0,  # 0 builds no dropout module
        # The two augmentations' GPU switches, the picked one on; the dataset below reads both, so one override sets
        # both sides.
        **image_aug_on_gpu("ROBODOJO_IMAGE_AUG", _CANVAS, _CANVAS_LAYOUT, _RESOLUTION),
    )
    return cfg


action_expert_robodojo_nano = LazyDict(
    dict(
        defaults=[
            {"override /model": "action_expert_mot_fsdp"},
            {"override /data_train": None},
            {"override /data_val": None},
            {"override /optimizer": "fusedadamw"},
            {"override /scheduler": "lambdalinear"},
            {"override /checkpoint": "s3"},
            {
                "override /callbacks": [
                    "basic",
                    "optimization",
                    "job_monitor",
                ]
            },
            {"override /ema": "power"},
            {"override /tokenizer": "wan2pt2_tokenizer"},
            {"override /sound_tokenizer": None},
            {"override /vlm_config": None},
            {"override /ckpt_type": "dcp"},
            "_self_",
        ],
        job=dict(
            project="cosmos3",
            group="action_expert",
            name="action_expert_robodojo_nano",
            wandb_mode="disabled",
        ),
        model=dict(
            config=_action_expert_robodojo_nano_model_config(),
        ),
        optimizer=dict(
            betas=[0.9, 0.99],
            eps=1.0e-08,
            fused=True,
            # Gen tower + VFM heads + external ActionDiT; the und tower stays frozen by not being selected.
            keys_to_select=[
                "moe_gen",
                "time_embedder",
                "vae2llm",
                "llm2vae",
                "action_dit",
            ],
            lr=5.0e-05,
            # The fresh ActionDiT trains at 5x the backbone's learning rate, as in the RoboCasa recipe.
            lr_multipliers={"action_dit": 5.0},
            optimizer_type="FusedAdam",
            weight_decay=0.05,
        ),
        scheduler=dict(
            lr_scheduler_type="LambdaLinear",
            cycle_lengths=[100],  # smoke; real run sets via TOML
            f_max=[1.0],
            f_min=[0.0],
            f_start=[1.0e-06],
            verbosity_interval=0,
            warm_up_steps=[0],  # smoke; real run sets via TOML
        ),
        trainer=dict(
            distributed_parallelism="fsdp",
            grad_accum_iter=1,
            logging_iter=1,
            max_iter=100,  # smoke
            max_val_iter=None,
            run_validation=False,
            run_validation_on_start=False,
            save_zero_checkpoint=False,
            seed=42,
            timeout_period=999999999,
            validation_iter=100,
            compile_config=dict(recompile_limit=8, use_duck_shape=False),
            # Throughput patch V2 (UPSTREAM.md): cuDNN picks each conv plan by heuristic, so the VAE latents of an
            # input are the same in every process (benchmark=True times near-equal plans and picks one per process).
            cudnn=dict(benchmark=False, deterministic=False),
            ddp=dict(broadcast_buffers=True, find_unused_parameters=False, static_graph=True),
            grad_scaler_args=dict(enabled=False),
            callbacks=dict(
                # AOT-compile the VAE encoder once shapes settle (iter 3): a single resolution bucket (256x320 under
                # t320) and a fixed encode_exact_durations, so the compiled graph never respecializes.
                compile_tokenizer=dict(
                    compile_after_iterations=3,
                    enabled=True,
                    warmup_resolutions=[_RESOLUTION],
                ),
                dataloader_speed=dict(every_n=100, save_s3=False, step_size=1),
                device_monitor=dict(
                    every_n=200, log_memory_detail=True, save_s3=False, step_size=1, upload_every_n_mul=5
                ),
                grad_clip=dict(clip_norm=1.0, force_finite=True),
                heart_beat=dict(every_n=200, save_s3=False, step_size=1, update_interval_in_minute=20),
                iter_speed=dict(every_n=1, hit_thres=50, save_s3=False, save_s3_every_log_n=500),
                low_precision=dict(update_iter=1),
                manual_gc=dict(every_n=5, gc_level=1, warm_up=1),
                param_count=dict(save_s3=False),
                skip_nan_step=dict(max_consecutive_nan=100),
                training_stats=dict(log_freq=100),
            ),
        ),
        checkpoint=dict(
            broadcast_via_filesystem=False,
            dcp_async_mode_enabled=False,
            enable_gcs_patch_in_boto3=True,
            keys_not_to_resume=[],
            # Skip net_ema and the ActionDiT: the base checkpoint has no ActionDiT.
            keys_to_skip_loading=[
                "net_ema.",
                "action_dit",
            ],
            load_ema_to_reg=False,
            load_path="???",  # Cosmos3-Nano DCP dir; supply via TOML/env
            load_training_state=False,
            only_load_scheduler_state=False,
            save_iter=100,
            strict_resume=False,
            verbose=True,
            hf_export=dict(
                enabled=False,
                export_every_n=1,
                hf_repo_id=None,
                upload_to_object_store=dict(bucket="", credentials="", enabled=False),
            ),
            jit=dict(device="cuda", dtype="bfloat16", enabled=False, input_shape=None, strict=True),
            load_from_object_store=dict(bucket="", credentials="", enabled=False),
            save_to_object_store=dict(bucket="", credentials="", enabled=False),
        ),
        dataloader_train=L(PackingDataLoader)(
            audio_sample_rate=48000,
            dataset_name="action_robodojo",
            max_samples_per_batch=128,
            max_sequence_length=None,
            patch_spatial=2,
            sound_latent_fps=0,
            tokenizer_spatial_compression_factor=16,
            tokenizer_temporal_compression_factor=4,
            dataloader=L(RankPartitionedDataLoader)(
                batch_size=1,
                in_order=False,
                # Each worker streams one episode at a time, so fewer workers than a rank's 16 clips per step put
                # adjacent windows of one episode into a batch. 8 workers (withdrawn patch NW, UPSTREAM.md) were
                # faster but cost put_bottles 76 -> 54 % on RD_MINI; the dataset's episode_streams below (NS) is the
                # way to run fewer workers.
                num_workers=20,
                persistent_workers=True,
                pin_memory=True,
                prefetch_factor=4,
                sampler=None,
                # Single dataset, so this runs at any world_size. Shuffling is the dataset's (iterable_shuffle).
                datasets={
                    "robodojo": dict(
                        ratio=1,
                        dataset=L(get_action_robodojo_sft_dataset)(
                            action_space=_ACTION_SPACE,
                            root="${oc.env:ROBODOJO_ROOT}",
                            fps=25.0,
                            chunk_length=_CHUNK_LENGTH,
                            action_video_freq_ratio=_ACTION_VIDEO_FREQ_RATIO,
                            video_chunk_length=_VIDEO_CHUNK_LENGTH,
                            mode="policy",
                            viewpoint="concat_view",
                            canvas=_CANVAS,
                            canvas_layout=_CANVAS_LAYOUT,
                            video_backend=_VIDEO_BACKEND,
                            **image_aug_kwargs("ROBODOJO_IMAGE_AUG"),
                            # The GPU switches are the model's keys, so dataset and model cannot disagree.
                            image_aug_hue_on_gpu="${model.config.action_expert.image_aug_hue_on_gpu}",
                            image_color_jitter_on_gpu="${model.config.action_expert.image_color_jitter_on_gpu}",
                            action_normalization="meanstd",
                            state_prefix=_STATE_PREFIX,
                            task_names=_TASKS,
                            critical_phase=_CRITICAL_PHASE == "1",
                            task_balance=_TASK_BALANCE,
                            split="train",
                            val_ratio=0.01,
                            seed=0,
                            resolution=_RESOLUTION,
                            max_action_dim="${model.config.max_action_dim}",
                            cfg_dropout_rate=0.1,
                            format_prompt_as_json=True,
                            iterable_shuffle=True,
                            episode_shuffle_seed=42,
                            # Opt-in NS (UPSTREAM.md): episode_streams=20 with num_workers=8 serves the samples of 20
                            # workers from 8 (0.72 -> 0.675 s/it); off by default, its augmentation draws differ.
                            episode_streams=None,
                            tokenizer_config="${model.config.vlm_config.tokenizer}",
                        ),
                    )
                },
            ),
        ),
        dataloader_val=None,
        upload_reproducible_setup=False,
    ),
    flags={"allow_objects": True},
)


for _item in [action_expert_robodojo_nano]:
    _name = [k for k, v in globals().items() if v is _item][0]
    cs.store(group="experiment", package="_global_", name=_name, node=_item)
