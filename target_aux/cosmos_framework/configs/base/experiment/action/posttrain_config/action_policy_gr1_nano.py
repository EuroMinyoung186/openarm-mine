# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""``action_policy_gr1_nano`` — Cosmos3-Nano GR1 humanoid tabletop action-policy SFT recipe.

Feeds ``GR1LeRobotDataset`` (29D absolute joint positions sliced from the raw 44D
humanoid target, quantile-normalized, single 256x256 ego_view camera) and trains the
generation + action heads from the public ``nvidia/Cosmos3-Nano`` base.

This is the GR1 sibling of ``action_policy_libero_all_nano`` and deliberately reuses the
OFFICIAL LIBERO recipe scalars verbatim (lr 5e-5 + 5x action-head multiplier, FusedAdam
betas/eps/wd, LambdaLinear, loss_scale 10 + image_loss_scale None, selective AC, fresh
diffusion-expert init, action-head skip-load, EMA, encode_exact_durations=[17, 61, 73]).
Only the data contract differs -- embodiment, action space, and camera set:

    knob                LIBERO-all                  GR1
    domain              libero (5)                  gr1 (17)
    action              10D rot6d frame-wise-rel    29D absolute joint position
    normalization       quantile_rot                quantile (bundled q01/q99)
    camera              concat_view -> 256x512      single ego_view -> 256x256
    datasets            4 suites, equal mix         1 dataset (suite subdirs via GR1_TASKS)

``GR1_ROOT`` is the GR00T-X-Embodiment-Sim parent dir (LeRobot v2.0: one parquet + mp4
per episode). ``GR1_TASKS`` is an optional comma-separated suite allowlist; unset = all
suites under the root.
"""

import copy
import os

from hydra.core.config_store import ConfigStore

from cosmos_framework.configs.base.experiment.sft.models.nano_model_config import NANO_MODEL_CONFIG
from cosmos_framework.data.generator.action.datasets.action_sft_dataset import get_action_gr1_sft_dataset
from cosmos_framework.data.generator.joint_dataloader import (
    PackingDataLoader,
    RankPartitionedDataLoader,
)
from cosmos_framework.utils.lazy_config import LazyCall as L
from cosmos_framework.utils.lazy_config import LazyDict

cs = ConfigStore.instance()

# Optional suite allowlist, e.g. GR1_TASKS="gr1_unified.PnPBottleToCabinetClose_...,gr1_unified.PnPCanToDrawerClose_..."
# Unset => every suite subdir under GR1_ROOT.
_TASKS_ENV = os.environ.get("GR1_TASKS", "").strip()
_TASKS = [s.strip() for s in _TASKS_ENV.split(",") if s.strip()] or None

# Opt-in temporal-layout knobs (ADDITIVE; unset => chunk 16 / dense video => 5 latents,
# mirroring the official LIBERO layout). GR1_CHUNK_LENGTH=8 + GR1_ACTION_VIDEO_FREQ_RATIO=2
# gives the FastWAM / DiT4DiT "latent1" layout: 8 dense actions, video subsampled every 2nd
# frame => 5-frame clip => 2 latents (1 cond + 1 future). The subsampled clip's real-time
# alignment requires the model config to enable FPS modulation
# (model.config.diffusion_expert_config.enable_fps_modulation=True) and a matching
# encode_exact_durations (e.g. [5]); the latent1 launcher injects both. ratio must divide
# chunk_length, and chunk_length must stay divisible by 4.
_CHUNK_LENGTH = int(os.environ.get("GR1_CHUNK_LENGTH", "16"))
_ACTION_VIDEO_FREQ_RATIO = int(os.environ.get("GR1_ACTION_VIDEO_FREQ_RATIO", "1"))
# Clean VIDEO history latents (opt-in, default 0 = official single-frame conditioning).
# GR1_NUM_HISTORY_VIDEO_LATENTS=1 prepends 1 clean past latent before the current frame
# (real frame-stacking, not autoregressive rollout).
_NUM_HISTORY_VIDEO_LATENTS = int(os.environ.get("GR1_NUM_HISTORY_VIDEO_LATENTS", "0"))
# STRICT video history (opt-in, default 0; mutually exclusive with NUM_HISTORY). Encodes a
# SECOND clip so "now" keeps a sharp 1:1 latent while S blurred recent-past latents are added
# -- a single-variable history ablation that holds sharp-now + future identical to baseline.
_STRICT_HISTORY_VIDEO_LATENTS = int(os.environ.get("GR1_STRICT_HISTORY_VIDEO_LATENTS", "0"))
# Proprioceptive state prefixing (opt-in, default 0 = pure VLA, matching official LIBERO).
_STATE_PREFIX = bool(int(os.environ.get("GR1_STATE_PREFIX", "0")))
# Action target space (opt-in, default "absolute" = native GR1 joint target).
# GR1_ACTION_REPRESENTATION=relative predicts action[t] - state[start] instead, using
# gr1_lerobot_relative_stats.json. Orthogonal to GR1_STATE_PREFIX (target vs input), so
# the two can be ablated independently. Eval must add state[start] back after
# denormalizing -- an absolute-trained checkpoint served as relative (or vice versa) is
# silently wrong, so the launcher must keep the two ends in sync.
_ACTION_REPRESENTATION = os.environ.get("GR1_ACTION_REPRESENTATION", "absolute")


def _action_policy_gr1_nano_model_config() -> dict:
    """GR1 model config — identical to the official LIBERO one.

    A GR1 sample carries roughly HALF the vision tokens of a LIBERO sample (single
    256x256 ego_view vs concat_view 256x512), so the 74000 packed-token cap is if
    anything conservative here; it is kept identical so the two recipes stay
    comparable. Keep ``encode_exact_durations=[17, 61, 73]`` to match the Cosmos3-Nano
    base (the latent1 launcher overrides it when the clip length changes).
    """
    cfg = copy.deepcopy(NANO_MODEL_CONFIG)  # action_gen=True, max_action_dim=64
    cfg["max_num_tokens_after_packing"] = 74000
    cfg["activation_checkpointing"]["mode"] = "selective"
    cfg["diffusion_expert_config"]["load_weights_from_pretrained"] = False
    cfg["rectified_flow_training_config"]["loss_scale"] = 10.0
    cfg["rectified_flow_training_config"]["image_loss_scale"] = None
    cfg["tokenizer"]["encode_exact_durations"] = [17, 61, 73]  # match Cosmos3 base + reference SFT (do NOT reduce)
    return cfg


action_policy_gr1_nano = LazyDict(
    dict(
        defaults=[
            {"override /model": "mot_fsdp"},
            {"override /data_train": None},
            {"override /data_val": None},
            # FusedAdam with fp32 master_weights + eps 1e-8 (bf16 params + eps 1e-6
            # diverged on the action loss).
            {"override /optimizer": "fusedadamw"},
            {"override /scheduler": "lambdalinear"},  # linear LR decay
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
            group="action_sft",
            name="action_policy_gr1_nano",
            wandb_mode="disabled",
        ),
        model=dict(
            config=_action_policy_gr1_nano_model_config(),
        ),
        optimizer=dict(
            betas=[0.9, 0.99],
            eps=1.0e-08,
            fused=True,  # popped by build_optimizer for FusedAdam (fused by construction)
            # Train the generation + action heads.
            keys_to_select=[
                "moe_gen",
                "time_embedder",
                "vae2llm",
                "llm2vae",
                "action2llm",
                "llm2action",
                "action_modality_embed",
            ],
            lr=5.0e-05,
            lr_multipliers={
                "action2llm": 5.0,
                "llm2action": 5.0,
                "action_modality_embed": 5.0,
            },
            optimizer_type="FusedAdam",
            weight_decay=0.05,
        ),
        scheduler=dict(
            lr_scheduler_type="LambdaLinear",
            cycle_lengths=[100],  # smoke: 100 iters (real run sets via TOML)
            f_max=[1.0],
            f_min=[0.0],
            f_start=[1.0e-06],
            verbosity_interval=0,
            warm_up_steps=[0],  # smoke (real run sets via TOML)
        ),
        trainer=dict(
            distributed_parallelism="fsdp",
            grad_accum_iter=1,  # real run sets via TOML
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
            cudnn=dict(benchmark=True, deterministic=False),
            ddp=dict(broadcast_buffers=True, find_unused_parameters=False, static_graph=True),
            grad_scaler_args=dict(enabled=False),
            callbacks=dict(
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
            # Skip net_ema (EMA warm-starts from net, see dcp.py) and the action heads, so
            # they init fresh from the base (the public Cosmos3-Nano base has no GR1-trained
            # action heads).
            keys_to_skip_loading=[
                "net_ema.",
                "action2llm",
                "llm2action",
                "action_modality_embed",
                "action_pos_embed",
            ],
            load_ema_to_reg=False,
            load_path="???",  # Cosmos3-Nano DCP dir; supply via TOML/env
            load_training_state=False,
            only_load_scheduler_state=False,
            save_iter=100,
            strict_resume=False,  # base init: tolerate key set differences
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
            dataset_name="action_gr1",
            max_samples_per_batch=128,  # peak-mem bound; global = 128 x DP8 x grad_accum = 1024
            max_sequence_length=None,  # None disables token packing (TOML can't express null)
            patch_spatial=2,
            sound_latent_fps=0,
            tokenizer_spatial_compression_factor=16,
            tokenizer_temporal_compression_factor=4,
            dataloader=L(RankPartitionedDataLoader)(
                batch_size=1,
                in_order=False,
                num_workers=20,
                persistent_workers=True,
                pin_memory=True,
                prefetch_factor=4,
                sampler=None,
                # Shuffling is handled by the dataset (iterable_shuffle=True below):
                # ActionIterableShuffleDataset streams rank x worker-sharded, episode-order-
                # shuffled, sequential-within-episode.
                # Single GR1 dataset: GR1_TASKS selects suite subdirs under GR1_ROOT (unset =
                # all). One entry, so this runs on any world_size (unlike libero-all, whose
                # 4-way mix needs world_size >= 4).
                datasets={
                    "gr1": dict(
                        ratio=1,
                        dataset=L(get_action_gr1_sft_dataset)(
                            root="${oc.env:GR1_ROOT}",
                            tasks=_TASKS,
                            fps=20.0,
                            chunk_length=_CHUNK_LENGTH,
                            action_video_freq_ratio=_ACTION_VIDEO_FREQ_RATIO,
                            num_history_video_latents=_NUM_HISTORY_VIDEO_LATENTS,
                            strict_history_video_latents=_STRICT_HISTORY_VIDEO_LATENTS,
                            mode="policy",
                            viewpoint="ego_view",
                            state_prefix=_STATE_PREFIX,
                            action_representation=_ACTION_REPRESENTATION,
                            resolution=None,
                            max_action_dim="${model.config.max_action_dim}",
                            cfg_dropout_rate=0.1,
                            format_prompt_as_json=True,
                            iterable_shuffle=True,
                            episode_shuffle_seed=42,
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


for _item in [action_policy_gr1_nano]:
    _name = [k for k, v in globals().items() if v is _item][0]
    cs.store(group="experiment", package="_global_", name=_name, node=_item)
