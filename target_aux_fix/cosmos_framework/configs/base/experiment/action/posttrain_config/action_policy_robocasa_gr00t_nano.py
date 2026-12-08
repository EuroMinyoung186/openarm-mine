# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""``action_policy_robocasa_gr00t_nano`` — Cosmos3-Nano RoboCasa GR00T-300 action-policy SFT.

Feeds ``RoboCasaGr00tLeRobotDataset`` (``robocasa_mg_gr00t_300``: 12D per-step delta
actions, meanstd-normalized, three 256x256 views in a DROID-style "T" stack -> 384x256)
and trains the generation + action heads from the public ``nvidia/Cosmos3-Nano`` base.

Sibling of ``action_policy_libero_all_nano`` / ``action_policy_gr1_nano``, reusing the
OFFICIAL LIBERO recipe scalars verbatim (lr 5e-5 + 5x action-head multiplier, FusedAdam
betas/eps/wd, LambdaLinear, loss_scale 10 + image_loss_scale None, selective AC, fresh
diffusion-expert init, action-head skip-load, EMA, encode_exact_durations=[17, 61, 73]).
Only the data contract differs:

    knob                LIBERO-all                  RoboCasa GR00T-300
    domain              libero (5)                  robocasa_gr00t (10)
    action              10D rot6d frame-wise-rel    12D per-step delta
    normalization       quantile_rot                meanstd
    camera              concat_view -> 256x512      wrist/left/right "T" -> 384x256
    datasets            4 suites, equal mix         1 dataset

Resolution: the 1.5-aspect T-stack snaps to the ``9,16`` bucket (192x320) under the stock
``"256"`` tier, which is what the reference run trained at — so ``resolution="256"`` IS the
reference here. (The pre-rebase fork needed a separate ``"256_stock"`` tier only because it
had added a custom ``7,11`` bucket to its own ``"256"``; upstream has no such bucket.)

``ROBOCASA_GR00T_ROOT`` is the LeRobot v2.0 dataset dir.
"""

import copy
import os

from hydra.core.config_store import ConfigStore

from cosmos_framework.configs.base.experiment.sft.models.nano_model_config import NANO_MODEL_CONFIG
from cosmos_framework.data.generator.action.datasets.action_sft_dataset import (
    get_action_robocasa_gr00t_sft_dataset,
)
from cosmos_framework.data.generator.joint_dataloader import (
    PackingDataLoader,
    RankPartitionedDataLoader,
)
from cosmos_framework.utils.lazy_config import LazyCall as L
from cosmos_framework.utils.lazy_config import LazyDict

cs = ConfigStore.instance()

_CHUNK_LENGTH = int(os.environ.get("ROBOCASA_GR00T_CHUNK_LENGTH", "16"))
# Opt-in video subsampling (ADDITIVE; unset => dense video => 5 latents). ratio N keeps all
# chunk_length actions at native rate but takes every Nth VIDEO frame, giving a
# chunk_length//N + 1 frame clip. chunk 16 + ratio 2 => 9 frames => 3 latents (1 cond + 2
# future). The sparser clip is realigned to real time by per-modality FPS (the dataset emits
# conditioning_fps = fps/ratio, conditioning_fps_action = fps), which requires the model
# config to enable FPS modulation
# (model.config.diffusion_expert_config.enable_fps_modulation=True) and a matching
# encode_exact_durations (e.g. [9]); the launcher injects both. ratio must divide
# chunk_length, and the frame count must stay on a causal-VAE boundary (4n+1).
_ACTION_VIDEO_FREQ_RATIO = int(os.environ.get("ROBOCASA_GR00T_ACTION_VIDEO_FREQ_RATIO", "1"))
# Reference bucket set; see the module docstring. Override only for a higher-res variant.
_RESOLUTION = os.environ.get("ROBOCASA_GR00T_RESOLUTION", "256")


def _action_policy_robocasa_gr00t_nano_model_config() -> dict:
    """RoboCasa GR00T model config — identical to the official LIBERO one.

    Keep ``encode_exact_durations=[17, 61, 73]`` to match the Cosmos3-Nano base.
    """
    cfg = copy.deepcopy(NANO_MODEL_CONFIG)  # action_gen=True, max_action_dim=64
    cfg["max_num_tokens_after_packing"] = 74000
    cfg["activation_checkpointing"]["mode"] = "selective"
    cfg["diffusion_expert_config"]["load_weights_from_pretrained"] = False
    cfg["rectified_flow_training_config"]["loss_scale"] = 10.0
    cfg["rectified_flow_training_config"]["image_loss_scale"] = None
    cfg["tokenizer"]["encode_exact_durations"] = [17, 61, 73]  # match Cosmos3 base + reference SFT (do NOT reduce)
    return cfg


action_policy_robocasa_gr00t_nano = LazyDict(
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
            name="action_policy_robocasa_gr00t_nano",
            wandb_mode="disabled",
        ),
        model=dict(
            config=_action_policy_robocasa_gr00t_nano_model_config(),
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
            # they init fresh from the base (the public Cosmos3-Nano base has no
            # RoboCasa-trained action heads).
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
            dataset_name="action_robocasa_gr00t",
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
                # Shuffling is handled by the dataset (iterable_shuffle=True below).
                # Single dataset, so this runs at any world_size (unlike libero-all's 4-way mix).
                datasets={
                    "robocasa_gr00t": dict(
                        ratio=1,
                        dataset=L(get_action_robocasa_gr00t_sft_dataset)(
                            root="${oc.env:ROBOCASA_GR00T_ROOT}",
                            fps=20.0,
                            chunk_length=_CHUNK_LENGTH,
                            action_video_freq_ratio=_ACTION_VIDEO_FREQ_RATIO,
                            mode="policy",
                            viewpoint="concat_view",
                            action_normalization="meanstd",
                            resolution=_RESOLUTION,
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


for _item in [action_policy_robocasa_gr00t_nano]:
    _name = [k for k, v in globals().items() if v is _item][0]
    cs.store(group="experiment", package="_global_", name=_name, node=_item)
