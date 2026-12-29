# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Video-ONLY GR1 humanoid tabletop SFT — adapts the gen tower to GR1 video.

The GR1 sibling of ``video_robocasa_gr00t_nano``, and the same idea: same dataset,
temporal layout and optimizer scalars as ``action_expert_gr1_nano``, with the action
pathway removed entirely:

* ``mode="image2video"`` — ``build_sequence_plan_from_mode`` sets ``has_action=False``,
  so ``ActionTransformPipeline`` nullifies every action field and the packer emits no
  action tokens.
* ``action_gen=False`` — the network builds no action modules and ``omni_mot_model``
  skips the action flow-matching loss entirely.
* ``keys_to_select`` is exactly the backbone set the action-expert recipes train
  (``moe_gen``/``time_embedder``/``vae2llm``/``llm2vae``) minus the action heads, so the
  resulting checkpoint drops straight into an action run as its base.

Purpose: produce a GR1-adapted backbone to initialise a FROZEN-backbone action-expert run
(``train_backbone=False``) — the ``…_h512stride2_detach_waver_vbasefrozen_sigma1_…`` arms.
Freezing the stock Cosmos3-Nano backbone would confound "does the backbone need to adapt?"
with "has the backbone ever seen GR1?" — this run separates the two.

STATE PREFIX IS FORCED OFF here, unlike ``action_expert_gr1_nano`` which reads
``GR1_STATE_PREFIX``. There is no action stream to prepend a state row to: the transform
nullifies it either way, and honouring the env would only suggest the knob does something.

``mode="image2video"`` NEEDS NO DATASET CHANGE on the GR1 side. ``GR1LeRobotDataset`` does
not validate ``mode`` against ``_MODE_CHOICES`` in ``__init__`` (unlike
``RoboCasaGr00tLeRobotDataset``, which had to be taught the string explicitly), and
``_choose_mode`` passes any non-``"joint"`` value straight through — so ``"joint"`` still
never samples it.

Env: ``GR1_ROOT``, plus the shared knobs ``GR1_TASKS`` / ``GR1_CHUNK_LENGTH`` /
``GR1_ACTION_VIDEO_FREQ_RATIO`` / ``GR1_NUM_HISTORY_VIDEO_LATENTS`` /
``GR1_STRICT_HISTORY_VIDEO_LATENTS``.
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

# Read from the SAME environment variables as action_expert_gr1_nano, so the video-only run
# sees byte-identical clips to the action run it will initialise.
_TASKS_ENV = os.environ.get("GR1_TASKS", "").strip()
_TASKS = [s.strip() for s in _TASKS_ENV.split(",") if s.strip()] or None
_CHUNK_LENGTH = int(os.environ.get("GR1_CHUNK_LENGTH", "16"))
_ACTION_VIDEO_FREQ_RATIO = int(os.environ.get("GR1_ACTION_VIDEO_FREQ_RATIO", "1"))
_NUM_HISTORY_VIDEO_LATENTS = int(os.environ.get("GR1_NUM_HISTORY_VIDEO_LATENTS", "0"))
_STRICT_HISTORY_VIDEO_LATENTS = int(os.environ.get("GR1_STRICT_HISTORY_VIDEO_LATENTS", "0"))


def _video_gr1_nano_model_config() -> dict:
    cfg = copy.deepcopy(NANO_MODEL_CONFIG)  # action_gen=True by default
    # Video-only: no action tokens, no action loss, no action modules.
    cfg["action_gen"] = False
    cfg["max_num_tokens_after_packing"] = 74000
    cfg["activation_checkpointing"]["mode"] = "selective"
    cfg["diffusion_expert_config"]["load_weights_from_pretrained"] = False
    cfg["rectified_flow_training_config"]["loss_scale"] = 10.0
    cfg["rectified_flow_training_config"]["image_loss_scale"] = None
    cfg["tokenizer"]["encode_exact_durations"] = [17, 61, 73]  # match Cosmos3-Nano base
    return cfg


video_gr1_nano = LazyDict(
    dict(
        defaults=[
            {"override /model": "mot_fsdp"},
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
            group="video_sft",
            name="video_gr1_nano",
            wandb_mode="disabled",
        ),
        model=dict(
            config=_video_gr1_nano_model_config(),
        ),
        optimizer=dict(
            betas=[0.9, 0.99],
            eps=1.0e-08,
            fused=True,
            # Generation tower + VAE bridges only — the same backbone set the action-expert
            # recipes train, minus the action heads. No lr_multipliers: there is no fresh
            # action module to accelerate.
            keys_to_select=[
                "moe_gen",
                "time_embedder",
                "vae2llm",
                "llm2vae",
            ],
            lr=5.0e-05,
            optimizer_type="FusedAdam",
            weight_decay=0.05,
        ),
        scheduler=dict(
            lr_scheduler_type="LambdaLinear",
            cycle_lengths=[100],  # smoke: real run sets via TOML
            f_max=[1.0],
            f_min=[0.0],
            f_start=[1.0e-06],
            verbosity_interval=0,
            warm_up_steps=[0],  # smoke: real run sets via TOML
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
            cudnn=dict(benchmark=True, deterministic=False),
            ddp=dict(broadcast_buffers=True, find_unused_parameters=False, static_graph=True),
            grad_scaler_args=dict(enabled=False),
            callbacks=dict(
                # AOT-compile the VAE encoder once shapes settle (iter 3), as in every GR1
                # action recipe. Every GR1 sample is a single 256x256 ego_view, which is
                # exactly VIDEO_RES_SIZE_INFO["256"]["1,1"], so "256" is the right warmup
                # key even though the dataset auto-detects pixel size (resolution=None).
                # Pure speed — it touches no weight, so it does not make this checkpoint
                # any less of a drop-in base for the action arms.
                compile_tokenizer=dict(
                    compile_after_iterations=3,
                    enabled=True,
                    warmup_resolutions=["256"],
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
            # Skip net_ema (EMA warm-starts from net, see dcp.py). No action-head skips:
            # action_gen=False means those modules do not exist here.
            keys_to_skip_loading=[
                "net_ema.",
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
            max_samples_per_batch=128,  # peak-mem bound; launcher overrides for gbs 256
            max_sequence_length=None,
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
                # Single GR1 dataset (GR1_TASKS selects suite subdirs under GR1_ROOT),
                # so this runs at any world_size.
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
                            # Video-only: no action tokens in the packed sequence.
                            mode="image2video",
                            viewpoint="ego_view",
                            # Forced off, not read from GR1_STATE_PREFIX — see the module
                            # docstring. There is no action stream to prefix.
                            state_prefix=False,
                            # Inert with has_action=False; left at the default so the line
                            # reads the same as the action recipe's.
                            action_representation="absolute",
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


for _item in [video_gr1_nano]:
    _name = [k for k, v in globals().items() if v is _item][0]
    cs.store(group="experiment", package="_global_", name=_name, node=_item)
