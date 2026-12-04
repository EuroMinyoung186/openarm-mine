# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""``action_expert_gr1_nano`` — external action-expert (option B) GR1 humanoid
tabletop recipe.

Same data path as ``action_policy_gr1_nano`` (GR00T-X-Embodiment-Sim LeRobot dirs,
29D absolute joint actions, single 256x256 ``ego_view``, env-driven temporal layout
via ``GR1_CHUNK_LENGTH`` / ``GR1_ACTION_VIDEO_FREQ_RATIO``), but the model is
``ActionExpertMoTModel``: the inline action pathway is replaced by an external head
that reads the backbone. This is the GR1 sibling of
``action_expert_robocasa_gr00t_nano``.

The arm this file exists for is ``coupling='dit4dit'`` (the WAM head),
but nothing here is dit4dit-specific: the defaults below are the ordinary ActionDiT
ones, exactly as in the RoboCasa sibling, so a future one_way/joint GR1 arm needs no
change to this file.

STATE PREFIX IS NOT SUPPORTED BY THE dit4dit ARM. ``GR1_STATE_PREFIX=1`` prepends the
current 29D state as an extra clean row in the ACTION stream, which the WAM head cannot
tell apart from an action: it would train on 17 rows and generate 16 at inference, so
row 0 of every predicted chunk would be the state slot. The launcher refuses the
combination and ``network._forward_dit4dit`` asserts on the row count. It is left
readable here because the inline GR1 reference run
(``action_policy_gr1_robocasa_recipe_latent4_8gpu_b1024_16k``) does use it.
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

# Every knob below is read from the SAME environment variable as action_policy_gr1_nano,
# on purpose: the two recipes then describe the same data with one env, and an
# action-expert arm can be compared to its inline sibling without re-deriving the layout.
_TASKS_ENV = os.environ.get("GR1_TASKS", "").strip()
_TASKS = [s.strip() for s in _TASKS_ENV.split(",") if s.strip()] or None
_CHUNK_LENGTH = int(os.environ.get("GR1_CHUNK_LENGTH", "16"))
_ACTION_VIDEO_FREQ_RATIO = int(os.environ.get("GR1_ACTION_VIDEO_FREQ_RATIO", "1"))
_NUM_HISTORY_VIDEO_LATENTS = int(os.environ.get("GR1_NUM_HISTORY_VIDEO_LATENTS", "0"))
_STRICT_HISTORY_VIDEO_LATENTS = int(os.environ.get("GR1_STRICT_HISTORY_VIDEO_LATENTS", "0"))
_STATE_PREFIX = bool(int(os.environ.get("GR1_STATE_PREFIX", "0")))  # see module docstring
_ACTION_REPRESENTATION = os.environ.get("GR1_ACTION_REPRESENTATION", "absolute")


def _action_expert_gr1_nano_model_config() -> dict:
    cfg = copy.deepcopy(NANO_MODEL_CONFIG)  # action_gen=True, max_action_dim=64
    cfg["max_num_tokens_after_packing"] = 74000
    cfg["activation_checkpointing"]["mode"] = "selective"
    cfg["diffusion_expert_config"]["load_weights_from_pretrained"] = False
    cfg["rectified_flow_training_config"]["loss_scale"] = 10.0
    cfg["rectified_flow_training_config"]["image_loss_scale"] = None
    cfg["tokenizer"]["encode_exact_durations"] = [17, 61, 73]  # match Cosmos3 base (do NOT reduce)

    # ── action-expert deltas (identical to action_expert_robocasa_gr00t_nano) ───────
    cfg["rectified_flow_training_config"]["independent_action_schedule"] = True
    cfg["rectified_flow_training_config"]["shift_action"] = 5
    cfg["action_expert"] = dict(
        hidden_size=1024,
        num_layers=36,
        intermediate_size=4096,
        timestep_conditioning="adaln_zero",
        modulation_granularity="per_token",
        cross_kv_source="gen_und",
        layer_mapping="identity",
        # Reverse-ladder knobs, spelled out at their dataclass defaults for the same hydra
        # reason as the dit4dit_* block below: plain-path overrides compose only for keys
        # that already exist here, and the shared ladder launcher emits all four unconditionally (AE_CONST_LAYER / AE_HEADS / AE_MOD_SOURCE /
        # AE_BLOCK_ATTENTION). Values match ActionExpertConfig, so no existing run changes.
        constant_backbone_layer=21,  # rung A, read only when layer_mapping="constant"
        num_attention_heads=32,  # rung D
        modulation_source="shared",  # rung G
        block_attention="fused",  # rung E
        init="interp_from_gen",
        coupling="one_way",
        train_backbone=True,
        detach_backbone_kv=False,
        # Rung H's knob, at its dataclass default for the same hydra reason. None = the
        # capture rides the video-training forward at whatever sigma the scheduler drew;
        # 1.0 = a separate no_grad extraction forward with the future latents replaced by
        # pure noise, which is what serving does every time
        # (prefill_backbone_kv(stamp_future_sigma=1.0)). one_way only.
        capture_sigma_future=None,
        # capture_grad at its dataclass default for the same reason: the launcher's
        # model.config.action_expert.capture_grad override composes only if the key exists here.
        # False = that extraction forward runs under no_grad; True = with grad (action loss reaches the backbone).
        capture_grad=False,
        # dit4dit (WAM head) knobs at their dataclass defaults so hydra can compose the
        # launcher's model.config.action_expert.dit4dit_* overrides (plain-path overrides
        # only compose for keys that already exist).
        dit4dit_feature_layer=21,
        # Multi-layer conditioning (one tap per cross block); None = the single-layer
        # arm. Listed for the same hydra reason as the knobs around it.
        dit4dit_feature_layers=None,
        dit4dit_extract_early_exit=False,
        dit4dit_cross_kv_source="gen_only",
        # Which stage of the captured layer feeds the head: "hidden" (block output,
        # re-projected by the head) or "attn_kv" (the backbone's own k/v, mrope already
        # applied). Listed here for the same hydra reason as the knobs around it.
        dit4dit_cross_kv_stage="hidden",
        dit4dit_head=None,
    )
    return cfg


action_expert_gr1_nano = LazyDict(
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
            name="action_expert_gr1_nano",
            wandb_mode="disabled",
        ),
        model=dict(
            config=_action_expert_gr1_nano_model_config(),
        ),
        optimizer=dict(
            betas=[0.9, 0.99],
            eps=1.0e-08,
            fused=True,
            # Gen tower + VFM heads + the external expert; und tower frozen by omission.
            # The inline action heads (action2llm/llm2action/action_modality_embed) do not
            # exist in this model, which is why this list differs from action_policy_gr1_nano.
            keys_to_select=[
                "moe_gen",
                "time_embedder",
                "vae2llm",
                "llm2vae",
                "action_dit",
            ],
            lr=5.0e-05,
            # Same 5x the inline GR1 recipe gives its fresh action heads — the expert is
            # from-scratch either way (adaLN zero-init for the ActionDiT, plain scratch for
            # the WAM head), so it gets the action-pathway LR, not the backbone's.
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
            cudnn=dict(benchmark=True, deterministic=False),
            ddp=dict(broadcast_buffers=True, find_unused_parameters=False, static_graph=True),
            grad_scaler_args=dict(enabled=False),
            callbacks=dict(
                # AOT-compile the VAE encoder once shapes settle (iter 3), as in the RoboCasa
                # action-expert sibling. The GR1 dataset auto-detects pixel size
                # (resolution=None below) rather than naming a bucket, but every GR1 sample is
                # a single 256x256 ego_view, which is exactly VIDEO_RES_SIZE_INFO["256"]["1,1"]
                # — so "256" is the right warmup key. The callback does not pass an
                # aspect_ratio, so all five ratios at that key get compiled and four go unused;
                # that is the same cost the RoboCasa arms already pay.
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
            # Skip net_ema (EMA warm-starts from net) and the expert itself. An inline-action
            # base checkpoint's action2llm/... keys simply don't exist in this model.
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
            dataset_name="action_gr1",
            max_samples_per_batch=128,  # launcher lowers it for the two-forward dit4dit step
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
                            mode="policy",  # dit4dit launchers override to forward_dynamics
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


for _item in [action_expert_gr1_nano]:
    _name = [k for k, v in globals().items() if v is _item][0]
    cs.store(group="experiment", package="_global_", name=_name, node=_item)
