# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""``action_expert_robocasa_gr00t_nano`` — joint gen-tower + external ActionDiT
(option B) RoboCasa GR00T-300 recipe.

Same data path as ``action_policy_robocasa_gr00t_nano`` (robocasa_mg_gr00t_300
LeRobot dir, env-driven temporal layout: ``ROBOCASA_GR00T_CHUNK_LENGTH`` /
``ROBOCASA_GR00T_ACTION_VIDEO_FREQ_RATIO`` / ``ROBOCASA_GR00T_RESOLUTION``),
but the model is ``ActionExpertMoTModel``: the inline action pathway is
replaced by an external ~0.84B ActionDiT reading the backbone's captured
per-layer K/V (co_denoise, coupling="one_way" default). Gen tower + VFM heads
co-train on the video loss exactly like the inline recipe (EMA / torch.compile
/ selective AC unchanged). See docs/action_expert_design.md and the libero
sibling ``action_expert_libero_nano``.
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

# Same opt-in temporal-layout knobs as action_policy_robocasa_gr00t_nano
# (latent2/stride2 = chunk 16 / ratio 2, injected by the launcher).
_CHUNK_LENGTH = int(os.environ.get("ROBOCASA_GR00T_CHUNK_LENGTH", "16"))
_ACTION_VIDEO_FREQ_RATIO = int(os.environ.get("ROBOCASA_GR00T_ACTION_VIDEO_FREQ_RATIO", "1"))
_RESOLUTION = os.environ.get("ROBOCASA_GR00T_RESOLUTION", "256")
# Clean VIDEO history (opt-in, default 0 = current frame only). H>0 extends the
# sampled clip back by H*tcf*ratio frames, so the launcher must widen
# model.config.tokenizer.encode_exact_durations to match (H*tcf + chunk//ratio + 1).
# Mirrors LIBERO_NUM_HISTORY_VIDEO_LATENTS in action_expert_libero_nano.
_NUM_HISTORY_VIDEO_LATENTS = int(os.environ.get("ROBOCASA_GR00T_NUM_HISTORY_VIDEO_LATENTS", "0"))


def _action_expert_robocasa_gr00t_nano_model_config() -> dict:
    cfg = copy.deepcopy(NANO_MODEL_CONFIG)  # action_gen=True, max_action_dim=64
    cfg["max_num_tokens_after_packing"] = 74000
    cfg["activation_checkpointing"]["mode"] = "selective"
    cfg["diffusion_expert_config"]["load_weights_from_pretrained"] = False
    cfg["rectified_flow_training_config"]["loss_scale"] = 10.0
    cfg["rectified_flow_training_config"]["image_loss_scale"] = None
    cfg["tokenizer"]["encode_exact_durations"] = [17, 61, 73]  # match Cosmos3 base (do NOT reduce)

    # ── action-expert deltas (identical to action_expert_libero_nano) ───────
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
        # Reverse-ladder knobs, spelled out at their dataclass defaults for the same
        # hydra reason as the dit4dit_* block below: plain-path overrides compose only
        # for keys that already exist here, and the ladder launcher emits all four
        # unconditionally (AE_CONST_LAYER / AE_HEADS / AE_MOD_SOURCE /
        # AE_BLOCK_ATTENTION), so every arm — baseline included — died at composition
        # without them. Values match ActionExpertConfig, so no existing run changes.
        constant_backbone_layer=21,  # rung A, read only when layer_mapping="constant"
        num_attention_heads=32,  # rung D
        modulation_source="shared",  # rung G
        block_attention="fused",  # rung E
        init="interp_from_gen",
        coupling="one_way",
        train_backbone=True,
        detach_backbone_kv=False,
        # Rung H's knob, spelled out at its dataclass default for the same hydra reason as
        # the ladder knobs above: plain-path overrides compose only for keys that already
        # exist here, so the launcher's model.config.action_expert.capture_sigma_future
        # override would die at composition without this line. None = the capture rides the
        # video-training forward at whatever sigma the scheduler drew; 1.0 = a separate
        # no_grad extraction forward with the future latents replaced by pure noise, which
        # is what serving does every time.
        capture_sigma_future=None,
        # capture_grad at its dataclass default for the same reason: the launcher's
        # model.config.action_expert.capture_grad override composes only if the key exists here.
        # False = that extraction forward runs under no_grad; True = with grad (action loss reaches the backbone).
        capture_grad=False,
        # dit4dit (WAM head) knobs, spelled out at their dataclass defaults so the
        # values are unchanged for every existing run. They are listed here because
        # hydra only composes plain-path overrides for keys that already exist —
        # without them the launcher's model.config.action_expert.dit4dit_* override
        # dies with a ConfigCompositionException.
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
        # Same reason as the two above, and it bites harder: the waver arm's launcher
        # overrides dit4dit_head={train_time_schedule:waver,...} and would have died at
        # composition without the key existing here.
        dit4dit_head=None,
        # FRED self-distillation knobs (action_expert/fred_selfdistill.py) at their dataclass
        # defaults, listed for the same hydra reason; fred_sd_layers=None = off.
        fred_sd_layers=None,
        fred_sd_gamma=0.1,
        fred_sd_num_prototypes=4096,
        fred_sd_tau_student=0.1,
        fred_sd_tau_teacher=0.04,
        fred_sd_center_momentum=0.9,
        fred_sd_head_ema_momentum=0.996,
        fred_sd_teacher_sigma=0.25,
        fred_sd_grad_accum=1,  # must equal trainer.grad_accum_iter when FRED is on (scripts/train.py checks it)
        # Expert-block dropout (ActionExpertConfig.dropout) at its default 0, same hydra reason.
        dropout=0.0,
        # FRED augmentation's hue step on the GPU (ActionExpertConfig.image_aug_hue_on_gpu), default off, same hydra
        # reason. The RoboCasa dataset below reads this value, so one override sets both sides.
        image_aug_hue_on_gpu=False,
    )
    return cfg


action_expert_robocasa_gr00t_nano = LazyDict(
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
            name="action_expert_robocasa_gr00t_nano",
            wandb_mode="disabled",
        ),
        model=dict(
            config=_action_expert_robocasa_gr00t_nano_model_config(),
        ),
        optimizer=dict(
            betas=[0.9, 0.99],
            eps=1.0e-08,
            fused=True,
            # Joint default: gen tower + VFM heads + external ActionDiT (the
            # inline action heads don't exist in this model); und tower frozen
            # by not being selected.
            keys_to_select=[
                "moe_gen",
                "time_embedder",
                "vae2llm",
                "llm2vae",
                "action_dit",
                # FRED's student heads (parameters only when fred_sd_layers is set; with FRED off nothing matches).
                # Without it, FRED turned on through a hydra override trains with frozen student heads.
                "fred_sd_student",
            ],
            lr=5.0e-05,
            # The ActionDiT is effectively from-scratch (adaLN zero-init makes
            # the trunk an identity at step 0; interp only warm-starts resized
            # projections), so give it the same 5x the inline recipe gave its
            # fresh action heads — effective peak 5e-5 x f_max 0.4 x 5 = 1e-4,
            # matching the reference action pathway while the backbone stays
            # at 2e-5.
            # fred_sd_student: the FRED self-distillation student heads (fresh modules, same 5x).
            # Declared here because lr_multipliers is a struct dict that overrides cannot extend;
            # no parameter matches it unless model.config.action_expert.fred_sd_layers is set.
            lr_multipliers={"action_dit": 5.0, "fred_sd_student": 5.0},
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
                # AOT-compile the VAE encoder once shapes settle (iter 3). This
                # recipe is the ideal case: a single resolution bucket and fixed
                # encode_exact_durations, so the compiled graph never respecializes.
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
            # Skip net_ema and the expert (fresh interp_from_gen warm start from
            # the loaded gen tower). An inline-action base checkpoint's
            # action2llm/... keys simply don't exist in this model.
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
            dataset_name="action_robocasa_gr00t",
            max_samples_per_batch=128,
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
                # Single dataset, so this runs at any world_size.
                datasets={
                    "robocasa_gr00t": dict(
                        ratio=1,
                        dataset=L(get_action_robocasa_gr00t_sft_dataset)(
                            root="${oc.env:ROBOCASA_GR00T_ROOT}",
                            fps=20.0,
                            chunk_length=_CHUNK_LENGTH,
                            action_video_freq_ratio=_ACTION_VIDEO_FREQ_RATIO,
                            num_history_video_latents=_NUM_HISTORY_VIDEO_LATENTS,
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
                            # FRED's training augmentation; off (the default) is the upstream recipe. Listed so the
                            # plain override `...dataset.image_aug=moderate_allview` resolves.
                            image_aug=None,
                            # Its hue step on the GPU: the model's knob, so dataset and model cannot disagree.
                            image_aug_hue_on_gpu="${model.config.action_expert.image_aug_hue_on_gpu}",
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


for _item in [action_expert_robocasa_gr00t_nano]:
    _name = [k for k, v in globals().items() if v is _item][0]
    cs.store(group="experiment", package="_global_", name=_name, node=_item)
