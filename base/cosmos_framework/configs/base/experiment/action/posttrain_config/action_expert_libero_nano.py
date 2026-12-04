# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""``action_expert_libero_nano`` — joint gen-tower + external ActionDiT (option B)
LIBERO-all recipe.

Same data path as ``action_policy_libero_all_nano`` (4-suite LIBERO,
env-driven latent layout: ``LIBERO_CHUNK_LENGTH`` / ``LIBERO_ACTION_VIDEO_FREQ_RATIO`` /
``LIBERO_NUM_HISTORY_VIDEO_LATENTS``), but the model is ``ActionExpertMoTModel``:
the inline action pathway is replaced by an external ~0.84B ActionDiT that reads
the backbone's captured per-layer K/V (co_denoise, one-way attention). By
default the gen tower + VFM heads co-train on the video loss exactly like the
inline recipe (EMA / torch.compile / selective AC unchanged), and action-loss
gradients also reach the gen tower through the captured K/V.
See docs/action_expert_design.md.

Deltas vs the inline-action recipe:
- model group ``action_expert_mot_fsdp`` + ``model.config.action_expert`` (ablation knobs).
- optimizer trains gen tower + VFM heads + ``action_dit`` (inline action heads
  don't exist in this model); und tower stays frozen as before.
- independent action schedule (shift_action=5), the design default for co_denoise.
- checkpoint: skip ``action_dit`` on load (fresh interp_from_gen warm start from the
  loaded gen tower); the base checkpoint may be Cosmos3-Nano or an inline-action SFT
  checkpoint (its ``action2llm``/``llm2action`` keys are simply not in this model).

Frozen-backbone ablation: ``model.config.action_expert.train_backbone=False`` +
``optimizer.keys_to_select=["action_dit"]``.
"""

import copy
import os

from hydra.core.config_store import ConfigStore

from cosmos_framework.configs.base.experiment.sft.models.nano_model_config import NANO_MODEL_CONFIG
from cosmos_framework.data.generator.action.datasets.action_sft_dataset import get_action_libero_sft_dataset
from cosmos_framework.data.generator.joint_dataloader import (
    PackingDataLoader,
    RankPartitionedDataLoader,
)
from cosmos_framework.utils.lazy_config import LazyCall as L
from cosmos_framework.utils.lazy_config import LazyDict

cs = ConfigStore.instance()

# Same opt-in temporal-layout knobs as action_policy_libero_all_nano (latent1 =
# chunk 8 / ratio 2, injected by the launcher).
_CHUNK_LENGTH = int(os.environ.get("LIBERO_CHUNK_LENGTH", "16"))
_ACTION_VIDEO_FREQ_RATIO = int(os.environ.get("LIBERO_ACTION_VIDEO_FREQ_RATIO", "1"))
_NUM_HISTORY_VIDEO_LATENTS = int(os.environ.get("LIBERO_NUM_HISTORY_VIDEO_LATENTS", "0"))
_STRICT_HISTORY_VIDEO_LATENTS = int(os.environ.get("LIBERO_STRICT_HISTORY_VIDEO_LATENTS", "0"))
# Suite subset (comma-separated). RankPartitionedDataLoader needs world_size >=
# number of datasets, so 1-GPU smoke runs must pick a single suite
# (LIBERO_SUITES=libero_10). Default: all 4 (identical to the inline recipe).
_SUITES = tuple(
    s for s in os.environ.get("LIBERO_SUITES", "libero_spatial,libero_object,libero_goal,libero_10").split(",") if s
)


def _action_expert_libero_nano_model_config() -> dict:
    cfg = copy.deepcopy(NANO_MODEL_CONFIG)  # action_gen=True, max_action_dim=64
    cfg["max_num_tokens_after_packing"] = 74000
    cfg["activation_checkpointing"]["mode"] = "selective"
    cfg["diffusion_expert_config"]["load_weights_from_pretrained"] = False
    cfg["rectified_flow_training_config"]["loss_scale"] = 10.0
    cfg["rectified_flow_training_config"]["image_loss_scale"] = None
    cfg["tokenizer"]["encode_exact_durations"] = [17, 61, 73]  # match Cosmos3 base (do NOT reduce)

    # ── action-expert deltas ────────────────────────────────────────────────
    # Design default for co_denoise (fastwam-validated): independent action
    # schedule with shift 5. Ablate via TOML tail overrides.
    cfg["rectified_flow_training_config"]["independent_action_schedule"] = True
    cfg["rectified_flow_training_config"]["shift_action"] = 5
    # EMA / torch.compile / selective AC stay exactly as the inline gen recipe
    # (NANO_MODEL_CONFIG + libero overrides): the gen tower trains jointly with
    # the expert, so all its training-speed machinery applies unchanged.
    # ActionExpertConfig kwargs (see model/generator/action_expert/config.py for
    # the full ablation matrix; attention geometry / action_dim / timestep_scale
    # are forced from the backbone in ActionExpertMoTModel.build_net).
    cfg["action_expert"] = dict(
        hidden_size=1024,
        num_layers=36,
        intermediate_size=4096,
        timestep_conditioning="adaln_zero",
        modulation_granularity="per_token",
        cross_kv_source="gen_und",
        layer_mapping="identity",
        init="interp_from_gen",
        # Default: gen tower + expert co-train (video loss on the backbone,
        # action-loss grads reach the gen tower through the captured K/V).
        # train_backbone=False + keys_to_select=["action_dit"] = frozen ablation.
        train_backbone=True,
        detach_backbone_kv=False,
        # Rung H's knob, spelled out at its dataclass default for a hydra reason: plain-path
        # overrides compose only for keys that already exist here, so the vbasefrozen_sigma1
        # arms' model.config.action_expert.capture_sigma_future override would die at
        # composition without this line. None = the capture rides the video-training forward
        # at whatever sigma the scheduler drew; 1.0 = a separate no_grad extraction forward
        # with the future latents replaced by pure noise, which is what serving does.
        # Same line, same reason, as action_expert_robocasa_gr00t_nano / action_expert_gr1_nano.
        capture_sigma_future=None,
        # capture_grad at its dataclass default for the same reason: the launcher's
        # model.config.action_expert.capture_grad override composes only if the key exists here.
        # False = that extraction forward runs under no_grad; True = with grad (action loss reaches the backbone).
        capture_grad=False,
    )
    return cfg


action_expert_libero_nano = LazyDict(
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
            name="action_expert_libero_nano",
            wandb_mode="disabled",
        ),
        model=dict(
            config=_action_expert_libero_nano_model_config(),
        ),
        optimizer=dict(
            betas=[0.9, 0.99],
            eps=1.0e-08,
            fused=True,
            # Joint default: gen tower + VFM heads (same set as the inline gen
            # recipe, minus the inline action heads that no longer exist) + the
            # external ActionDiT. The und tower stays frozen by not being
            # selected. Frozen-backbone ablation: ["action_dit"] alone (+
            # model.config.action_expert.train_backbone=False).
            keys_to_select=[
                "moe_gen",
                "time_embedder",
                "vae2llm",
                "llm2vae",
                "action_dit",
            ],
            lr=5.0e-05,
            # The ActionDiT is effectively from-scratch (adaLN zero-init makes
            # the trunk an identity at step 0; interp only warm-starts resized
            # projections), so give it the same 5x the inline recipe gave its
            # fresh action heads — keeps the action-pathway effective LR at
            # parity with the inline reference while the backbone stays at the
            # base lr.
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
            # Skip net_ema and the expert itself: the ActionDiT initializes fresh
            # (interp_from_gen warm start from the loaded gen tower). The base
            # checkpoint's inline action heads (action2llm/...) simply don't
            # exist in this model; strict_resume=False tolerates them.
            keys_to_skip_loading=[
                "net_ema.",
                "action_dit",
            ],
            load_ema_to_reg=False,
            load_path="???",  # Cosmos3-Nano (or inline-action SFT) DCP dir; via TOML/env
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
            dataset_name="action_libero_all",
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
                datasets={
                    _suite: dict(
                        ratio=1,
                        dataset=L(get_action_libero_sft_dataset)(
                            root="${oc.env:LIBERO_ROOT}/" + _suite,
                            fps=20,
                            chunk_length=_CHUNK_LENGTH,
                            action_video_freq_ratio=_ACTION_VIDEO_FREQ_RATIO,
                            num_history_video_latents=_NUM_HISTORY_VIDEO_LATENTS,
                            strict_history_video_latents=_STRICT_HISTORY_VIDEO_LATENTS,
                            image_size=256,  # concat_view -> 256x512
                            mode="policy",
                            camera_mode="concat_view",
                            action_space="frame_wise_relative",
                            rotation_space="6d",
                            pose_coordinate_frame="native",
                            action_normalization="quantile_rot",
                            val_ratio=0.01,
                            iterable_shuffle=True,
                            episode_shuffle_seed=42,
                            resolution=None,
                            max_action_dim="${model.config.max_action_dim}",
                            cfg_dropout_rate=0.1,
                            format_prompt_as_json=True,
                            tokenizer_config="${model.config.vlm_config.tokenizer}",
                        ),
                    )
                    for _suite in _SUITES
                },
            ),
        ),
        dataloader_val=None,
        upload_reproducible_setup=False,
    ),
    flags={"allow_objects": True},
)


for _item in [action_expert_libero_nano]:
    _name = [k for k, v in globals().items() if v is _item][0]
    cs.store(group="experiment", package="_global_", name=_name, node=_item)
