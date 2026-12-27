# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.
"""
Cosmos Policy (Predict2.5 2B) on OpenArm -- experiment ``cosmos_policy_openarm`` (2026-12-23).

Inherits ``cosmos_predict2p5_2b_480p_libero`` (9 latents: blank | proprio | rgb | render | action | future proprio |
future rgb | future render | value -- the LIBERO slot count with wrist -> rgb, primary -> render), 224 px, rectified
flow, lr 2e-4. Everything run-specific comes from the environment, so one registered experiment serves every run:

  CP_INDEX        RLDX-2 OpenArm index json (default: oa_v5sq20.json, the sim set of the sim-only RLDX-2 runs)
  CP_TEXT_TABLE   text table (rj/cp_text_table.py); row 0 = empty string
  CP_ARRAYS       state/action cache prefix (built on first use)
  CP_INIT         initial weights, a consolidated .pt (default: the released RoboCasa Cosmos Policy)
  CP_BS / CP_WORKERS / CP_MAX_ITER / CP_SAVE_ITER / CP_LR / CP_JOB_NAME
  WORLD_SIZE      (torchrun) -> fsdp_shard_size
"""

import os

from hydra.core.config_store import ConfigStore
from megatron.core import parallel_state
from torch.utils.data import DataLoader, DistributedSampler

from cosmos_predict2._src.imaginaire.lazy_config import LazyCall as L
from cosmos_predict2._src.imaginaire.lazy_config import LazyDict
from cosmos_predict2._src.predict2.cosmos_policy.datasets.openarm_dataset import OpenArmCosmosPolicyDataset
from cosmos_predict2._src.predict2.cosmos_policy.models.openarm_policy_model import OpenArmCosmosPolicyModel

CP_ROOT = os.environ.get("CP_ROOT", "/rlwrld-unified-checkpoints/minyoung/cosmos_policy")
_env = os.environ.get

openarm_dataset = L(OpenArmCosmosPolicyDataset)(
    index_path=_env("CP_INDEX", "/rlwrld-unified-checkpoints/minyoung/vwam/openarm_index/oa_v5sq20.json"),
    split="train",
    chunk_size=32,  # 1.6 s at 20 Hz (RLDX-2 OpenArm: 32 actions)
    final_image_size=224,
    text_table_path=_env("CP_TEXT_TABLE", f"{CP_ROOT}/text/text_table_empty.pt"),
    arrays_cache=_env("CP_ARRAYS", f"{CP_ROOT}/cache/oa_v5sq20"),
    use_image_aug=True,
    use_stronger_image_aug=False,  # mild, as the RLDX-2 rgb aug (no rotation)
    use_render=True,
    use_proprio=True,
    num_duplicates_per_image=4,
    return_value_function_returns=True,
    gamma=0.99,
)

_NO_S3_CALLBACKS = dict(
    heart_beat=dict(save_s3=False),
    iter_speed=dict(save_s3=False),
    device_monitor=dict(save_s3=False),
    every_n_sample_reg=dict(save_s3=False),
    every_n_sample_ema=dict(save_s3=False),
    wandb=dict(save_s3=False),
    wandb_10x=dict(save_s3=False),
    dataloader_speed=dict(save_s3=False),
)

cosmos_policy_openarm = LazyDict(
    dict(
        defaults=[
            "/experiment/cosmos_predict2p5_2b_480p_libero",
            "_self_",
        ],
        model=L(OpenArmCosmosPolicyModel)(
            config=dict(
                state_t=9,  # blank, proprio, rgb, render, action, future proprio, future rgb, future render, value
                min_num_conditional_frames=4,  # blank + proprio + rgb + render
                max_num_conditional_frames=4,
                conditional_frames_probs={0: 0, 1: 0, 2: 0, 3: 0, 4: 1.0},
                # 1 blank + 8 x 4; the Wan2.1 VAE from the Predict2.5 repo we hold (the stock path is the gated
                # Predict2-2B-Video2World copy of the same VAE)
                tokenizer=dict(
                    chunk_duration=33,
                    vae_pth=_env("CP_VAE", f"{CP_ROOT}/hf/Cosmos-Predict2.5-2B/tokenizer.pth"),
                ),
                fsdp_shard_size=int(_env("WORLD_SIZE", "1")),
            ),
        ),
        optimizer=dict(lr=float(_env("CP_LR", "2e-4"))),
        trainer=dict(
            max_iter=int(_env("CP_MAX_ITER", "40000")),
            logging_iter=10,
            straggler_detection=dict(enabled=False),
            callbacks=_NO_S3_CALLBACKS,
        ),
        checkpoint=dict(
            load_path=_env("CP_INIT", f"{CP_ROOT}/hf/Cosmos-Predict2.5-2B/robot/policy/robocasa/model.pt"),
            load_training_state=False,
            strict_resume=False,
            save_iter=int(_env("CP_SAVE_ITER", "5000")),
            load_ema_to_reg=True,
            load_from_object_store=dict(enabled=False),
            save_to_object_store=dict(enabled=False),
        ),
        dataloader_train=L(DataLoader)(
            num_workers=int(_env("CP_WORKERS", "12")),
            persistent_workers=True,
            pin_memory=True,
            pin_memory_device="",
            timeout=0,
            dataset=openarm_dataset,
            sampler=L(DistributedSampler)(
                dataset=openarm_dataset,
                num_replicas=L(parallel_state.get_data_parallel_world_size)(),
                rank=L(parallel_state.get_data_parallel_rank)(),
                shuffle=True,
                seed=0,
            ),
            batch_size=int(_env("CP_BS", "25")),
            drop_last=True,
        ),
        job=dict(
            group="cosmos_policy_openarm",
            name=_env("CP_JOB_NAME", "cosmos_policy_openarm"),
            wandb_mode="disabled",
        ),
        upload_reproducible_setup=False,
    )
)

ConfigStore.instance().store(
    group="experiment", package="_global_", name="cosmos_policy_openarm", node=cosmos_policy_openarm
)
