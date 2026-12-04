# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""``action_expert_an24_rj_nano`` -- the Video-WAM Base WAM (MoT) on an24 (GR1 sim, 24 tasks, ActionNet-camera
replay) with flux3a's robot render stream (2026-11-20).

Everything model / optimizer / schedule is the RoboDojo Base WAM experiment (``action_expert_robodojo_nano``: one-way
MoT ActionDiT 36 x 1024 from scratch, 10 L_video + 10 L_action into the backbone, waver shift 3 with the action on
the video sigma, FusedAdam, power EMA, bf16, selective AC, torch.compile); only the data and the rj knobs change.

Variant (env ``RJ_VARIANT``, flux3a names):
  ours      rgb + render + action, rgb and render futures denoised with the window's sigma, the action cannot read rgb
  both      ours without the rgb block (the action reads rgb and render)
  rgbgt     the rgb clip is given clean (no loss), render future denoised, the action cannot read rgb
  norender  no render clip at all (the plain Video-WAM on an24 = F3A finetuning's counterpart)
"""

import copy
import os

from hydra.core.config_store import ConfigStore

from cosmos_framework.configs.base.experiment.action.posttrain_config.action_expert_robodojo_nano import (
    action_expert_robodojo_nano as _ROBODOJO,
)
from cosmos_framework.data.generator.action.datasets.action_sft_dataset import get_action_an24_render_sft_dataset
from cosmos_framework.utils.lazy_config import LazyCall as L

_VARIANTS = {
    # name: (use_render, block_action_rgb, rgb_future)
    "ours": (True, True, "predict"),
    "both": (True, False, "predict"),
    "rgbgt": (True, True, "given"),
    "norender": (False, False, "predict"),
    "rgbcur": (True, True, "current"),  # rj 11-22: rgb current frame only + render (rgb_future="current")
    # 11-24: accepted so the shared RJ_VARIANT of the OpenArm oursie / rgbcurie runs does not trip this module's
    # import-time check (make_config imports every experiment); the render item embedding is OpenArm-only.
    "oursie": (True, True, "predict"),
    "rgbcurie": (True, True, "current"),
}
_VARIANT = os.environ.get("RJ_VARIANT", "ours")
assert _VARIANT in _VARIANTS, f"RJ_VARIANT must be one of {sorted(_VARIANTS)}, got {_VARIANT!r}"
_USE_RENDER, _BLOCK, _RGB_FUTURE = _VARIANTS[_VARIANT]

_AN24 = os.environ.get("AN24_ROOT", "/rlwrld-unified-checkpoints/minyoung/sim_replay_ancam320")
_RENDER_DIR = os.environ.get("AN24_RENDER_DIR", "render")  # NOT render_aligned (user 2026-11-20)
_CHUNK = int(os.environ.get("AN24_CHUNK_LENGTH", "32"))
_RATIO = int(os.environ.get("AN24_ACTION_VIDEO_FREQ_RATIO", "4"))
_TASKS = [t for t in os.environ.get("AN24_TASKS", "").split(",") if t.strip()] or None

action_expert_an24_rj_nano = copy.deepcopy(_ROBODOJO)
_c = action_expert_an24_rj_nano
_c["job"]["name"] = "action_expert_an24_rj_nano"
_c["model"]["config"]["action_expert"]["block_action_rgb"] = _BLOCK
_c["model"]["config"]["action_expert"]["rgb_future"] = _RGB_FUTURE
_c["dataloader_train"]["dataset_name"] = "action_an24"
_c["dataloader_train"]["dataloader"]["datasets"] = {
    "an24": dict(
        ratio=1,
        dataset=L(get_action_an24_render_sft_dataset)(
            index_path=f"{_AN24}/index/an24.json",
            data_root=f"{_AN24}/data",
            render_root=f"{_AN24}/{_RENDER_DIR}",
            split="train",
            chunk_length=_CHUNK,
            action_video_freq_ratio=_RATIO,
            fps=20.0,
            mode="policy",
            state_prefix=True,
            use_render=_USE_RENDER,
            tasks=_TASKS,
            resolution="256",  # RLDX-2 tier (user 11-20): 512x320 -> 16,9 bucket 320x192 (307x192 + reflection pad)
            max_action_dim="${model.config.max_action_dim}",
            tokenizer_config="${model.config.vlm_config.tokenizer}",
            cfg_dropout_rate=0.1,
            format_prompt_as_json=True,
            iterable_shuffle=True,
            episode_shuffle_seed=42,
        ),
    )
}
_c["trainer"]["callbacks"]["compile_tokenizer"]["warmup_resolutions"] = ["256"]

ConfigStore.instance().store(
    group="experiment", package="_global_", name="action_expert_an24_rj_nano", node=action_expert_an24_rj_nano
)
