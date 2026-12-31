# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""``action_expert_openarm_rj_nano`` -- the Video-WAM Base WAM (MoT) on OpenArm (openarm_rh56f1, 28-D joints) with the
ActionNet-camera robot render stream (2026-11-22). The an24 rj experiment with OpenArm data; model / optimizer /
schedule = the RoboDojo Base WAM experiment (deepcopy), as action_expert_an24_rj_nano.

User's six runs (11-22): data (env ``OA_INDEX``)  x  variant (env ``RJ_VARIANT``)
  OA_INDEX   = an index json from rj/prep_openarm_index.py: oa_sim.json (sim only) | oa_sim_v3.json (sim + teleop v3)
  norender   1) / 2)  rgb only (no render clip; the plain Video-WAM)
  ours       3) / 4)  rgb + render, both futures denoised, the action cannot read rgb (F3A Ours)
  rgbcur     5) / 6)  rgb current frame only + render future, the action cannot read rgb (F3A ~/flux3a_rgbcur)
  (both / rgbgt kept for parity with an24.)
"""

import copy
import os

from hydra.core.config_store import ConfigStore

from cosmos_framework.configs.base.experiment.action.posttrain_config.action_expert_robodojo_nano import (
    action_expert_robodojo_nano as _ROBODOJO,
)
from cosmos_framework.data.generator.action.datasets.action_sft_dataset import get_action_openarm_render_sft_dataset
from cosmos_framework.utils.lazy_config import LazyCall as L

_VARIANTS = {
    # name: (use_render, block_action_rgb, rgb_future)
    "norender": (False, False, "predict"),
    "ours": (True, True, "predict"),
    "rgbcur": (True, True, "current"),
    "both": (True, False, "predict"),
    "rgbgt": (True, True, "given"),
    # rj 11-24: ours / rgbcur + a learned render item embedding (rgb and render share one mRoPE grid)
    "oursie": (True, True, "predict"),
    "rgbcurie": (True, True, "current"),
}
_VARIANT = os.environ.get("RJ_VARIANT", "ours")
assert _VARIANT in _VARIANTS, f"RJ_VARIANT must be one of {sorted(_VARIANTS)}, got {_VARIANT!r}"
_USE_RENDER, _BLOCK, _RGB_FUTURE = _VARIANTS[_VARIANT]

_INDEX = os.environ.get("OA_INDEX", "/rlwrld-unified-checkpoints/minyoung/vwam/openarm_index/oa_sim.json")
_CHUNK = int(os.environ.get("OA_CHUNK_LENGTH", "32"))
_RATIO = int(os.environ.get("OA_ACTION_VIDEO_FREQ_RATIO", "4"))
# rj 11-26 release-2026-11: training-stream options (rj/train_openarm.sh sets them for OA_RECIPE=rel2611)
_CRITICAL_PHASE = os.environ.get("OA_CRITICAL_PHASE", "0") == "1"
_TASK_BALANCE = os.environ.get("OA_TASK_BALANCE", "off")

action_expert_openarm_rj_nano = copy.deepcopy(_ROBODOJO)
_c = action_expert_openarm_rj_nano
_c["job"]["name"] = "action_expert_openarm_rj_nano"
_c["model"]["config"]["action_expert"]["block_action_rgb"] = _BLOCK
_c["model"]["config"]["action_expert"]["rgb_future"] = _RGB_FUTURE
_IE = _VARIANT.endswith("ie")
_c["model"]["config"]["action_expert"]["render_item_embed"] = _IE
if _IE:  # train it, and do not look for it in the base checkpoint
    _c["optimizer"]["keys_to_select"] = [*_c["optimizer"]["keys_to_select"], "rj_render_item_embed"]
    _c["checkpoint"]["keys_to_skip_loading"] = [*_c["checkpoint"]["keys_to_skip_loading"], "rj_render_item_embed"]
_DA = os.environ.get("RJ_DA", "")  # rj21 12-29: "" = no head | <lambda> (0 = probe only)
if _DA:
    _c["model"]["config"]["action_expert"]["da_layers"] = [int(x) for x in os.environ.get("RJ_DA_LAYERS", "8,14,20,26").split(",")]
    _c["model"]["config"]["action_expert"]["da_lambda"] = float(_DA)
    _c["optimizer"]["keys_to_select"] = [*_c["optimizer"]["keys_to_select"], "rj_da_head"]
    _c["optimizer"]["lr_multipliers"] = {**(_c["optimizer"].get("lr_multipliers") or {}), "rj_da_head": 10.0}
    _c["checkpoint"]["keys_to_skip_loading"] = [*_c["checkpoint"]["keys_to_skip_loading"], "rj_da_head"]
_c["dataloader_train"]["dataset_name"] = "action_openarm"
_c["dataloader_train"]["dataloader"]["datasets"] = {
    "openarm": dict(
        ratio=1,
        dataset=L(get_action_openarm_render_sft_dataset)(
            index_path=_INDEX,
            split="train",
            chunk_length=_CHUNK,
            action_video_freq_ratio=_RATIO,
            fps=20.0,
            mode="policy",
            state_prefix=True,
            use_render=_USE_RENDER,
            resolution="256",  # RLDX-2 tier; 256x192 rgb -> the 4,3 bucket, the render is letterboxed onto it first
            max_action_dim="${model.config.max_action_dim}",
            tokenizer_config="${model.config.vlm_config.tokenizer}",
            cfg_dropout_rate=0.1,
            format_prompt_as_json=True,
            iterable_shuffle=True,
            episode_shuffle_seed=42,
            critical_phase=_CRITICAL_PHASE,
            task_balance=_TASK_BALANCE,
        ),
    )
}
_c["trainer"]["callbacks"]["compile_tokenizer"]["warmup_resolutions"] = ["256"]

ConfigStore.instance().store(
    group="experiment", package="_global_", name="action_expert_openarm_rj_nano", node=action_expert_openarm_rj_nano
)
