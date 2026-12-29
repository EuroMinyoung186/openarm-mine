# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.
"""``action_policy_openarm_rj_nano`` -- the OFFICIAL Cosmos3-Nano policy (MoT, action tokens in the gen tower, no separate
ActionDiT; recipe = action_policy_gr1_nano) on OpenArm 28-D joints with the robot render stream (2026-12-28, user "cosmos 3").
Env: OA_INDEX, C3P_MODE (renderrgbcur = the action reads render + the current rgb frame | renderonly = render only | rgbrender = both | rgbonly = no render at all), OA_CRITICAL_PHASE, OA_TASK_BALANCE."""

import copy
import os

from hydra.core.config_store import ConfigStore

from cosmos_framework.configs.base.experiment.action.posttrain_config.action_policy_gr1_nano import (
    action_policy_gr1_nano as _GR1,
)
from cosmos_framework.configs.base.defaults.reasoner import (
    Nemotron3DenseVLMoTConfig,
    Nemotron3DenseVLTextForCausalLM,
    create_vlm_config,
)
from cosmos_framework.data.generator.processors import build_edge_text_processor
from cosmos_framework.data.generator.action.datasets.action_sft_dataset import get_action_openarm_render_sft_dataset
from cosmos_framework.utils.lazy_config import LazyCall as L

action_policy_openarm_rj_nano = copy.deepcopy(_GR1)
_c = action_policy_openarm_rj_nano
_c["job"]["name"] = "action_policy_openarm_rj_nano"
_m = _c["model"]["config"]
_MODE = os.environ.get("C3P_MODE", "renderonly")
assert _MODE in ("renderonly", "renderrgbcur", "rgbrender", "rgbonly"), _MODE
_m["rj_block_action_rgb"] = _MODE in ("renderonly", "renderrgbcur")
_m["rj_block_keep_rgb_current"] = _MODE == "renderrgbcur"  # the action reads render + the current rgb frame, no future rgb
_m["rj_render_item_embed"] = _MODE != "rgbonly"
if os.environ.get("C3P_SIZE", "edge") == "edge":  # Cosmos3-Edge backbone (official edge_model_config.py: only vlm_config differs here)
    _m["vlm_config"] = dict(
        layer_module=None,
        model_name="nvidia/Cosmos3-Edge",
        tie_word_embeddings=False,
        use_system_prompt=False,
        pretrained_weights=dict(enabled=False, backbone_path="hf://nvidia/Cosmos3-Edge", credentials_path="", enable_gcs_patch_in_boto3=True),
        model_instance=L(Nemotron3DenseVLTextForCausalLM)(
            config=L(create_vlm_config)(
                base_config=L(Nemotron3DenseVLMoTConfig.from_json_file)(
                    json_file="cosmos_framework/model/generator/reasoner/nemotron_3_dense_vl/configs/Nemotron-2B-Dense-VL.json"
                ),
                freeze_und=False,
                layer_module="MoTDecoderLayer",
                qk_norm_for_text=False,
                use_und_k_norm_for_gen=True,
                include_visual=None,
                tie_word_embeddings=True,
            ),
        ),
        tokenizer=L(build_edge_text_processor)(path="/rlwrld-unified-checkpoints/minyoung/vwam/checkpoints/Cosmos3-Edge-hf/text_tokenizer"),
    )
    _c["optimizer"]["keys_to_select"] = [*_c["optimizer"]["keys_to_select"], "k_norm_und_for_gen"]
# c3po 12-28: the VAE packages are built for the clips this run encodes: 320x256 canvas, one batch = this rank's rgb (+ render) clips
_m["vae_encode_batch_size"] = int(os.environ.get("C3P_PER_RANK", "8")) * (1 if _MODE == "rgbonly" else 2)
_m["tokenizer"]["encode_chunk_frames"] = {**_m["tokenizer"]["encode_chunk_frames"], "oa256": 68}
_m["cache_frozen_und_kv"] = os.environ.get("C3P_UND_CACHE", "0") == "1"  # off: its bitwise check stops the run when a prompt's K/V differ between batches
_m["cache_frozen_und_kv_max_gb"] = 4.0
_c["trainer"]["cudnn"]["benchmark"] = False
_c["trainer"]["callbacks"]["compile_tokenizer"] = dict(
    compile_after_iterations=3, enabled=True, warmup_resolutions=["oa256"]
)
_c["optimizer"]["keys_to_select"] = [*_c["optimizer"]["keys_to_select"], "rj_render_item_embed"]
_c["checkpoint"]["keys_to_skip_loading"] = [*_c["checkpoint"]["keys_to_skip_loading"], "rj_render_item_embed"]
_c["dataloader_train"]["dataset_name"] = "action_openarm"
_c["dataloader_train"]["dataloader"]["datasets"] = {
    "openarm": dict(
        ratio=1,
        dataset=L(get_action_openarm_render_sft_dataset)(
            index_path=os.environ.get("OA_INDEX", "/rlwrld-unified-checkpoints/minyoung/vwam/openarm_index/oa_v5sq20.json"),
            split="train",
            chunk_length=32,
            action_video_freq_ratio=4,
            fps=20.0,
            mode="policy",
            state_prefix=True,
            use_render=_MODE != "rgbonly",
            resolution="256",
            max_action_dim="${model.config.max_action_dim}",
            tokenizer_config="${model.config.vlm_config.tokenizer}",
            cfg_dropout_rate=0.1,
            format_prompt_as_json=True,
            iterable_shuffle=True,
            episode_shuffle_seed=42,
            critical_phase=os.environ.get("OA_CRITICAL_PHASE", "0") == "1",
            task_balance=os.environ.get("OA_TASK_BALANCE", "off"),
        ),
    )
}

ConfigStore.instance().store(
    group="experiment", package="_global_", name="action_policy_openarm_rj_nano", node=action_policy_openarm_rj_nano
)
