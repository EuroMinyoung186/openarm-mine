# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""Warm-start the ActionDiT trunk from the frozen backbone's gen tower
(``init='interp_from_gen'``).

Port of the fastwam ``preprocess_action_dit_backbone.py`` trick: the expert
block is module-isomorphic to the gen tower (enforced by the config validator),
so every ``*_moe_gen`` weight maps to its expert twin by 1-D linear
interpolation along each resized axis (backbone hidden 4096 / FFN 12288 →
expert 1024 / 4096).  Head-dim-sized tensors (q_norm/k_norm) copy verbatim.
Input-dim shrinkage rescales by ``sqrt(in_old / in_new)`` to preserve
activation variance.  adaLN modulation / time / action-I/O modules have no
backbone counterpart and keep their fresh (zero) init, so the trunk is still
an exact identity at step 0.

Reference: Fast-WAM, "Do World Action Models Need Test-time Future
Imagination?" (https://arxiv.org/abs/2603.16666); code
https://github.com/yuantianyuan01/FastWAM, ``scripts/preprocess_action_dit_backbone.py``.

Runs after checkpoint load (the gen tower must be populated). FSDP2-sharded
(DTensor) parameters are supported: source weights are all-gathered
(``full_tensor``), resized identically on every rank, and re-distributed onto
the destination's placement.
"""

import math

import torch
import torch.nn.functional as F
from torch.distributed.tensor import DTensor, distribute_tensor

from cosmos_framework.model.generator.action_expert.action_dit import ActionDiT


def _resize_last_dim(weight: torch.Tensor, new_size: int) -> torch.Tensor:
    """[A,B] → [A,new_size] by 1-D linear interpolation along the last dim."""
    if weight.shape[-1] == new_size:
        return weight
    return F.interpolate(weight.unsqueeze(1), size=new_size, mode="linear", align_corners=True).squeeze(1)


def _resize_linear_weight(weight: torch.Tensor, out_features: int, in_features: int) -> torch.Tensor:
    """Resize a ``[O,I]`` linear weight to ``[out_features,in_features]``.

    Interpolates along each axis independently and rescales by
    ``sqrt(I / in_features)`` so pre-activation variance survives the reduced
    fan-in.
    """
    original_in = weight.shape[1]
    weight = weight.float()
    weight = _resize_last_dim(weight, in_features)
    weight = _resize_last_dim(weight.t().contiguous(), out_features).t().contiguous()
    return weight * math.sqrt(original_in / in_features)


def _resize_vector(vector: torch.Tensor, new_size: int) -> torch.Tensor:
    return _resize_last_dim(vector.float().unsqueeze(0), new_size).squeeze(0)


def _full(tensor: torch.Tensor) -> torch.Tensor:
    """Materialize the global tensor (all-gather when FSDP-sharded)."""
    return tensor.full_tensor() if isinstance(tensor, DTensor) else tensor


def _copy_full(dst: torch.nn.Parameter, new_full: torch.Tensor) -> None:
    """Copy a globally-identical full tensor into ``dst``, re-sharding when
    ``dst`` is a DTensor (every rank must pass the same ``new_full``)."""
    new_full = new_full.to(dst.dtype)
    if isinstance(dst.data, DTensor):
        dst.data.copy_(distribute_tensor(new_full, dst.data.device_mesh, dst.data.placements))
    else:
        dst.data.copy_(new_full)


def _copy_resized_linear(dst: torch.nn.Parameter, src: torch.Tensor) -> None:
    _copy_full(dst, _resize_linear_weight(_full(src.detach()), dst.shape[0], dst.shape[1]))


def _copy_resized_vector(dst: torch.nn.Parameter, src: torch.Tensor) -> None:
    _copy_full(dst, _resize_vector(_full(src.detach()), dst.shape[0]))


@torch.no_grad()
def init_action_dit_from_gen_tower(action_dit: ActionDiT, text_model: torch.nn.Module) -> None:
    """Interpolation warm start of the ActionDiT blocks from ``text_model``'s
    ``*_moe_gen`` weights (``text_model`` = the backbone Qwen3VLTextModel)."""
    config = action_dit.config
    assert config.init == "interp_from_gen", f"init={config.init!r} does not use the interpolation warm start"

    layers = text_model.layers
    layer_indices = config.num_backbone_layers(len(layers))
    for block, layer_idx in zip(action_dit.blocks, layer_indices):
        src = layers[layer_idx]
        attn = block.self_attn
        _copy_resized_linear(attn.q_proj.weight, src.self_attn.q_proj_moe_gen.weight)
        # A CROSS block under block_attention='interleaved' builds no k/v projections (it
        # attends the backbone alone), so there is nothing to warm-start for them.
        # Interleaved self blocks pair with the same backbone layer as the cross block
        # before them — layer_indices repeats each tap.
        if getattr(attn, "self_attn_on", True):
            _copy_resized_linear(attn.k_proj.weight, src.self_attn.k_proj_moe_gen.weight)
            _copy_resized_linear(attn.v_proj.weight, src.self_attn.v_proj_moe_gen.weight)
        _copy_resized_linear(attn.o_proj.weight, src.self_attn.o_proj_moe_gen.weight)
        # Head-dim-sized norms: geometry matches the backbone, copy verbatim.
        _copy_full(attn.q_norm.weight, _full(src.self_attn.q_norm_moe_gen.weight.detach()).float())
        if getattr(attn, "self_attn_on", True):
            _copy_full(attn.k_norm.weight, _full(src.self_attn.k_norm_moe_gen.weight.detach()).float())

        _copy_resized_linear(block.mlp.gate_proj.weight, src.mlp_moe_gen.gate_proj.weight)
        _copy_resized_linear(block.mlp.up_proj.weight, src.mlp_moe_gen.up_proj.weight)
        _copy_resized_linear(block.mlp.down_proj.weight, src.mlp_moe_gen.down_proj.weight)

        _copy_resized_vector(block.input_layernorm.weight, src.input_layernorm_moe_gen.weight)
        _copy_resized_vector(block.post_attention_layernorm.weight, src.post_attention_layernorm_moe_gen.weight)

    _copy_resized_vector(action_dit.norm_out.weight, text_model.norm_moe_gen.weight)
