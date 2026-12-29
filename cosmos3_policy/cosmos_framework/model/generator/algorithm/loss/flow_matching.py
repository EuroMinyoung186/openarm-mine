# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Rectified-flow matching loss (vision / action / sound modalities).

Extracted from OmniMoTModel._compute_flow_matching_loss. The loss math is
unchanged; the only structural change is that ``tensor_kwargs_fp32`` is now
passed explicitly instead of being read from ``self``.
"""

from __future__ import annotations

import torch

from cosmos_framework.model.generator.diffusion.rectified_flow import RectifiedFlow
from cosmos_framework.utils import host_values


def _host_ints(values: list) -> list[int] | None:
    """Python ints of ``values`` (ints or one-element tensors), with at most one device read."""
    if any(v is None for v in values):
        return None
    device = [v for v in values if isinstance(v, torch.Tensor) and v.device.type != "cpu"]
    if device:
        if len(device) != len(values):
            return None
        pre = host_values.lookup_all(values)  # the training step's metadata prefetch (no sync; throughput patch HS)
        if pre is not None and all(len(p) == 1 for p in pre):
            return [int(p[0]) for p in pre]
        return [int(v) for v in torch.stack([v.reshape(()) for v in values]).tolist()]  # one sync
    return [int(v) for v in values]


def _batched_flow_matching_loss(
    pred: list[torch.Tensor],
    target: list[torch.Tensor],
    condition_mask: list[torch.Tensor],
    timesteps: torch.Tensor,
    rectified_flow: RectifiedFlow,
    tensor_kwargs_fp32: dict,
    raw_action_dim: list[torch.Tensor] | None,
    normalize_by_active: bool,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """The per-item loop of :func:`compute_flow_matching_loss` as one batched computation (throughput patch F1,
    UPSTREAM.md).

    Applies when every item has the same pred/target/mask shapes and the same raw action width. Returns ``None``
    otherwise. Each item is reduced over its own elements, so the values match the loop up to floating-point
    reduction order; the loop issues ~10 small kernels per item, this issues the same work once.
    """
    if len(pred) == 0:
        return None
    # One timestep row per item: the loop reads timesteps[i] for the items only, and the legacy action schedule hands
    # the vision rows, one per sample, which outnumber the action items when some samples carry none.
    if timesteps.shape[0] != len(pred):
        return None
    if len({tuple(p.shape) for p in pred}) != 1 or len({tuple(t.shape) for t in target}) != 1:
        return None
    if len({tuple(m.shape) for m in condition_mask}) != 1:
        return None
    raw_width = None
    if raw_action_dim is not None:
        widths = _host_ints(list(raw_action_dim))
        if widths is None or len(set(widths)) != 1:
            return None
        raw_width = widths[0]

    B = len(pred)
    lead = [1] * (pred[0].ndim - condition_mask[0].ndim)  # pred dims the mask broadcasts over from the left
    sqerr = (torch.stack(pred) - torch.stack(target)) ** 2  # [B,*item]
    noisy_mask = (1.0 - torch.stack(condition_mask)).reshape(B, *lead, *condition_mask[0].shape)  # [B,*1,*mask]
    if raw_width is not None:
        sqerr = sqerr[:, :, :raw_width]  # item dim 1 = action width
    reduce_dims = tuple(range(1, sqerr.ndim))

    if normalize_by_active:
        active_channels = sqerr[0].numel() // condition_mask[0].numel()
        active_count = (noisy_mask.sum(dim=reduce_dims) * active_channels).clamp(min=1)  # [B]
        per_instance_loss = (sqerr * noisy_mask).sum(dim=reduce_dims) / active_count  # [B]
    else:
        per_instance_loss = (sqerr * noisy_mask).mean(dim=reduce_dims)  # [B]

    # The loop's ts_i / tw_i for all items at once: condition_mask is T-first, so T is its axis 0.
    T = condition_mask[0].shape[0]
    ts = timesteps[:, :T] if timesteps.dim() > 1 else timesteps[:, None]  # [B,T_w], T_w = T or 1
    tw = rectified_flow.train_time_weight(ts, tensor_kwargs_fp32)  # [B,T_w]
    tw = tw.reshape(B, *lead, -1, *([1] * (condition_mask[0].ndim - 1)))  # same per-item shape as the loop's tw_i
    weighted_sqerr = sqerr * tw * noisy_mask
    if normalize_by_active:
        per_instance_weighted_loss = weighted_sqerr.sum(dim=reduce_dims) / active_count  # [B]
    else:
        per_instance_weighted_loss = weighted_sqerr.mean(dim=reduce_dims)  # [B]
    return per_instance_weighted_loss.mean(), per_instance_loss  # [], [B]


def compute_flow_matching_loss(
    pred: list[torch.Tensor],
    target: list[torch.Tensor],
    condition_mask: list[torch.Tensor],
    timesteps: torch.Tensor,
    has_valid_tokens: bool,
    rectified_flow: RectifiedFlow,
    tensor_kwargs_fp32: dict,
    raw_action_dim: list[torch.Tensor] | None = None,
    normalize_by_active: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute flow matching loss for a modality.

    Args:
        pred: Predicted velocity field (list of tensors, one per sample).
        target: Target velocity field (list of tensors, one per sample).
            Under rectified flow the target is ``v = eps - x0``.
        condition_mask: Mask where 1 = clean/conditioning, 0 = noisy/generation (list of tensors).
        timesteps: Diffusion timesteps for time weighting. Shape [B,1] for
            base/teacher_forcing (all frames share one timestep) or [B,T_max]
            for diffusion_forcing (per-frame independent timesteps). Time weights
            are applied per-frame before averaging, so non-uniform weight functions
            are handled correctly.
        has_valid_tokens: Whether this modality has valid noisy tokens.
        rectified_flow: The rectified flow object for time weighting.
        tensor_kwargs_fp32: Dict of dtype/device kwargs forwarded to
            ``rectified_flow.train_time_weight``.
        normalize_by_active: When True, normalize per-instance loss by the count of
            active (noisy) elements rather than all elements. Preserves the
            ``sum / active_count`` semantics needed for distillation critics where
            conditioned frames contribute no signal and should not dilute the
            denominator.

    Returns:
        tuple: A tuple containing two elements:
            - Flow matching loss (or dummy loss for gradient consistency).
            - Per-instance loss (or dummy loss for gradient consistency).
    """
    if not has_valid_tokens:
        # Dummy loss to maintain backward graph consistency across ranks
        dummy_loss = 0.0 * sum(p.sum() for p in pred)
        return dummy_loss, dummy_loss.unsqueeze(0)  # make per-instance loss 1-D

    # Throughput patch F1: same-shape items in one batched computation; the loop below otherwise.
    batched = _batched_flow_matching_loss(
        pred, target, condition_mask, timesteps, rectified_flow, tensor_kwargs_fp32, raw_action_dim, normalize_by_active
    )
    if batched is not None:
        return batched

    # condition_mask[i] is T-first with trailing singletons: [T,1,1] vision, [T,1] action.
    # tw_i gets the same shape so w(σ_t) broadcasts element-wise over non-T dims.
    per_instance_losses = []
    per_instance_weighted_losses = []

    for i in range(len(pred)):
        T_i = condition_mask[i].shape[0]
        sqerr_i = (pred[i] - target[i]) ** 2  # vision:[C,T,H,W]  action/sound:[T,D]
        noisy_mask_i = 1.0 - condition_mask[i]  # vision:[T,1,1]  action/sound:[T,1]
        if raw_action_dim is not None and raw_action_dim[i] is not None:
            sqerr_i = sqerr_i[:, : raw_action_dim[i]]
        if normalize_by_active:
            active_count = (noisy_mask_i.sum() * (sqerr_i.numel() // noisy_mask_i.numel())).clamp(min=1)
            per_instance_losses.append((sqerr_i * noisy_mask_i).sum() / active_count)  # []
        else:
            per_instance_losses.append((sqerr_i * noisy_mask_i).mean())  # []

        ts_i = timesteps[i, :T_i] if timesteps.dim() > 1 else timesteps[i]  # DF:[T_i]  TF:[1]
        tw_i = rectified_flow.train_time_weight(ts_i, tensor_kwargs_fp32)  # DF:[T_i]  TF:[1]
        tw_i = tw_i.reshape(-1, *([1] * (condition_mask[i].ndim - 1)))  # vision:[T_i,1,1]  action/sound:[T_i,1]
        if normalize_by_active:
            per_instance_weighted_losses.append((sqerr_i * tw_i * noisy_mask_i).sum() / active_count)
        else:
            per_instance_weighted_losses.append((sqerr_i * tw_i * noisy_mask_i).mean())

    per_instance_loss = torch.stack(per_instance_losses)  # [B]
    per_instance_weighted_loss = torch.stack(per_instance_weighted_losses)  # [B]
    return (
        per_instance_weighted_loss.mean(),  # []
        per_instance_loss,  # [B]
    )
