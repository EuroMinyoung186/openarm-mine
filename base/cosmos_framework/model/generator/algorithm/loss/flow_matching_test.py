# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""Throughput patch F1: the batched flow-matching loss against the per-item loop it replaces."""

import pytest
import torch

from cosmos_framework.model.generator.algorithm.loss import flow_matching
from cosmos_framework.model.generator.algorithm.loss.flow_matching import (
    _batched_flow_matching_loss,
    compute_flow_matching_loss,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


class _UnitWeightFlow:
    def train_time_weight(self, timesteps, tensor_kwargs):
        return torch.ones_like(timesteps, **tensor_kwargs)


class _TimeDependentFlow:
    """Elementwise, non-constant weight, so a misaligned per-frame weight changes the result."""

    def train_time_weight(self, timesteps, tensor_kwargs):
        return 1.0 + 0.5 * timesteps


def _loop_reference(monkeypatch, **kwargs):
    with monkeypatch.context() as m:
        m.setattr(flow_matching, "_batched_flow_matching_loss", lambda *a, **k: None)
        return compute_flow_matching_loss(**kwargs)


def _items(kind: str, n: int, per_frame_t: bool, generator: torch.Generator):
    if kind == "vision":
        T = 4
        pred = [torch.randn(1, 6, T, 3, 2, generator=generator) for _ in range(n)]
        target = [torch.randn(1, 6, T, 3, 2, generator=generator) for _ in range(n)]
        cond = [torch.tensor([1.0, 1.0, 0.0, 0.0]).reshape(T, 1, 1) for _ in range(n)]
        cond[1] = torch.ones(T, 1, 1)  # one fully conditioned item
        raw = None
    else:
        T = 5
        pred = [torch.randn(T, 8, generator=generator) for _ in range(n)]
        target = [torch.randn(T, 8, generator=generator) for _ in range(n)]
        cond = [torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0]).reshape(T, 1) for _ in range(n)]
        cond[2] = torch.ones(T, 1)
        raw = [torch.tensor(6) for _ in range(n)]
    timesteps = torch.rand(n, T if per_frame_t else 1, generator=generator) * 1000
    return pred, target, cond, timesteps, raw


@pytest.mark.parametrize("kind", ["vision", "action"])
@pytest.mark.parametrize("per_frame_t", [False, True])
@pytest.mark.parametrize("normalize_by_active", [False, True])
def test_batched_path_matches_per_item_loop(monkeypatch, kind, per_frame_t, normalize_by_active) -> None:
    g = torch.Generator().manual_seed(0)
    pred, target, cond, timesteps, raw = _items(kind, 4, per_frame_t, g)
    results = []
    for use_loop in (False, True):
        leaves = [p.clone().requires_grad_(True) for p in pred]
        kwargs = dict(
            pred=leaves,
            target=target,
            condition_mask=cond,
            timesteps=timesteps,
            has_valid_tokens=True,
            rectified_flow=_TimeDependentFlow(),
            tensor_kwargs_fp32={"dtype": torch.float32},
            raw_action_dim=raw,
            normalize_by_active=normalize_by_active,
        )
        weighted, per_instance = (
            _loop_reference(monkeypatch, **kwargs) if use_loop else compute_flow_matching_loss(**kwargs)
        )
        weighted.backward()
        results.append((weighted, per_instance, [p.grad for p in leaves]))
    (w, pi, grads), (w_ref, pi_ref, grads_ref) = results
    torch.testing.assert_close(w, w_ref)
    torch.testing.assert_close(pi, pi_ref)
    for a, b in zip(grads, grads_ref, strict=True):
        torch.testing.assert_close(a, b)


def test_batched_path_declines_mixed_shapes_and_widths() -> None:
    common = dict(
        timesteps=torch.zeros(2, 1),
        rectified_flow=_UnitWeightFlow(),
        tensor_kwargs_fp32={"dtype": torch.float32},
        normalize_by_active=False,
    )
    mixed = [torch.zeros(2, 3), torch.zeros(3, 3)]
    masks = [torch.zeros(2, 1), torch.zeros(3, 1)]
    assert _batched_flow_matching_loss(mixed, mixed, masks, raw_action_dim=None, **common) is None
    same = [torch.zeros(2, 3), torch.zeros(2, 3)]
    same_masks = [torch.zeros(2, 1), torch.zeros(2, 1)]
    widths = [torch.tensor(2), torch.tensor(3)]
    assert _batched_flow_matching_loss(same, same, same_masks, raw_action_dim=widths, **common) is None
    assert _batched_flow_matching_loss(same, same, same_masks, raw_action_dim=[2, None], **common) is None
    assert _batched_flow_matching_loss(same, same, same_masks, raw_action_dim=None, **common) is not None


def test_batched_path_declines_more_timestep_rows_than_items() -> None:
    """The legacy action schedule passes one vision row per sample; with fewer action items the loop reads the first
    rows, and the batched path must leave it to the loop instead of reshaping the extra rows into the items."""
    common = dict(
        rectified_flow=_UnitWeightFlow(),
        tensor_kwargs_fp32={"dtype": torch.float32},
        raw_action_dim=None,
        normalize_by_active=False,
    )
    same = [torch.zeros(16, 3), torch.zeros(16, 3)]
    same_masks = [torch.zeros(16, 1), torch.zeros(16, 1)]
    assert _batched_flow_matching_loss(same, same, same_masks, timesteps=torch.zeros(4, 1), **common) is None
    assert _batched_flow_matching_loss(same, same, same_masks, timesteps=torch.zeros(2, 1), **common) is not None
