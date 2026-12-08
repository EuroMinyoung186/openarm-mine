# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""GradClip's force_finite path (throughput patch NF): nan_to_num only when the global norm is non-finite."""

import types

import pytest
import torch

from cosmos_framework.callbacks import grad_clip


def _model(grads: list[torch.Tensor]) -> torch.nn.Module:
    model = torch.nn.ParameterList([torch.nn.Parameter(torch.zeros_like(g)) for g in grads])
    for p, g in zip(model, grads):
        p.grad = g.clone()
    return model


def _callback() -> grad_clip.GradClip:
    callback = grad_clip.GradClip(clip_norm=1.0, force_finite=True)
    callback.config = types.SimpleNamespace(trainer=types.SimpleNamespace(logging_iter=1000))
    return callback


def _reference(grads: list[torch.Tensor]) -> list[torch.Tensor]:
    """The previous order: sanitize every grad, then norm and clip in one call."""
    model = _model(grads)
    params = list(model.parameters())
    for p in params:
        torch.nan_to_num(p.grad, nan=0.0, posinf=0.0, neginf=0.0, out=p.grad)
    torch.nn.utils.clip_grad_norm_(params, 1.0, foreach=True)
    return [p.grad for p in params]


@pytest.mark.parametrize("non_finite", [None, float("nan"), float("inf")])
def test_force_finite_matches_sanitize_first(monkeypatch, non_finite):
    torch.manual_seed(0)
    grads = [torch.randn(7, 5) * 3, torch.randn(11), torch.randn(4, 4) * 0.1]
    if non_finite is not None:
        grads[1][3] = non_finite
    calls = []
    original = grad_clip._fused_nan_to_num
    monkeypatch.setattr(grad_clip, "_fused_nan_to_num", lambda gs: (calls.append(len(gs)), original(gs)))

    model = _model(grads)
    _callback().on_before_optimizer_step(model, None, None, None, iteration=1)

    assert calls == ([] if non_finite is None else [len(grads)])
    for got, want in zip((p.grad for p in model.parameters()), _reference(grads)):
        assert torch.equal(got, want)
