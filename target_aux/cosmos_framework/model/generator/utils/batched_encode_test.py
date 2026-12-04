# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""Throughput patch G2: same-shape clips batched per VAE call, latents back in input order."""

from __future__ import annotations

import pytest
import torch

from cosmos_framework.model.generator.utils.batched_encode import encode_in_shape_groups

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _fake_encode(calls: list[tuple[int, ...]]):
    """A row-independent 'VAE': halves T and spatial dims, and records each call's shape."""

    def encode(x: torch.Tensor) -> torch.Tensor:  # [B,C,T,H,W] -> [B,C,T//2,H//2,W//2]
        calls.append(tuple(x.shape))
        return x[:, :, ::2, ::2, ::2] * 2.0 + 1.0

    return encode


def _clips() -> list[torch.Tensor]:
    g = torch.Generator().manual_seed(0)
    a = [torch.rand(1, 3, 9, 8, 8, generator=g) for _ in range(5)]
    b = [torch.rand(1, 3, 13, 8, 8, generator=g) for _ in range(3)]
    # Interleaved, so the output order has to be restored from the groups.
    return [a[0], b[0], a[1], a[2], b[1], a[3], b[2], a[4]]


def test_batched_equals_per_clip_in_input_order() -> None:
    clips = _clips()
    per_clip = [_fake_encode([])(c) for c in clips]
    calls: list[tuple[int, ...]] = []
    batched = encode_in_shape_groups(clips, _fake_encode(calls), max_batch=16)
    assert len(batched) == len(clips)
    for got, want in zip(batched, per_clip, strict=True):
        assert torch.equal(got, want)
    # One call per shape group.
    assert sorted(calls) == [(3, 3, 13, 8, 8), (5, 3, 9, 8, 8)]


def test_max_batch_caps_each_call() -> None:
    calls: list[tuple[int, ...]] = []
    encode_in_shape_groups(_clips(), _fake_encode(calls), max_batch=2)
    assert sorted(c[0] for c in calls) == [1, 1, 2, 2, 2]  # 9-frame: 2+2+1, 13-frame: 2+1
    assert all(c[0] <= 2 for c in calls)


def test_max_batch_one_is_the_per_clip_loop() -> None:
    calls: list[tuple[int, ...]] = []
    clips = _clips()
    out = encode_in_shape_groups(clips, _fake_encode(calls), max_batch=1)
    assert [c[0] for c in calls] == [1] * len(clips)
    assert [tuple(c[2:]) for c in calls] == [tuple(c.shape[2:]) for c in clips]  # original order
    assert len(out) == len(clips)


def test_dtype_splits_groups_and_prepare_runs_per_clip() -> None:
    u8 = [torch.randint(0, 256, (1, 3, 9, 8, 8), dtype=torch.uint8) for _ in range(2)]
    f32 = [torch.rand(1, 3, 9, 8, 8)]
    prepared: list[torch.dtype] = []

    def prepare(x: torch.Tensor) -> torch.Tensor:
        prepared.append(x.dtype)
        return x.float() / 127.5 - 1.0 if x.dtype == torch.uint8 else x

    calls: list[tuple[int, ...]] = []
    out = encode_in_shape_groups([u8[0], f32[0], u8[1]], _fake_encode(calls), max_batch=8, prepare=prepare)
    assert sorted(c[0] for c in calls) == [1, 2]  # uint8 and float never share a call
    assert sorted(prepared, key=str) == sorted([torch.uint8, torch.uint8, torch.float32], key=str)
    torch.testing.assert_close(out[0], _fake_encode([])(prepare(u8[0])))
