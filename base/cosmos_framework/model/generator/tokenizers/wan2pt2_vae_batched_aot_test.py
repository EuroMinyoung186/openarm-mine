# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""Throughput patch G2: batch-B AOT package keys for the Wan2.2 encoder, enumeration and dispatch (CPU, no compile)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from cosmos_framework.model.generator.tokenizers import wan2pt2_vae_4x16x16 as wan

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

# 256x320 canvas -> 128x160 after the 2x2 patchify; 24-frame post-prime chunks.
_SHAPE = (24, 128, 160)
# What compile_encode enumerates for that shape and encode_exact_durations=[13]: prime, first full chunk, steady
# state, and the 12-frame remainder of a 13-frame clip.
_BASE = [
    ((1, 128, 160, 0), _SHAPE),
    ((24, 128, 160, 1), _SHAPE),
    ((24, 128, 160, 2), _SHAPE),
    ((12, 128, 160, 1), _SHAPE),
]


def test_batched_variants_cover_only_prime_and_remainders() -> None:
    batched = wan._batched_encode_chunk_variants(_BASE, batch_sizes=(1, 16))
    assert [k for k, _ in batched] == [(16, 1, 128, 160, 0), (16, 12, 128, 160, 1)]
    assert all(shape == _SHAPE for _, shape in batched)


def test_batch_one_adds_nothing() -> None:
    assert wan._batched_encode_chunk_variants(_BASE, batch_sizes=(1,)) == []


def test_key_batch() -> None:
    assert wan._aot_key_batch((12, 128, 160, 1)) == 1
    assert wan._aot_key_batch((16, 12, 128, 160, 1)) == 16


def _fake_vae(fns: dict, exact: int):
    """The attributes ``WanVAE_.encode`` reads; the eager chunk records its input shape."""
    eager: list[tuple[int, ...]] = []

    def eager_chunk(x, cache, scale):
        eager.append(tuple(x.shape))
        return torch.zeros(x.shape[0], 1, 1, 1, 1), [torch.zeros(x.shape[0], 2, 1, 1, 1)]

    fake = SimpleNamespace(
        temporal_window=24,
        _encode_exact_durations={exact},
        _new_enc_cache=lambda: [None],
        _aot_chunk_fns=fns,
        _encode_chunk_impl=eager_chunk,
    )
    return fake, eager


def _aot(tag: str, hits: list):
    def fn(x, cache):
        hits.append((tag, x.shape[0], x.shape[2]))
        return torch.zeros(x.shape[0], 1, 1, 1, 1), [torch.zeros(x.shape[0], 2, 1, 1, 1)]

    return fn


@pytest.mark.parametrize("batch", [1, 16])
def test_dispatch_uses_the_package_of_the_call_batch(batch: int) -> None:
    hits: list = []
    fns = {
        (1, 2, 2, 0): _aot("b1", hits),
        (12, 2, 2, 1): _aot("b1", hits),
        (16, 1, 2, 2, 0): _aot("b16", hits),
        (16, 12, 2, 2, 1): _aot("b16", hits),
    }
    fake, eager = _fake_vae(fns, exact=13)
    wan.WanVAE_.encode(fake, torch.zeros(batch, 3, 13, 4, 4), scale=None)
    tag = "b1" if batch == 1 else "b16"
    assert not eager and hits == [(tag, batch, 1), (tag, batch, 12)]


def test_batch_without_its_package_runs_eager_not_a_batch_one_package() -> None:
    hits: list = []
    fake, eager = _fake_vae({(1, 2, 2, 0): _aot("b1", hits), (12, 2, 2, 1): _aot("b1", hits)}, exact=13)
    wan.WanVAE_.encode(fake, torch.zeros(8, 3, 13, 4, 4), scale=None)
    assert not hits and eager == [(8, 12, 1, 2, 2), (8, 12, 12, 2, 2)]
