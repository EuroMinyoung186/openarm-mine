# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""Throughput patch G3b (UPSTREAM.md): the host-side readers return exactly what the per-sample device reads they
replace returned.

Each case builds the batch metadata the way the step sees it (on CUDA when available), reads it the
old way (``.item()`` per element) and the new way (prefetch / registered host values), and compares
the Python values for equality, not closeness.
"""

import pytest
import torch

from cosmos_framework.data.generator.sequence_packing.packers import _get_optional_fps, _host_fps
from cosmos_framework.data.generator.sequence_packing.sequence import _index_tensor
from cosmos_framework.model.generator.omni_mot_model import (
    _all_conditioning,
    _host_image_sizes,
    _host_text_tokens,
    _ints_host,
    _register_host_cast,
)
from cosmos_framework.utils import host_values

DEV = "cuda" if torch.cuda.is_available() else "cpu"


@pytest.fixture(autouse=True)
def _clear():
    host_values.clear()
    yield
    host_values.clear()


def test_image_sizes_list_and_tensor():
    rows = [torch.tensor([[256, 320, 480, 640]], device=DEV) for _ in range(3)]
    batch = {"image_size": rows}
    host_values.prefetch(batch, ("image_size",))
    host = _host_image_sizes(rows)
    for r, h in zip(rows, host, strict=True):
        assert h.device.type == "cpu" and h.dtype == r.dtype and torch.equal(h, r.cpu())
    stacked = torch.tensor([[256, 320, 480, 640], [256, 256, 480, 640]], device=DEV)
    assert torch.equal(_host_image_sizes(stacked), stacked.cpu())  # not prefetched: one .cpu()


def test_fps_cast_replay_matches_device_bf16():
    raw = [torch.tensor(25.0 / 4, device=DEV), torch.tensor(25.0, device=DEV), torch.tensor(29.97, device=DEV)]
    batch = {"conditioning_fps": raw}
    host_values.prefetch(batch, ("conditioning_fps",))
    fps_raw = torch.stack(raw).flatten()
    cast = fps_raw.to(dtype=torch.bfloat16)
    _register_host_cast(batch["conditioning_fps"], fps_raw, cast)
    old = [_get_optional_fps(cast, i) for i in range(len(raw))]  # .item() per sample on the device tensor
    host_values.clear()  # prove the per-sample path did not depend on the registry
    host_values.prefetch(batch, ("conditioning_fps",))
    _register_host_cast(batch["conditioning_fps"], fps_raw, cast)
    new = [_get_optional_fps(_host_fps(cast), i) for i in range(len(raw))]
    assert new == old


def test_ints_host_prefetched_and_not():
    dims = [torch.tensor(14, device=DEV), None, torch.tensor(7, device=DEV)]
    assert _ints_host(dims) == [14, None, 7]
    host_values.prefetch({"raw_action_dim": dims}, ("raw_action_dim",))
    assert _ints_host(dims) == [14, None, 7]


@pytest.mark.parametrize("cond", [set(), {0}, {0, 1, 2, 3}])
def test_all_conditioning_matches_device(cond):
    t = 4
    mask = torch.zeros((t, 1), device=DEV)
    for i in cond:
        mask[i, 0].fill_(1.0)
    old = bool(torch.all(mask == 1).item())
    host_values.register(mask, [1.0 if i in cond else 0.0 for i in range(t)])
    assert _all_conditioning(mask) == old


def test_index_tensor_values():
    idx = [1, 2, 5]
    out = _index_tensor(idx, torch.device(DEV))
    assert out.dtype == torch.long and out.cpu().tolist() == idx
    assert _index_tensor([], torch.device(DEV)).numel() == 0


def test_text_tokens_match_per_sample_tolist():
    """Throughput patch HS: the text token rows from the step's prefetch."""
    # Ragged per-sample captions [1, L_i] (and one sample with two rows), token ids past 2**16.
    ids = [
        torch.tensor([[151643, 9707, 0, 151645]], device=DEV),
        torch.tensor([[17, 151644]], device=DEV),
        torch.tensor([[3, 4, 5], [6, 7, 151000]], device=DEV),
    ]
    old = [tokens.tolist() for x in ids for tokens in x]
    assert _host_text_tokens(ids) is None  # not prefetched: the caller reads it itself
    host_values.prefetch({"text_token_ids": ids}, ("text_token_ids",))
    assert _host_text_tokens(ids) == old
    assert _host_text_tokens(torch.stack([ids[0], ids[0]])) is None  # not a list of [rows, L] tensors


def test_text_tokens_per_caption_lists():
    # One list of 1-D captions per sample.
    ids = [
        [torch.tensor([151643, 9707, 151645], device=DEV)],
        [torch.tensor([17, 18], device=DEV), torch.tensor([151000], device=DEV)],
    ]
    old = [tokens.tolist() for x in ids for tokens in x]
    host_values.prefetch({"text_token_ids": ids}, ("text_token_ids",))
    assert _host_text_tokens(ids) == old


def test_prefetch_reads_each_device_separately():
    """A batch whose metadata sits on two devices is read per device (torch.cat needs one)."""
    a, b = torch.tensor([1.0, 2.0]), torch.tensor([3.0], device=DEV)
    host_values.prefetch({"x": [a, b]}, ("x",))
    assert host_values.lookup(a) == [1.0, 2.0] and host_values.lookup(b) == [3.0]
