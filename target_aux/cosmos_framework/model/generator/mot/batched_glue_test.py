# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""Throughput patch SV: the batched glue around the MoT blocks returns the per-sample loops' values bit for bit."""

from types import SimpleNamespace

import pytest
import torch

from cosmos_framework.model.generator.mot import cosmos3_vfm_network as net
from cosmos_framework.model.generator.omni_mot_model import OmniMoTModel

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _noisy(n: int, frames: list[int]) -> list[torch.Tensor]:
    return [torch.tensor(frames) for _ in range(n)]


@pytest.mark.parametrize("original", [None, (3, 7, 5)])
def test_unpatchify_matches_the_loop(monkeypatch, original):
    torch.manual_seed(0)
    n, p, c, shape, frames = 4, 2, 6, (3, 4, 3), [1, 2]
    self = SimpleNamespace(latent_patch_size=p, latent_channel=c)
    preds = torch.randn(n * len(frames) * shape[1] * shape[2], p * p * c, requires_grad=True)
    noisy = _noisy(n, frames)
    originals = None if original is None else [original] * n
    out = net.Cosmos3VFMNetwork.unpatchify_and_unpack_latents(self, preds, [shape] * n, noisy, originals, noisy)
    monkeypatch.setenv("COSMOS_BATCHED_GLUE", "0")  # the loop
    ref = net.Cosmos3VFMNetwork.unpatchify_and_unpack_latents(self, preds, [shape] * n, noisy, originals, noisy)
    for a, b in zip(out, ref, strict=True):
        assert a.shape == b.shape and torch.equal(a, b)
    g = torch.autograd.grad(sum(o.square().sum() for o in out), preds)[0]
    g_ref = torch.autograd.grad(sum(o.square().sum() for o in ref), preds)[0]
    assert torch.equal(g, g_ref)


def test_unpatchify_declines_mixed_noisy_frames():
    noisy = [torch.tensor([1, 2]), torch.tensor([2])]
    assert net._unpatchify_uniform_batch(torch.zeros(1, 24), [(3, 4, 3)] * 2, noisy, None, 6, 2) is None


def test_unpack_action_matches_the_loop():
    torch.manual_seed(0)
    n, t, frames = 3, 5, [1, 2, 3, 4]
    self = SimpleNamespace(action_dim=7)
    preds = torch.randn(n * len(frames), 7)
    noisy = _noisy(n, frames)
    out = net.Cosmos3VFMNetwork.unpack_action(self, preds, [(t,)] * n, noisy, noisy)
    ref = net.Cosmos3VFMNetwork.unpack_action(self, preds, [(t,)] * n, noisy, None)
    for a, b in zip(out, ref, strict=True):
        assert torch.equal(a, b)


def test_timestep_scatter_with_host_indexes_matches_the_device_indexes():
    torch.manual_seed(0)
    shapes, noisy = [(3, 2, 2), (3, 2, 2), (2, 2, 2)], [torch.tensor([1, 2]), torch.tensor([2]), torch.tensor([1])]
    tokens = torch.randn(sum(s[0] * s[1] * s[2] for s in shapes), 5)
    embeds = torch.randn(sum(len(i) * 4 for i in noisy), 5)
    host = net._apply_timestep_embeds_to_noisy_tokens(tokens, embeds, noisy, shapes, [i.clone() for i in noisy])
    ref = net._apply_timestep_embeds_to_noisy_tokens(tokens, embeds, noisy, shapes)
    assert torch.equal(host, ref)


def test_video_normalization_matches_the_loop(monkeypatch):
    torch.manual_seed(0)
    clips = [torch.randint(0, 256, (3, 5, 4, 6), dtype=torch.uint8) for _ in range(3)]
    clips.append(torch.randint(0, 256, (3, 5, 8, 6), dtype=torch.uint8))  # another shape: its own group
    self = SimpleNamespace(input_video_key="video", tensor_kwargs_fp32={"device": "cpu", "dtype": torch.float32})
    self._normalize_uint8_videos_batched = lambda items: OmniMoTModel._normalize_uint8_videos_batched(self, items)
    batch = {"video": [[c] for c in clips]}  # the packing loader nests each clip in a list
    OmniMoTModel._normalize_video_databatch_inplace(self, batch)
    monkeypatch.setenv("COSMOS_BATCHED_GLUE", "0")  # the loop
    ref = {"video": [[c] for c in clips]}
    OmniMoTModel._normalize_video_databatch_inplace(self, ref)
    assert batch["is_preprocessed"] and ref["is_preprocessed"]
    for a, b in zip(batch["video"], ref["video"], strict=True):
        assert a.shape == b.shape and torch.equal(a, b)
