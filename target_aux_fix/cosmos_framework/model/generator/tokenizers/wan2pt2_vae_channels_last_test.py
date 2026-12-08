# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""The channels-last VAE encoder (throughput patch U4) against the standard layout, same weights and clip.

The CPU test checks the layouts and that the latents agree closely. The GPU test is the check to run before
adopting U4: it encodes a clip at the training shapes both ways (eager, the AOT packages follow the same layouts)
and prints how many latent values differ. Not bitwise in general: the encoder's RMS norms reduce over the
channel dimension, which is innermost under channels-last and strided otherwise, and cuDNN may pick a different
engine for an NHWC input than for an NCHW one it converts itself. Run it with ``-s`` to see the numbers.
"""

import copy

import pytest
import torch

from cosmos_framework.model.generator.tokenizers import wan2pt2_vae_4x16x16 as vae


def _pair(monkeypatch, device, dtype, **kwargs) -> tuple[vae.WanVAE_, vae.WanVAE_]:
    """(standard, channels-last) encoders with the same random weights."""
    monkeypatch.setenv("COSMOS_VAE_CHANNELS_LAST", "0")
    torch.manual_seed(0)
    standard = vae.WanVAE_(**kwargs).eval()
    for p in standard.parameters():
        torch.nn.init.normal_(p, std=0.05)
    standard = standard.to(device=device, dtype=dtype)
    channels_last = copy.deepcopy(standard)
    monkeypatch.setenv("COSMOS_VAE_CHANNELS_LAST", "1")
    channels_last.enable_channels_last_encoder()
    return standard, channels_last


def _report(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float]:
    diff = (a.float() - b.float()).abs()
    frac = (a != b).float().mean().item()
    print(
        f"\nU4 latents {tuple(a.shape)}: bitwise={torch.equal(a, b)} differ={frac:.4%} max_abs={diff.max().item():.3e}"
    )
    return frac, diff.max().item()


def test_switch_sets_the_layouts(monkeypatch):
    standard, channels_last = _pair(monkeypatch, "cpu", torch.float32, dim=16, dec_dim=16, z_dim=4)
    assert standard.encode_memory_format == torch.contiguous_format
    assert channels_last.encode_memory_format == torch.channels_last_3d
    conv = next(m for m in channels_last.encoder.modules() if isinstance(m, vae.CausalConv3d))
    assert conv.weight.is_contiguous(memory_format=torch.channels_last_3d)
    assert conv.cache_memory_format == torch.channels_last_3d
    assert next(m for m in standard.encoder.modules() if isinstance(m, vae.CausalConv3d)).weight.is_contiguous()


def test_channels_last_latents_close_on_cpu(monkeypatch):
    standard, channels_last = _pair(monkeypatch, "cpu", torch.float32, dim=16, dec_dim=16, z_dim=4)
    x = torch.randn(1, 3, 9, 64, 64)
    scale = (torch.zeros(4), torch.ones(4))
    with torch.no_grad():
        a, b = standard.encode(x, scale), channels_last.encode(x, scale)
    _report(a, b)
    torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU check")
@pytest.mark.parametrize("shape", [(1, 3, 17, 256, 320), (4, 3, 17, 256, 320)])
def test_channels_last_latents_on_gpu(monkeypatch, shape):
    """The full-size encoder in bf16, as in training; reports the difference, fails only beyond bf16 noise."""
    standard, channels_last = _pair(monkeypatch, "cuda", torch.bfloat16, temporal_window=16)
    torch.manual_seed(1)
    x = torch.rand(shape, device="cuda", dtype=torch.bfloat16) * 2 - 1
    scale = (torch.zeros(48, device="cuda"), torch.ones(48, device="cuda"))
    with torch.no_grad(), torch.backends.cudnn.flags(benchmark=False):
        a, b = standard.encode(x, scale), channels_last.encode(x, scale)
    _report(a, b)
    torch.testing.assert_close(a.float(), b.float(), rtol=0.05, atol=0.05)
