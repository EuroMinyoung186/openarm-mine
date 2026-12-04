# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""Throughput patch SG: embedding each run of equal timesteps once equals embedding every token."""

import pytest
import torch

from cosmos_framework.model.generator.mot.modeling_utils import TimestepEmbedder, embed_timestep_runs

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@pytest.mark.parametrize("num_runs", [3, 200])  # fewer runs than the padded minimum, and more
def test_runs_match_per_token_embedding_and_grads(num_runs: int) -> None:
    torch.manual_seed(0)
    embedder = TimestepEmbedder(hidden_size=32, frequency_embedding_size=16)
    values = torch.rand(num_runs) * 1000  # [R]
    lengths = torch.randint(1, 9, (num_runs,))  # [R]
    per_token = values.repeat_interleave(lengths)  # [N]

    ref = embedder(per_token)  # [N,32]
    ref_grads = torch.autograd.grad(ref.square().sum(), list(embedder.parameters()))
    out = embed_timestep_runs(embedder, values, lengths, per_token.shape[0])  # [N,32]
    grads = torch.autograd.grad(out.square().sum(), list(embedder.parameters()))

    assert out.shape == ref.shape
    torch.testing.assert_close(out, ref, rtol=1e-6, atol=1e-6)
    for a, b in zip(grads, ref_grads, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)
