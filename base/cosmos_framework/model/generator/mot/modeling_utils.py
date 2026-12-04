# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import math

import torch
from torch import nn
from transformers.activations import ACT2FN

from cosmos_framework.data.generator.sequence_packing import ModalityData


def has_noisy_tokens(modality_data: ModalityData | None) -> bool:
    """Check if a modality has valid noisy tokens for loss computation."""
    return (
        modality_data is not None
        and modality_data.tokens is not None
        and isinstance(modality_data.mse_loss_indexes, torch.Tensor)
        and modality_data.mse_loss_indexes.numel() > 0
    )


# --------------------------------------------------------
# TimestepEmbedder
# Reference:
# DiT: https://github.com/facebookresearch/DiT/blob/main/models.py
# --------------------------------------------------------
class _RepeatRuns(torch.autograd.Function):
    """Rows of ``x`` repeated by ``lengths`` (contiguous runs); the backward sums each run's rows."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, lengths: torch.Tensor, total: int) -> torch.Tensor:  # [R,D] -> [N,D]
        ctx.save_for_backward(lengths)
        return torch.repeat_interleave(x, lengths, dim=0, output_size=total)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):  # [N,D] -> [R,D]
        (lengths,) = ctx.saved_tensors
        # unsafe: skip the validation (lengths >= 0, sum == rows), a device read and so a stream sync in the
        # backward; the lengths come from unique_consecutive's counts and sum to the rows by construction. Same
        # kernel, same values.
        return torch.segment_reduce(grad, "sum", lengths=lengths, axis=0, unsafe=True), None, None


# Throughput patch SG (UPSTREAM.md). Fewest rows the embedder is run on when it embeds runs of timesteps: cuBLAS
# picks a different fp32 kernel for GEMMs this short, which changes the result's bits; from 96 rows up it gives each
# row the bits it gets in a GEMM over every noisy token (H100 sweep, N 640-12288, in the source repository).
_TIMESTEP_RUN_MIN_ROWS = 128
# Fewest noisy tokens for which the network embeds runs instead of every token: the per-token GEMM must be long
# enough to run the kernel the run GEMM runs. The sweep above covered 640 tokens and up.
TIMESTEP_RUN_MIN_TOKENS = 640


def embed_timestep_runs(
    embedder: "TimestepEmbedder",
    run_values: torch.Tensor,  # [R]
    run_lengths: torch.Tensor,  # [R]
    total: int,
) -> torch.Tensor:  # [total,hidden_size]
    """``embedder(run_values.repeat_interleave(run_lengths))``, embedding each run once (throughput patch SG).

    Same forward values (each row is computed by the same kernel on the same input, see
    ``_TIMESTEP_RUN_MIN_ROWS``); the parameter gradients sum the same terms in a different order
    (per run first), so they agree to fp32 rounding rather than bit for bit.
    """
    num_runs = run_values.shape[0]
    padded = run_values
    if num_runs < _TIMESTEP_RUN_MIN_ROWS:
        padded = torch.cat([run_values, run_values[-1:].expand(_TIMESTEP_RUN_MIN_ROWS - num_runs)])  # [P]
    embeds = embedder(padded)[:num_runs]  # [R,hidden_size]
    return _RepeatRuns.apply(embeds, run_lengths, total)


# Throughput patch TF (UPSTREAM.md): the sinusoid frequencies per (half, max_period, device). They are computed on the
# CPU and copied over, a pageable host-to-device copy (a stream sync) on every timestep embedding: the backbone's and
# the ActionDiT's, every step. Built once with the same CPU computation, so the same values.
_TIMESTEP_FREQUENCIES: dict[tuple[int, float, torch.device], torch.Tensor] = {}


def _timestep_frequencies(half: int, max_period: float, device: torch.device) -> torch.Tensor:
    key = (half, max_period, device)
    freqs = _TIMESTEP_FREQUENCIES.get(key)
    if freqs is None:
        freqs = torch.exp(-math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half)
        freqs = _TIMESTEP_FREQUENCIES[key] = freqs.to(device=device)  # [half]
    return freqs


class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """

    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size
        self.hidden_size = hidden_size

    def _init_weights(self):
        std = 1.0 / math.sqrt(self.frequency_embedding_size)
        torch.nn.init.trunc_normal_(self.mlp[0].weight, std=std, a=-3 * std, b=3 * std)
        torch.nn.init.zeros_(self.mlp[0].bias)

        std = 1.0 / math.sqrt(self.hidden_size)
        torch.nn.init.trunc_normal_(self.mlp[2].weight, std=std, a=-3 * std, b=3 * std)
        torch.nn.init.zeros_(self.mlp[2].bias)

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        """
        Create sinusoidal timestep embeddings.
        :param t: a 1-D Tensor of N indices, one per batch element.
                          These may be fractional.
        :param dim: the dimension of the output.
        :param max_period: controls the minimum frequency of the embeddings.
        :return: an (N, D) Tensor of positional embeddings.
        """
        half = dim // 2
        freqs = _timestep_frequencies(half, max_period, t.device)  # [D/2]
        args = t[:, None] * freqs[None]  # [N,D/2]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)  # [N,D]
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)  # [N,D+1]
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)  # [N,frequency_embedding_size]
        t_emb = self.mlp(t_freq)  # [N,hidden_size]
        return t_emb


class MLPconnector(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden_act: str):
        super().__init__()
        self.activation_fn = ACT2FN[hidden_act]
        self.fc1 = nn.Linear(in_dim, out_dim)
        self.fc2 = nn.Linear(out_dim, out_dim)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.fc1(hidden_states)  # [N,out_dim]
        hidden_states = self.activation_fn(hidden_states)  # [N,out_dim]
        hidden_states = self.fc2(hidden_states)  # [N,out_dim]
        return hidden_states
