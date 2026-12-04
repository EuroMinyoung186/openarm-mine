# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""Encode several same-shape clips per VAE call, returning one latent per clip in input order (throughput patch
G2, UPSTREAM.md)."""

from __future__ import annotations

from collections.abc import Callable

import torch


def encode_in_shape_groups(
    states: list[torch.Tensor],  # each [B_i,C,T,H,W]
    encode_fn: Callable[[torch.Tensor], torch.Tensor],
    max_batch: int,
    prepare: Callable[[torch.Tensor], torch.Tensor] = lambda x: x,
) -> list[torch.Tensor]:
    """``[encode_fn(prepare(s)) for s in states]``, with same-shape clips batched.

    Clips sharing ``(shape[1:], dtype)`` are concatenated along the batch axis, at most
    ``max_batch`` per call, and the latents are split back in input order. ``prepare`` runs
    per clip just before its group is encoded, so only one group is materialized at a time.
    The per-clip encode is a long chain of small kernels whose launch cost dominates on a busy
    host; one batched call amortizes it. The causal VAE treats batch rows independently, so
    only the conv kernels' reduction order can differ from the per-clip result.
    ``max_batch <= 1`` is the per-clip loop.
    """
    if max_batch <= 1:
        return [encode_fn(prepare(s)) for s in states]
    out: list[torch.Tensor | None] = [None] * len(states)
    groups: dict[tuple, list[int]] = {}
    for i, s in enumerate(states):
        groups.setdefault((tuple(s.shape[1:]), s.dtype), []).append(i)
    for idx in groups.values():
        for k in range(0, len(idx), max_batch):
            chunk = idx[k : k + max_batch]
            latents = encode_fn(torch.cat([prepare(states[i]) for i in chunk], dim=0))  # [sum B_i,...]
            for i, latent in zip(chunk, latents.split([states[i].shape[0] for i in chunk], dim=0), strict=True):
                out[i] = latent
    return out  # type: ignore[return-value]
