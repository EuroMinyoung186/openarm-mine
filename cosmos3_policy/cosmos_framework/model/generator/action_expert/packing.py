# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""Split a fully-packed multimodal sequence into a backbone view without action
tokens plus the action-expert side inputs (option B).

The dataloader/packer stay untouched: they still produce a ``PackedSequence``
whose per-sample "full" split is ``[vision | action]``.  At network-forward
time we (a) collect the action tokens' packed inputs for the ActionDiT and
(b) rebuild a backbone view of the pack with every action row removed and all
sequence-global indexes remapped, so the frozen backbone forward is
bit-identical to an action-less pretraining forward.
"""

import copy
from dataclasses import dataclass

import numpy as np
import torch

from cosmos_framework.data.generator.sequence_packing.types import ModalityData, PackedSequence
from cosmos_framework.utils import host_values


@dataclass
class ActionExpertBatch:
    """Packed per-token ActionDiT inputs, sample-aligned with the backbone pack.

    ``cu_seqlens_act`` covers ALL samples of the pack (zero-length entries for
    samples without action) so varlen cross-attention against the captured
    backbone K/V pairs sample i's action queries with sample i's cache.
    """

    tokens: torch.Tensor  # [N_act,action_dim] noised action latents (clean rows already blended)
    domain_ids: torch.Tensor  # [N_act] long
    timesteps: torch.Tensor  # [N_act] float32, 0 on clean rows
    noisy_token_mask: torch.Tensor  # [N_act] bool
    position_ids: torch.Tensor  # [3,N_act] mrope ids shared verbatim with the backbone pack
    cu_seqlens_act: torch.Tensor  # [B+1] int32 over all samples
    max_seqlen_act: int
    # Per action-bearing sample, for unpacking predictions into the loss format.
    token_shapes: list[tuple[int, ...]]
    noisy_frame_indexes: list[torch.Tensor]


def build_action_expert_batch(packed_seq: PackedSequence) -> ActionExpertBatch:
    """Collect the ActionDiT inputs from a finalized ``PackedSequence``."""
    action = packed_seq.action
    assert action is not None and action.tokens is not None
    assert isinstance(action.sequence_indexes, torch.Tensor)
    assert isinstance(action.timesteps, torch.Tensor)
    assert isinstance(packed_seq.position_ids, torch.Tensor)
    device = action.sequence_indexes.device

    tokens = torch.cat(
        [tok[: shape[0]] for tok, shape in zip(action.tokens, action.token_shapes)], dim=0
    )  # [N_act,action_dim]
    domain_ids = torch.cat(
        [d_id.expand(shape[0]) for d_id, shape in zip(action.domain_id, action.token_shapes)], dim=0
    ).to(dtype=torch.long)  # [N_act]

    # Per-token timesteps / noisy mask. ``action.timesteps`` covers noisy frames
    # only, concatenated in sample order; clean (conditioning) rows keep t=0. Throughput patch AE1 (UPSTREAM.md):
    # the row layout is planned on the host (the packer registers each sample's noisy frame indexes) and applied
    # with one gather, so nothing here waits for the GPU.
    # The host planning runs in numpy (throughput patch AP, UPSTREAM.md): torch's CPU kernels split even a few
    # hundred elements across the intra-op thread pool (bucketize's grain is 200), and with the loader workers
    # occupying the cores each such op took tens of ms on the main thread. Same integers.
    n_act = int(tokens.shape[0])
    noisy_rows_list = []
    offset = 0
    for shape, nfi in zip(action.token_shapes, action.noisy_frame_indexes):
        noisy_rows_list.append(offset + _host_long(nfi).numpy())
        offset += shape[0]
    noisy_rows = np.concatenate(noisy_rows_list) if noisy_rows_list else np.zeros(0, dtype=np.int64)  # [N_noisy]
    n_noisy = int(noisy_rows.size)
    source = np.full(n_act, n_noisy, dtype=np.int64)  # [N_act] row -> index into [noisy timesteps | 0]
    source[noisy_rows] = np.arange(n_noisy, dtype=np.int64)
    noisy_token_mask = np.zeros(n_act, dtype=np.bool_)
    noisy_token_mask[noisy_rows] = True
    noisy_timesteps = host_values.to_device(action.timesteps[:n_noisy], device).to(torch.float32)  # [N_noisy]
    timesteps = torch.cat([noisy_timesteps, noisy_timesteps.new_zeros(1)])[
        host_values.to_device(torch.from_numpy(source), device)
    ]
    noisy_token_mask = host_values.to_device(torch.from_numpy(noisy_token_mask), device)

    # Per-sample action counts over ALL samples (0 where a sample has no action), planned on the host from the
    # pack's host indexes so the step never waits for the GPU here.
    counts = _tokens_per_range(_host_indexes(action), packed_seq.sample_lens)  # [B] numpy
    cu_seqlens_act = np.zeros(len(packed_seq.sample_lens) + 1, dtype=np.int32)
    cu_seqlens_act[1:] = np.cumsum(counts).astype(np.int32)

    return ActionExpertBatch(
        tokens=tokens,
        domain_ids=domain_ids,
        timesteps=timesteps,
        noisy_token_mask=noisy_token_mask,
        position_ids=packed_seq.position_ids[:, action.sequence_indexes],
        cu_seqlens_act=host_values.to_device(torch.from_numpy(cu_seqlens_act), device),
        max_seqlen_act=int(counts.max()),
        token_shapes=list(action.token_shapes),
        noisy_frame_indexes=list(action.noisy_frame_indexes),
    )


def strip_action_tokens(packed_seq: PackedSequence) -> PackedSequence:
    """Backbone view of the pack with every action row removed.

    Returns a shallow copy of ``packed_seq`` whose sequence-global indexes
    (text/vision/sound/ce) are remapped into the shortened sequence,
    ``split_lens``/``sample_lens``/``sequence_length`` shrunk accordingly,
    ``position_ids`` sliced, and ``action`` set to ``None``.  Underlying
    payload tensors are shared, not copied.
    """
    action = packed_seq.action
    assert action is not None and isinstance(action.sequence_indexes, torch.Tensor)
    assert packed_seq.num_action_tokens_per_supertoken == 0 and not packed_seq.null_action_supertokens, (
        "temporal-causal action supertokens are not supported by the action expert (option B)"
    )
    n_total = packed_seq.sequence_length
    action_idx = action.sequence_indexes  # [N_act] long
    device = action_idx.device

    # Throughput patch AE1: plan the new layout on the host (the pack's host copies of its indexes), then move the
    # index maps over asynchronously: no device->host read, so the CPU keeps queueing the backbone forward ahead of
    # the GPU. Same integer indexes.
    # (In numpy: see build_action_expert_batch, throughput patch AP.)
    host_action_idx = _host_indexes(action).numpy()  # [N_act]
    keep = np.ones(n_total, dtype=np.bool_)
    keep[host_action_idx] = False
    host_new_pos = np.cumsum(keep, dtype=np.int64) - 1  # old index -> new index (valid on kept rows)
    new_pos = host_values.to_device(torch.from_numpy(host_new_pos), device)
    kept_rows = host_values.to_device(torch.from_numpy(np.flatnonzero(keep)), device)  # [N_keep] old indexes kept

    removed_per_split = _tokens_per_range(host_action_idx, packed_seq.split_lens)
    removed_per_sample = _tokens_per_range(host_action_idx, packed_seq.sample_lens)
    new_split_lens = (np.asarray(packed_seq.split_lens, dtype=np.int64) - removed_per_split).tolist()
    new_sample_lens = (np.asarray(packed_seq.sample_lens, dtype=np.int64) - removed_per_sample).tolist()
    assert all(n > 0 for n in new_split_lens), "stripping action emptied a split (action-only split?)"

    backbone_seq = copy.copy(packed_seq)
    backbone_seq.sequence_length = n_total - int(action_idx.numel())
    backbone_seq.split_lens = new_split_lens
    backbone_seq.sample_lens = new_sample_lens
    backbone_seq.text_indexes = new_pos[packed_seq.text_indexes]
    host_text = getattr(packed_seq, "host_text_indexes", None)
    if host_text is not None:
        backbone_seq.host_text_indexes = torch.from_numpy(host_new_pos[host_text.numpy()])
        # the network's pack builder reads the und indexes from here instead of the device
        host_values.register(backbone_seq.text_indexes, backbone_seq.host_text_indexes.tolist())
    backbone_seq.position_ids = packed_seq.position_ids.index_select(1, kept_rows)
    if isinstance(packed_seq.ce_loss_indexes, torch.Tensor) and packed_seq.ce_loss_indexes.numel() > 0:
        backbone_seq.ce_loss_indexes = new_pos[packed_seq.ce_loss_indexes]
    backbone_seq.vision = _remap_modality(packed_seq.vision, new_pos, host_new_pos)
    backbone_seq.sound = _remap_modality(packed_seq.sound, new_pos, host_new_pos)
    backbone_seq.action = None
    return backbone_seq


def _host_indexes(modality: ModalityData) -> torch.Tensor:
    """CPU ``sequence_indexes`` of ``modality``: the copy ``to_cuda`` kept, else a (synchronizing) read."""
    host = getattr(modality, "host_sequence_indexes", None)
    return host if host is not None else modality.sequence_indexes.cpu()


def _host_long(indexes: torch.Tensor) -> torch.Tensor:
    """CPU copy of a small index tensor: the values the packer registered (``host_values``), else a read."""
    pre = host_values.lookup(indexes)
    return torch.tensor(pre, dtype=torch.long) if pre is not None else indexes.cpu().to(torch.long)


def _tokens_per_range(indexes: torch.Tensor | np.ndarray, range_lens: list[int]) -> np.ndarray:
    """Count how many of ``indexes`` (CPU) fall into each contiguous range of ``range_lens`` (int64 ``[R]``)."""
    indexes = indexes.numpy() if isinstance(indexes, torch.Tensor) else indexes
    bounds = np.cumsum(np.asarray(range_lens, dtype=np.int64))  # [R]
    range_of_index = np.searchsorted(bounds, indexes, side="right")  # [N], torch.bucketize(right=True)
    return np.bincount(range_of_index, minlength=len(range_lens)).astype(np.int64)  # [R]


def _remap_modality(
    modality: ModalityData | None, new_pos: torch.Tensor, host_new_pos: np.ndarray
) -> ModalityData | None:
    if modality is None:
        return None
    remapped = copy.copy(modality)
    remapped.sequence_indexes = new_pos[modality.sequence_indexes]
    if getattr(modality, "host_sequence_indexes", None) is not None:
        remapped.host_sequence_indexes = torch.from_numpy(host_new_pos[modality.host_sequence_indexes.numpy()])
    if isinstance(modality.mse_loss_indexes, torch.Tensor):
        remapped.mse_loss_indexes = new_pos[modality.mse_loss_indexes]
    return remapped
