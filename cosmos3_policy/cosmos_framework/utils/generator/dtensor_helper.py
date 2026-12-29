# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from __future__ import annotations

from typing import Any

import torch
from torch.distributed._functional_collectives import AsyncCollectiveTensor
from torch.distributed.tensor import DTensor

from cosmos_framework.utils.generator import param_slots
from cosmos_framework.utils.misc import get_local_tensor_if_DTensor as dt2lt


def local_shard(tensor: torch.Tensor) -> torch.Tensor:
    """The local shard of a DTensor (any other tensor as is), read off the wrapper (throughput patch D4, UPSTREAM.md).

    ``DTensor.to_local()`` returns a view of this same tensor (same storage, sizes and strides)
    through an autograd Function: a few microseconds of host time per call, while the GPU sits idle
    behind the sync before the optimizer step. FusedAdam unwraps five tensors per parameter and the
    grad clip one per gradient, so they read ``_local_tensor`` instead; the kernels get the same
    pointers either way.
    """
    if isinstance(tensor, DTensor):
        local = tensor._local_tensor
        return local.wait() if isinstance(local, AsyncCollectiveTensor) else local
    return tensor


class DTensorFastEmaModelUpdater:
    """
    Similar as FastEmaModelUpdater
    """

    def __init__(self, skip_frozen: bool = True):
        # Flag to indicate whether the cache is taken or not. Useful to avoid cache overwrite
        self.is_cached = False
        # Throughput patch E1 (UPSTREAM.md): frozen source parameters are copied into the EMA once and skipped
        # afterwards (see update_average). False keeps upstream's blend of every parameter.
        self.skip_frozen = skip_frozen
        # EMA parameters of frozen source parameters already set to the source's value.
        self._frozen_synced: set[int] = set()

    def copy_to(self, src_model: torch.nn.Module, tgt_model: torch.nn.Module) -> None:
        with torch.no_grad():
            for tgt_params, src_params in zip(tgt_model.parameters(), src_model.parameters()):
                dt2lt(tgt_params).data.copy_(dt2lt(src_params).data)

    @torch.no_grad()
    def update_average(self, src_model: torch.nn.Module, tgt_model: torch.nn.Module, beta: float = 0.9999) -> None:
        """``ema = beta * ema + (1 - beta) * param`` for every parameter the optimizer trains.

        With ``skip_frozen`` (throughput patch E1), frozen parameters (``requires_grad=False``, e.g. the und tower
        the optimizer does not select, about half of the net) are copied once, the first time they are seen, and
        skipped afterwards, instead of being blended with an unchanged value every step (ulp drift, and a foreach
        pass over several GB per rank). The copy matters: a warm start loads ``net`` but not ``net_ema``, whose
        frozen part is then still the pre-load init; the blend used to overwrite it at the first update (beta 0 at
        iteration 0).
        """
        target_list = []
        source_list = []
        # Cached parameter slots: no module-tree walk per step (throughput patch PS).
        for tgt_params, src_params in zip(param_slots.parameters(tgt_model), param_slots.parameters(src_model)):
            if self.skip_frozen and not src_params.requires_grad:
                if id(tgt_params) not in self._frozen_synced:
                    dt2lt(tgt_params).data.copy_(dt2lt(src_params).data)
                    self._frozen_synced.add(id(tgt_params))
                continue
            assert tgt_params.dtype == torch.float32, (
                f"EMA model only works in FP32 dtype, got {tgt_params.dtype} instead."
            )
            target_list.append(dt2lt(tgt_params))
            source_list.append(dt2lt(src_params).data)
        torch._foreach_mul_(target_list, beta)
        torch._foreach_add_(target_list, source_list, alpha=1.0 - beta)

    @torch.no_grad()
    def cache(self, parameters: Any, is_cpu: bool = False) -> None:
        assert self.is_cached is False, "EMA cache is already taken. Did you forget to restore it?"
        device = "cpu" if is_cpu else "cuda"
        self.collected_params = [dt2lt(param).clone().to(device) for param in parameters]
        self.is_cached = True

    @torch.no_grad()
    def restore(self, parameters: Any) -> None:
        assert self.is_cached, "EMA cache is not taken yet."
        for c_param, param in zip(self.collected_params, parameters, strict=False):
            dt2lt(param).copy_(c_param.data.type_as(param.data))
        self.collected_params = []
        # Release the cache after we call restore
        self.is_cached = False
