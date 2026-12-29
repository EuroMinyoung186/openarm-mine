# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""Leave the frozen und tower's weights sharded on und K/V cache steps (throughput patch UG, UPSTREAM.md).

Each decoder block is one FSDP2 unit (``apply_fsdp``) holding both towers, so its all-gather -- in forward, and
again in backward since blocks reshard after forward -- brings in the und projections, MLP and norms too. A step
that takes its und K/V from the und K/V cache (``und_kv_cache.py``, mode ``"cached"``) never reads them: the
decoder layer passes the und stream through and the attention reads the cached K/V. For such a step every
block's param group gathers only its gen tower (``*_moe_gen``) parameters; the und ones stay sharded, so the
all-gather, its copy-out and the unsharded und buffers drop out. The gen weights gathered are the same bits.

The und parameters left out must be frozen (they get no gradient to reduce); that is what makes a step
``"cached"`` in the first place, and it is checked when the gen-only list is built.

Every rank must gather the same parameters, but each picks its cache mode from its own prompts: one rank may
capture a new prompt while the others are cached. So the ranks agree first -- a MIN all-reduce of one int over a
gloo group, on the host (no device sync) -- and gather the gen tower only when all of them are cached.

The choice also holds through the backward, which re-gathers each block (and, with activation checkpointing,
recomputes its forward). A training step that runs more than one forward with grad before its backward -- the
action expert's capture_sigma_future extraction with capture_grad, FRED's student taps -- may have a forward that
did read the und weights, so the caller lets only the first forward with grad of a training step gather the gen
tower only; a later one puts every block back on all its parameters, which the backward then gathers.

``COSMOS_SKIP_UND_ALL_GATHER=0`` gathers both towers on every step, as before.
"""

import os

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.fsdp import FSDPModule

_agree_group: dist.ProcessGroup | None = None


def enabled() -> bool:
    """Whether cached steps gather the gen tower only (read per call, so it can be switched at run time)."""
    return os.environ.get("COSMOS_SKIP_UND_ALL_GATHER", "1") != "0"


def _all_ranks(flag: bool) -> bool:
    """Whether ``flag`` holds on every rank (host-side gloo all-reduce; collective, so every rank must call it)."""
    global _agree_group
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return flag
    if _agree_group is None:
        _agree_group = dist.new_group(backend="gloo")
    t = torch.tensor([int(flag)], dtype=torch.int32)
    dist.all_reduce(t, op=dist.ReduceOp.MIN, group=_agree_group)
    return bool(t.item())


def set_gen_only_all_gather(layers: nn.Module, gen_only: bool, collective: bool) -> None:
    """Make every FSDP block in ``layers`` gather its gen tower only or all its parameters.

    ``gen_only``: this rank's step is cached. ``collective``: every rank makes this call for this forward (a
    training step with the und K/V cache), so they can agree; otherwise the blocks gather all parameters.
    Called before a step's forward, while the blocks are sharded; the choice holds through that step's backward.
    """
    gen_only = collective and enabled() and _all_ranks(gen_only)
    for block in layers.children():
        if not isinstance(block, FSDPModule):
            continue
        group = block._get_fsdp_state()._fsdp_param_group
        if group is None or not group._reset_sharded_params:  # not lazily initialized yet: no step has run
            continue
        all_params = getattr(group, "_all_fsdp_params", None)
        if all_params is None:
            all_params = group._all_fsdp_params = list(group.fsdp_params)
            gen_params = []
            for fsdp_param in all_params:
                assert fsdp_param._param_fqn is not None
                if "moe_gen" in fsdp_param._param_fqn or "k_norm_und_for_gen" in fsdp_param._param_fqn:
                    gen_params.append(fsdp_param)
                else:
                    assert not fsdp_param.sharded_param.requires_grad, (
                        f"{fsdp_param._param_fqn}: an und parameter left sharded must be frozen"
                    )
            group._gen_fsdp_params = gen_params
        params = group._gen_fsdp_params if gen_only else all_params
        if group.fsdp_params is not params:
            assert group.is_sharded and group._all_gather_result is None, "switched while gathered"
            group.fsdp_params = params
