# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""``module.parameters()`` without walking the module tree every step (throughput patch PS, UPSTREAM.md).

``parameters()`` / ``named_parameters()`` recurse through ``named_modules()`` on each call: for the VFM network
(~3,000 modules) that is a few thousand Python generator frames per walk, and the step walks it several times
(grad clip, EMA, the und-tower check). The slots -- each parameter's owning module and attribute name -- are fixed once
the model is built, so they are found once; a lookup then reads ``owner._parameters[name]``, i.e. whichever
parameter object is registered at that moment (FSDP2 swaps the sharded and unsharded ones in place).
"""

from __future__ import annotations

import torch

_SLOTS_ATTR = "_cosmos_param_slots"


def parameter_slots(module: torch.nn.Module) -> list[tuple[str, torch.nn.Module, str]]:
    """``(qualified name, owner, attribute)`` of each of ``module.named_parameters()``, in that order.

    Built on the first call and kept on ``module``; same order and de-duplication (by object, at build time) as
    ``named_parameters()``.
    """
    slots = module.__dict__.get(_SLOTS_ATTR)
    if slots is None:
        seen: set[int] = set()
        slots = []
        for prefix, owner in module.named_modules():
            for attr, param in owner._parameters.items():
                if param is None or id(param) in seen:
                    continue
                seen.add(id(param))
                slots.append((f"{prefix}.{attr}" if prefix else attr, owner, attr))
        module.__dict__[_SLOTS_ATTR] = slots
    return slots


def parameters(module: torch.nn.Module) -> list[torch.nn.Parameter]:
    """``list(module.parameters())`` from the cached slots."""
    return [owner._parameters[attr] for _, owner, attr in parameter_slots(module)]
