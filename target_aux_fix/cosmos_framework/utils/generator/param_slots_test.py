# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""param_slots (throughput patch PS): the same parameters as named_parameters(), and swaps are seen."""

import torch

from cosmos_framework.utils.generator import param_slots


def _model() -> torch.nn.Module:
    shared = torch.nn.Linear(3, 3)
    model = torch.nn.Sequential(
        torch.nn.Linear(4, 3),
        torch.nn.Sequential(shared, torch.nn.LayerNorm(3), shared),  # a module reached twice
        torch.nn.Linear(3, 2, bias=False),  # bias registered as None
    )
    model[2].tied = model[0].weight  # a parameter registered under two names
    return model


def test_slots_follow_named_parameters():
    model = _model()
    want = list(model.named_parameters())
    assert [name for name, _, _ in param_slots.parameter_slots(model)] == [name for name, _ in want]
    assert all(a is b for a, (_, b) in zip(param_slots.parameters(model), want, strict=True))


def test_slots_read_the_registered_parameter():
    model = _model()
    param_slots.parameters(model)  # build the cache
    swapped = torch.nn.Parameter(torch.ones(3, 4), requires_grad=False)
    model[0]._parameters["weight"] = swapped  # what FSDP2's unsafe_setattr_param does
    assert param_slots.parameters(model)[0] is swapped
