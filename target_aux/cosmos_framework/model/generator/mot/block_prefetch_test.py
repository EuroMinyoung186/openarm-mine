# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Throughput patch P1: ``set_block_prefetch`` gives each block the next / previous blocks to prefetch; depth 0
gives an empty list, which FSDP2 treats as its default."""

from unittest.mock import MagicMock

import torch

from cosmos_framework.model.generator.mot.parallelize_unified_mot import set_block_prefetch


def _model(n: int) -> tuple[torch.nn.Module, list[torch.nn.Module]]:
    layers = torch.nn.Module()
    for i in range(n):
        block = torch.nn.Linear(2, 2)
        block.set_modules_to_forward_prefetch = MagicMock()
        block.set_modules_to_backward_prefetch = MagicMock()
        layers.register_module(str(i), block)
    model = torch.nn.Module()
    model.model = torch.nn.Module()
    model.model.layers = layers
    return model, list(layers.children())


def test_depths() -> None:
    model, b = _model(4)
    set_block_prefetch(model, forward_depth=2, backward_depth=2)
    forward = [blk.set_modules_to_forward_prefetch.call_args.args[0] for blk in b]
    backward = [blk.set_modules_to_backward_prefetch.call_args.args[0] for blk in b]
    assert forward == [[b[1], b[2]], [b[2], b[3]], [b[3]], []]
    assert backward == [[], [b[0]], [b[1], b[0]], [b[2], b[1]]]


def test_zero_depth_clears() -> None:
    model, b = _model(3)
    set_block_prefetch(model, forward_depth=0, backward_depth=0)
    for blk in b:
        blk.set_modules_to_forward_prefetch.assert_called_once_with([])
        blk.set_modules_to_backward_prefetch.assert_called_once_with([])


def _sharded_model(n: int, per_unit: int, monkeypatch) -> torch.nn.Module:
    """``n`` blocks wrapped by ``apply_fsdp`` on a one-rank CPU (gloo) mesh, ``per_unit`` blocks per FSDP unit."""
    import torch.distributed as dist

    from cosmos_framework.model.generator.mot import parallelize_unified_mot as pum

    if not dist.is_initialized():
        dist.init_process_group("gloo", init_method="tcp://127.0.0.1:29533", rank=0, world_size=1)
    mesh = torch.distributed.device_mesh.init_device_mesh("cpu", (1,))
    monkeypatch.setattr(pum, "fsdp_mesh", lambda parallel_dims: mesh)
    monkeypatch.setenv("COSMOS_FSDP_BLOCKS_PER_UNIT", str(per_unit))
    model, _ = _model(n)
    for block in model.model.layers.children():
        del block.set_modules_to_forward_prefetch, block.set_modules_to_backward_prefetch
        block.reasoner_forward = block.forward
    pum.apply_fsdp(model, parallel_dims=None)
    return model


def test_block_groups(monkeypatch) -> None:
    """Throughput patch FG: 5 blocks, 2 per unit -> units [0, 1], [2, 3], [4]; prefetch depths count units."""
    from cosmos_framework.model.generator.mot.parallelize_unified_mot import _fsdp_units

    model = _sharded_model(5, 2, monkeypatch)
    b = list(model.model.layers.children())
    assert _fsdp_units(b) == [[b[0], b[1]], [b[2], b[3]], [b[4]]]
    set_block_prefetch(model, forward_depth=1, backward_depth=1)
    state = [blk._get_fsdp_state() for blk in b]
    assert state[0] is state[1] and state[2] is state[3] and state[1] is not state[2]
    assert state[0]._states_to_forward_prefetch == [state[2]]
    assert state[2]._states_to_forward_prefetch == [state[4]]
    assert state[4]._states_to_forward_prefetch == []
    assert state[4]._states_to_backward_prefetch == [state[2]]
    assert state[2]._states_to_backward_prefetch == [state[0]]


def test_one_block_per_unit_by_default(monkeypatch) -> None:
    model = _sharded_model(3, 1, monkeypatch)
    b = list(model.model.layers.children())
    assert len({id(blk._get_fsdp_state()) for blk in b}) == 3


def test_block_groups_grads_match(monkeypatch) -> None:
    """Throughput patch FG: 2 blocks per unit gives bitwise the gradients of 1 block per unit."""
    from torch.distributed.fsdp import fully_shard

    from cosmos_framework.model.generator.mot import parallelize_unified_mot as pum

    x = torch.randn(4, 2, generator=torch.Generator().manual_seed(1))
    grads = []
    for per_unit in (1, 2):
        torch.manual_seed(0)
        model = _sharded_model(4, per_unit, monkeypatch)
        blocks = list(model.model.layers.children())

        def forward(h: torch.Tensor, blocks=blocks) -> torch.Tensor:
            for block in blocks:
                h = torch.tanh(block(h))
            return h

        model.forward = forward
        fully_shard(model, mesh=pum.fsdp_mesh(None))  # the root unit, as parallelize_vfm_network wraps the network
        model(x).square().sum().backward()
        grads.append([p.grad.full_tensor() for p in model.parameters()])
    assert all(torch.equal(a, b) for a, b in zip(*grads, strict=True))
