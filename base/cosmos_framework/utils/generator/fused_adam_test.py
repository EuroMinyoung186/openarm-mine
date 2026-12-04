# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""Throughput patch D4: FusedAdam unwraps DTensors through ``_local_tensor``, bit-identical to ``to_local()``."""

import socket
import time

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Shard, distribute_tensor

from cosmos_framework.utils.misc import get_local_tensor_if_DTensor

pytestmark = [pytest.mark.gpus(1), pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")]

# Mixed ranks like the action-policy SFT's trainable set: 2-D weights, 1-D norms/biases.
_SHAPES = [(256, 128), (128,), (64, 32, 4), (1000, 3), (7,)] * 8


@pytest.fixture(scope="module")
def mesh():
    if not dist.is_initialized():
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{port}", rank=0, world_size=1)
    yield init_device_mesh("cuda", (1,), mesh_dim_names=("dp_shard",))
    dist.destroy_process_group()


def _params(mesh, seed: int) -> list[torch.nn.Parameter]:
    gen = torch.Generator(device="cuda").manual_seed(seed)
    return [
        torch.nn.Parameter(distribute_tensor(torch.randn(s, device="cuda", generator=gen), mesh, [Shard(0)]))
        for s in _SHAPES
    ]


def _run(mesh, monkeypatch, unwrap, steps: int = 4) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    from cosmos_framework.utils.generator import fused_adam

    monkeypatch.setattr(fused_adam, "_local_shard", unwrap)
    params = _params(mesh, seed=0)
    opt = fused_adam.FusedAdam(params, lr=1e-3, betas=(0.9, 0.99), weight_decay=0.05)
    gen = torch.Generator(device="cuda").manual_seed(1)
    for step in range(steps):
        for i, p in enumerate(params):
            # Leave one grad out on alternate steps: the loop must skip it identically.
            grad = torch.randn(p.shape, device="cuda", generator=gen)
            p.grad = None if (step % 2 and i == 3) else distribute_tensor(grad, mesh, [Shard(0)])
        opt.step()
    states = [opt.state[p][k].to_local().clone() for p in params for k in ("exp_avg", "exp_avg_sq")]
    return [p.to_local().clone() for p in params], states + [opt.param_groups[0]["step"].clone()]


def test_local_shard_aliases_to_local(mesh) -> None:
    from cosmos_framework.utils.generator.fused_adam import _local_shard

    plain = torch.randn(4, 3, device="cuda")
    assert _local_shard(plain) is plain
    for p in _params(mesh, seed=2):
        fast, ref = _local_shard(p), p.to_local()
        assert (fast.data_ptr(), fast.shape, fast.stride(), fast.dtype) == (
            ref.data_ptr(),
            ref.shape,
            ref.stride(),
            ref.dtype,
        )


def test_step_bit_identical_to_to_local_unwrap(mesh, monkeypatch) -> None:
    from cosmos_framework.utils.generator.fused_adam import _local_shard

    params_fast, state_fast = _run(mesh, monkeypatch, _local_shard)
    params_ref, state_ref = _run(mesh, monkeypatch, get_local_tensor_if_DTensor)
    for a, b in zip(params_fast + state_fast, params_ref + state_ref, strict=True):
        assert torch.equal(a, b)


def test_unwrap_host_time(mesh) -> None:
    """Not an assertion on speed: prints the per-call host time of both unwraps for the record."""
    from cosmos_framework.utils.generator.fused_adam import _local_shard

    params = _params(mesh, seed=3)
    for p in params:
        p.grad = distribute_tensor(torch.zeros(p.shape, device="cuda"), mesh, [Shard(0)])
    for name, fn in (("to_local", get_local_tensor_if_DTensor), ("_local_tensor", _local_shard)):
        t0 = time.perf_counter()
        for _ in range(50):
            for p in params:
                fn(p)
                fn(p.grad)
        us = (time.perf_counter() - t0) / (50 * 2 * len(params)) * 1e6
        print(f"[unwrap-host] {name} {us:.2f} us/call")
