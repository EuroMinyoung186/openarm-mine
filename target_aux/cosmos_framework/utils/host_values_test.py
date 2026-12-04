# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""Throughput patch G3b: host-side values for the training step, the same values as the device reads, without
the sync."""

from __future__ import annotations

import pytest
import torch

from cosmos_framework.utils import host_values

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@pytest.fixture(autouse=True)
def _clean():
    host_values.clear()
    yield
    host_values.clear()


def test_prefetch_reads_every_listed_tensor_once():
    sizes = torch.tensor([[320, 256, 300, 256], [256, 320, 256, 320]])
    dims = [torch.tensor(14), None, torch.tensor(7)]
    host_values.prefetch({"image_size": sizes, "raw_action_dim": dims}, ("image_size", "raw_action_dim", "missing"))
    assert host_values.lookup(sizes) == sizes.reshape(-1).double().tolist()
    assert host_values.lookup_all([dims[0], dims[2]]) == [[14.0], [7.0]]
    assert host_values.lookup(torch.tensor([1.0])) is None  # not prefetched: the caller reads it


def test_identity_not_equality_decides_a_hit():
    a = torch.tensor([1.0, 2.0])
    host_values.prefetch({"x": a}, ("x",))
    assert host_values.lookup(a.clone()) is None


def test_host_copy_returns_the_registered_values():
    t = torch.rand(4, 1) * 1000
    host_values.register(t, t.reshape(-1).tolist())
    out = host_values.host_copy(t)
    assert out.dtype == t.dtype and out.shape == t.shape and torch.equal(out, t)
    host_values.forget(t)
    assert host_values.lookup(t) is None
    assert torch.equal(host_values.host_copy(t), t)


def test_to_device_on_cpu_is_a_plain_cast():
    t = torch.tensor([0.25, 0.5], dtype=torch.float64)
    out = host_values.to_device(t, "cpu", torch.float32)
    assert out.dtype == torch.float32 and torch.equal(out, t.float())


def test_host_sampled_timesteps_match_the_device_formula():
    """The shift is applied on the host now; elementwise IEEE ops give the same values."""
    # The loss package first: importing rectified_flow on its own hits a circular import upstream.
    import cosmos_framework.model.generator.algorithm.loss  # noqa: F401
    from cosmos_framework.model.generator.diffusion.rectified_flow import TrainTimeSampler

    for dist in ("uniform", "logitnormal"):
        g = torch.Generator().manual_seed(0)
        shifts = torch.sqrt(torch.tensor([4096.0, 1024.0, 2304.0]) / 1024.0)
        t = TrainTimeSampler(dist)(3, device=torch.device("cpu"), generator=g, shifts=shifts)
        g = torch.Generator().manual_seed(0)
        raw = torch.rand((3,), generator=g) if dist == "uniform" else torch.sigmoid(torch.randn((3,), generator=g))
        assert torch.equal(t, shifts * raw / (1 + (shifts - 1) * raw))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_host_shift_matches_the_device_shift_bitwise():
    """What the change relies on: CPU and CUDA give the same float32 bits for the shift."""
    g = torch.Generator().manual_seed(1)
    raw = torch.rand((4096,), generator=g)
    shifts = torch.rand((4096,), generator=g) * 3 + 1
    host = shifts * raw / (1 + (shifts - 1) * raw)
    dev = (lambda s, r: s * r / (1 + (s - 1) * r))(shifts.cuda(), raw.cuda()).cpu()
    assert torch.equal(host, dev)


def test_mirror_registers_device_copies_and_prefetch_keeps_them():
    """Throughput patch HM: values come from the host batch; prefetch reads only what mirror could not register."""
    host = {
        "image_size": [torch.tensor([[256, 320, 256, 320]]), torch.tensor([[256, 320, 240, 320]])],
        "x": [torch.ones(2)],
    }
    device = {"image_size": [t.clone() for t in host["image_size"]], "x": [torch.full((2,), 3.0)]}  # stand-ins
    host_values.mirror(host, device, ("image_size",))
    assert host_values.lookup(device["image_size"][1]) == [256.0, 320.0, 240.0, 320.0]
    host_values.prefetch(device, ("image_size", "x"))
    assert host_values.lookup(device["image_size"][0]) == [256.0, 320.0, 256.0, 320.0]  # kept
    assert host_values.lookup(device["x"][0]) == [3.0, 3.0]  # read by prefetch
    host_values.prefetch(device, ("image_size",))  # a step without mirror starts from scratch
    assert host_values.lookup(device["x"][0]) is None


def test_pack_unpack_round_trip_keeps_values_dtypes_shapes_and_alignment():
    """Throughput patch HB: the shared buffer gives each tensor back bit for bit, at aligned offsets."""
    tensors = [
        torch.arange(7, dtype=torch.long),
        torch.tensor([True, False, True]),
        torch.randn(3, 5),
        torch.empty(0, 4, dtype=torch.long),
        torch.tensor(2.5, dtype=torch.float64),
        torch.randint(0, 255, (9,), dtype=torch.uint8),
        torch.randn(2, 3).to(torch.bfloat16),
    ]
    host, offsets = host_values._pack(tensors, pin=False)
    views = host_values._unpack(host.clone(), tensors, offsets)
    for t, v, start in zip(tensors, views, offsets):
        assert v.dtype == t.dtype and v.shape == t.shape and v.is_contiguous() and torch.equal(v, t)
        assert start % host_values._H2D_ALIGN == 0


def test_to_device_many_off_cuda_is_to_device():
    tensors = [torch.arange(3), None, torch.ones(2, 2)]
    out = host_values.to_device_many(tensors, "cpu")
    assert out[1] is None and all(torch.equal(a, b) for a, b in zip((out[0], out[2]), (tensors[0], tensors[2])))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_to_device_traces_under_torch_compile():
    # The policy server compiles the whole network (compiled_region="all"); pin_memory has no fake-tensor kernel, so a
    # traced call must take the plain copy, with the same values.
    def f(index: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        moved = host_values.to_device(index, x.device)
        a, b = host_values.to_device_many([index, index + 1], x.device)
        return x[moved] + x[a] + x[b]

    index = torch.tensor([0, 2, 1])
    x = torch.arange(4.0, device="cuda")
    assert torch.equal(torch.compile(f, fullgraph=True)(index, x), f(index, x))


def test_lookup_inside_a_compile_trace_misses_without_id_guards():
    # A registry hit would guard on the tensor's id and recompile per batch; under torch.compile lookup misses.
    x = torch.tensor([1.0, 2.0])
    host_values.register(x, [1.0, 2.0])

    def f(t: torch.Tensor) -> torch.Tensor:
        return t + (0.0 if host_values.lookup(t) is None else 100.0)

    compiled = torch.compile(f, backend="eager", fullgraph=True)
    assert torch.equal(compiled(x), x)
    assert torch.equal(compiled(torch.tensor([1.0, 2.0])), x)
    assert host_values.lookup(x) == [1.0, 2.0]
