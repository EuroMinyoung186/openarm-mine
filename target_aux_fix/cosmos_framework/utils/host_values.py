# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""Host copies of small per-sample batch tensors, read once before the step queues GPU work.

Throughput patch G3b (UPSTREAM.md). ``misc.to`` moves the whole batch to the GPU, so the per-sample metadata the
training step reads on the host (``image_size``, ``conditioning_fps``, ``raw_action_dim``) is a device tensor. Every
read of it is a stream sync, and a sync after the VAE encode is queued waits for the encode -- the CPU then packs the
batch while the GPU sits idle. ``prefetch`` reads all of them with one sync at the start of the step; ``lookup``
returns the values a later reader would have read, or ``None`` for a tensor that was not prefetched (the caller then
reads it itself, as before).

Entries hold a reference to their tensor, so an ``id`` cannot be reused while it is registered.
``prefetch`` replaces the previous step's entries.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping

import torch

_ENTRIES: dict[int, tuple[torch.Tensor, list[float]]] = {}
# Set by ``mirror`` for the step whose batch it registered; the step's ``prefetch`` then keeps those entries.
_MIRRORED = [False]


def _tensors(value) -> list[torch.Tensor]:
    """The tensors in ``value``: a tensor, or a list of tensors and/or lists of tensors (e.g. per-sample captions)."""
    if isinstance(value, torch.Tensor):
        return [value]
    if isinstance(value, (list, tuple)):
        return [t for v in value for t in _tensors(v)]
    return []


def mirror(host_batch: Mapping, device_batch: Mapping, keys: Iterable[str]) -> None:
    """Register the device tensors under ``keys`` with the values of the host tensors they were copied from.

    ``device_batch`` is ``misc.to(host_batch, "cuda")``: the same structure, each CPU tensor replaced by its device
    copy. Reading the host side needs no device sync, so the step's ``prefetch`` (which keeps these entries) finds
    them and does not wait for the GPU to finish the previous step's work (throughput patch HM, UPSTREAM.md). Entries
    whose structure or shapes do not line up are skipped; ``prefetch`` reads those as before.
    """
    _ENTRIES.clear()
    for key in keys:
        host, device = _tensors(host_batch.get(key)), _tensors(device_batch.get(key))
        if len(host) != len(device):
            continue
        for h, d in zip(host, device, strict=True):
            if h.device.type == "cpu" and h.shape == d.shape and not h.is_complex() and h.numel() > 0:
                _ENTRIES[id(d)] = (d, h.detach().reshape(-1).to(torch.float64).tolist())
    _MIRRORED[0] = True


def prefetch(data_batch: Mapping, keys: Iterable[str]) -> None:
    """Read the tensors under ``keys`` (a tensor, or a possibly nested list of tensors, each) with one device sync.

    Tensors ``mirror`` registered for this step are not read again; with all of them registered there is no sync."""
    if not _MIRRORED[0]:
        _ENTRIES.clear()
    _MIRRORED[0] = False
    tensors = [t for key in keys for t in _tensors(data_batch.get(key))]
    tensors = [t for t in tensors if not t.is_complex() and t.numel() > 0 and lookup(t) is None]
    if not tensors:
        return
    # One read per device (one sync for the CUDA tensors, none for host ones): torch.cat needs one device.
    by_device: dict[torch.device, list[torch.Tensor]] = {}
    for t in tensors:
        by_device.setdefault(t.device, []).append(t)
    for group in by_device.values():
        flat = torch.cat([t.detach().reshape(-1).to(torch.float64) for t in group]).tolist()
        start = 0
        for t in group:
            n = t.numel()
            _ENTRIES[id(t)] = (t, flat[start : start + n])
            start += n


# Entries are a cache: a reader that misses reads the device itself. Paths that never call ``prefetch`` (serving
# loops pack and register every request) would otherwise keep every registered tensor alive.
_MAX_ENTRIES = 1 << 14


def register(tensor: torch.Tensor, values: list[float]) -> None:
    """Record the host values of a tensor derived on the device from prefetched ones."""
    if len(_ENTRIES) >= _MAX_ENTRIES:
        _ENTRIES.clear()
    _ENTRIES[id(tensor)] = (tensor, list(values))


def lookup(tensor) -> list[float] | None:
    """Flat host values of ``tensor`` as float64, or ``None`` when it was not prefetched.

    Always ``None`` inside a torch.compile trace: the registry is keyed by object identity, so Dynamo would guard on
    each tensor's id and recompile for every new batch (the policy server compiles the whole network). Callers then
    take their device path, as without the prefetch.
    """
    if torch.compiler.is_compiling():
        return None
    entry = _ENTRIES.get(id(tensor))
    return entry[1] if entry is not None and entry[0] is tensor else None


def lookup_all(values) -> list[list[float]] | None:
    """``lookup`` for a tensor (one flat list) or a list of tensors (one flat list each); ``None`` if any is missing."""
    items = [values] if isinstance(values, torch.Tensor) else list(values)
    out = [lookup(v) if isinstance(v, torch.Tensor) else None for v in items]
    return None if any(o is None for o in out) else out


def forget(tensor) -> None:
    """Drop ``tensor``'s entry, e.g. after it was overwritten in place on the device."""
    if lookup(tensor) is not None:
        del _ENTRIES[id(tensor)]


def host_copy(tensor: torch.Tensor) -> torch.Tensor:
    """``tensor.cpu()``, from the registered values when there are some (no sync)."""
    pre = lookup(tensor)
    if pre is None:
        return tensor.cpu()
    return torch.tensor(pre, dtype=tensor.dtype).reshape(tensor.shape)


def to_device(t: torch.Tensor, device, dtype=None) -> torch.Tensor:
    """``t.to(device=device, dtype=dtype)`` for a host tensor, without waiting for queued kernels.

    A copy from pageable memory to CUDA waits for every kernel already queued on the stream; cast on
    the host and copied from pinned memory with ``non_blocking`` it is only enqueued (the caching host
    allocator keeps the buffer alive until the copy completes). Same values either way. Inside a torch.compile
    trace (the policy server compiles the whole network) the plain copy: Dynamo cannot trace ``pin_memory``.
    """
    dtype = t.dtype if dtype is None else dtype
    if t.device.type == "cpu" and torch.device(device).type == "cuda" and not torch.compiler.is_compiling():
        return t.to(dtype=dtype).pin_memory().to(device=device, non_blocking=True)
    return t.to(device=device, dtype=dtype)


_H2D_ALIGN = 64  # bytes: each tensor's offset in the shared buffer (vectorized loads and Inductor want >= 16)


def to_device_many(tensors: list[torch.Tensor | None], device) -> list[torch.Tensor | None]:
    """``[to_device(t, device) for t in tensors]`` (``None`` stays ``None``), the host tensors in one pinned copy.

    Throughput patch HB (UPSTREAM.md): ``to_cuda`` of a packed sequence moved ~140 small host tensors one by one, each
    a pinned staging buffer, a copy and an event. Contiguous host tensors here are laid out in one byte buffer (each at
    a 64-byte aligned offset), pinned and copied once; each result is a view of its own bytes in the device buffer,
    with the source's shape, dtype and (contiguous) strides. Same values. Other tensors (on the device already, not
    contiguous, requiring grad) take ``to_device``. ``COSMOS_BATCHED_H2D=0`` copies one by one, as does a call inside a
    torch.compile trace (no pinned staging there).
    """
    if (
        torch.device(device).type != "cuda"
        or os.environ.get("COSMOS_BATCHED_H2D", "1") == "0"
        or torch.compiler.is_compiling()
    ):
        return [t if t is None else to_device(t, device) for t in tensors]
    out: list[torch.Tensor | None] = list(tensors)
    staged = [i for i, t in enumerate(tensors) if _stageable(t)]
    batched = set(staged) if len(staged) >= 2 else set()
    for i, t in enumerate(tensors):
        if t is not None and i not in batched:
            out[i] = to_device(t, device)
    if batched:
        host, offsets = _pack([tensors[i] for i in staged], pin=True)
        views = _unpack(host.to(device=device, non_blocking=True), [tensors[i] for i in staged], offsets)
        for i, v in zip(staged, views):
            out[i] = v
    return out


def _stageable(t: torch.Tensor | None) -> bool:
    return t is not None and t.device.type == "cpu" and t.is_contiguous() and not t.requires_grad and not t.is_complex()


def _pack(tensors: list[torch.Tensor], pin: bool) -> tuple[torch.Tensor, list[int]]:
    """The tensors' bytes in one uint8 buffer, each at a ``_H2D_ALIGN``-aligned offset; the buffer and the offsets."""
    offsets, size = [], 0
    for t in tensors:
        offsets.append(size)
        size += -(-t.numel() * t.element_size() // _H2D_ALIGN) * _H2D_ALIGN
    host = torch.empty(size, dtype=torch.uint8, pin_memory=pin)
    for t, start in zip(tensors, offsets):
        if t.numel():
            host[start : start + t.numel() * t.element_size()].view(t.dtype).copy_(t.reshape(-1))
    return host, offsets


def _unpack(buffer: torch.Tensor, tensors: list[torch.Tensor], offsets: list[int]) -> list[torch.Tensor]:
    """Views of ``buffer`` (a copy of ``_pack``'s) with each tensor's dtype and shape."""
    return [
        buffer[start : start + t.numel() * t.element_size()].view(t.dtype).view(t.shape)
        for t, start in zip(tensors, offsets)
    ]


def clear() -> None:
    _ENTRIES.clear()
    _MIRRORED[0] = False
