# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""Throughput patch Y1: the und K/V cache's bookkeeping (modes, tables, gather index, comparison, cap) on CPU."""

import pytest
import torch

from cosmos_framework.model.generator.mot.und_kv_cache import UndKVCache

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

_LAYERS, _HEADS, _DIM = 2, 2, 4
_ROW_BYTES = 2 * _LAYERS * _HEADS * _DIM * 4  # float32 rows


def _kv(prompts: list[tuple[int, ...]], layer: int, n_pad: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """A frozen und tower's K/V for a step's und stream: a function of each prompt token and position alone."""
    rows = []
    for key in prompts:
        for pos, tok in enumerate(key):
            rows.append(torch.full((_HEADS, _DIM), float(tok * 100 + pos * 10 + layer)))
    rows += [torch.zeros(_HEADS, _DIM)] * n_pad
    k = torch.stack(rows)  # [N_und_pad,H,D]
    return k, -k


def _step(cache: UndKVCache, prompts: list[tuple[int, ...]], n_pad: int = 0, mismatch: bool = False) -> str | None:
    lens = [len(p) for p in prompts]
    mode = cache.begin_step(prompts, lens, sum(lens) + n_pad, torch.device("cpu"))
    if mode == "capture":
        for layer in range(_LAYERS):
            k, v = _kv(prompts, layer, n_pad)
            if mismatch:
                k = k + 1
            cache.observe(layer, k, v)
    elif mode == "cached":
        for layer in range(_LAYERS):
            k_tab, v_tab = cache.tables(layer)
            k, v = _kv(prompts, layer, n_pad)
            assert torch.equal(k_tab.index_select(0, cache.gather_idx), k)
            assert torch.equal(v_tab.index_select(0, cache.gather_idx), v)
    cache.end_step()
    return mode


def test_capture_then_cached_reproduces_the_rows():
    cache = UndKVCache(_LAYERS, row_bytes=_ROW_BYTES, max_bytes=10**9, use_cache=True)
    a, b, c = (1, 2, 3), (4, 5), (6,)
    assert _step(cache, [a, b]) == "capture"
    assert _step(cache, [b, a, a]) == "cached"  # every prompt seen: rows gathered from the tables
    assert _step(cache, [a, c], n_pad=2) == "capture"  # a new prompt; the seen one is compared
    assert _step(cache, [c, b, a], n_pad=3) == "cached"  # pad rows point at the zero row
    report = cache.report()
    assert report["prompts"] == 3 and report["steps_cached"] == 2 and report["steps_capture"] == 2
    assert report["compared_samples"] == 1 and report["mismatch_rows_k"] == 0 and report["mismatch_pad_rows_k"] == 0


def test_probe_mode_never_serves_from_the_tables():
    cache = UndKVCache(_LAYERS, row_bytes=_ROW_BYTES, max_bytes=10**9, use_cache=False)
    assert _step(cache, [(1, 2)]) == "capture"
    assert _step(cache, [(1, 2)]) == "capture"


def test_a_mismatch_raises_at_the_report():
    cache = UndKVCache(_LAYERS, row_bytes=_ROW_BYTES, max_bytes=10**9, use_cache=True)
    _step(cache, [(1, 2)])
    _step(cache, [(1, 2), (3,)], mismatch=True)  # the seen prompt's rows now differ
    with pytest.raises(RuntimeError, match="differed between batches"):
        cache.report()


def test_a_full_table_leaves_the_step_on_the_plain_forward():
    # Room for the zero row and 3 real rows.
    cache = UndKVCache(_LAYERS, row_bytes=_ROW_BYTES, max_bytes=4 * _ROW_BYTES, use_cache=True)
    assert _step(cache, [(1, 2, 3)]) == "capture"
    assert _step(cache, [(4, 5)]) is None  # cannot be stored, nothing else new: plain und forward
    assert _step(cache, [(1, 2, 3)]) == "cached"
    assert cache.report()["prompts_not_stored"] == 1
