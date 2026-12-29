# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""Throughput patch Y1: a decoder layer fed the und K/V from the cache returns the plain layer's gen stream and K/V.

CPU, two tiny MoT decoder layers, the packed attention replaced by a reference two-way attention (the GPU backends
do not run here). The cached layers must hand the gen stream the same bits, pass the und stream through, and give
an observe-only memory the same (gen K, gen V, und K, und V) the plain layers give it.
"""

import pytest
import torch
import torch.nn.functional as F

from cosmos_framework.data.generator.sequence_packing.runtime import (
    from_mode_splits,
    get_causal_seq,
    get_full_only_seq,
    get_gen_seq,
    get_und_seq,
)
from cosmos_framework.model.generator.mot.attention import build_packed_sequence
from cosmos_framework.model.generator.mot.und_kv_cache import UndKVCache
from cosmos_framework.model.generator.mot.unified_mot import LayerTypes, MoTDecoderLayer
from cosmos_framework.model.generator.reasoner.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig
from cosmos_framework.model.generator.utils.memory import MemoryValue

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

_HEADS, _KV_HEADS, _HEAD_DIM, _HIDDEN = 4, 2, 8, 32


class _Observe(MemoryValue):
    @property
    def observes_only(self) -> bool:
        return True


def _reference_two_way(q, k, v, mask, natten_metadata=None, memory_value=None, packed_key_states_normalized=None):
    """Causal und -> und per sample, full gen -> (und + gen) per sample; skips the causal pass on cached steps."""
    rep = _HEADS // _KV_HEADS
    sample_lens = mask.sample_lens
    und_q, und_off = get_causal_seq(q)
    und_k, _ = get_causal_seq(k)
    und_v, _ = get_causal_seq(v)
    gen_q, gen_off = get_full_only_seq(q)
    gen_k, _ = get_full_only_seq(k)
    und_kn = und_k if packed_key_states_normalized is None else get_causal_seq(packed_key_states_normalized)[0]
    gen_v, _ = get_full_only_seq(v)
    und_out, gen_out = [], []
    for i in range(len(sample_lens)):
        u0, u1 = int(und_off[i]), int(und_off[i + 1])
        g0, g1 = int(gen_off[i]), int(gen_off[i + 1])
        ku = und_k[u0:u1].repeat_interleave(rep, 1).transpose(0, 1)
        vu = und_v[u0:u1].repeat_interleave(rep, 1).transpose(0, 1)
        if "_und_kv_gather_idx" not in q:
            und_out.append(F.scaled_dot_product_attention(und_q[u0:u1].transpose(0, 1), ku, vu, is_causal=True))
        kn = und_kn[u0:u1].repeat_interleave(rep, 1).transpose(0, 1)
        kk = torch.cat([kn, gen_k[g0:g1].repeat_interleave(rep, 1).transpose(0, 1)], dim=1)
        vv = torch.cat([vu, gen_v[g0:g1].repeat_interleave(rep, 1).transpose(0, 1)], dim=1)
        gen_out.append(F.scaled_dot_product_attention(gen_q[g0:g1].transpose(0, 1), kk, vv))
    gen = torch.cat(gen_out, dim=1).transpose(0, 1).flatten(-2)
    und = und_q.flatten(-2) if not und_out else torch.cat(und_out, dim=1).transpose(0, 1).flatten(-2)
    return from_mode_splits(und, gen, q), None


def _layers() -> torch.nn.ModuleList:
    config = Qwen3VLTextConfig(
        hidden_size=_HIDDEN,
        intermediate_size=64,
        num_attention_heads=_HEADS,
        num_key_value_heads=_KV_HEADS,
        head_dim=_HEAD_DIM,
        num_hidden_layers=2,
    )
    torch.manual_seed(0)
    layers = torch.nn.ModuleList(
        MoTDecoderLayer(
            config,
            layer_idx=i,
            layer_types=LayerTypes("qwen3_vl_dense"),
            qk_norm_for_text=True,
            qk_norm_for_diffusion=True,
        )
        for i in range(2)
    )
    for p in layers.parameters():
        torch.nn.init.normal_(p, std=0.2)
    for layer in layers:
        layer.self_attn.dispatch_attention_fn = _reference_two_way
    return layers


def _pack():
    sample_lens, split_lens, modes = [9, 7], [4, 5, 3, 4], ["causal", "full", "causal", "full"]
    und = torch.tensor([0, 1, 2, 3, 9, 10, 11])
    gen = torch.tensor([4, 5, 6, 7, 8, 12, 13, 14, 15])
    x = torch.randn(16, _HIDDEN)
    pack, meta, _ = build_packed_sequence(
        "two_way",
        packed_sequence=x,
        attn_modes=modes,
        split_lens=split_lens,
        sample_lens=sample_lens,
        packed_und_token_indexes=und,
        packed_gen_token_indexes=gen,
        num_heads=_HEADS,
        head_dim=_HEAD_DIM,
        num_layers=2,
    )
    rope = torch.randn(16, _HEAD_DIM)
    pos = (from_mode_splits(rope[und], rope[gen], pack), from_mode_splits(rope[und] * 0.5, rope[gen] * 0.5, pack))
    return pack, meta, pos


def _run(layers, pack, meta, pos, cache: UndKVCache | None, memory: bool):
    """The layer loop of ``_impl_forward``: the cache's mode, gather index and per-layer capture or tables."""
    mode = cache.mode if cache is not None else None
    hidden = dict(pack)
    if mode == "cached":
        hidden["_und_kv_gather_idx"] = cache.gather_idx
    stored = []
    for i, layer in enumerate(layers):
        hidden, _, kv = layer(
            hidden,
            meta,
            pos,
            memory_value=_Observe() if memory else None,
            capture_und_kv=mode == "capture",
            cached_und_kv=cache.tables(i) if mode == "cached" else None,
        )
        if mode == "capture":
            cache.observe(i, *kv[-2:])
            kv = kv[:-2] if memory else None
        stored.append(kv)
    if cache is not None:
        cache.end_step()
    return hidden, stored


@pytest.mark.parametrize("memory", [False, True])
def test_cached_layers_match_the_plain_layers(memory: bool):
    layers = _layers()
    pack, meta, pos = _pack()
    keys = [(1, 2, 3, 4), (5, 6, 7)]
    cache = UndKVCache(2, row_bytes=2 * 2 * _KV_HEADS * _HEAD_DIM * 4, max_bytes=10**9, use_cache=True)
    with torch.no_grad():
        plain, plain_kv = _run(layers, pack, meta, pos, None, memory)
        assert cache.begin_step(keys, [4, 3], 7, torch.device("cpu")) == "capture"
        captured, captured_kv = _run(layers, pack, meta, pos, cache, memory)
        assert cache.begin_step(keys, [4, 3], 7, torch.device("cpu")) == "cached"
        cached, cached_kv = _run(layers, pack, meta, pos, cache, memory)
    assert cache.report()["mismatch_rows_k"] == 0
    for out in (captured, cached):
        assert torch.equal(get_gen_seq(out), get_gen_seq(plain))
    assert torch.equal(get_und_seq(captured), get_und_seq(plain))
    assert torch.equal(get_und_seq(cached), get_und_seq(pack))  # passed through unchanged
    for kvs in (captured_kv, cached_kv):
        for a, b in zip(kvs, plain_kv, strict=True):
            assert (a is None and b is None) or all(torch.equal(x, y) for x, y in zip(a, b, strict=True))


def test_cached_layers_with_the_trained_und_k_norm(monkeypatch):
    """Cosmos3-Edge (qk_norm_for_text=False, k_norm_und_for_gen): the cached step gives the plain step's gen stream and the
    same gradients, the norm's included."""
    real = MoTDecoderLayer.__init__
    monkeypatch.setattr(
        MoTDecoderLayer, "__init__", lambda self, *a, **k: real(self, *a, **{**k, "qk_norm_for_text": False, "use_und_k_norm_for_gen": True})
    )
    layers = _layers()
    assert all(layer.self_attn.k_norm_und_for_gen is not None for layer in layers)
    pack, meta, pos = _pack()
    keys = [(1, 2, 3, 4), (5, 6, 7)]
    cache = UndKVCache(2, row_bytes=2 * 2 * _KV_HEADS * _HEAD_DIM * 4, max_bytes=10**9, use_cache=True)
    names = [n for n, _ in layers.named_parameters() if "moe_gen" in n or "k_norm_und_for_gen" in n]

    def step(c):
        layers.zero_grad()
        out, _ = _run(layers, pack, meta, pos, c, False)
        get_gen_seq(out).square().sum().backward()
        grads = {n: p.grad for n, p in layers.named_parameters() if n in names}
        return get_gen_seq(out).detach().clone(), {n: g.clone() for n, g in grads.items() if g is not None}

    plain, g_plain = step(None)
    assert cache.begin_step(keys, [4, 3], 7, torch.device("cpu")) == "capture"
    step(cache)
    assert cache.begin_step(keys, [4, 3], 7, torch.device("cpu")) == "cached"
    cached, g_cached = step(cache)
    assert torch.equal(plain, cached)
    assert any("k_norm_und_for_gen" in n for n in g_plain) and g_plain.keys() == g_cached.keys()
    assert all(torch.equal(g_plain[n], g_cached[n]) for n in g_plain)
