# rj18 12-19 (user: "2번" = LoRA that adapts the rgb to the real scene without touching the render path).
# With the preset rj_gen_attn_dit_rgb (or RJ_LORA_TOKENS=rgb) the gen-tower q/k/v/o LoRA delta is applied on the rgb
# item's tokens only; render tokens, action tokens and padding run the frozen sim weights. The preset name lives in
# config.yaml, so inference (openloop, policy server) turns the mask on by itself.
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from cosmos_framework.utils import log

STATE = {"rgb_only": os.environ.get("RJ_LORA_TOKENS", "") == "rgb", "logged": 0}


def gen_proj(mod: nn.Module, x: torch.Tensor, pack) -> torch.Tensor:
    """mod(x) for a gen-tower projection; with the pack's rgb mask, the LoRA delta only on the rgb rows."""
    m = pack.get("rj_lora_mask") if isinstance(pack, dict) else None
    if m is None or not hasattr(mod, "lora_A"):
        return mod(x)
    return F.linear(x, mod.weight, mod.bias) + mod._lora_scale * mod.lora_B(mod.lora_A(x)) * m


def gen_token_mask(packed_seq, input_pack: dict, n_total: int, cp_world_size: int) -> torch.Tensor:
    """[N_gen_padded, 1]: 1 on the gen rows of vision item 0 (rgb), in get_gen_seq order (full splits, then padding).
    12-20 fix: the rgb rows come from the vision spans of THIS pack (even payloads = rgb of each [rgb, render] pair,
    as in ActionExpertNetwork._rj_gen_exclude) -- the packer-time indexes are stale after strip_action_tokens."""
    assert cp_world_size == 1 and not input_pack.get("is_sharded", False), "rgb-only LoRA: no context parallel"
    full = input_pack["full_only_seq"]
    vis = packed_seq.vision
    m = torch.zeros(n_total, 1, dtype=full.dtype)
    n_rgb = 0
    if vis is not None:
        n_samples, n_items = len(packed_seq.sample_lens), len(vis.tokens)
        assert n_items == 2 * n_samples, f"rgb-only LoRA expects [rgb, render] per sample: {n_items} items / {n_samples}"
        host = getattr(vis, "host_sequence_indexes", None)
        host = host if host is not None else vis.sequence_indexes.cpu()
        parts, off = [], 0
        for span in vis.spans:
            if span.payload_index % 2 == 0:
                parts.append(host[off : off + span.sequence_len])
            off += span.sequence_len
        assert off == host.numel(), (off, host.numel())
        if parts:
            idx = torch.cat(parts).to(torch.long)
            assert int(idx.max()) < n_total, (int(idx.max()), n_total)
            m[idx] = 1
            n_rgb = int(idx.numel())
    g = m.to(full.device, non_blocking=True).index_select(0, input_pack["_full_indices"].long())
    if g.shape[0] < full.shape[0]:
        g = torch.cat([g, g.new_zeros(full.shape[0] - g.shape[0], 1)])
    if STATE["logged"] < 3:
        STATE["logged"] += 1
        log.info(f"[rj-lora-rgb] seq {n_total} gen rows {full.shape[0]} rgb rows {n_rgb} "
                 f"vision rows {0 if vis is None else int(vis.sequence_indexes.numel())} mask sum {float(g.sum()):.0f}")
    return g
