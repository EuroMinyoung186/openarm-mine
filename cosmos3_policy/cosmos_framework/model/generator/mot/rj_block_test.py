"""CPU: which tokens each row reads, taken from the real packer + add_block_indexes (rj 12-28). RJ_MASK_OUT=<npz> saves the maps."""
import os

import numpy as np
import torch

from cosmos_framework.data.generator.sequence_packing import SequencePlan, pack_input_sequence
from cosmos_framework.model.generator.mot.attention import build_packed_sequence
from cosmos_framework.model.generator.mot.rj_block import add_block_indexes, blocked_action_rows, vision_rows
from cosmos_framework.model.generator.utils.data_and_condition import GenerationDataClean

T, H, W, A = 3, 6, 8, 33  # latent frames, patches of 256x192, state token + 32 actions
SP = {"eos_token_id": 11, "start_of_generation": 20, "end_of_generation": 21, "bos_token_id": 1}


def packed(n_items: int, texts=(9, 14)):
    n = len(texts)
    gen = GenerationDataClean(
        batch_size=n, is_image_batch=False, num_vision_items_per_sample=[n_items] * n,
        x0_tokens_vision=[torch.randn(1, 48, T, H, W) for _ in range(n * n_items)],
        x0_tokens_action=[torch.randn(A, 64) for _ in range(n)],
    )
    plans = [
        SequencePlan(has_text=True, has_vision=True, condition_frame_indexes_vision=[0], share_vision_temporal_positions=n_items > 1,
                     generate_all_vision_items=n_items > 1, has_action=True, condition_frame_indexes_action=[0], action_start_frame_offset=0)
        for _ in range(n)
    ]
    return pack_input_sequence(plans, [list(range(100, 100 + t)) for t in texts], gen, torch.full((n,), 0.5), SP, latent_patch_size=1)


def reads(mode: str):
    """bool [rows, columns] over all packed tokens, plus a name per token and the sample ids."""
    p = packed(1 if mode == "rgbonly" else 2)
    total = sum(p.sample_lens)
    sid = torch.repeat_interleave(torch.arange(len(p.sample_lens)), torch.tensor(p.sample_lens))
    names = np.array(["text"] * total, dtype=object)
    vis, off = p.vision, 0
    host = vis.sequence_indexes.cpu()
    for s in vis.spans:
        item = "rgb" if mode == "rgbonly" or s.payload_index % 2 == 0 else "render"
        names[host[off : off + s.sequence_len].numpy()] = f"{item}_{'now' if s.payload_start == 0 else 'future'}"
        off += s.sequence_len
    act = p.action.sequence_indexes.cpu().long()
    names[act.numpy()] = "action"
    names[act.reshape(len(p.sample_lens), A)[:, 0].numpy()] = "state"
    pack, _, _ = build_packed_sequence(
        "two_way", packed_sequence=torch.zeros(total, 8), attn_modes=p.attn_modes, split_lens=p.split_lens, sample_lens=p.sample_lens,
        packed_und_token_indexes=p.text_indexes, packed_gen_token_indexes=torch.arange(total), num_heads=2, head_dim=4, num_layers=1)
    full = torch.cat([torch.full((n,), m != "causal") for n, m in zip(p.split_lens, p.attn_modes)])
    m = sid[:, None] == sid[None]
    causal = torch.tril(torch.ones(total, total, dtype=torch.bool)) & ~full[None]
    m = m & torch.where(full[:, None], torch.ones_like(m), causal)
    if mode in ("renderonly", "renderrgbcur"):
        add_block_indexes(p, pack, total, rgb_current=mode == "renderrgbcur")
        gen = full.nonzero().flatten()
        kv = torch.zeros(total, dtype=torch.bool)
        kv[pack["rj_blk_kv"]] = True
        q = gen[pack["rj_blk_q"]]
        m[q] = (sid[q][:, None] == sid[None]) & kv[None]
    return m.numpy(), names, sid.numpy(), pack


def test_who_reads_what():
    want = {
        "rgbonly": {"text", "rgb_now", "rgb_future", "state", "action"},
        "rgbrender": {"text", "rgb_now", "rgb_future", "render_now", "render_future", "state", "action"},
        "renderonly": {"text", "render_now", "render_future", "state", "action"},
        "renderrgbcur": {"text", "rgb_now", "render_now", "render_future", "state", "action"},
    }
    out = {}
    for mode, seen in want.items():
        m, names, sid, _ = reads(mode)
        for r in np.flatnonzero(names == "action"):
            got = set(names[m[r]])
            assert got == seen, (mode, got)
            assert (sid[m[r]] == sid[r]).all()
            for s in seen:  # every token of the group, not a part of it
                assert m[r][(names == s) & (sid == sid[r])].all(), (mode, s)
        now = names == "rgb_now"
        assert now.sum() == 2 * H * W
        if mode == "renderrgbcur":  # the current rgb rows must not carry the future on
            assert not m[now][:, names == "rgb_future"].any()
        assert m[names == "render_future"][:, sid == 0].any() or mode == "rgbonly"
        out[mode + "_mask"], out[mode + "_names"], out[mode + "_sid"] = m, names.astype(str), sid
    if os.environ.get("RJ_MASK_OUT"):
        np.savez(os.environ["RJ_MASK_OUT"], **out)


def _plain_attention(q, k, v, cumulative_seqlen_Q, cumulative_seqlen_KV, max_seqlen_Q, max_seqlen_KV):
    """The varlen attention written out per sample (the real backends need a GPU)."""
    out, cq, ck = [], cumulative_seqlen_Q.tolist(), cumulative_seqlen_KV.tolist()
    for a, b, c, d in zip(cq[:-1], cq[1:], ck[:-1], ck[1:]):
        assert b - a <= max_seqlen_Q and d - c <= max_seqlen_KV
        x = torch.nn.functional.scaled_dot_product_attention(*(t.transpose(1, 2) for t in (q[:, a:b], k[:, c:d], v[:, c:d])))
        out.append(x.transpose(1, 2))
    return torch.cat(out, 1)


def test_future_rgb_values_do_not_reach_the_recomputed_rows(monkeypatch):
    monkeypatch.setattr("cosmos_framework.model.generator.mot.rj_block.attention", _plain_attention)
    m, names, sid, pack = reads("renderrgbcur")
    total, g = len(names), torch.Generator().manual_seed(0)
    n_full = pack["full_only_seq"].shape[0]
    q, k, v = (torch.randn(n, 2, 8, generator=g) for n in (n_full, total, total))
    base = torch.zeros(n_full, 16)
    a = blocked_action_rows(base, q, k, v, pack)
    v2, k2 = v.clone(), k.clone()
    f = torch.from_numpy(names == "rgb_future")
    v2[f] += 5.0
    k2[f] += 5.0
    assert torch.equal(a, blocked_action_rows(base, q, k2, v2, pack))
    c = torch.from_numpy(names == "rgb_now")
    v3 = v.clone()
    v3[c] += 5.0
    assert not torch.equal(a, blocked_action_rows(base, q, k, v3, pack))
