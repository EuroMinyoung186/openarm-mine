# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""``ActionExpertConfig.visible_video_latents``: the capture compaction on synthetic K/V, CPU only.

The backbone and the varlen attention need GPU kernels (and the network module triton), so this checks the
part that decides what the action queries can read: which gen tokens survive, the recomputed offsets, the
untouched text stream, and that training and serving build their capture through the same helper.
"""

import ast
from pathlib import Path

import pytest
import torch

from cosmos_framework.data.generator.sequence_packing.runtime import init_sequence_pack
from cosmos_framework.data.generator.sequence_packing.types import ModalityData, PackedSequence
from cosmos_framework.model.generator.action_expert.config import make_action_expert_config
from cosmos_framework.model.generator.action_expert.kv_capture import KVCaptureMemoryState, hidden_video_latent_index
from cosmos_framework.model.generator.action_expert.packing import strip_action_tokens

TEXT = [5, 9]  # per-sample text (causal) lengths
T, H, W = 4, 8, 10  # 4 latents x 80 tokens
VIS, ACT = T * H * W, 33


def packed() -> PackedSequence:
    """Per sample: [text | vision 320, action 33, end-of-generation 1] (the action-expert pack layout)."""
    vis, act, text, split_lens, sample_lens, pos = [], [], [], [], [], 0
    for n_text in TEXT:
        text += range(pos, pos + n_text)
        vis += range(pos + n_text, pos + n_text + VIS)
        act += range(pos + n_text + VIS, pos + n_text + VIS + ACT)
        split_lens += [n_text, VIS + ACT + 1]
        sample_lens.append(n_text + VIS + ACT + 1)
        pos += sample_lens[-1]
    return PackedSequence(
        sample_lens=sample_lens,
        split_lens=split_lens,
        attn_modes=["causal", "full"] * len(TEXT),
        sequence_length=pos,
        text_indexes=torch.tensor(text),
        position_ids=torch.zeros(3, pos, dtype=torch.long),
        vision=ModalityData(sequence_indexes=torch.tensor(vis), token_shapes=[(T, H, W)] * len(TEXT)),
        action=ModalityData(sequence_indexes=torch.tensor(act), token_shapes=[(ACT,)] * len(TEXT)),
    )


def capture(n: int | None, **kwargs):
    seq = strip_action_tokens(packed())
    pack = init_sequence_pack(seq.sample_lens, seq.split_lens, seq.attn_modes, torch.device("cpu"))
    cap = KVCaptureMemoryState(None if n is None else hidden_video_latent_index(seq, n), **kwargs)
    cap.init(pack, torch.device("cpu"))
    n_gen, n_und = pack["_num_full_tokens"], pack["_num_causal_tokens"]
    gen = torch.arange(n_gen, dtype=torch.float32).view(1, n_gen, 1, 1).expand(1, n_gen, 2, 4)  # value = gen position
    und = torch.arange(n_und * 8, dtype=torch.float32).view(1, n_und, 2, 4)
    for layer in range(2):
        cap.write_for_layer(layer, (gen, gen + 0.5, und, und))
    return cap, gen, und


def test_window_keeps_text_and_the_first_latents():
    cap, gen, und = capture(3)
    seg = VIS + 1  # per-sample gen segment after stripping: 320 vision + end-of-generation
    keep = [*range(0, 240), VIS, *range(seg, seg + 240), seg + VIS]  # latents 0..2 + the eog token, per sample
    assert cap.cu_seqlens_gen.tolist() == [0, 241, 482] and cap.cu_seqlens_gen.dtype == torch.int32
    assert cap.max_seqlen_gen == 241
    assert cap.cu_seqlens_und.tolist() == [0, *torch.tensor(TEXT).cumsum(0).tolist()]  # text untouched
    for layer in range(2):
        gen_k, gen_v, und_k, und_v = cap.captured[layer]
        assert gen_k.shape == (1, 482, 2, 4) and gen_k[0, :, 0, 0].tolist() == keep
        assert torch.equal(gen_v, gen_k + 0.5) and und_k is und and und_v is und
    cap.detach_()
    assert cap.captured[0][0].shape == (1, 482, 2, 4)


def test_interleaved_consumer_reads_what_the_capture_stores():
    """Throughput patch AE2's ``on_layer`` gets each layer's K/V after the window and the layer filter, as the plain
    capture stores them, with the same offsets."""
    plain, _, _ = capture(3)
    seen = {}
    cap, _, _ = capture(3, layers=[1], on_layer=lambda layer, kv: seen.__setitem__(layer, kv))
    assert list(seen) == [1] and not cap.captured
    assert all(torch.equal(a, b) for a, b in zip(seen[1], plain.captured[1]))
    assert (cap.cu_seqlens_gen.tolist(), cap.max_seqlen_gen) == (plain.cu_seqlens_gen.tolist(), plain.max_seqlen_gen)


def test_none_is_identity_and_a_wide_window_drops_nothing():
    cap, gen, und = capture(None)
    assert cap.captured[0][0] is gen and cap.cu_seqlens_gen.tolist() == [0, VIS + 1, 2 * (VIS + 1)]
    assert cap.max_seqlen_gen == VIS + 1
    for n in (T, T + 1):
        wide, gen, _ = capture(n)
        assert torch.equal(wide.captured[0][0], gen) and wide.cu_seqlens_gen.tolist() == cap.cu_seqlens_gen.tolist()


def test_config_validation():
    assert make_action_expert_config(visible_video_latents=3).visible_video_latents == 3
    assert make_action_expert_config().visible_video_latents is None
    for bad in (0, -1, True, 2.0):
        with pytest.raises(AssertionError, match="visible_video_latents must be an int"):
            make_action_expert_config(visible_video_latents=bad)
    for coupling, extra in (("joint", {}), ("dit4dit", {"init": "scratch"})):
        with pytest.raises(AssertionError, match="restricts the one_way K/V capture"):
            make_action_expert_config(visible_video_latents=3, coupling=coupling, **extra)


def test_training_and_serving_share_the_capture_helper():
    """network.py imports the backbone (triton), so read it: every one_way capture goes through _new_capture."""
    tree = ast.parse(Path(__file__).with_name("network.py").read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ActionExpertVFMNetwork")
    methods = {f.name: f for f in cls.body if isinstance(f, ast.FunctionDef)}

    def calls(fn):
        return {
            (c.func.attr if isinstance(c.func, ast.Attribute) else getattr(c.func, "id", None))
            for c in ast.walk(fn)
            if isinstance(c, ast.Call)
        }

    # training + serving joint sampler (plain and interleaved, throughput patch AE2); --action-prefill-steps
    for name in ("forward", "_forward_interleaved", "prefill_backbone_kv"):
        assert "_new_capture" in calls(methods[name]) and "KVCaptureMemoryState" not in calls(methods[name]), name
    assert "KVCaptureMemoryState" in calls(methods["_new_capture"])
