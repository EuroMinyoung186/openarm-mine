# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""Tests for the external action expert (option B).

CPU: config validator/preset invariants, adaLN-Zero init guarantees, capture
shim install guard.  GPU (``gpus(1)``): promotion of the milestone-1 spike
(capture bit-identity, LSE merge vs concat) plus ActionDiT forward behavior —
adaLN-Zero identity at init (output independent of the captured K/V), the
additive path actually reading the cache, and ``cross_kv_source='gen_only'``
ignoring und K/V.
"""

import pytest
import torch

from cosmos_framework.data.generator.sequence_packing.types import ModalityData, PackedSequence
from cosmos_framework.model.attention import attention
from cosmos_framework.model.generator.action_expert import (
    ActionDiT,
    KVCaptureMemoryState,
    install_capture_shim,
)
from cosmos_framework.model.generator.action_expert.attention import action_joint_attention
from cosmos_framework.model.generator.action_expert.config import make_action_expert_config
from cosmos_framework.model.generator.action_expert.interp_init import init_action_dit_from_gen_tower
from cosmos_framework.model.generator.action_expert.packing import (
    build_action_expert_batch,
    strip_action_tokens,
)
from cosmos_framework.model.generator.mot.attention import build_packed_sequence
from cosmos_framework.model.generator.mot.unified_mot import Qwen3VLTextModel
from cosmos_framework.model.generator.reasoner.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig

NUM_Q_HEADS = 8
NUM_KV_HEADS = 2
HEAD_DIM = 64
BACKBONE_HIDDEN = NUM_Q_HEADS * HEAD_DIM
BACKBONE_LAYERS = 2
SAMPLE_LENS = [24, 16]  # per-sample backbone tokens; first half und (causal), rest gen (full)
UND_LENS = [s // 2 for s in SAMPLE_LENS]
GEN_LENS = [s - u for s, u in zip(SAMPLE_LENS, UND_LENS)]
ACT_LENS = [8, 4]
ACTION_DIM = 16
NUM_DOMAINS = 4
DTYPE = torch.bfloat16


def tiny_backbone_config() -> Qwen3VLTextConfig:
    return Qwen3VLTextConfig(
        hidden_size=BACKBONE_HIDDEN,
        num_attention_heads=NUM_Q_HEADS,
        num_key_value_heads=NUM_KV_HEADS,
        head_dim=HEAD_DIM,
        num_hidden_layers=BACKBONE_LAYERS,
        intermediate_size=4 * BACKBONE_HIDDEN,
        vocab_size=128,
        attention_bias=False,
        rope_scaling={"rope_type": "default", "mrope_section": [16, 8, 8], "mrope_interleaved": True},
    )


def tiny_expert_config(**overrides):
    defaults = dict(
        hidden_size=128,
        num_layers=BACKBONE_LAYERS,
        intermediate_size=256,
        num_attention_heads=NUM_Q_HEADS,
        num_key_value_heads=NUM_KV_HEADS,
        head_dim=HEAD_DIM,
        action_dim=ACTION_DIM,
        num_embodiment_domains=NUM_DOMAINS,
    )
    defaults.update(overrides)
    return make_action_expert_config(**defaults)


def make_backbone(device: torch.device | None = None) -> Qwen3VLTextModel:
    torch.manual_seed(0)
    model = Qwen3VLTextModel(
        tiny_backbone_config(),
        qk_norm_for_text=True,
        qk_norm_for_diffusion=True,
        use_und_k_norm_for_gen=False,
    )
    if device is not None:
        model = model.to(device=device, dtype=DTYPE).eval()
        # .to(dtype=...) casts the rope inv_freq buffer too; the rotary module
        # requires fp32 (matches how the real model loader keeps it).
        model.rotary_emb.float()
    return model


def make_expert(device: torch.device, **overrides) -> ActionDiT:
    torch.manual_seed(1)
    expert = ActionDiT(tiny_expert_config(**overrides), tiny_backbone_config())
    expert = expert.to(device=device, dtype=DTYPE).eval()
    expert.rotary_emb.float()
    return expert


def make_pack(device: torch.device):
    torch.manual_seed(42)
    split_lens, attn_modes = [], []
    und_idx, gen_idx, token_shapes = [], [], []
    pos = 0
    for slen, und_len in zip(SAMPLE_LENS, UND_LENS):
        gen_len = slen - und_len
        split_lens.extend([und_len, gen_len])
        attn_modes.extend(["causal", "full"])
        und_idx.extend(range(pos, pos + und_len))
        gen_idx.extend(range(pos + und_len, pos + slen))
        token_shapes.append((1, gen_len))
        pos += slen

    n_total = sum(SAMPLE_LENS)
    hidden = torch.randn(n_total, BACKBONE_HIDDEN, device=device, dtype=DTYPE)
    pack, split_info, natten_list = build_packed_sequence(
        "two_way",
        packed_sequence=hidden,
        attn_modes=attn_modes,
        split_lens=split_lens,
        sample_lens=SAMPLE_LENS,
        packed_und_token_indexes=torch.tensor(und_idx, dtype=torch.long, device=device),
        packed_gen_token_indexes=torch.tensor(gen_idx, dtype=torch.long, device=device),
        num_heads=NUM_Q_HEADS,
        head_dim=HEAD_DIM,
        num_layers=BACKBONE_LAYERS,
        token_shapes=token_shapes,
    )
    position_ids = torch.arange(n_total, device=device).unsqueeze(0).expand(3, -1).contiguous()
    return pack, split_info, natten_list, position_ids


def run_backbone(model, device, memory=None):
    pack, split_info, natten_list, position_ids = make_pack(device)
    with torch.no_grad():
        out_pack, _ = model(
            pack,
            attention_mask=split_info,
            position_ids=position_ids,
            natten_metadata_list=natten_list,
            memory=memory,
        )
    return out_pack


def captured_state(device: torch.device) -> KVCaptureMemoryState:
    backbone = make_backbone(device)
    install_capture_shim(backbone)
    capture = KVCaptureMemoryState()
    run_backbone(backbone, device, memory=capture)
    return capture


def expert_inputs(device: torch.device) -> dict:
    n_act = sum(ACT_LENS)
    torch.manual_seed(7)
    return dict(
        action_tokens=torch.randn(n_act, ACTION_DIM, device=device, dtype=DTYPE),
        domain_ids=torch.randint(0, NUM_DOMAINS, (n_act,), device=device),
        timesteps=torch.rand(n_act, device=device) * 1000,
        noisy_token_mask=torch.ones(n_act, dtype=torch.bool, device=device),
        position_ids=torch.arange(n_act, device=device).unsqueeze(0).expand(3, -1).contiguous(),
        cu_seqlens_act=torch.tensor([0, ACT_LENS[0], n_act], dtype=torch.int32, device=device),
        max_seqlen_act=max(ACT_LENS),
    )


def perturb(capture: KVCaptureMemoryState, which: str) -> None:
    idx = {"gen": (0, 1), "und": (2, 3)}[which]
    for layer, kv in capture.captured.items():
        kv = list(kv)
        for i in idx:
            kv[i] = torch.randn_like(kv[i])
        capture.captured[layer] = tuple(kv)


# ---------------------------------------------------------------------------
# CPU: config invariants
# ---------------------------------------------------------------------------


def test_default_and_preset_configs_validate():
    assert make_action_expert_config().timestep_conditioning == "adaln_zero"
    assert make_action_expert_config("cosmos3_native").timestep_conditioning == "additive"
    assert make_action_expert_config("fastwam").timestep_conditioning == "adaln_zero"
    # Overrides apply on top of the preset.
    assert make_action_expert_config("cosmos3_native", num_layers=18, layer_mapping="stride2").num_layers == 18


def test_unimplemented_ablation_branches_raise():
    for overrides in (
        dict(rope_style="rope_1d"),
        dict(final_head="adaln_final"),
        dict(init="scratch", ffn_type="gelu_tanh"),
        dict(init="scratch", norm_type="layernorm"),
        dict(init="scratch", qk_norm="none"),
    ):
        with pytest.raises(NotImplementedError):
            make_action_expert_config(**overrides)


def test_invalid_factor_value_rejected():
    with pytest.raises(AssertionError):
        make_action_expert_config(timestep_conditioning="bogus")
    with pytest.raises(AssertionError):
        make_action_expert_config(layer_mapping="stride4")


def test_joint_coupling_constraints():
    assert make_action_expert_config(coupling="joint").coupling == "joint"
    with pytest.raises(AssertionError):
        make_action_expert_config(coupling="joint", detach_backbone_kv=True)
    with pytest.raises(AssertionError):
        make_action_expert_config(coupling="joint", layer_mapping="stride2", num_layers=18)
    # The co-step runs one block inside every backbone layer: a shallow expert is one_way only.
    with pytest.raises(AssertionError, match="one_way only"):
        make_action_expert_config(coupling="joint", num_layers=30).num_backbone_layers(36)


def test_layer_mapping_resolution():
    assert tiny_expert_config().num_backbone_layers(BACKBONE_LAYERS) == list(range(BACKBONE_LAYERS))
    cfg = make_action_expert_config(num_layers=18, layer_mapping="stride2")
    assert cfg.num_backbone_layers(36) == list(range(0, 36, 2))
    with pytest.raises(AssertionError):
        make_action_expert_config(num_layers=36, layer_mapping="stride2").num_backbone_layers(36)
    # Fewer blocks than layers: the shallow expert reads the first ones, the deepest backbone layers go unread.
    assert make_action_expert_config(num_layers=30).num_backbone_layers(36) == list(range(30))
    with pytest.raises(AssertionError, match="37 expert blocks need one each"):
        make_action_expert_config(num_layers=37).num_backbone_layers(36)
    with pytest.raises(AssertionError, match="positive int"):
        make_action_expert_config(num_layers=0)


# ---------------------------------------------------------------------------
# CPU: module init guarantees
# ---------------------------------------------------------------------------


def test_adaln_zero_init_guarantees():
    expert = ActionDiT(tiny_expert_config(), tiny_backbone_config())
    assert torch.all(expert.time_projection[1].weight == 0)
    assert torch.all(expert.time_projection[1].bias == 0)
    for block in expert.blocks:
        assert torch.all(block.modulation == 0)
    assert torch.all(expert.action_in.bias.weight == 0)
    assert torch.all(expert.action_out.bias.weight == 0)


def test_init_weights_covers_every_parameter_after_meta_build():
    # The meta-device build path (OmniMoTModel.build_net) discards __init__-time
    # values at to_empty(); init_weights must then cover EVERY parameter.
    # Regression test for the iter-1 NaN: fill materialized params with NaN and
    # require init_weights to overwrite all of them (interp/scratch warm starts
    # only ever touch the trunk afterwards, so nothing may stay NaN here).
    for overrides in (dict(), dict(timestep_conditioning="additive"), dict(add_modality_embed=True)):
        with torch.device("meta"):
            expert = ActionDiT(tiny_expert_config(**overrides), tiny_backbone_config())
        expert = expert.to_empty(device="cpu")
        for param in expert.parameters():
            param.data.fill_(float("nan"))
        expert.rotary_emb.init_weights(None)
        expert.rotary_emb.float()
        expert.init_weights()
        for name, param in expert.named_parameters():
            assert torch.isfinite(param).all(), f"init_weights leaves {name} uninitialized ({overrides})"
        assert torch.isfinite(expert.rotary_emb.inv_freq).all()


def test_additive_config_omits_adaln_modules():
    expert = ActionDiT(tiny_expert_config(timestep_conditioning="additive"), tiny_backbone_config())
    assert not hasattr(expert, "time_projection")
    for block in expert.blocks:
        assert not hasattr(block, "modulation")


def test_dropout_is_off_by_default_and_adds_no_parameters():
    base = ActionDiT(tiny_expert_config(), tiny_backbone_config())
    drop = ActionDiT(tiny_expert_config(dropout=0.2), tiny_backbone_config())
    # Dropout carries no state, so checkpoints load across the knob.
    assert list(base.state_dict()) == list(drop.state_dict())
    for block in base.blocks:
        assert block.attn_dropout is None and block.mlp_hidden_dropout is None
    for block in drop.blocks:
        ps = {m.p for m in (block.attn_dropout, block.attn_final_dropout, block.mlp_hidden_dropout, block.mlp_out_dropout)}
        assert ps == {0.2}
    with pytest.raises(AssertionError):
        make_action_expert_config(dropout=1.0)


def test_dropout_mlp_is_the_plain_mlp_in_eval_mode():
    torch.manual_seed(0)
    block = ActionDiT(tiny_expert_config(dropout=0.2), tiny_backbone_config()).blocks[0]
    h = torch.randn(10, 128)
    block.eval()
    assert torch.equal(block._mlp(h), block.mlp(h))
    block.train()
    assert not torch.allclose(block._mlp(h), block.mlp(h))


def test_capture_shim_install_guard():
    backbone = make_backbone()
    install_capture_shim(backbone)
    install_capture_shim(backbone)  # idempotent

    def not_the_base_dispatch(*args, **kwargs):
        raise AssertionError("should never be called")

    backbone.layers[0].self_attn.dispatch_attention_fn = not_the_base_dispatch
    with pytest.raises(AssertionError):
        install_capture_shim(backbone)


# ---------------------------------------------------------------------------
# CPU: pack splitting (strip + expert batch)
# ---------------------------------------------------------------------------


def _make_toy_packed_sequence() -> PackedSequence:
    """Two samples, layout per sample: [text causal | vision + action full].

    sample 0: text 4 | vision 6 | action 3   (indexes 0..12)
    sample 1: text 3 | vision 4 | action 2   (indexes 13..21)
    """
    action = ModalityData(
        sequence_indexes=torch.tensor([10, 11, 12, 20, 21]),
        # noisy frames: sample0 -> frames [0, 2], sample1 -> frames [0, 1]
        timesteps=torch.tensor([700.0, 700.0, 300.0, 300.0]),
        mse_loss_indexes=torch.tensor([10, 12, 20, 21]),
        token_shapes=[(3,), (2,)],
        tokens=[torch.arange(3 * 7, dtype=torch.float32).view(3, 7), torch.ones(2, 7)],
        condition_mask=[torch.tensor([[0.0], [1.0], [0.0]]), torch.zeros(2, 1)],
        noisy_frame_indexes=[torch.tensor([0, 2]), torch.tensor([0, 1])],
        domain_id=[torch.tensor([3]), torch.tensor([1])],
    )
    vision = ModalityData(
        sequence_indexes=torch.tensor([4, 5, 6, 7, 8, 9, 16, 17, 18, 19]),
        timesteps=torch.tensor([500.0, 500.0]),
        mse_loss_indexes=torch.tensor([7, 8, 9, 18, 19]),
        token_shapes=[(3, 1, 2), (2, 1, 2)],
    )
    return PackedSequence(
        sample_lens=[13, 9],
        split_lens=[4, 9, 3, 6],
        attn_modes=["causal", "full", "causal", "full"],
        sequence_length=22,
        text_indexes=torch.tensor([0, 1, 2, 3, 13, 14, 15]),
        position_ids=torch.arange(22).unsqueeze(0).expand(3, -1).contiguous(),
        vision=vision,
        action=action,
    )


def test_strip_action_tokens():
    packed_seq = _make_toy_packed_sequence()
    backbone_seq = strip_action_tokens(packed_seq)

    assert backbone_seq.sequence_length == 17
    assert backbone_seq.split_lens == [4, 6, 3, 4]
    assert backbone_seq.sample_lens == [10, 7]
    assert backbone_seq.attn_modes == packed_seq.attn_modes
    assert backbone_seq.action is None
    # Sample-0 indexes precede the removed rows and stay put; sample-1 shifts by 3.
    assert backbone_seq.text_indexes.tolist() == [0, 1, 2, 3, 10, 11, 12]
    assert backbone_seq.vision.sequence_indexes.tolist() == [4, 5, 6, 7, 8, 9, 13, 14, 15, 16]
    assert backbone_seq.vision.mse_loss_indexes.tolist() == [7, 8, 9, 15, 16]
    # position_ids of kept rows survive verbatim.
    keep = [i for i in range(22) if i not in (10, 11, 12, 20, 21)]
    assert torch.equal(backbone_seq.position_ids, packed_seq.position_ids[:, keep])
    # The original pack is untouched (shallow view semantics).
    assert packed_seq.sequence_length == 22 and packed_seq.action is not None
    assert packed_seq.vision.sequence_indexes[-1].item() == 19


def test_build_action_expert_batch():
    packed_seq = _make_toy_packed_sequence()
    batch = build_action_expert_batch(packed_seq)

    assert torch.equal(batch.tokens, torch.cat([packed_seq.action.tokens[0], packed_seq.action.tokens[1]]))
    assert batch.domain_ids.tolist() == [3, 3, 3, 1, 1]
    # Noisy rows carry their sample's timestep; the clean row (sample0 frame 1) is 0.
    assert batch.timesteps.tolist() == [700.0, 0.0, 700.0, 300.0, 300.0]
    assert batch.noisy_token_mask.tolist() == [True, False, True, True, True]
    assert torch.equal(batch.position_ids, packed_seq.position_ids[:, [10, 11, 12, 20, 21]])
    assert batch.cu_seqlens_act.tolist() == [0, 3, 5]
    assert batch.cu_seqlens_act.dtype == torch.int32
    assert batch.max_seqlen_act == 3


def test_strip_action_tokens_plans_from_host_indexes():
    """Throughput patch AE1: a finalized pack keeps the CPU indexes ``to_cuda`` moved; the strip and the expert batch
    planned from them (and from the registered noisy-frame values) match the ones read from the indexes."""
    from cosmos_framework.utils import host_values

    toy = _make_toy_packed_sequence()
    reference_seq = strip_action_tokens(toy)
    reference_batch = build_action_expert_batch(toy)

    packed_seq = _make_toy_packed_sequence()
    for m in (packed_seq.vision, packed_seq.action):
        m.host_sequence_indexes = m.sequence_indexes.clone()
    packed_seq.host_text_indexes = packed_seq.text_indexes.clone()
    host_values.clear()
    for nfi in packed_seq.action.noisy_frame_indexes:
        host_values.register(nfi, nfi.tolist())
    try:
        backbone_seq = strip_action_tokens(packed_seq)
        batch = build_action_expert_batch(packed_seq)
        assert host_values.lookup(backbone_seq.text_indexes) == reference_seq.text_indexes.tolist()
    finally:
        host_values.clear()
    assert backbone_seq.split_lens == reference_seq.split_lens and backbone_seq.sample_lens == reference_seq.sample_lens
    assert torch.equal(backbone_seq.text_indexes, reference_seq.text_indexes)
    assert torch.equal(backbone_seq.host_text_indexes, reference_seq.text_indexes)
    assert torch.equal(backbone_seq.position_ids, reference_seq.position_ids)
    assert torch.equal(backbone_seq.vision.sequence_indexes, reference_seq.vision.sequence_indexes)
    assert torch.equal(backbone_seq.vision.host_sequence_indexes, reference_seq.vision.sequence_indexes)
    for name in ("tokens", "domain_ids", "timesteps", "noisy_token_mask", "position_ids", "cu_seqlens_act"):
        assert torch.equal(getattr(batch, name), getattr(reference_batch, name)), name
    assert batch.max_seqlen_act == reference_batch.max_seqlen_act


# ---------------------------------------------------------------------------
# CPU: interp_from_gen warm start
# ---------------------------------------------------------------------------


def test_interp_init_identity_when_dims_match():
    # Expert sized exactly like the tiny backbone gen tower: every interp is a
    # no-op and the warm start must copy the gen weights verbatim.
    backbone = make_backbone()
    expert = ActionDiT(
        tiny_expert_config(hidden_size=BACKBONE_HIDDEN, intermediate_size=4 * BACKBONE_HIDDEN),
        tiny_backbone_config(),
    )
    init_action_dit_from_gen_tower(expert, backbone)

    for block, src in zip(expert.blocks, backbone.layers):
        assert torch.equal(block.self_attn.q_proj.weight, src.self_attn.q_proj_moe_gen.weight)
        assert torch.equal(block.self_attn.o_proj.weight, src.self_attn.o_proj_moe_gen.weight)
        assert torch.equal(block.self_attn.q_norm.weight, src.self_attn.q_norm_moe_gen.weight)
        assert torch.equal(block.mlp.down_proj.weight, src.mlp_moe_gen.down_proj.weight)
        assert torch.equal(block.input_layernorm.weight, src.input_layernorm_moe_gen.weight)
        # adaLN modulation has no backbone counterpart and stays zero.
        assert torch.all(block.modulation == 0)
    assert torch.equal(expert.norm_out.weight, backbone.norm_moe_gen.weight)
    assert torch.all(expert.time_projection[1].weight == 0)


def test_interp_init_resized():
    backbone = make_backbone()
    expert = ActionDiT(tiny_expert_config(), tiny_backbone_config())  # hidden 128 vs backbone 512
    init_action_dit_from_gen_tower(expert, backbone)

    block, src = expert.blocks[0], backbone.layers[0]
    assert block.self_attn.q_proj.weight.shape == (NUM_Q_HEADS * HEAD_DIM, 128)
    # align_corners=True endpoint preservation + sqrt(in_old/in_new) rescale on
    # the input-dim shrink (512 -> 128).
    scale = (BACKBONE_HIDDEN / 128) ** 0.5
    src_w = src.self_attn.q_proj_moe_gen.weight
    assert torch.allclose(block.self_attn.q_proj.weight[:, 0], src_w[:, 0] * scale, atol=1e-5)
    assert torch.allclose(block.self_attn.q_proj.weight[:, -1], src_w[:, -1] * scale, atol=1e-5)
    # Norm vectors interp without rescale; endpoints preserved.
    assert torch.allclose(block.input_layernorm.weight[0], src.input_layernorm_moe_gen.weight[0])
    assert torch.allclose(block.input_layernorm.weight[-1], src.input_layernorm_moe_gen.weight[-1])
    # Head-dim norms copy verbatim (geometry matches the backbone).
    assert torch.equal(block.self_attn.k_norm.weight, src.self_attn.k_norm_moe_gen.weight)


# ---------------------------------------------------------------------------
# GPU
# ---------------------------------------------------------------------------


@pytest.mark.gpus(1)
def test_capture_matches_plain_forward():
    device = torch.device("cuda")
    backbone = make_backbone(device)
    install_capture_shim(backbone)

    out_plain = run_backbone(backbone, device, memory=None)
    capture = KVCaptureMemoryState()
    out_cap = run_backbone(backbone, device, memory=capture)

    # Capture must not perturb the backbone forward at all.
    for key in ("causal_seq", "full_only_seq"):
        assert torch.equal(out_plain[key], out_cap[key]), f"{key} differs with capture enabled"

    assert sorted(capture.captured.keys()) == list(range(BACKBONE_LAYERS))
    n_gen, n_und = sum(GEN_LENS), sum(UND_LENS)
    for kv in capture.captured.values():
        gen_k, gen_v, und_k, und_v = kv
        assert gen_k.shape == gen_v.shape == (1, n_gen, NUM_KV_HEADS, HEAD_DIM)
        assert und_k.shape == und_v.shape == (1, n_und, NUM_KV_HEADS, HEAD_DIM)
        assert gen_k.dtype == und_k.dtype == DTYPE

    # Per-sample offsets snapshot for the expert's varlen cross-attention.
    assert capture.cu_seqlens_gen.tolist() == [0, GEN_LENS[0], n_gen]
    assert capture.cu_seqlens_und.tolist() == [0, UND_LENS[0], n_und]
    assert capture.max_seqlen_gen == max(GEN_LENS)
    assert capture.max_seqlen_und == max(UND_LENS)


@pytest.mark.gpus(1)
def test_joint_attention_matches_concat_reference():
    device = torch.device("cuda")
    torch.manual_seed(3)
    act_lens, gen_lens, und_lens = [8, 4], [12, 20], [6, 10]

    def stream(lens, num_heads):
        return torch.randn(1, sum(lens), num_heads, HEAD_DIM, device=device, dtype=DTYPE)

    def cu(lens):
        return torch.tensor([0, lens[0], sum(lens)], dtype=torch.int32, device=device)

    q = stream(act_lens, NUM_Q_HEADS)
    k_act, v_act = stream(act_lens, NUM_KV_HEADS), stream(act_lens, NUM_KV_HEADS)
    gen_k, gen_v = stream(gen_lens, NUM_KV_HEADS), stream(gen_lens, NUM_KV_HEADS)
    und_k, und_v = stream(und_lens, NUM_KV_HEADS), stream(und_lens, NUM_KV_HEADS)

    merged = action_joint_attention(
        q,
        k_act,
        v_act,
        gen_k,
        gen_v,
        und_k,
        und_v,
        cu_seqlens_act=cu(act_lens),
        cu_seqlens_gen=cu(gen_lens),
        cu_seqlens_und=cu(und_lens),
        max_seqlen_act=max(act_lens),
        max_seqlen_gen=max(gen_lens),
        max_seqlen_und=max(und_lens),
    )
    assert merged.shape == (sum(act_lens), NUM_Q_HEADS * HEAD_DIM)

    # Per-sample dense attention over the concatenated K/V as reference.
    a0 = g0 = u0 = 0
    for a, g, u in zip(act_lens, gen_lens, und_lens):
        k_cat = torch.cat([k_act[:, a0 : a0 + a], gen_k[:, g0 : g0 + g], und_k[:, u0 : u0 + u]], dim=1)
        v_cat = torch.cat([v_act[:, a0 : a0 + a], gen_v[:, g0 : g0 + g], und_v[:, u0 : u0 + u]], dim=1)
        ref = attention(q[:, a0 : a0 + a], k_cat, v_cat).squeeze(0).flatten(-2, -1)
        max_diff = (merged[a0 : a0 + a].float() - ref.float()).abs().max().item()
        assert max_diff < 3e-2, f"LSE merge deviates from concat reference: max|diff|={max_diff:.4e}"
        a0, g0, u0 = a0 + a, g0 + g, u0 + u


@pytest.mark.gpus(1)
def test_adaln_zero_forward_identity_and_kv_independence():
    device = torch.device("cuda")
    capture = captured_state(device)
    expert = make_expert(device)
    inputs = expert_inputs(device)

    with torch.no_grad():
        out = expert(**inputs, capture=capture, backbone_num_layers=BACKBONE_LAYERS)
    assert out.shape == (sum(ACT_LENS), ACTION_DIM)
    assert out.dtype == DTYPE
    assert torch.isfinite(out.float()).all()

    # adaLN-Zero at init: every gate is exactly zero, so each block is an exact
    # identity and the trunk reduces to action_in -> norm_out -> action_out.
    with torch.no_grad():
        bypass = expert.action_out(
            expert.norm_out(expert.action_in(inputs["action_tokens"], inputs["domain_ids"])),
            inputs["domain_ids"],
        )
    assert torch.equal(out, bypass)

    # Hence the init output cannot depend on the captured K/V.
    perturb(capture, "gen")
    perturb(capture, "und")
    with torch.no_grad():
        out_perturbed = expert(**inputs, capture=capture, backbone_num_layers=BACKBONE_LAYERS)
    assert torch.equal(out, out_perturbed)


@pytest.mark.gpus(1)
def test_additive_forward_reads_captured_kv():
    device = torch.device("cuda")
    capture = captured_state(device)
    expert = make_expert(device, timestep_conditioning="additive")
    inputs = expert_inputs(device)

    with torch.no_grad():
        out = expert(**inputs, capture=capture, backbone_num_layers=BACKBONE_LAYERS)
    assert out.shape == (sum(ACT_LENS), ACTION_DIM)
    assert torch.isfinite(out.float()).all()

    # Without gating, the blocks are live at init: the cross-attention must
    # actually read the captured cache.
    perturb(capture, "gen")
    with torch.no_grad():
        out_perturbed = expert(**inputs, capture=capture, backbone_num_layers=BACKBONE_LAYERS)
    assert not torch.equal(out, out_perturbed)


@pytest.mark.gpus(1)
def test_dropout_expert_matches_plain_expert_in_eval_and_drops_in_train():
    device = torch.device("cuda")
    capture = captured_state(device)
    # additive: blocks are live at init (adaLN-Zero gates would hide the dropout).
    base = make_expert(device, timestep_conditioning="additive")
    drop = make_expert(device, timestep_conditioning="additive", dropout=0.2)
    drop.load_state_dict(base.state_dict())
    inputs = expert_inputs(device)
    with torch.no_grad():
        ref = base(**inputs, capture=capture, backbone_num_layers=BACKBONE_LAYERS)
        assert torch.equal(drop(**inputs, capture=capture, backbone_num_layers=BACKBONE_LAYERS), ref)
        drop.train()
        out = drop(**inputs, capture=capture, backbone_num_layers=BACKBONE_LAYERS)
    assert torch.isfinite(out.float()).all()
    assert not torch.equal(out, ref)

    # Training compiles each block fullgraph (apply_compile_action_expert); dropout must trace and backprop.
    for block_id, block in list(drop.blocks.named_children()):
        drop.blocks.register_module(block_id, torch.compile(block, fullgraph=True))
    out = drop(**inputs, capture=capture, backbone_num_layers=BACKBONE_LAYERS)
    out.float().square().mean().backward()
    grad = drop.blocks[0].self_attn.q_proj.weight.grad
    assert grad is not None and torch.isfinite(grad.float()).all() and grad.abs().sum() > 0


@pytest.mark.gpus(1)
def test_joint_costep_matches_monolithic_expert():
    # The joint state machine (begin/finish interleaved via read/write hooks)
    # must reproduce the monolithic one-way expert forward bit-for-bit when fed
    # the same captured backbone K/V.
    from cosmos_framework.model.generator.action_expert.joint import ActionJointMemoryState
    from cosmos_framework.model.generator.action_expert.packing import ActionExpertBatch

    device = torch.device("cuda")
    capture = captured_state(device)
    expert = make_expert(device, timestep_conditioning="additive")  # additive => blocks live at init
    inputs = expert_inputs(device)

    with torch.no_grad():
        ref = expert(**inputs, capture=capture, backbone_num_layers=BACKBONE_LAYERS)

    batch = ActionExpertBatch(
        tokens=inputs["action_tokens"],
        domain_ids=inputs["domain_ids"],
        timesteps=inputs["timesteps"],
        noisy_token_mask=inputs["noisy_token_mask"],
        position_ids=inputs["position_ids"],
        cu_seqlens_act=inputs["cu_seqlens_act"],
        max_seqlen_act=inputs["max_seqlen_act"],
        token_shapes=[(ACT_LENS[0],), (ACT_LENS[1],)],
        noisy_frame_indexes=[torch.arange(n, device=device) for n in ACT_LENS],
    )
    state = ActionJointMemoryState(expert, batch)
    fake_pack = {
        "_causal_seq_offsets": capture.cu_seqlens_und,
        "_full_only_seq_offsets": capture.cu_seqlens_gen,
        "max_causal_len": capture.max_seqlen_und,
        "max_full_len": capture.max_seqlen_gen,
    }
    with torch.no_grad():
        state.init(fake_pack, device)
        for layer_idx in range(BACKBONE_LAYERS):
            mv = state.read_for_layer(layer_idx)
            assert mv.action_k.shape == (sum(ACT_LENS), NUM_KV_HEADS, HEAD_DIM)
            state.write_for_layer(layer_idx, capture.captured[layer_idx])
        stepped = state.finalize()
    assert torch.equal(ref, stepped)


@pytest.mark.gpus(1)
def test_joint_backbone_reads_action_kv():
    # Full joint forward through the tiny backbone: gen (full) outputs must
    # change vs the plain forward (video now attends action K/V) while und
    # (causal/text) outputs stay bit-identical (text never sees action). The
    # video-side graph must reach expert parameters (video loss -> expert).
    from cosmos_framework.model.generator.action_expert.joint import ActionJointMemoryState
    from cosmos_framework.model.generator.action_expert.packing import ActionExpertBatch

    device = torch.device("cuda")
    backbone = make_backbone(device)
    install_capture_shim(backbone)
    out_plain = run_backbone(backbone, device, memory=None)

    expert = make_expert(device, timestep_conditioning="additive")
    inputs = expert_inputs(device)
    batch = ActionExpertBatch(
        tokens=inputs["action_tokens"],
        domain_ids=inputs["domain_ids"],
        timesteps=inputs["timesteps"],
        noisy_token_mask=inputs["noisy_token_mask"],
        position_ids=inputs["position_ids"],
        cu_seqlens_act=inputs["cu_seqlens_act"],
        max_seqlen_act=inputs["max_seqlen_act"],
        token_shapes=[(ACT_LENS[0],), (ACT_LENS[1],)],
        noisy_frame_indexes=[torch.arange(n, device=device) for n in ACT_LENS],
    )
    state = ActionJointMemoryState(expert, batch)
    pack, split_info, natten_list, position_ids = make_pack(device)
    out_joint, _ = backbone(
        pack,
        attention_mask=split_info,
        position_ids=position_ids,
        natten_metadata_list=natten_list,
        memory=state,
    )
    preds = state.finalize()
    assert preds.shape == (sum(ACT_LENS), ACTION_DIM)
    assert torch.isfinite(preds.float()).all()

    assert torch.equal(out_plain["causal_seq"], out_joint["causal_seq"]), "und/text side must not see action"
    assert not torch.equal(out_plain["full_only_seq"], out_joint["full_only_seq"]), "gen side must see action"

    # Video-side gradient reaches the expert through its action K/V.
    out_joint["full_only_seq"].float().sum().backward()
    k_grad = expert.blocks[0].self_attn.k_proj.weight.grad
    assert k_grad is not None and k_grad.abs().sum() > 0


def _make_joint_state(expert, device):
    from cosmos_framework.model.generator.action_expert.joint import ActionJointMemoryState
    from cosmos_framework.model.generator.action_expert.packing import ActionExpertBatch

    inputs = expert_inputs(device)
    batch = ActionExpertBatch(
        tokens=inputs["action_tokens"],
        domain_ids=inputs["domain_ids"],
        timesteps=inputs["timesteps"],
        noisy_token_mask=inputs["noisy_token_mask"],
        position_ids=inputs["position_ids"],
        cu_seqlens_act=inputs["cu_seqlens_act"],
        max_seqlen_act=inputs["max_seqlen_act"],
        token_shapes=[(ACT_LENS[0],), (ACT_LENS[1],)],
        noisy_frame_indexes=[torch.arange(n, device=device) for n in ACT_LENS],
    )
    return ActionJointMemoryState(expert, batch)


def _compile_backbone_blocks(backbone, **compile_kwargs):
    # Mirrors parallelize_unified_mot.apply_compile: per-block, fullgraph.
    for layer_id, block in backbone.layers.named_children():
        backbone.layers.register_module(layer_id, torch.compile(block, fullgraph=True, **compile_kwargs))


@pytest.mark.gpus(1)
def test_joint_forward_under_torch_compile():
    # coupling='joint' with compiled backbone blocks: the dispatch shim's joint
    # branch (ActionJointMemoryValue -> two_way_attention_with_action_kv) must
    # trace fullgraph (any graph break raises under fullgraph=True), reproduce
    # the eager joint forward, and keep the video-loss->expert gradient path.
    device = torch.device("cuda")
    backbone = make_backbone(device)
    install_capture_shim(backbone)
    expert = make_expert(device, timestep_conditioning="additive")

    state = _make_joint_state(expert, device)
    pack, split_info, natten_list, position_ids = make_pack(device)
    with torch.no_grad():
        out_eager, _ = backbone(
            pack, attention_mask=split_info, position_ids=position_ids,
            natten_metadata_list=natten_list, memory=state,
        )
        preds_eager = state.finalize()

    _compile_backbone_blocks(backbone, dynamic=True)
    state = _make_joint_state(expert, device)
    pack, split_info, natten_list, position_ids = make_pack(device)
    out_comp, _ = backbone(
        pack, attention_mask=split_info, position_ids=position_ids,
        natten_metadata_list=natten_list, memory=state,
    )
    preds_comp = state.finalize()

    torch.testing.assert_close(preds_comp.float(), preds_eager.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(
        out_comp["full_only_seq"].float(), out_eager["full_only_seq"].float(), atol=2e-2, rtol=2e-2
    )
    torch.testing.assert_close(
        out_comp["causal_seq"].float(), out_eager["causal_seq"].float(), atol=2e-2, rtol=2e-2
    )

    # Video-side gradient must still reach the expert through the compiled blocks.
    out_comp["full_only_seq"].float().sum().backward()
    k_grad = expert.blocks[0].self_attn.k_proj.weight.grad
    assert k_grad is not None and k_grad.abs().sum() > 0


@pytest.mark.gpus(1)
def test_joint_forward_under_cuda_graphs():
    # The serving path compiles with mode='reduce-overhead' (use_cuda_graphs)
    # and marks every sampler step with cudagraph_mark_step_begin (velocity_fn
    # in omni_mot_model.py) — required here too: without it, iteration N+1's
    # replays trip the stale-output check on iteration N's graph outputs. The
    # expert co-step runs eagerly between block replays, so its fresh K/V
    # tensors are copied into the graphs' static inputs each call. Three runs
    # cover warmup -> record -> true replay; every run must agree.
    device = torch.device("cuda")
    backbone = make_backbone(device)
    install_capture_shim(backbone)
    expert = make_expert(device, timestep_conditioning="additive")
    _compile_backbone_blocks(backbone, dynamic=False, mode="reduce-overhead")

    preds = []
    for _ in range(3):
        torch.compiler.cudagraph_mark_step_begin()
        state = _make_joint_state(expert, device)
        pack, split_info, natten_list, position_ids = make_pack(device)
        with torch.no_grad():
            backbone(
                pack, attention_mask=split_info, position_ids=position_ids,
                natten_metadata_list=natten_list, memory=state,
            )
            preds.append(state.finalize().float().clone())
    assert torch.isfinite(preds[0]).all()
    torch.testing.assert_close(preds[1], preds[0], atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(preds[2], preds[0], atol=2e-2, rtol=2e-2)


def _compile_expert_blocks(expert, **compile_kwargs):
    # Mirrors parallelize_vfm_network.apply_compile_action_expert: per-block, fullgraph.
    for block_id, block in expert.blocks.named_children():
        expert.blocks.register_module(block_id, torch.compile(block, fullgraph=True, **compile_kwargs))


@pytest.mark.gpus(1)
def test_one_way_expert_forward_under_torch_compile():
    # coupling='one_way' with compiled expert blocks: ActionExpertBlock.forward
    # (begin + finish, incl. action_joint_attention) must trace fullgraph (any
    # graph break raises under fullgraph=True), reproduce the eager forward,
    # and keep the action-loss -> expert gradient path.
    device = torch.device("cuda")
    capture = captured_state(device)
    inputs = expert_inputs(device)

    expert = make_expert(device, timestep_conditioning="additive")
    with torch.no_grad():
        out_eager = expert(**inputs, capture=capture, backbone_num_layers=BACKBONE_LAYERS)

    _compile_expert_blocks(expert, dynamic=True)
    out_comp = expert(**inputs, capture=capture, backbone_num_layers=BACKBONE_LAYERS)
    torch.testing.assert_close(out_comp.float(), out_eager.float(), atol=2e-2, rtol=2e-2)

    # Action-loss gradient must still reach the expert through the compiled blocks.
    out_comp.float().sum().backward()
    k_grad = expert.blocks[0].self_attn.k_proj.weight.grad
    assert k_grad is not None and k_grad.abs().sum() > 0

    # The adaLN-Zero branch (the production recipe) must trace fullgraph too;
    # at init every block is an identity map, so just require finite outputs.
    expert_adaln = make_expert(device, timestep_conditioning="adaln_zero")
    _compile_expert_blocks(expert_adaln, dynamic=True)
    with torch.no_grad():
        out_adaln = expert_adaln(**inputs, capture=capture, backbone_num_layers=BACKBONE_LAYERS)
    assert torch.isfinite(out_adaln.float()).all()


@pytest.mark.gpus(1)
def test_gen_only_ignores_und_kv():
    device = torch.device("cuda")
    capture = captured_state(device)
    expert = make_expert(device, timestep_conditioning="additive", cross_kv_source="gen_only")
    inputs = expert_inputs(device)

    with torch.no_grad():
        out = expert(**inputs, capture=capture, backbone_num_layers=BACKBONE_LAYERS)

    perturb(capture, "und")
    with torch.no_grad():
        out_und = expert(**inputs, capture=capture, backbone_num_layers=BACKBONE_LAYERS)
    assert torch.equal(out, out_und)

    perturb(capture, "gen")
    with torch.no_grad():
        out_gen = expert(**inputs, capture=capture, backbone_num_layers=BACKBONE_LAYERS)
    assert not torch.equal(out, out_gen)


# ---------------------------------------------------------------------------
# Reverse-ladder rungs: the ActionDiT mutated one axis at a time toward the WAM
# head. Each of these is an ablation arm, so the point of the tests is that the
# axis is REAL (the module actually changes) and that nothing unused is left
# behind — an unused trainable module is an FSDP/optimizer hazard, which is why
# the k/v projections are dropped rather than merely bypassed.
# ---------------------------------------------------------------------------


def test_constant_layer_mapping_points_every_block_at_one_backbone_layer():
    """layer_mapping='constant' is the head's single-tap conditioning on the ActionDiT."""
    cfg = tiny_expert_config(layer_mapping="constant", constant_backbone_layer=1)
    cfg.validate()
    assert cfg.num_backbone_layers(BACKBONE_LAYERS) == [1] * BACKBONE_LAYERS
    # Unlike the strides it carries no divisibility constraint, so num_layers is free.
    free = tiny_expert_config(num_layers=5, layer_mapping="constant", constant_backbone_layer=0)
    assert free.num_backbone_layers(BACKBONE_LAYERS) == [0] * 5
    # ...but the layer still has to exist.
    with pytest.raises(AssertionError):
        tiny_expert_config(layer_mapping="constant", constant_backbone_layer=BACKBONE_LAYERS).num_backbone_layers(
            BACKBONE_LAYERS
        )
    # It is an ActionDiT knob; the head's tap is dit4dit_feature_layer.
    with pytest.raises(AssertionError):
        tiny_expert_config(coupling="dit4dit", init="scratch", layer_mapping="constant").validate()


def test_per_block_modulation_moves_the_adaln_projection_into_the_blocks():
    """modulation_source='per_block' is the head's arrangement: one projection per block."""
    shared = ActionDiT(tiny_expert_config(), tiny_backbone_config())
    per_block = ActionDiT(tiny_expert_config(modulation_source="per_block"), tiny_backbone_config())

    assert hasattr(shared, "time_projection") and not hasattr(shared.blocks[0], "time_projection")
    assert not hasattr(per_block, "time_projection") and hasattr(per_block.blocks[0], "time_projection")
    # Every block owns one, and the per-block arrangement is the more expensive of the two.
    assert all(hasattr(b, "time_projection") for b in per_block.blocks)
    assert sum(p.numel() for p in per_block.parameters()) > sum(p.numel() for p in shared.parameters())

    # adaLN-Zero contract survives the move: the projection is zero at init, so every
    # block is still an exact identity before training.
    for b in per_block.blocks:
        assert torch.all(b.time_projection[1].weight == 0) and torch.all(b.time_projection[1].bias == 0)
        assert torch.all(b.modulation == 0)

    # There is no adaLN projection to move when the timestep is added instead.
    with pytest.raises(AssertionError):
        tiny_expert_config(timestep_conditioning="additive", modulation_source="per_block").validate()


@pytest.mark.gpus(1)
def test_per_block_modulation_forward_keeps_the_adaln_zero_contract():
    """Moving the adaLN projection into the blocks must not break adaLN-Zero: the trunk is
    still an exact identity at init, and still responds once the modulation is non-zero."""
    device = torch.device("cuda")
    capture = captured_state(device)
    expert = make_expert(device, modulation_source="per_block")
    inputs = expert_inputs(device)

    with torch.no_grad():
        out = expert(**inputs, capture=capture, backbone_num_layers=BACKBONE_LAYERS)
    assert out.shape == (sum(ACT_LENS), ACTION_DIM)
    assert torch.isfinite(out.float()).all()

    with torch.no_grad():
        bypass = expert.action_out(
            expert.norm_out(expert.action_in(inputs["action_tokens"], inputs["domain_ids"])),
            inputs["domain_ids"],
        )
    assert torch.equal(out, bypass), "per-block adaLN-Zero must still be identity at init"

    # Zero init is the only reason it is an identity — break it and the blocks engage,
    # which is what proves the per-block projection is actually wired into the forward.
    with torch.no_grad():
        for block in expert.blocks:
            block.time_projection[1].weight.normal_(0.0, 0.02)
        out_live = expert(**inputs, capture=capture, backbone_num_layers=BACKBONE_LAYERS)
    assert not torch.equal(out, out_live)
    assert torch.isfinite(out_live.float()).all()


def test_interleaved_blocks_split_self_and_cross_and_keep_the_tap_count():
    """block_attention='interleaved' is the WAM head's arrangement at FULL tap density.

    The head interleaves too, which is why a 16-layer head has 8 taps. Here num_layers
    counts real blocks, so 2N interleaved blocks give N cross blocks and N taps — the
    head's structure without also halving the conditioning.
    """
    n_blocks = BACKBONE_LAYERS * 2
    cfg = tiny_expert_config(num_layers=n_blocks, block_attention="interleaved", layer_mapping="identity")
    cfg.validate()

    # One entry per block (the zip(blocks, indices) contract), each tap repeated for the
    # self block that follows its cross block.
    idx = cfg.num_backbone_layers(BACKBONE_LAYERS)
    assert len(idx) == n_blocks
    assert idx == [j // 2 for j in range(n_blocks)]

    model = ActionDiT(cfg, tiny_backbone_config())
    roles = [b.block_role for b in model.blocks]
    assert roles == ["cross", "self"] * BACKBONE_LAYERS
    for b in model.blocks:
        attn = b.self_attn
        if b.block_role == "cross":
            assert b.reads_backbone and not attn.self_attn_on
            assert not hasattr(attn, "k_proj"), "a cross block has no action k/v to build"
        else:
            assert not b.reads_backbone and attn.self_attn_on
            assert hasattr(attn, "k_proj")
    # Distinct taps == cross blocks: the conditioning density is NOT halved.
    assert len({i for i, b in zip(idx, model.blocks) if b.reads_backbone}) == BACKBONE_LAYERS

    # Guards: an odd block count has no pairing, and only one_way has the structure to
    # split (joint co-steps every block with the backbone; dit4dit is the head itself).
    with pytest.raises(AssertionError):
        tiny_expert_config(num_layers=3, block_attention="interleaved").validate()
    with pytest.raises(AssertionError):
        tiny_expert_config(num_layers=n_blocks, block_attention="interleaved", coupling="joint").validate()


@pytest.mark.gpus(1)
def test_interleaved_forward_reads_the_backbone_and_still_mixes_action_rows():
    """Both halves of the split have to work: cross blocks must see the capture, self
    blocks must let the action rows reach each other. 'additive' again, so the blocks are
    live at init instead of adaLN-Zero identities."""
    device = torch.device("cuda")
    capture = captured_state(device)
    inputs = expert_inputs(device)
    expert = make_expert(
        device,
        timestep_conditioning="additive",
        num_layers=BACKBONE_LAYERS * 2,
        block_attention="interleaved",
        layer_mapping="identity",
    )

    with torch.no_grad():
        out = expert(**inputs, capture=capture, backbone_num_layers=BACKBONE_LAYERS)
    assert out.shape == (sum(ACT_LENS), ACTION_DIM)
    assert torch.isfinite(out.float()).all()

    # The cross blocks read the capture.
    perturb(capture, "gen")
    with torch.no_grad():
        out_gen = expert(**inputs, capture=capture, backbone_num_layers=BACKBONE_LAYERS)
    assert not torch.equal(out, out_gen)

    # The self blocks still let an action row reach its sample-mates. Splitting self and
    # cross into separate blocks must not cost the action chunk its internal coupling —
    # that is the whole difference between this arm and simply making everything cross.
    bumped = {**inputs, "action_tokens": inputs["action_tokens"].clone()}
    bumped["action_tokens"][0] += 1.0
    with torch.no_grad():
        moved = expert(**bumped, capture=capture, backbone_num_layers=BACKBONE_LAYERS)
    assert not torch.equal(out_gen[slice(1, ACT_LENS[0])], moved[slice(1, ACT_LENS[0])])


def test_shared_linear_action_io_is_initialized_by_init_weights():
    # to_empty() leaves every tensor uninitialized; init_weights must cover the plain nn.Linear action I/O too.
    expert = ActionDiT(tiny_expert_config(action_io="shared_linear"), tiny_backbone_config())
    for lin in (expert.action_in, expert.action_out):
        assert isinstance(lin, torch.nn.Linear)
        torch.nn.init.constant_(lin.weight, float("nan"))
        torch.nn.init.constant_(lin.bias, float("nan"))
    expert.init_weights()
    for lin in (expert.action_in, expert.action_out):
        assert torch.isfinite(lin.weight).all() and lin.weight.abs().sum() > 0
        assert torch.equal(lin.bias, torch.zeros_like(lin.bias))


def _per_head_joint_attention(q, k, v, gen_k, gen_v, und_k, und_v, meta):
    """The joint attention with query heads as heads (GQA in the kernel): the reference for the KV-head row packing."""
    from cosmos_framework.model.attention import attention, merge_attentions

    outputs, lses = [], []
    for kk, vv, cu_kv, max_kv in (
        (k, v, meta["cu_seqlens_act"], meta["max_seqlen_act"]),
        (gen_k, gen_v, meta["cu_seqlens_gen"], meta["max_seqlen_gen"]),
        (und_k, und_v, meta["cu_seqlens_und"], meta["max_seqlen_und"]),
    ):
        out, lse = attention(
            q,
            kk,
            vv,
            cumulative_seqlen_Q=meta["cu_seqlens_act"],
            cumulative_seqlen_KV=cu_kv,
            max_seqlen_Q=meta["max_seqlen_act"],
            max_seqlen_KV=max_kv,
            return_lse=True,
        )
        outputs.append(out)
        lses.append(lse)
    merged, _ = merge_attentions(outputs=outputs, lse_tensors=lses, torch_compile=False)
    return merged.squeeze(0).flatten(-2, -1)


@pytest.mark.gpus(1)
def test_joint_attention_kv_head_rows_match_per_head_attention():
    # Throughput patch AE5: action_joint_attention runs the G query heads of a KV head as G rows per token. With no mask every query row
    # keeps its own scores against the same keys, so the output is the per-head GQA call's bits; the gradients sum the
    # same terms in another order.
    torch.manual_seed(0)
    device = torch.device("cuda")
    num_heads, num_kv_heads, head_dim = 32, 8, 128
    act, gen, und = [33, 30, 33], [448, 400, 420], [180, 150, 200]

    def offsets(lens):
        return torch.tensor([0, *torch.tensor(lens).cumsum(0).tolist()], dtype=torch.int32, device=device)

    meta = dict(
        cu_seqlens_act=offsets(act),
        cu_seqlens_gen=offsets(gen),
        cu_seqlens_und=offsets(und),
        max_seqlen_act=max(act),
        max_seqlen_gen=max(gen),
        max_seqlen_und=max(und),
    )

    def leaf(n, heads):
        return torch.randn(1, n, heads, head_dim, device=device, dtype=DTYPE).requires_grad_()

    inputs = [
        leaf(sum(act), num_heads),
        leaf(sum(act), num_kv_heads),
        leaf(sum(act), num_kv_heads),
        leaf(sum(gen), num_kv_heads),
        leaf(sum(gen), num_kv_heads),
        leaf(sum(und), num_kv_heads),
        leaf(sum(und), num_kv_heads),
    ]
    out = action_joint_attention(*inputs, **meta)
    ref = _per_head_joint_attention(*inputs, meta)
    assert out.shape == ref.shape == (sum(act), num_heads * head_dim)
    assert torch.equal(out, ref)

    grad_out = torch.randn_like(out)
    grads = torch.autograd.grad(out, inputs, grad_out)
    grads_ref = torch.autograd.grad(ref, inputs, grad_out)
    for g, g_ref in zip(grads, grads_ref):
        torch.testing.assert_close(g.float(), g_ref.float(), atol=2e-2, rtol=2e-2)


@pytest.mark.gpus(1)
def test_cuda_graph_blocks_match_compiled_blocks(monkeypatch):
    # Throughput patch AE7 guard (cuda_graphs.py): the blocks as CUDA graphs on K/V padded to the StaticKV capacities must give the
    # per-block compile's forward bit for bit, and the backward must run through the graphs. A change to
    # ActionExpertBlock that needs a data-dependent shape, a host read or the padded rows breaks this test.
    from cosmos_framework.model.generator.action_expert import cuda_graphs

    device = torch.device("cuda")
    capture = captured_state(device)
    inputs = expert_inputs(device)
    expert = make_expert(device, timestep_conditioning="adaln_zero")
    with torch.no_grad():
        for block in expert.blocks:  # off the adaLN-Zero identity, so every block's output depends on its inputs
            block.modulation.normal_(std=0.5)
    layer_indices = expert.config.num_backbone_layers(BACKBONE_LAYERS)
    x0, t_mod, cos, sin = expert.prepare(
        inputs["action_tokens"],
        inputs["domain_ids"],
        inputs["timesteps"],
        inputs["noisy_token_mask"],
        inputs["position_ids"],
    )
    t_mod, cos, sin = t_mod.detach(), cos.detach(), sin.detach()  # each pass below runs its own backward
    seq_meta = expert.seq_meta(capture, inputs["cu_seqlens_act"], inputs["max_seqlen_act"])
    layers_kv = [
        expert.layer_kv(block, capture.captured[i] if block.reads_backbone else None)
        for block, i in zip(expert.blocks, layer_indices)
    ]

    # Reference with autograd on, as in training (Inductor compiles a no-grad forward differently).
    compiled = [torch.compile(block, fullgraph=True, dynamic=False) for block in expert.blocks]
    x = x0.detach().requires_grad_()
    for block, kv in zip(compiled, layers_kv):
        x = block(x, t_mod, cos, sin, kv, seq_meta)
    reference = x.detach().clone()

    static_kv = cuda_graphs.StaticKV()
    static_meta = static_kv.seq_meta(seq_meta, layers_kv[0])
    assert static_meta["max_seqlen_und"] > seq_meta["max_seqlen_und"]  # the test really pads
    for _ in range(3):  # warm-up, recording, replay
        torch.compiler.cudagraph_mark_step_begin()
        x = x0.detach().requires_grad_()
        y = x
        for block, kv in zip(expert.blocks, layers_kv):
            y = cuda_graphs.graphed(block)(y, t_mod, cos, sin, static_kv.layer_kv(kv), static_meta)
        assert torch.equal(y.detach(), reference), float((y.detach().float() - reference.float()).abs().max())
        y.float().square().mean().backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()
        assert all(p.grad is not None for p in expert.blocks[0].parameters())
        expert.zero_grad(set_to_none=True)

    # The first-step check: a block that reads past cu_seqlens (here the last sample's und offsets run into the
    # padding) gives a different graph output than the plain compile on the unpadded K/V, and the check turns the
    # graphs off instead of letting the padding into the result.
    padded_kv = static_kv.layer_kv(layers_kv[0])
    leaky_meta = dict(static_meta, cu_seqlens_und=static_meta["cu_seqlens_und"].clone())
    leaky_meta["cu_seqlens_und"][-1] = padded_kv[2].shape[1]
    x = x0.detach().requires_grad_()
    leaked = compiled[0](x, t_mod, cos, sin, padded_kv, leaky_meta)
    plain = compiled[0](x, t_mod, cos, sin, layers_kv[0], seq_meta)
    monkeypatch.setattr(cuda_graphs, "_STATE", {"checked": False, "off": False})
    assert cuda_graphs.check_first_block(plain, plain) and cuda_graphs.enabled()
    monkeypatch.setattr(cuda_graphs, "_STATE", {"checked": False, "off": False})
    assert not cuda_graphs.check_first_block(leaked, plain)
    assert cuda_graphs.first_block_checked() and not cuda_graphs.enabled()
