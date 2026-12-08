# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""coupling='dit4dit' (WAM head) unit tests — CPU only.

The backbone forward is replaced by a fake that records the pack it was handed and
runs ``language_model.model.layers`` as real modules, so the capture hook fires
exactly as it does in production while the network/head code under test is the real
thing. Harness shape follows the upstream WAM fork's fadistill_test.py, minus
FA-distill and proprio state (neither is ported here).

    PYTHONPATH=. .venv/bin/python -m pytest \\
        cosmos_framework/model/generator/action_expert/dit4dit_test.py -q
"""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from cosmos_framework.data.generator.sequence_packing.types import ModalityData, PackedSequence
from cosmos_framework.model.generator.action_expert.config import make_action_expert_config
from cosmos_framework.model.generator.action_expert.network import ActionExpertVFMNetwork
from cosmos_framework.model.generator.action_expert.packing import ActionExpertBatch
from cosmos_framework.model.generator.mot.cosmos3_vfm_network import Cosmos3VFMNetwork, Cosmos3VFMNetworkConfig

# Tiny fixtures — 2 samples, per sample: [text | vision T=3 (H=2,W=2), cond frame 0]
# Text length differs per sample ON PURPOSE: prompts vary in the real packs, and the
# gen_und cross-K/V path has to pad and mask them (the vision half never does).
TEXT_LENS = [3, 2]
HIDDEN = 32
N_LAYERS = 4
C_LAT = 6
T_LAT, H_LAT, W_LAT = 3, 2, 2  # latent_patch_size=1 => token_shapes=(T,2,2), stride=4
N_TOK_PER_ITEM = T_LAT * H_LAT * W_LAT  # 12
COND_FRAME = 0
NOISY_FRAMES = [1, 2]
ACTION_DIM = 8
RAW_ACTION_DIM = 5
ACT_T = 4
FEATURE_LAYER = 2
# _FakeTextModel's attention geometry (num_key_value_heads x head_dim) — what a captured
# backbone K/V is shaped like, and what an attn_kv head has to line its queries up with.
KV_HEADS, KV_HEAD_DIM = 2, HIDDEN // 4

TINY_HEAD = dict(
    hidden_size=16,
    input_embedding_dim=16,
    action_horizon=ACT_T,
    max_state_dim=8,
    max_seq_len=64,
    diffusion_model_cfg={
        "num_attention_heads": 2,
        "attention_head_dim": 8,
        "num_layers": 2,
        "output_dim": 16,
        "dropout": 0.0,
        "final_dropout": False,
        "interleave_self_attention": True,
        "norm_type": "ada_norm",
        "positional_embeddings": None,
    },
)

_RECORD: dict = {}


class _PackLayer(nn.Module):
    """Fake backbone block: a real nn.Module so forward hooks fire for real, with the
    ``(pack_dict, ...)`` output shape ``get_gen_seq(out[0])`` expects.

    Both streams advance per block, as they do in the MoT backbone (separate experts,
    hence the separate projection) — otherwise a "same layer" claim about the text
    capture would be untestable."""

    def __init__(self, hidden: int):
        super().__init__()
        self.proj = nn.Linear(hidden, hidden, bias=False)
        self.und_proj = nn.Linear(hidden, hidden, bias=False)

    def forward(self, pack: dict):
        _RECORD["blocks_run"] = _RECORD.get("blocks_run", 0) + 1
        out = dict(pack)
        out["full_only_seq"] = self.proj(pack["full_only_seq"])
        if "causal_seq" in pack:
            out["causal_seq"] = self.und_proj(pack["causal_seq"])
        return (out, None)


class _FakeTextModel(nn.Module):
    def __init__(self, hidden: int, n_layers: int):
        super().__init__()
        self.config = SimpleNamespace(
            hidden_size=hidden,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=hidden // 4,
            num_hidden_layers=n_layers,
            # Enough of a rope config for the REAL Qwen3VLTextRotaryEmbedding to build on
            # this fake: query_rope arms construct the backbone's own rotary, so a stub
            # would test the stub. mrope_section sums to head_dim/2, as it does at scale
            # ([24,20,20] for head_dim 128).
            max_position_embeddings=2048,
            rope_theta=10000.0,
            partial_rotary_factor=1.0,
            rope_scaling={"rope_type": "default", "mrope_section": [2, 1, 1], "mrope_interleaved": True},
        )
        self.layers = nn.ModuleList([_PackLayer(hidden) for _ in range(n_layers)])


class _LMWrap(nn.Module):
    def __init__(self, text_model: nn.Module):
        super().__init__()
        self.model = text_model
        self.config = text_model.config


def _tiny_net(seed: int = 0, **cfg_overrides) -> ActionExpertVFMNetwork:
    torch.manual_seed(seed)
    text = _FakeTextModel(HIDDEN, N_LAYERS)
    lm = _LMWrap(text)
    net_cfg = Cosmos3VFMNetworkConfig(
        vlm_config=text.config,
        latent_patch_size=1,
        latent_channel_size=C_LAT,
        action_gen=False,
        vision_gen=True,
        timestep_scale=0.001,
    )
    overrides = dict(
        coupling="dit4dit",
        init="scratch",
        action_dim=ACTION_DIM,
        dit4dit_feature_layer=FEATURE_LAYER,
        dit4dit_head=dict(TINY_HEAD),
    )
    overrides.update(cfg_overrides)
    return ActionExpertVFMNetwork(lm, net_cfg, make_action_expert_config(**overrides))


def _make_backbone_seq(seed: int = 7) -> PackedSequence:
    """2 samples: [text 3|2 | vision 12] each. cond frame 0, noisy frames {1,2} => 8 noisy tok/sample."""
    torch.manual_seed(seed)
    tokens, cond_masks, nfis, shapes = [], [], [], []
    seq_idx, mse_idx, ts, text_idx = [], [], [], []
    sample_lens = []
    split_lens, attn_modes = [], []
    pos = 0
    for _s in range(2):
        n_text = TEXT_LENS[_s]
        sample_lens.append(n_text + N_TOK_PER_ITEM)
        split_lens.extend([n_text, N_TOK_PER_ITEM])
        attn_modes.extend(["causal", "full"])
        text_idx.extend(range(pos, pos + n_text))
        pos += n_text  # text rows
        tokens.append(torch.randn(1, C_LAT, T_LAT, H_LAT, W_LAT))
        cm = torch.zeros(T_LAT, 1, 1)
        cm[COND_FRAME] = 1.0
        cond_masks.append(cm)
        nfis.append(torch.tensor(NOISY_FRAMES, dtype=torch.long))
        shapes.append((T_LAT, H_LAT, W_LAT))
        seq_idx.extend(range(pos, pos + N_TOK_PER_ITEM))
        stride = H_LAT * W_LAT
        for f in NOISY_FRAMES:
            start = pos + f * stride
            mse_idx.extend(range(start, start + stride))
            ts.extend([500.0] * stride)  # packer convention: noisy tokens only, flat
        pos += N_TOK_PER_ITEM
    vision = ModalityData(
        sequence_indexes=torch.tensor(seq_idx, dtype=torch.long),
        timesteps=torch.tensor(ts, dtype=torch.float32),
        mse_loss_indexes=torch.tensor(mse_idx, dtype=torch.long),
        token_shapes=shapes,
        tokens=tokens,
        condition_mask=cond_masks,
        noisy_frame_indexes=nfis,
    )
    return PackedSequence(
        sample_lens=sample_lens,
        split_lens=split_lens,
        attn_modes=attn_modes,
        sequence_length=sum(sample_lens),
        text_indexes=torch.tensor(text_idx),
        position_ids=torch.arange(sum(sample_lens)).unsqueeze(0).expand(3, -1).contiguous(),
        vision=vision,
        action=None,
    )


def _make_expert_batch(noisy: bool = False, rows: int = ACT_T) -> ActionExpertBatch:
    """``rows`` != ACT_T models a dataset that adds a row to the action stream (e.g. GR1's
    state_prefix, which prepends the current proprio state)."""
    torch.manual_seed(21)
    n_act = 2 * rows
    return ActionExpertBatch(
        tokens=torch.randn(n_act, ACTION_DIM),
        domain_ids=torch.zeros(n_act, dtype=torch.long),
        timesteps=torch.zeros(n_act),
        noisy_token_mask=torch.full((n_act,), noisy, dtype=torch.bool),
        position_ids=torch.arange(n_act).unsqueeze(0).expand(3, -1).contiguous(),
        cu_seqlens_act=torch.tensor([0, rows, n_act], dtype=torch.int32),
        max_seqlen_act=rows,
        token_shapes=[(rows,), (rows,)],
        noisy_frame_indexes=[torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long)],
    )


def _fake_causal_stream() -> dict:
    """The und (text) half of the pack, plus the core metadata ``get_causal_seq`` requires.

    Deterministic on purpose (arange, not randn): the extraction forward draws its future
    noise from the global RNG, and the bit-identity tests compare runs seeded around it.
    One trailing row of padding is included — the real packer rounds the causal buffer up,
    and the unpacker has to slice it off by offsets rather than trust the tensor length.
    """
    n_und = sum(TEXT_LENS)
    offsets = torch.tensor([0, TEXT_LENS[0], n_und], dtype=torch.int32)
    und = torch.arange((n_und + 1) * HIDDEN, dtype=torch.float32).reshape(n_und + 1, HIDDEN) * 0.01
    return {
        "causal_seq": und,
        "_causal_seq_offsets": offsets,
        "_causal_indices": torch.arange(n_und),
        "_full_indices": torch.arange(2 * N_TOK_PER_ITEM),
        "_full_only_seq_offsets": torch.tensor(
            [0, N_TOK_PER_ITEM, 2 * N_TOK_PER_ITEM], dtype=torch.int32
        ),
        "sample_offsets": torch.tensor(
            [0, TEXT_LENS[0] + N_TOK_PER_ITEM, n_und + 2 * N_TOK_PER_ITEM], dtype=torch.int32
        ),
        "max_sample_len": max(TEXT_LENS) + N_TOK_PER_ITEM,
        "max_causal_len": max(TEXT_LENS),
        "max_full_len": N_TOK_PER_ITEM,
        "is_sharded": False,
    }


def _fake_kv(seq: torch.Tensor) -> tuple:
    """Per-layer (k, v) in the backbone's storage layout, from a stream's block output.

    The real thing is ``k_gen_[:gen_len].unsqueeze(0)`` — RoPE and QK-norm already applied,
    shaped [1,N,num_kv_heads,head_dim] (unified_mot.PackedAttentionMoT.forward). What
    matters for the capture wiring under test is the layout and that the tensor CHANGES
    per layer, both of which hold when it is cut out of that layer's own output.
    """
    n = seq.shape[0]
    k = seq[:, : KV_HEADS * KV_HEAD_DIM].reshape(n, KV_HEADS, KV_HEAD_DIM)
    v = seq[:, KV_HEADS * KV_HEAD_DIM : 2 * KV_HEADS * KV_HEAD_DIM].reshape(n, KV_HEADS, KV_HEAD_DIM)
    return k.unsqueeze(0), v.unsqueeze(0)


def _fake_video_forward(self, packed_seq, memory=None):
    """Stand-in for ``Cosmos3VFMNetwork.forward``: records the pack it received and runs
    the real layer modules (so hooks fire), returning a differentiable preds_vision.

    A ``memory`` argument is honoured the way the real forward honours it — init once with
    the pack, then one ``write_for_layer`` per block — so ``cross_kv_stage='attn_kv'``
    exercises the same MemoryState the one_way/ActionDiT path uses.
    """
    _RECORD["n_calls"] = _RECORD.get("n_calls", 0) + 1
    _RECORD.setdefault("packs", []).append(packed_seq)
    vision = packed_seq.vision
    cols = []
    for tok in vision.tokens:
        t = tok[0].float()  # [C,T,H,W]
        cols.append(t.permute(1, 2, 3, 0).reshape(-1, t.shape[0]))  # (t,h,w) order => [n_tok, C]
    flat = torch.cat(cols, dim=0)
    x = self.vae2llm(flat.to(self.vae2llm.weight.dtype))  # [N_vis, hidden]
    pack = {"full_only_seq": x, **_fake_causal_stream()}
    if memory is not None:
        memory.init(pack, x.device)
        _RECORD["kv_state"] = memory
    for idx, layer in enumerate(self.language_model.model.layers):
        pack = layer(pack)[0]
        if memory is not None:
            gen_k, gen_v = _fake_kv(pack["full_only_seq"])
            und_k, und_v = _fake_kv(pack["causal_seq"])
            memory.write_for_layer(idx, (gen_k, gen_v, und_k, und_v))
    v_flat = self.llm2vae(pack["full_only_seq"])  # [N_vis, C]
    preds, off = [], 0
    for tok, nfi in zip(vision.tokens, vision.noisy_frame_indexes):
        _, c, t_l, h_l, w_l = tok.shape
        n = t_l * h_l * w_l
        cur = v_flat[off : off + n].reshape(t_l, h_l, w_l, c).permute(3, 0, 1, 2)  # [C,T,H,W]
        pv = torch.zeros(1, c, t_l, h_l, w_l, dtype=v_flat.dtype)
        pv[0][:, nfi] = cur[:, nfi]
        preds.append(pv)
        off += n
    return {"preds_vision": preds}


@pytest.fixture()
def fake_backbone(monkeypatch):
    monkeypatch.setattr(Cosmos3VFMNetwork, "forward", _fake_video_forward)
    _RECORD.clear()
    yield _RECORD


def test_head_replaces_action_dit_and_keeps_the_action_dit_name():
    """The 5x lr_multiplier, optimizer keys_to_select and the frozen-backbone rule all
    match on the substring "action_dit" — the head must keep that attribute name."""
    net = _tiny_net()
    assert type(net.action_dit).__name__ == "WAMDiT4DiTActionHead"
    assert any("action_dit" in n for n, _ in net.named_parameters())
    # state is not wired on this port: registered (name-stable) but frozen.
    assert net.action_dit.state_encoder is not None
    assert not any(p.requires_grad for p in net.action_dit.state_encoder.parameters())


def test_forward_runs_two_backbone_passes_and_returns_the_head_loss(fake_backbone):
    net = _tiny_net()
    out = net._forward_dit4dit(_make_backbone_seq(), _make_expert_batch(), RAW_ACTION_DIM)
    assert fake_backbone["n_calls"] == 2, "expected extraction forward (a) + video forward (b)"
    loss = out["loss_action_dit4dit"]
    assert loss.requires_grad and loss.ndim == 0
    # The framework action path must stay inert: constant zeros at every action row.
    assert len(out["preds_action"]) == 2
    assert all(float(p.abs().sum()) == 0.0 for p in out["preds_action"])


def test_extraction_forward_noises_future_frames_and_stamps_sigma(fake_backbone):
    seq = _make_backbone_seq()
    net = _tiny_net()
    net._forward_dit4dit(seq, _make_expert_batch(), RAW_ACTION_DIM)
    va = fake_backbone["packs"][0]  # forward (a) runs first
    for orig, used in zip(seq.vision.tokens, va.vision.tokens):
        assert torch.equal(orig[:, :, COND_FRAME], used[:, :, COND_FRAME]), "cond frame must stay clean"
        for f in NOISY_FRAMES:
            assert not torch.equal(orig[:, :, f], used[:, :, f]), "future frame must be replaced by noise"
    # sigma=1.0 stamped as sigma / timestep_scale — the value the packer would have written.
    assert torch.allclose(va.vision.timesteps, torch.full_like(va.vision.timesteps, 1000.0))
    # forward (b) sees the untouched pack.
    assert fake_backbone["packs"][1] is seq


def test_noisy_action_rows_are_rejected(fake_backbone):
    """Double noising: the head samples its own t, so the framework's must be inert."""
    net = _tiny_net()
    with pytest.raises(AssertionError, match="CLEAN action tokens"):
        net._forward_dit4dit(_make_backbone_seq(), _make_expert_batch(noisy=True), RAW_ACTION_DIM)


def test_prepended_conditioning_row_is_rejected(fake_backbone):
    """A dataset that adds a row to the action stream (GR1 state_prefix) would train the
    head on T+1 rows while predict_action still emits action_horizon — every predicted
    chunk shifted by one, with nothing downstream to notice."""
    net = _tiny_net()
    with pytest.raises(AssertionError, match="action_horizon"):
        net._forward_dit4dit(_make_backbone_seq(), _make_expert_batch(rows=ACT_T + 1), RAW_ACTION_DIM)


def test_no_action_rank_keeps_head_params_in_the_graph(fake_backbone):
    net = _tiny_net()
    out = net._forward_dit4dit(_make_backbone_seq(), None, None)
    assert out["loss_action_dit4dit"].requires_grad
    assert fake_backbone["n_calls"] == 1, "no action data => no extraction forward"


def test_extracted_feature_is_detached(fake_backbone):
    net = _tiny_net()
    feats = net._dit4dit_extract(_make_backbone_seq())
    assert not feats.requires_grad
    assert feats.shape[0] == 2 * N_TOK_PER_ITEM  # gen axis = vision tokens


def test_early_exit_is_bit_identical_and_skips_blocks(fake_backbone):
    seq = _make_backbone_seq()
    net_off = _tiny_net(seed=5)
    net_off.train()
    torch.manual_seed(99)
    feats_off = net_off._dit4dit_extract(seq)
    blocks_off = _RECORD["blocks_run"]

    _RECORD.clear()
    net_on = _tiny_net(seed=5, dit4dit_extract_early_exit=True)
    net_on.train()
    torch.manual_seed(99)
    feats_on = net_on._dit4dit_extract(seq)
    blocks_on = _RECORD["blocks_run"]

    assert torch.equal(feats_off, feats_on), "early exit must not change the captured feature"
    assert blocks_on == FEATURE_LAYER + 1 and blocks_off == N_LAYERS


def test_eval_mode_never_early_exits(fake_backbone):
    net = _tiny_net(dit4dit_extract_early_exit=True)
    net.eval()
    net._dit4dit_extract(_make_backbone_seq())
    assert _RECORD["blocks_run"] == N_LAYERS, "eval must stay full depth (serving path unchanged)"


def test_capture_hook_fires_through_torch_compile(fake_backbone):
    """The recipe compiles the backbone per block (``layers[i] = torch.compile(block)``),
    so the capture hook lands on an OptimizedModule. Hooks on the wrapper run eagerly
    around the compiled call — outside the graph — so the feature must be identical to
    the eager run and the hook must still fire. This is the property that makes
    compile-on safe for dit4dit; if it ever regresses, extraction silently returns the
    wrong layer (or KeyErrors) instead of degrading.
    """
    seq = _make_backbone_seq()
    net = _tiny_net(seed=3)
    torch.manual_seed(99)
    feats_eager = net._dit4dit_extract(seq)

    for layer_id, block in list(net.language_model.model.layers.named_children()):
        net.language_model.model.layers.register_module(layer_id, torch.compile(block, dynamic=True))
    torch.manual_seed(99)
    feats_compiled = net._dit4dit_extract(seq)

    assert torch.allclose(feats_eager, feats_compiled, atol=1e-5), (
        "captured feature changed once the backbone blocks were compiled"
    )
    # And the hook must be gone again afterwards — a leaked hook on a compiled module
    # would keep capturing (and holding activations) on every later forward.
    assert not net.language_model.model.layers[FEATURE_LAYER]._forward_hooks


def test_early_exit_works_with_compiled_blocks(fake_backbone):
    """Early exit raises out of a forward hook. With the backbone compiled per block the
    hook is on the OptimizedModule wrapper, so the exception unwinds through eager code
    — but if that ever stopped holding, the run would die mid-step instead of exiting
    early, so pin it: same feature as the un-compiled eager run, blocks still skipped.
    """
    seq = _make_backbone_seq()
    net = _tiny_net(seed=11)
    net.train()
    torch.manual_seed(7)
    feats_eager = net._dit4dit_extract(seq)

    net_ee = _tiny_net(seed=11, dit4dit_extract_early_exit=True)
    net_ee.train()
    for layer_id, block in list(net_ee.language_model.model.layers.named_children()):
        net_ee.language_model.model.layers.register_module(layer_id, torch.compile(block, dynamic=True))
    _RECORD.clear()
    torch.manual_seed(7)
    feats_ee = net_ee._dit4dit_extract(seq)

    assert torch.allclose(feats_eager, feats_ee, atol=1e-5)
    assert _RECORD["blocks_run"] == FEATURE_LAYER + 1, "early exit did not skip the tail blocks"


def test_frozen_backbone_runs_only_the_extraction_forward(fake_backbone):
    """train_backbone=False makes the video forward dead compute (no param can receive
    its gradient), and it is a FULL backbone pass — half the step. It must be skipped,
    with a correctly shaped zero placeholder for preds_vision and the flag that tells
    the model to neutralize the meaningless vision loss.
    """
    seq = _make_backbone_seq()
    net = _tiny_net(train_backbone=False)
    out = net._forward_dit4dit(seq, _make_expert_batch(), RAW_ACTION_DIM)

    assert fake_backbone["n_calls"] == 1, "frozen backbone must run extraction only"
    assert out["video_forward_skipped"] is True
    assert len(out["preds_vision"]) == len(seq.vision.tokens)
    for pred, tok in zip(out["preds_vision"], seq.vision.tokens):
        assert pred.shape == tok.shape and float(pred.abs().sum()) == 0.0
    # The head still trains.
    assert out["loss_action_dit4dit"].requires_grad


def test_skipped_video_loss_is_backed_out_and_reported_nan(monkeypatch):
    """The parent computes ||0 - target|| from the placeholder. Our override must remove
    exactly that term from the total and mark the metric NaN — otherwise a plausible
    constant rides the video-loss curve and silently shifts total_loss.
    """
    from cosmos_framework.model.generator.action_expert.model import ActionExpertMoTModel
    from cosmos_framework.model.generator.omni_mot_model import OmniMoTModel

    fake_vision = torch.tensor(1.25)  # no grad: the frozen backbone cannot produce one
    per_instance = torch.tensor([1.2, 1.3])
    head_loss = torch.tensor(0.4, requires_grad=True)

    def _parent(self, *a, **kw):
        return torch.tensor(0.0) + fake_vision * 10.0, {
            "flow_matching_loss_vision": fake_vision,
            "flow_matching_loss_vision_per_instance": per_instance,
        }

    monkeypatch.setattr(OmniMoTModel, "_compute_losses", _parent)
    m = ActionExpertMoTModel.__new__(ActionExpertMoTModel)
    m.config = SimpleNamespace(
        rectified_flow_training_config=SimpleNamespace(action_loss_weight=10.0, loss_scale=10.0, image_loss_scale=None)
    )
    out_net = {"loss_action_dit4dit": head_loss, "video_forward_skipped": True}
    total, d = m._compute_losses(out_net, None, None, torch.zeros(1), False)

    assert torch.isclose(total, head_loss * 10.0), "the fake vision term did not cancel"
    assert torch.isnan(d["flow_matching_loss_vision"])
    assert torch.isnan(d["flow_matching_loss_vision_per_instance"]).all()
    assert d["flow_matching_loss_action_dit4dit"] is head_loss


def test_dense_actions_masks_padded_dims():
    from cosmos_framework.model.generator.action_expert.network import _dit4dit_dense_actions

    acts, mask = _dit4dit_dense_actions(_make_expert_batch(), RAW_ACTION_DIM)
    assert acts.shape == (2, ACT_T, ACTION_DIM) and mask.shape == acts.shape
    assert bool(mask[:, :, :RAW_ACTION_DIM].all()) and not bool(mask[:, :, RAW_ACTION_DIM:].any())


def test_dense_future_selects_only_noisy_vision_tokens(fake_backbone):
    from cosmos_framework.model.generator.action_expert.network import _dit4dit_dense_future

    seq = _make_backbone_seq()
    feats = _tiny_net()._dit4dit_extract(seq)
    vl, n_future = _dit4dit_dense_future(feats, seq)
    assert n_future == len(NOISY_FRAMES) * H_LAT * W_LAT
    assert vl.shape == (2, n_future, HIDDEN)


# =====================================================================
# dit4dit_cross_kv_source='gen_und' — text K/V at the SAME backbone layer
# =====================================================================


def test_gen_only_is_the_default_and_adds_nothing(fake_backbone):
    """The knob is off unless asked for: no capture, no module, no state-dict key."""
    net = _tiny_net()
    assert net.action_expert_config.dit4dit_cross_kv_source == "gen_only"
    feats, text = net._dit4dit_capture(_make_backbone_seq())
    assert text is None
    assert feats.shape[0] == 2 * N_TOK_PER_ITEM
    head = net.action_dit
    assert head.kv_modality_embed is None
    assert not [k for k in head.state_dict() if "kv_modality_embed" in k]
    # ...and the K/V builder is a pass-through, so the vision-only arms cannot move.
    vl = torch.randn(2, 5, HIDDEN)
    kv, mask = head._build_cross_kv(vl, None, None, None)
    assert kv is vl and mask is None


def test_gen_und_captures_the_text_stream_at_the_feature_layer(fake_backbone):
    """The text half must come off the SAME block as the vision half — not the final
    layer, not the embedding. Checked against the und projections applied by hand."""
    net = _tiny_net(dit4dit_cross_kv_source="gen_und")
    feats, text = net._dit4dit_capture(_make_backbone_seq())
    assert text is not None
    und, offsets = text
    assert not und.requires_grad and not feats.requires_grad
    assert offsets.tolist() == [0, TEXT_LENS[0], sum(TEXT_LENS)]

    want = _fake_causal_stream()["causal_seq"]
    for layer in list(net.language_model.model.layers)[: FEATURE_LAYER + 1]:
        want = layer.und_proj(want)
    assert torch.allclose(und, want, atol=1e-6), "text was not captured at the feature layer"
    # A deeper capture would differ — otherwise the assertion above proves nothing.
    deeper = net.language_model.model.layers[FEATURE_LAYER + 1].und_proj(want)
    assert not torch.allclose(und, deeper, atol=1e-6)


def test_dense_text_pads_to_the_longest_prompt_and_masks_the_rest(fake_backbone):
    from cosmos_framework.model.generator.action_expert.network import _dit4dit_dense_text

    _, text = _tiny_net(dit4dit_cross_kv_source="gen_und")._dit4dit_capture(_make_backbone_seq())
    dense, mask = _dit4dit_dense_text(text, 2)
    und, offsets = text
    assert dense.shape == (2, max(TEXT_LENS), HIDDEN)
    assert mask.tolist() == [[True] * TEXT_LENS[0], [True] * TEXT_LENS[1] + [False]]
    assert torch.equal(dense[0], und[: TEXT_LENS[0]])
    assert torch.equal(dense[1, : TEXT_LENS[1]], und[offsets[1] : offsets[2]])
    assert not dense[1, TEXT_LENS[1] :].any(), "padded slots must be zeroed, not left as garbage"


def test_dense_text_rejects_an_empty_prompt():
    from cosmos_framework.model.generator.action_expert.network import _dit4dit_dense_text

    und = torch.randn(4, HIDDEN)
    with pytest.raises(AssertionError, match="zero text tokens"):
        _dit4dit_dense_text((und, torch.tensor([0, 4, 4])), 2)
    with pytest.raises(AssertionError, match="ONE causal .* segment per sample"):
        _dit4dit_dense_text((und, torch.tensor([0, 1, 2, 4])), 2)


def test_padded_text_slots_do_not_reach_the_attention(fake_backbone):
    """The mask is the whole safety of the padding: overwrite the pad rows with garbage
    and the head's output must not move by a bit. Without the mask threaded into SDPA
    (DiT.forward used to drop it) this fails."""
    head = _tiny_net(dit4dit_cross_kv_source="gen_und").action_dit
    head.eval()
    assert head.kv_modality_embed is not None
    vl = torch.randn(2, 4, HIDDEN)
    text = torch.randn(2, max(TEXT_LENS), HIDDEN)
    mask = torch.tensor([[True] * TEXT_LENS[0], [True] * TEXT_LENS[1] + [False]])

    torch.manual_seed(4)
    clean = head.predict_action(vl_embeds=vl, text_embeds=text, text_mask=mask)
    poisoned = text.clone()
    poisoned[1, TEXT_LENS[1] :] = 1e4
    torch.manual_seed(4)
    got = head.predict_action(vl_embeds=vl, text_embeds=poisoned, text_mask=mask)
    assert torch.equal(clean, got)

    # And the text is not decorative: a different PROMPT must change the actions.
    torch.manual_seed(4)
    other = head.predict_action(vl_embeds=vl, text_embeds=text + 1.0, text_mask=mask)
    assert not torch.equal(clean, other)


def test_gen_und_trains_the_stream_marker_end_to_end(fake_backbone):
    net = _tiny_net(dit4dit_cross_kv_source="gen_und")
    out = net._forward_dit4dit(_make_backbone_seq(), _make_expert_batch(), RAW_ACTION_DIM)
    loss = out["loss_action_dit4dit"]
    assert loss.requires_grad
    marker = net.action_dit.kv_modality_embed
    assert torch.equal(marker.weight, torch.zeros_like(marker.weight)), "marker starts neutral"
    loss.backward()
    assert marker.weight.grad is not None and marker.weight.grad.abs().sum() > 0


def test_cross_kv_knob_is_rejected_on_the_actiondit_couplings():
    from cosmos_framework.model.generator.action_expert.config import make_action_expert_config

    with pytest.raises(AssertionError, match="only meaningful with coupling='dit4dit'"):
        make_action_expert_config(coupling="one_way", dit4dit_cross_kv_source="gen_und")


def test_uniform_time_grid_is_unchanged_and_beta_grid_matches_training_quantiles():
    """The head's Euler nodes: default = source spacing, "beta" = training quantiles.

    Beta(a, 1) has CDF x^a, so the k-th node of the beta grid is (1 - k/N)^(1/a).
    Both grids must start at 1.0, end at 0.0 and descend, or the Euler loop would
    integrate a displacement that is not 1.
    """
    from cosmos_framework.model.generator.action_expert.wam_action_head import (
        WAMDiT4DiTActionHead,
        WAMDiT4DiTActionHeadConfig,
    )

    head = WAMDiT4DiTActionHead.__new__(WAMDiT4DiTActionHead)  # grid math needs no weights
    head.config = WAMDiT4DiTActionHeadConfig()
    assert head.config.inference_time_schedule == "uniform"

    uniform = head._inference_time_grid(4)
    assert uniform == [1.0, 0.75, 0.5, 0.25, 0.0]

    head.config.inference_time_schedule = "beta"
    beta = head._inference_time_grid(4)
    expected = [(1.0 - k / 4.0) ** (1.0 / 1.5) for k in range(5)]
    assert beta == pytest.approx(expected)
    assert beta[0] == 1.0 and beta[-1] == 0.0
    assert all(b > a for a, b in zip(beta[1:], beta[:-1])), "grid must descend"
    # Training density rises toward t=1, so every interior node sits ABOVE the uniform
    # one: more steps in the high-noise region, a longer final stride to clean.
    assert all(b > u for b, u in zip(beta[1:-1], uniform[1:-1]))
    assert sum(beta[k] - beta[k + 1] for k in range(4)) == pytest.approx(1.0)

    head.config.inference_time_schedule = "nope"
    with pytest.raises(ValueError, match="unknown inference_time_schedule"):
        head._inference_time_grid(4)


@pytest.mark.parametrize("shift", [1.0, 3.0])
def test_waver_train_time_schedule_matches_the_video_sampler(shift):
    """train_time_schedule='waver' must BE the video tower's sampler, not a lookalike.

    The head and cosmos share the parameterization (x_t = noise*t + clean*(1-t), target
    noise-clean), so t and sigma are the same variable and the draw can be compared
    directly against TrainTimeSampler under a shared seed.
    """
    from cosmos_framework.model.generator.diffusion.rectified_flow import TrainTimeSampler
    from cosmos_framework.model.generator.action_expert.wam_action_head import (
        WAMDiT4DiTActionHead,
        WAMDiT4DiTActionHeadConfig,
    )

    head = WAMDiT4DiTActionHead.__new__(WAMDiT4DiTActionHead)  # sampling needs no weights
    head.config = WAMDiT4DiTActionHeadConfig(train_time_schedule="waver", train_time_shift=shift)
    dev, n = torch.device("cpu"), 4096

    torch.manual_seed(0)
    got = head.sample_time(n, device=dev, dtype=torch.float32)
    torch.manual_seed(0)
    shifts = torch.full((n,), shift) if shift != 1.0 else None
    want = TrainTimeSampler("waver")(n, device=dev, dtype=torch.float32, shifts=shifts)
    assert torch.equal(got, want)
    assert float(got.min()) >= 0.0 and float(got.max()) <= 1.0

    # And it is a different density from the source Beta(1.5, 1) draw.
    head.config = WAMDiT4DiTActionHeadConfig()
    assert head.config.train_time_schedule == "beta"
    torch.manual_seed(0)
    head.beta_dist = torch.distributions.Beta(1.5, 1.0)
    beta = head.sample_time(n, device=dev, dtype=torch.float32)
    assert abs(float(beta.mean()) - float(got.mean())) > 0.05

    head.config = WAMDiT4DiTActionHeadConfig(train_time_schedule="nope")
    with pytest.raises(ValueError, match="unknown train_time_schedule"):
        head.sample_time(8, device=dev, dtype=torch.float32)


def test_logitnormal_train_time_schedule_matches_the_framework_action_sampler():
    """[FRED 4-arm addition] train_time_schedule='logitnormal' at shift 5 must BE the sampler the
    one_way arms put on their action stream (train_time_action_distribution=logitnormal,
    shift_action=5), so dit4dit and MoT arms train their action heads on one time density."""
    from cosmos_framework.model.generator.diffusion.rectified_flow import TrainTimeSampler
    from cosmos_framework.model.generator.action_expert.wam_action_head import (
        WAMDiT4DiTActionHead,
        WAMDiT4DiTActionHeadConfig,
    )

    head = WAMDiT4DiTActionHead.__new__(WAMDiT4DiTActionHead)  # sampling needs no weights
    head.config = WAMDiT4DiTActionHeadConfig(train_time_schedule="logitnormal", train_time_shift=5.0)
    dev, n = torch.device("cpu"), 4096
    torch.manual_seed(0)
    got = head.sample_time(n, device=dev, dtype=torch.float32)
    torch.manual_seed(0)
    want = TrainTimeSampler("logitnormal")(n, device=dev, dtype=torch.float32, shifts=torch.full((n,), 5.0))
    assert torch.equal(got, want)
    assert float(got.min()) >= 0.0 and float(got.max()) <= 1.0
    # shift 5 pushes the mass toward high noise
    assert float(got.mean()) > 0.7


@pytest.mark.parametrize("shift", [3.0, 5.0])
def test_shift_time_grid_matches_the_unipc_scheduler(shift):
    """inference_time_schedule='shift' must land on the ActionDiT arms' UniPC grid.

    The head integrates its own Euler and never enters the scheduler, so the grid is the
    only thing that transfers — assert it against the real FlowUniPCMultistepScheduler
    rather than against a hand-copied formula.
    """
    from cosmos_framework.model.generator.diffusion.samplers.fm_solvers_unipc import (
        FlowUniPCMultistepScheduler,
    )
    from cosmos_framework.model.generator.action_expert.wam_action_head import (
        WAMDiT4DiTActionHead,
        WAMDiT4DiTActionHeadConfig,
    )

    n = 4
    head = WAMDiT4DiTActionHead.__new__(WAMDiT4DiTActionHead)
    head.config = WAMDiT4DiTActionHeadConfig(
        inference_time_schedule="shift", inference_time_shift=shift
    )
    got = head._inference_time_grid(n)

    # Built the way the serving path builds it (omni_mot_model: UniPCSamplerConfig gets
    # rectified_flow_inference_config.shift, which is 1 in every action-expert checkpoint)
    # and then handed the serving --shift once. Constructing it with shift=shift instead
    # would warp TWICE — __init__ warps its sigma table and set_timesteps warps again —
    # which is not the grid any arm is evaluated on.
    sched = FlowUniPCMultistepScheduler(num_train_timesteps=1000, shift=1)
    sched.set_timesteps(n, shift=shift)
    want = [float(s) for s in sched.sigmas]  # [N+1], final sigma 0

    assert got == pytest.approx(want, abs=1e-6)
    # First node = the WARPED sigma_max (one bucket below pure noise, then shifted up),
    # last node = clean.
    sigma_max = 1.0 - 1.0 / 1000
    assert got[0] == pytest.approx(shift * sigma_max / (1 + (shift - 1) * sigma_max))
    assert sigma_max < got[0] < 1.0 and got[-1] == 0.0
    assert all(b > a for a, b in zip(got[1:], got[:-1])), "grid must descend"
    # The head stamps int(t * 1000); those must be the scheduler's own timesteps.
    assert [int(t * 1000) for t in got[:n]] == [int(t) for t in sched.timesteps]


# --------------------------------------------------------------------------------------
# Head classifier-free guidance (--dit4dit-guidance). The head learned p(a | ∅) for free:
# the dataset's cfg_dropout_rate=0.1 empties the caption for 1 sample in 10, so the
# features captured on those steps are the unconditional ones. Serving just has to build
# the second capture and extrapolate.
# --------------------------------------------------------------------------------------


def test_head_guidance_1_is_the_pre_cfg_path_bit_for_bit():
    """g=1.0 must not even LOOK at the uncond K/V — every existing arm's numbers stand."""
    head = _tiny_net().action_dit
    head.eval()
    vl = torch.randn(2, 4, HIDDEN)
    vl_u = torch.randn(2, 4, HIDDEN)  # deliberately unrelated

    torch.manual_seed(11)
    baseline = head.predict_action(vl_embeds=vl)
    torch.manual_seed(11)
    got = head.predict_action(vl_embeds=vl, vl_embeds_uncond=vl_u, guidance=1.0)
    assert torch.equal(baseline, got)
    # ...and passing no uncond K/V at all is the same, whatever g says.
    torch.manual_seed(11)
    assert torch.equal(baseline, head.predict_action(vl_embeds=vl, guidance=3.0))


def test_head_guidance_extrapolates_away_from_the_uncond_branch():
    """g>1 moves the actions along (cond - uncond), and identical branches are a no-op."""
    head = _tiny_net().action_dit
    head.eval()
    vl = torch.randn(2, 4, HIDDEN)
    vl_u = torch.randn(2, 4, HIDDEN)

    def run(**kw):
        torch.manual_seed(7)  # same action-noise draw for every branch
        return head.predict_action(vl_embeds=vl, **kw)

    cond_only = run()
    g3 = run(vl_embeds_uncond=vl_u, guidance=3.0)
    assert not torch.equal(cond_only, g3)

    # uncond == cond => (cond - uncond) is 0 at every step => guidance cannot move it,
    # for ANY scale. This is the invariant that catches a sign/order slip in the blend.
    for g in (2.0, 5.0):
        assert torch.allclose(cond_only, run(vl_embeds_uncond=vl, guidance=g), atol=1e-6)


def test_capture_generator_makes_the_cfg_pair_share_its_future_noise(fake_backbone):
    """The two captures of a CFG pair must differ by the CAPTION only. The extraction
    forward redraws the future latents, so without a seeded generator the pair would also
    differ by a fresh noise draw and the guidance would amplify that noise."""
    net = _tiny_net()
    seq = _make_backbone_seq()

    def noisy_tokens(seed):
        _RECORD.clear()
        gen = torch.Generator()
        gen.manual_seed(seed)
        net._dit4dit_capture(seq, generator=gen)
        # _fake_video_forward records the packs it was handed; the future slots of the
        # last one are what the capture overwrote.
        return [t.clone() for t in _RECORD["packs"][-1].vision.tokens]

    a, b, c = noisy_tokens(0), noisy_tokens(0), noisy_tokens(1)
    assert all(torch.equal(x, y) for x, y in zip(a, b)), "same seed => same future noise"
    assert any(not torch.equal(x, y) for x, y in zip(a, c)), "different seed => different noise"

    # Default (training) path keeps the unseeded fresh draw it always had.
    _RECORD.clear()
    net._dit4dit_capture(seq)
    d = [t.clone() for t in _RECORD["packs"][-1].vision.tokens]
    _RECORD.clear()
    net._dit4dit_capture(seq)
    e = [t.clone() for t in _RECORD["packs"][-1].vision.tokens]
    assert any(not torch.equal(x, y) for x, y in zip(d, e))


# --------------------------------------------------------------------------------------
# K/V position embedding (dit4dit_head.kv_pos_embed='learned'). The head has no RoPE and
# its own position_embedding covers only the action tokens, so without this the future
# vision tokens are an unordered set. Zero-init => the arm starts identical to the one
# without it.
# --------------------------------------------------------------------------------------


def test_kv_pos_embed_is_off_by_default_and_absent_from_the_state_dict():
    head = _tiny_net().action_dit
    assert head.kv_position_embedding is None
    assert not any("kv_position_embedding" in n for n in head.state_dict())


def test_kv_pos_embed_starts_at_zero_so_the_arm_is_bit_identical_at_init():
    """Zero rows added to the K/V change nothing — the axis costs nothing until learned."""
    plain = _tiny_net().action_dit
    posed = _tiny_net(dit4dit_head={**TINY_HEAD, "kv_pos_embed": "learned"}).action_dit
    posed.load_state_dict(plain.state_dict(), strict=False)  # same weights, plus the table
    assert posed.kv_position_embedding is not None
    assert torch.equal(
        posed.kv_position_embedding.weight, torch.zeros_like(posed.kv_position_embedding.weight)
    )
    plain.eval(), posed.eval()
    vl = torch.randn(2, 4, HIDDEN)
    torch.manual_seed(3)
    a = plain.predict_action(vl_embeds=vl)
    torch.manual_seed(3)
    b = posed.predict_action(vl_embeds=vl)
    assert torch.equal(a, b)


def test_kv_pos_embed_makes_the_head_position_aware_once_it_is_nonzero():
    """A trained table must (a) change the output and (b) break the head's permutation
    invariance over the K/V — which is the whole point: without it, shuffling the future
    vision tokens is a no-op."""
    head = _tiny_net(dit4dit_head={**TINY_HEAD, "kv_pos_embed": "learned"}).action_dit
    head.eval()
    vl = torch.randn(2, 4, HIDDEN)

    def run(x):
        torch.manual_seed(5)
        return head.predict_action(vl_embeds=x)

    # allclose, not equal: attention sums over the keys, so a permutation reorders a
    # float reduction. The invariance is mathematical; the arithmetic is not exact.
    perm = torch.tensor([2, 0, 3, 1])
    assert torch.allclose(run(vl), run(vl[:, perm]), atol=1e-5), "zero table: K/V order must not matter"

    with torch.no_grad():
        head.kv_position_embedding.weight.normal_(0.0, 0.5)
    moved = (run(vl) - run(vl[:, perm])).abs().max()
    assert moved > 1e-3, f"trained table: order must matter (max move {moved:.2e})"


def test_kv_pos_embed_refuses_a_layout_longer_than_its_table():
    head = _tiny_net(
        dit4dit_head={**TINY_HEAD, "kv_pos_embed": "learned", "max_kv_seq_len": 3}
    ).action_dit
    head.eval()
    with pytest.raises(AssertionError, match="exceed the K/V position table"):
        head.predict_action(vl_embeds=torch.randn(1, 4, HIDDEN))


# --------------------------------------------------------------------------------------
# Multi-layer conditioning (dit4dit_feature_layers): one captured backbone layer per
# CROSS-attention block. The head interleaves self-attention, so a 2N-layer head takes N
# taps — the count mismatch is the easy way to get this silently wrong.
# --------------------------------------------------------------------------------------


def _n_cross(net):
    return net.action_dit.num_cross_blocks


def test_num_cross_blocks_is_half_the_head_when_self_attention_is_interleaved():
    net = _tiny_net()
    cfg = net.action_dit.model.config
    assert cfg.interleave_self_attention
    assert _n_cross(net) == (cfg.num_layers + 1) // 2


def test_multilayer_capture_returns_one_feature_per_tap_in_depth_order(fake_backbone):
    taps = list(range(0, N_LAYERS, 2))[: (TINY_HEAD["diffusion_model_cfg"]["num_layers"] + 1) // 2]
    net = _tiny_net(dit4dit_feature_layers=taps)
    feats, text = net._dit4dit_capture(_make_backbone_seq())
    assert text is None
    assert isinstance(feats, list) and len(feats) == len(taps) == _n_cross(net)
    # Every tap is a DIFFERENT layer's output: the fake backbone applies a projection per
    # block, so equal tensors would mean two hooks landed on one layer.
    for a, b in zip(feats, feats[1:]):
        assert not torch.equal(a, b)
    assert all(not f.requires_grad for f in feats)


def test_multilayer_head_reads_tap_j_in_cross_block_j(fake_backbone):
    """Perturbing ONE tap must change the output — i.e. every tap is actually consumed,
    and the last one is not silently reused for all blocks."""
    taps = list(range(0, N_LAYERS, 2))[: (TINY_HEAD["diffusion_model_cfg"]["num_layers"] + 1) // 2]
    head = _tiny_net(dit4dit_feature_layers=taps).action_dit
    head.eval()
    base = [torch.randn(2, 4, HIDDEN) for _ in taps]

    def run(kv):
        torch.manual_seed(9)
        return head.predict_action(vl_embeds=kv)

    ref = run(base)
    for j in range(len(taps)):
        poked = [t.clone() for t in base]
        poked[j] = poked[j] + 1.0
        assert not torch.equal(ref, run(poked)), f"tap {j} is not reaching a cross block"


def test_multilayer_training_forward_runs_and_names_every_tap_in_the_banner(fake_backbone, monkeypatch, capsys):
    """The TRAINING forward, not just predict_action. A tap list has no ``.device`` and no
    ``.shape``, and both the head's device pick and the [DIT4DIT] banner used to read them
    off the list directly — so every multilayer arm died at iteration 0 while the
    single-tensor arms and predict_action stayed green."""
    taps = list(range(0, N_LAYERS, 2))[: (TINY_HEAD["diffusion_model_cfg"]["num_layers"] + 1) // 2]
    net = _tiny_net(dit4dit_feature_layers=taps)
    monkeypatch.setattr(ActionExpertVFMNetwork, "_DIT4DIT_LOGGED", False)  # force the banner

    out = net._forward_dit4dit(_make_backbone_seq(), _make_expert_batch(), RAW_ACTION_DIM)

    loss = out["loss_action_dit4dit"]
    assert loss.requires_grad and loss.ndim == 0
    banner = capsys.readouterr().out
    assert f"layers={taps}" in banner, f"banner must name every tap, got: {banner}"
    assert f"feats={len(taps)}x" in banner, f"banner must report the tap count, got: {banner}"


def test_multilayer_rejects_a_tap_count_that_is_not_the_cross_block_count():
    n_cross = (TINY_HEAD["diffusion_model_cfg"]["num_layers"] + 1) // 2
    with pytest.raises(AssertionError, match="cross-attention blocks"):
        _tiny_net(dit4dit_feature_layers=list(range(n_cross + 1)))


def test_multilayer_tap_list_must_be_ascending_and_gen_only():
    from cosmos_framework.model.generator.action_expert.config import make_action_expert_config

    with pytest.raises(AssertionError, match="strictly ascending"):
        make_action_expert_config(
            coupling="dit4dit", init="scratch", dit4dit_feature_layers=[5, 1, 9]
        )
    with pytest.raises(AssertionError, match="multi-layer K/V is gen_only"):
        make_action_expert_config(
            coupling="dit4dit",
            init="scratch",
            dit4dit_cross_kv_source="gen_und",
            dit4dit_feature_layers=[1, 5],
        )


# --------------------------------------------------------------------------------------
# cross_kv_stage='attn_kv' — the head attends the BACKBONE's own k/v (mrope + QK-norm
# already applied) instead of re-projecting block-output hidden states, and rotates its
# queries in the same mrope frame. This is the ActionDiT's conditioning interface on the
# WAM head's architecture; the width arm (heads x kv_head_dim inner dim) is its
# precondition, which is why the geometry asserts live here too.
# --------------------------------------------------------------------------------------


def _attn_kv_net(**over):
    """Tiny attn_kv arm. TINY_HEAD is 2 x 8 = 16 inner, the fake backbone is 2 kv heads x 8,
    so the query cuts into 2 heads of 8 and the GQA repeat is 1 — the same relationship the
    real pair has (8 x 128 head, 8 kv heads x 128)."""
    return _tiny_net(dit4dit_cross_kv_stage="attn_kv", **over)


def test_attn_kv_cross_blocks_have_no_to_k_or_to_v_at_all():
    """The whole point: re-projecting the backbone's keys would throw away the rotation."""
    head = _attn_kv_net().action_dit
    cross = [b for b in head.model.transformer_blocks if b.external_kv]
    assert len(cross) == head.num_cross_blocks
    assert all(not hasattr(b.attn1, "to_k") and not hasattr(b.attn1, "to_v") for b in cross)
    cross_ids = {id(b.attn1) for b in cross}
    assert not any(
        id(m) in cross_ids and any(p.endswith(("to_k.weight", "to_v.weight")) for p, _ in m.named_parameters())
        for m in head.modules()
    )
    # The interleaved SELF-attention blocks are untouched — they still own q/k/v.
    self_blocks = [b for b in head.model.transformer_blocks if not b.external_kv]
    assert self_blocks and all(hasattr(b.attn1, "to_k") for b in self_blocks)


def test_attn_kv_capture_hands_back_the_backbone_kv_in_head_layout(fake_backbone):
    net = _attn_kv_net()
    seq = _make_backbone_seq()
    feats, text_capture = net._dit4dit_capture(seq)
    assert text_capture is None
    assert isinstance(feats, tuple) and len(feats) == 2, "single tap => one (k, v) pair"
    k, v = feats
    assert k.shape == (2 * N_TOK_PER_ITEM, KV_HEADS, KV_HEAD_DIM), tuple(k.shape)
    assert v.shape == k.shape and not torch.equal(k, v)
    from cosmos_framework.model.generator.action_expert.network import _dit4dit_dense_cross

    (dk, dv), s = _dit4dit_dense_cross(feats, seq)
    assert s == len(NOISY_FRAMES) * H_LAT * W_LAT
    assert dk.shape == (2, s, KV_HEADS, KV_HEAD_DIM) and dv.shape == dk.shape


def test_attn_kv_captures_the_configured_layer_not_the_last_one(fake_backbone):
    """Same contract as the hidden stage: L{FEATURE_LAYER}, not whatever ran last."""
    net = _attn_kv_net()
    feats, _ = net._dit4dit_capture(_make_backbone_seq())
    state = _RECORD["kv_state"]
    assert torch.equal(feats[0], state.captured[FEATURE_LAYER][0].squeeze(0))
    assert not torch.equal(feats[0], state.captured[N_LAYERS - 1][0].squeeze(0))


def test_attn_kv_forward_trains_and_rotates_its_queries(fake_backbone):
    net = _attn_kv_net()
    assert net.action_dit.query_rope == "mrope_shared", "attn_kv turns query rotation on"
    assert net.dit4dit_rotary is not None
    out = net._forward_dit4dit(_make_backbone_seq(), _make_expert_batch(), RAW_ACTION_DIM)
    loss = out["loss_action_dit4dit"]
    assert torch.isfinite(loss) and loss.requires_grad
    loss.backward()
    grads = [p.grad for n, p in net.action_dit.named_parameters() if "attn1.to_q" in n]
    assert grads and all(g is not None and torch.isfinite(g).all() for g in grads)


def test_query_rope_actually_changes_the_prediction(fake_backbone):
    """A rotation that no tensor felt would be a config that reads like an axis."""
    rotated = _attn_kv_net(seed=3)
    plain = _attn_kv_net(seed=3, dit4dit_head={**TINY_HEAD, "query_rope": "none"})
    plain.action_dit.load_state_dict(rotated.action_dit.state_dict())
    assert plain.dit4dit_rotary is None
    seq = _make_backbone_seq()
    batch = _make_expert_batch()
    torch.manual_seed(11)
    a = rotated._forward_dit4dit(seq, batch, RAW_ACTION_DIM)["loss_action_dit4dit"]
    torch.manual_seed(11)
    b = plain._forward_dit4dit(seq, batch, RAW_ACTION_DIM)["loss_action_dit4dit"]
    assert not torch.allclose(a, b), "query_rope='mrope_shared' left the output unchanged"


def test_q_rope_is_required_when_configured_and_refused_when_not():
    """Both halves are silent failures: unrotated queries against rotated keys still train,
    and a q_rope handed to a hidden-stage head is simply dropped."""
    head = _attn_kv_net().action_dit
    vl = (
        torch.randn(2, 5, KV_HEADS, KV_HEAD_DIM),
        torch.randn(2, 5, KV_HEADS, KV_HEAD_DIM),
    )
    acts = torch.randn(2, ACT_T, ACTION_DIM)
    with pytest.raises(AssertionError, match="needs \\(cos, sin\\)"):
        head(vl, acts, torch.ones_like(acts))
    plain = _tiny_net().action_dit  # hidden stage
    cos = torch.randn(2, ACT_T, KV_HEAD_DIM)
    with pytest.raises(AssertionError, match="would be ignored"):
        plain(
            torch.randn(2, 5, HIDDEN),
            acts,
            torch.ones_like(acts),
            q_rope=(cos, cos),
        )


def test_attn_kv_predict_action_runs_the_serving_path(fake_backbone):
    net = _attn_kv_net()
    head = net.action_dit
    head.eval()
    seq = _make_backbone_seq()
    from cosmos_framework.model.generator.action_expert.network import _dit4dit_dense_cross

    feats, _ = net._dit4dit_capture(seq)
    cross, _s = _dit4dit_dense_cross(feats, seq)
    cos, sin = net._dit4dit_action_rope(_make_expert_batch())
    pred = head.predict_action(vl_embeds=cross, q_rope=(cos, sin))
    assert pred.shape == (2, ACT_T, ACTION_DIM) and torch.isfinite(pred).all()


def test_attn_kv_takes_one_backbone_layer_per_cross_block(fake_backbone):
    n_cross = (TINY_HEAD["diffusion_model_cfg"]["num_layers"] + 1) // 2
    taps = list(range(n_cross))
    net = _attn_kv_net(dit4dit_feature_layers=taps)
    feats, _ = net._dit4dit_capture(_make_backbone_seq())
    assert isinstance(feats, list) and len(feats) == n_cross
    assert all(isinstance(kv, tuple) and len(kv) == 2 for kv in feats)
    state = _RECORD["kv_state"]
    for i, li in enumerate(taps):
        assert torch.equal(feats[i][0], state.captured[li][0].squeeze(0))
    out = net._forward_dit4dit(_make_backbone_seq(), _make_expert_batch(), RAW_ACTION_DIM)
    assert torch.isfinite(out["loss_action_dit4dit"])


def test_attn_kv_refuses_a_head_whose_geometry_the_backbone_kv_does_not_fit():
    """The 8 x 128 width arm is this stage's precondition — DiT-B's 12 x 64 cannot attend
    128-wide keys, and the failure has to land here, not in an SDPA shape error."""
    with pytest.raises(AssertionError, match="whole number of"):
        _attn_kv_net(dit4dit_head={**TINY_HEAD, "kv_head_dim": 5})
    with pytest.raises(AssertionError, match="not a multiple of"):
        _attn_kv_net(dit4dit_head={**TINY_HEAD, "kv_num_heads": 3, "kv_head_dim": KV_HEAD_DIM})


def test_attn_kv_refuses_the_knobs_that_only_act_on_hidden_state_kv():
    with pytest.raises(AssertionError, match="no to_k to add a K/V position table"):
        _attn_kv_net(dit4dit_head={**TINY_HEAD, "kv_pos_embed": "learned"})
    with pytest.raises(AssertionError, match="attn_kv' is gen_only"):
        _attn_kv_net(dit4dit_cross_kv_source="gen_und")


def test_cross_kv_stage_is_a_dit4dit_only_knob():
    from cosmos_framework.model.generator.action_expert.config import make_action_expert_config

    with pytest.raises(AssertionError, match="only meaningful with coupling='dit4dit'"):
        make_action_expert_config(coupling="one_way", dit4dit_cross_kv_stage="attn_kv")


def test_head_width_must_match_the_dit_inner_dim():
    """The width arm moves input_embedding_dim and the head geometry together; moving one
    alone used to die inside a matmul with no mention of either."""
    with pytest.raises(AssertionError, match="must equal the DiT inner dim"):
        _tiny_net(dit4dit_head={**TINY_HEAD, "input_embedding_dim": TINY_HEAD["input_embedding_dim"] + 8})


def test_head_geometry_is_free_to_move_as_long_as_the_two_halves_agree(fake_backbone):
    """The width arm (…_wamhead_waver_wide_…) is exactly this: re-cut the head at a
    different heads x head_dim with everything else held. Nothing in the hidden-stage path
    depends on DiT-B's 12 x 64, and this is the check that keeps it that way."""
    wide = {
        **TINY_HEAD,
        "input_embedding_dim": 32,
        "diffusion_model_cfg": {**TINY_HEAD["diffusion_model_cfg"], "num_attention_heads": 2, "attention_head_dim": 16},
    }
    net = _tiny_net(dit4dit_head=wide)
    head = net.action_dit
    assert head.model.inner_dim == 32 and head.query_rope == "none"
    out = net._forward_dit4dit(_make_backbone_seq(), _make_expert_batch(), RAW_ACTION_DIM)
    assert torch.isfinite(out["loss_action_dit4dit"])


def test_dense_actions_mask_reads_raw_action_dim_by_action_sample():
    # pack rows: sample 0 has no action rows, sample 1 has 3; raw_action_dim lists the action-bearing sample only
    from types import SimpleNamespace

    from cosmos_framework.model.generator.action_expert.network import _dit4dit_dense_actions

    batch = SimpleNamespace(
        cu_seqlens_act=torch.tensor([0, 0, 3]), max_seqlen_act=3, tokens=torch.ones(3, 6)
    )
    acts, mask = _dit4dit_dense_actions(batch, [torch.tensor(2)])
    assert not mask[0].any()
    assert mask[1, :3, :2].all() and not mask[1, :, 2:].any()
    # one entry per pack row keeps its per-row meaning
    _, mask_rows = _dit4dit_dense_actions(batch, [torch.tensor(5), torch.tensor(4)])
    assert mask_rows[1, :3, :4].all() and not mask_rows[1, :, 4:].any()
