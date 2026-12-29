# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""CPU tests for ``action_expert.capture_sigma_future`` — the one_way extraction forward.

Serving on the ``--action-prefill-steps`` path always takes the capture at sigma 1
(``prefill_backbone_kv(stamp_future_sigma=1.0)``), while training took it from the
video forward at whatever sigma the scheduler drew. These tests pin the fix: the
capture the expert reads comes from a SEPARATE forward whose future latents are pure
noise, the video forward no longer overwrites it, and a frozen backbone runs the
extraction forward ALONE (the video pass is dead compute there).

The harness is dit4dit_test's — a fake backbone whose layers are real modules, so the
capture shim and the MemoryState behave exactly as they do at scale. Two things are
stubbed because these tests are about the forward STRUCTURE, not about arithmetic:
packing (``forward`` splits the pack itself; we supply both halves), and the ActionDiT
(its varlen cross-attention has no CPU backend). What is NOT stubbed is everything the
change actually touches — which backbone forwards run, on which pack, with which
MemoryState, and what lands in the capture.
"""

import pytest
import torch
from torch import nn

from cosmos_framework.model.generator.action_expert import network as network_mod
from cosmos_framework.model.generator.action_expert.config import make_action_expert_config
from cosmos_framework.model.generator.action_expert.dit4dit_test import (  # noqa: F401 (fixture)
    HIDDEN,
    N_LAYERS,
    NOISY_FRAMES,
    COND_FRAME,
    ACTION_DIM,
    _make_backbone_seq,
    _make_expert_batch,
    _tiny_net,
    fake_backbone,
)

# The fake backbone's attention geometry — the one_way build asserts the expert matches it.
BACKBONE_HEADS, BACKBONE_KV_HEADS, BACKBONE_HEAD_DIM = 4, 2, HIDDEN // 4


class _StubActionDiT(nn.Module):
    """Stands in for the real ActionDiT: records the capture it was handed and returns a
    correctly shaped prediction. The expert's own math is covered by action_expert_test
    (GPU); here it would only drag in an attention backend CPU does not have."""

    def __init__(self, action_dim: int):
        super().__init__()
        self.norm_out = nn.LayerNorm(action_dim)
        self.seen_captures: list = []

    def forward(self, *, action_tokens, capture, **_):
        self.seen_captures.append(capture)
        return torch.zeros_like(action_tokens)


def _one_way_net(**overrides):
    cfg = dict(
        coupling="one_way",
        init="scratch",
        action_dim=ACTION_DIM,
        hidden_size=16,
        intermediate_size=32,
        num_layers=N_LAYERS,
        layer_mapping="identity",
        num_attention_heads=BACKBONE_HEADS,
        num_key_value_heads=BACKBONE_KV_HEADS,
        head_dim=BACKBONE_HEAD_DIM,
        dit4dit_head=None,
    )
    cfg.update(overrides)
    net = _tiny_net(**cfg)
    net.action_dit = _StubActionDiT(ACTION_DIM)
    return net


@pytest.fixture()
def stub_packing(monkeypatch):
    """``forward`` splits the pack itself; these tests supply both halves directly."""
    batch = _make_expert_batch(noisy=True)
    monkeypatch.setattr(network_mod, "build_action_expert_batch", lambda seq: batch)
    monkeypatch.setattr(network_mod, "strip_action_tokens", lambda seq: seq)
    return batch


def _seq_with_action():
    seq = _make_backbone_seq()
    # `has_action` only reads .action.tokens; stub_packing supplies the real batch.
    seq.action = _make_expert_batch(noisy=True)
    return seq


# ---------------------------------------------------------------------------
# config validation
# ---------------------------------------------------------------------------


def test_capture_sigma_future_defaults_off_and_validates():
    assert make_action_expert_config().capture_sigma_future is None
    assert make_action_expert_config(capture_sigma_future=1.0).capture_sigma_future == 1.0
    # Only sigma 1 is implemented — _stamp_future_noise injects fresh randn unconditionally.
    with pytest.raises(AssertionError, match="only 1.0 is implemented"):
        make_action_expert_config(capture_sigma_future=0.5)
    # dit4dit already runs an extraction forward; joint has no single capture to re-take.
    with pytest.raises(AssertionError, match="one_way extraction forward"):
        make_action_expert_config(coupling="joint", layer_mapping="identity", capture_sigma_future=1.0)


def test_capture_grad_defaults_off_and_validates():
    assert make_action_expert_config().capture_grad is False
    assert make_action_expert_config(capture_sigma_future=1.0, capture_grad=True).capture_grad is True
    # it is the gradient through the extraction forward, so that forward has to exist
    with pytest.raises(AssertionError, match="set capture_sigma_future"):
        make_action_expert_config(capture_grad=True)
    # sending the action loss into the backbone contradicts both ways of keeping it out
    with pytest.raises(AssertionError, match="contradicts it"):
        make_action_expert_config(capture_sigma_future=1.0, capture_grad=True, detach_backbone_kv=True)
    with pytest.raises(AssertionError, match="contradicts it"):
        make_action_expert_config(capture_sigma_future=1.0, capture_grad=True, train_backbone=False)


# ---------------------------------------------------------------------------
# forward structure
# ---------------------------------------------------------------------------


def test_off_by_default_runs_one_forward_and_captures_the_scheduler_sigma(fake_backbone, stub_packing):
    seq = _seq_with_action()
    _one_way_net().forward(seq)
    assert fake_backbone["n_calls"] == 1, "legacy path: the capture rides the video forward"
    assert fake_backbone["packs"][0] is seq, "the pack must reach the backbone untouched"


def test_a_shallow_expert_captures_only_the_layers_it_reads(fake_backbone, stub_packing):
    """num_layers below the backbone depth: the capture keeps layers 0..num_layers-1, not the unread deepest ones."""
    net = _one_way_net(num_layers=N_LAYERS - 1)
    net.forward(_seq_with_action())
    assert sorted(net.action_dit.seen_captures[0].captured) == list(range(N_LAYERS - 1))


def test_extraction_forward_runs_first_and_noises_the_future_at_sigma_one(fake_backbone, stub_packing):
    seq = _seq_with_action()
    _one_way_net(capture_sigma_future=1.0).forward(seq)

    assert fake_backbone["n_calls"] == 2, "expected extraction forward (a) + video forward (b)"
    va = fake_backbone["packs"][0]  # (a) runs first, so its activations free before (b)
    for orig, used in zip(seq.vision.tokens, va.vision.tokens):
        assert torch.equal(orig[:, :, COND_FRAME], used[:, :, COND_FRAME]), "cond frame must stay clean"
        for f in NOISY_FRAMES:
            assert not torch.equal(orig[:, :, f], used[:, :, f]), "future frame must be replaced by noise"
    # sigma 1 stamped as sigma / timestep_scale — the value the packer would have written,
    # and the value prefill_backbone_kv(stamp_future_sigma=1.0) stamps at serve time.
    assert torch.allclose(va.vision.timesteps, torch.full_like(va.vision.timesteps, 1000.0))
    # (b) sees the untouched pack: the video loss keeps its own sigma.
    assert fake_backbone["packs"][1] is seq


def test_video_forward_does_not_overwrite_the_extracted_capture(fake_backbone, stub_packing):
    """(b) must run with ``memory=None``. Passing the capture again would refill it with
    the scheduler-sigma K/V and silently undo the whole point of (a)."""
    seq = _seq_with_action()
    net = _one_way_net(capture_sigma_future=1.0)

    seen = []
    real_forward = network_mod.Cosmos3VFMNetwork.forward

    def recording(self, packed_seq, memory=None):
        seen.append(memory)
        return real_forward(self, packed_seq, memory=memory)

    network_mod.Cosmos3VFMNetwork.forward = recording
    try:
        net.forward(seq)
    finally:
        network_mod.Cosmos3VFMNetwork.forward = real_forward

    assert len(seen) == 2
    assert seen[0] is not None, "(a) must fill the capture"
    assert seen[1] is None, "(b) must not touch it"


def test_extracted_capture_differs_from_the_scheduler_sigma_capture(fake_backbone, stub_packing):
    """The whole hypothesis in one assertion: the K/V the expert reads under
    capture_sigma_future are NOT the ones it read before."""
    seq = _seq_with_action()

    torch.manual_seed(0)
    _one_way_net().forward(seq)
    legacy = {k: v[0].clone() for k, v in fake_backbone["kv_state"].captured.items()}

    torch.manual_seed(0)
    _one_way_net(capture_sigma_future=1.0).forward(seq)
    extracted = {k: v[0].clone() for k, v in fake_backbone["kv_state"].captured.items()}

    assert set(legacy) == set(extracted)
    assert any(not torch.allclose(legacy[k], extracted[k]) for k in legacy), (
        "capture is identical with and without the extraction forward — (a) did not take effect"
    )


def test_frozen_backbone_runs_only_the_extraction_forward(fake_backbone, stub_packing):
    """With train_backbone=False the video forward reaches no parameter, and it is a FULL
    backbone pass — roughly half the step. It must be skipped, leaving a correctly shaped
    zero placeholder and the flag that makes the model neutralize the vision loss."""
    seq = _seq_with_action()
    out = _one_way_net(capture_sigma_future=1.0, train_backbone=False).forward(seq)

    assert fake_backbone["n_calls"] == 1, "frozen backbone must run the extraction forward only"
    assert out["video_forward_skipped"] is True
    assert len(out["preds_vision"]) == len(seq.vision.tokens)
    for pred, tok in zip(out["preds_vision"], seq.vision.tokens):
        assert pred.shape == tok.shape and float(pred.abs().sum()) == 0.0
    assert out["preds_action"] is not None


def test_frozen_backbone_without_extraction_still_runs_the_video_forward(fake_backbone, stub_packing):
    """The skip is tied to (a) existing, not to the freeze: without capture_sigma_future
    the video forward IS where the capture comes from, so it cannot be skipped."""
    _one_way_net(train_backbone=False).forward(_seq_with_action())
    assert fake_backbone["n_calls"] == 1


def _captured_tensors(net):
    """The gen-stream K/V of every captured layer (the und stream may be constant in the fake backbone)."""
    capture = net.action_dit.seen_captures[-1]
    return [t for kv in capture.captured.values() for t in kv[:2] if t is not None]


def test_extraction_capture_is_detached_by_default(fake_backbone, stub_packing):
    """Default: (a) runs under no_grad, so the K/V the expert reads carry no graph and the action loss stops at the
    expert."""
    net = _one_way_net(capture_sigma_future=1.0)
    net.forward(_seq_with_action())
    tensors = _captured_tensors(net)
    assert tensors and not any(t.requires_grad for t in tensors)


def test_capture_grad_keeps_the_extraction_capture_in_the_graph(fake_backbone, stub_packing):
    """capture_grad: (a) runs with grad and is not detached, so a loss on the capture reaches backbone parameters;
    the forward structure is unchanged ((a) on the sigma-1 pack first, then (b) on the untouched pack)."""
    seq = _seq_with_action()
    net = _one_way_net(capture_sigma_future=1.0, capture_grad=True)
    net.forward(seq)
    assert fake_backbone["n_calls"] == 2 and fake_backbone["packs"][1] is seq
    tensors = _captured_tensors(net)
    assert tensors and all(t.requires_grad for t in tensors)
    sum(t.float().sum() for t in tensors).backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in net.parameters() if p.requires_grad), (
        "no backbone parameter received a gradient through the capture"
    )


def test_extraction_forward_also_runs_on_a_rank_without_action_rows(fake_backbone):
    # FSDP all-gathers each layer's parameters per forward, so a rank with no action rows must run (a) too.
    seq = _make_backbone_seq()
    seq.action = None
    out = _one_way_net(capture_sigma_future=1.0).forward(seq)
    assert fake_backbone["n_calls"] == 2, "a rank without action rows skipped the extraction forward"
    assert out["preds_action"][0].shape == (1, 1)
    assert float(out["preds_action"][0].abs().sum()) == 0.0
