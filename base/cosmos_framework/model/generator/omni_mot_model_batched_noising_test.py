# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""Throughput patch N1: the batched noising returns bit for bit what the per-item loop of ``_add_noise_to_input``
returned.

Each case runs the loop (``randn`` per item, σ = row * (1 - mask), ``get_interpolation``, cast) and
``_batched_noising`` from the same RNG state, compares every output with ``torch.equal``, and checks that
both leave the generator in the same state (the draws that follow are unchanged).
"""

import pytest
import torch

# RectifiedFlow through omni_mot_model: importing rectified_flow first runs into the loss package's import cycle.
from cosmos_framework.model.generator.omni_mot_model import RectifiedFlow, _batched_noising

DEV = "cuda" if torch.cuda.is_available() else "cpu"
FP32 = {"device": torch.device(DEV), "dtype": torch.float32}
BF16 = {"device": torch.device(DEV), "dtype": torch.bfloat16}


def _flow() -> RectifiedFlow:
    return RectifiedFlow.__new__(RectifiedFlow)  # get_interpolation reads no state


def _loop(flow, x0, rows, masks, gen):
    eps = [torch.randn(x.size(), generator=gen, **FP32) for x in x0]
    sigma = [rows[i] * (1.0 - masks[i]) for i in range(len(x0))]
    xt, vt = flow.get_interpolation(eps, x0, sigma)
    return eps, sigma, [x.to(**BF16) for x in xt], vt


def _rng_state(gen):
    if gen is not None:
        return gen.get_state()
    return torch.cuda.get_rng_state() if DEV == "cuda" else torch.get_rng_state()


def _set_rng_state(gen, state):
    if gen is not None:
        gen.set_state(state)
    elif DEV == "cuda":
        torch.cuda.set_rng_state(state)
    else:
        torch.set_rng_state(state)


def _check(x0, rows, masks, seeded: bool):
    gen = torch.Generator(device=DEV).manual_seed(7) if seeded else None
    if not seeded:
        torch.manual_seed(7)
    flow = _flow()
    start = _rng_state(gen)
    ref = _loop(flow, x0, rows, masks, gen)
    after_ref = _rng_state(gen)
    _set_rng_state(gen, start)
    out = _batched_noising(flow, x0, rows, masks, gen, FP32, BF16, None)
    assert out is not None
    eps, sigma, xt, vt = out
    assert torch.equal(_rng_state(gen), after_ref)
    assert xt.dtype == torch.bfloat16 and xt.shape == (len(x0), *x0[0].shape)
    for name, a, b in (("eps", ref[0], eps), ("sigma", ref[1], sigma), ("xt", ref[2], list(xt)), ("vt", ref[3], vt)):
        assert len(a) == len(b), name
        for i, (u, v) in enumerate(zip(a, b, strict=True)):
            assert u.shape == v.shape and u.dtype == v.dtype, (name, i)
            assert torch.equal(u, v), (name, i)


def _vision(n=6, c=16, t=4, h=10, w=8, x0_dtype=torch.bfloat16):
    g = torch.Generator(device="cpu").manual_seed(0)
    x0 = [torch.randn(c, t, h, w, generator=g).to(device=DEV, dtype=x0_dtype) for _ in range(n)]
    masks = [torch.zeros(t, 1, 1, device=DEV) for _ in range(n)]
    for i in range(0, n, 2):
        masks[i][0] = 1.0  # first latent frame conditioned on every other item
    sigmas = torch.rand(n, 1, generator=g).to(DEV)  # [B,1]: one σ per item
    rows = [sigmas[i].view(-1, 1, 1)[:t] for i in range(n)]
    return x0, rows, masks


@pytest.mark.parametrize("seeded", [True, False])
@pytest.mark.parametrize("x0_dtype", [torch.bfloat16, torch.float32])
def test_vision_matches_loop(seeded, x0_dtype):
    _check(*_vision(x0_dtype=x0_dtype), seeded=seeded)


@pytest.mark.parametrize("seeded", [True, False])
def test_vision_per_frame_sigmas_match_loop(seeded):
    x0, _, masks = _vision(t=4)
    sigmas = torch.rand(len(x0), 5, device=DEV)  # diffusion forcing: [B,T_max], sliced to T
    rows = [sigmas[i].view(-1, 1, 1)[:4] for i in range(len(x0))]
    _check(x0, rows, masks, seeded=seeded)


@pytest.mark.parametrize("seeded", [True, False])
def test_vision_5d_items_match_loop(seeded):
    """The training step's latents are [1,C,T,H,W] per item."""
    x0, rows, masks = _vision()
    _check([x.unsqueeze(0) for x in x0], rows, masks, seeded=seeded)


@pytest.mark.parametrize("seeded", [True, False])
def test_action_matches_loop(seeded):
    n, t, d = 9, 16, 32
    x0 = [torch.randn(t, d, device=DEV, dtype=torch.bfloat16) for _ in range(n)]
    masks = [torch.zeros(t, 1, device=DEV) for _ in range(n)]
    masks[3][:2] = 1.0
    sigmas = torch.rand(n, 1, device=DEV)
    rows = [sigmas[i].view(-1, 1)[:t] for i in range(n)]
    _check(x0, rows, masks, seeded=seeded)


def test_declines_mixed_shapes_and_overridden_interpolation():
    x0, rows, masks = _vision()
    x0[-1] = x0[-1][:, :, :8]
    assert _batched_noising(_flow(), x0, rows, masks, None, FP32, BF16, None) is None
    x0, rows, masks = _vision()
    assert _batched_noising(_flow(), x0, rows[:-1], masks, None, FP32, BF16, None) is None
    assert _batched_noising(_flow(), [], [], [], None, FP32, BF16, None) is None

    class Custom(RectifiedFlow):
        def get_interpolation(self, x_0, x_1, t):
            return super().get_interpolation(x_0, x_1, t)

    assert _batched_noising(Custom.__new__(Custom), x0, rows, masks, None, FP32, BF16, None) is None
