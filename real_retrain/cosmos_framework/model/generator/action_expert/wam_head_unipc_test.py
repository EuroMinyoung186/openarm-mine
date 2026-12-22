# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""Cosmos3 action head, inference_sampler='unipc' (eval-only).

The head must integrate with the scheduler the MoT action expert is served with: upstream's
UniPCSampler wrapper around FlowUniPCMultistepScheduler (sampler shift 1, set_timesteps at the
serving --shift). These tests drive the head's own loop and that wrapper with one velocity field
and require the same answer, check both integrators on a field with a closed-form solution, and
pin the default (Euler) and the guards.
"""

import pytest
import torch

from cosmos_framework.model.generator.action_expert.dit4dit_test import HIDDEN, _tiny_net
from cosmos_framework.model.generator.diffusion.samplers.unipc import UniPCSampler, UniPCSamplerConfig

STEPS = 4
SHIFT = 5.0


def _head_with_field(field, sampler: str):
    """Tiny head whose velocity is field(x, t_bucket) instead of the DiT's: the encoder records the
    actions and timestep it is handed, the decoder returns the field at that point."""
    head = _tiny_net().action_dit
    head.eval()
    head.config.inference_time_schedule = "shift"
    head.config.inference_time_shift = SHIFT
    head.config.inference_sampler = sampler
    assert head.num_inference_timesteps == STEPS
    seen = {"x": [], "t": []}
    enc = head.action_encoder.forward

    def record(actions, timesteps):
        seen["x"].append(actions.clone())
        seen["t"].append(int(timesteps[0]))
        return enc(actions, timesteps)

    head.action_encoder.forward = record
    head.action_decoder.forward = lambda out: field(seen["x"][-1], seen["t"][-1])
    return head, seen


def _field(x, t_bucket):
    return torch.sin(3.0 * x) * (t_bucket / 1000.0) + 0.3 * x - 0.1


def test_head_unipc_matches_the_serving_unipc_sampler():
    head, seen = _head_with_field(_field, "unipc")
    vl = torch.randn(2, 4, HIDDEN)
    torch.manual_seed(5)
    got = head.predict_action(vl_embeds=vl)
    noise = seen["x"][0]
    assert noise.dtype == torch.float32

    sampler = UniPCSampler(cfg=UniPCSamplerConfig(num_train_timesteps=1000, shift=1.0), tensor_kwargs={"device": "cpu"})
    want = sampler(lambda latent, timestep: _field(latent, int(timestep.reshape(-1)[0])), noise, num_steps=STEPS, shift=SHIFT)

    assert seen["t"] == [int(t) for t in sampler_timesteps()]
    assert torch.allclose(got, want, atol=1e-5), (got - want).abs().max()


def test_head_unipc_one_step_matches_the_serving_unipc_sampler():
    # 1-step eval: the adapter sets the head's num_inference_timesteps from --num-steps.
    head, seen = _head_with_field(_field, "unipc")
    head.num_inference_timesteps = 1
    vl = torch.randn(2, 4, HIDDEN)
    torch.manual_seed(5)
    got = head.predict_action(vl_embeds=vl)
    noise = seen["x"][0]
    assert len(seen["t"]) == 1

    sampler = UniPCSampler(cfg=UniPCSamplerConfig(num_train_timesteps=1000, shift=1.0), tensor_kwargs={"device": "cpu"})
    want = sampler(lambda latent, timestep: _field(latent, int(timestep.reshape(-1)[0])), noise, num_steps=1, shift=SHIFT)
    assert torch.allclose(got, want, atol=1e-5), (got - want).abs().max()


def test_head_unipc_matches_serving_dtypes_in_bf16():
    # Serving: fp32 noise/state, the model sees bf16 actions and answers in bf16 (omni_mot_model._get_velocity
    # casts the noisy tokens to the model precision). The head must hand the scheduler the same dtypes.
    head, seen = _head_with_field(lambda x, t: _field(x.float(), t).to(x.dtype), "unipc")
    head.to(torch.bfloat16)
    vl = torch.randn(2, 4, HIDDEN, dtype=torch.bfloat16)
    torch.manual_seed(5)
    got = head.predict_action(vl_embeds=vl)
    assert got.dtype == torch.bfloat16 and all(x.dtype == torch.bfloat16 for x in seen["x"])
    torch.manual_seed(5)
    noise = torch.randn(seen["x"][0].shape)  # the head's fp32 draw, same seed

    sampler = UniPCSampler(cfg=UniPCSamplerConfig(num_train_timesteps=1000, shift=1.0), tensor_kwargs={"device": "cpu"})
    want = sampler(
        lambda latent, timestep: _field(latent.to(torch.bfloat16).float(), int(timestep.reshape(-1)[0])).to(torch.bfloat16),
        noise,
        num_steps=STEPS,
        shift=SHIFT,
    )
    assert torch.equal(got, want.to(torch.bfloat16)), (got.float() - want).abs().max()


def sampler_timesteps():
    from cosmos_framework.model.generator.diffusion.samplers.fm_solvers_unipc import FlowUniPCMultistepScheduler

    sched = FlowUniPCMultistepScheduler(num_train_timesteps=1000, shift=1)
    sched.set_timesteps(STEPS, shift=SHIFT)
    return sched.timesteps


@pytest.mark.parametrize("sampler", ["euler", "unipc"])
def test_both_integrators_are_exact_on_a_constant_field(sampler):
    # dx/dsigma = c from sigma_0 to 0 has the solution x(0) = x(sigma_0) - sigma_0 * c; a first-order
    # step is exact on it and UniPC's x0-prediction is exact at every node, so both must land there.
    def const(x, t):
        return torch.linspace(-1.0, 1.0, x.shape[-1], dtype=x.dtype).expand_as(x)

    head, seen = _head_with_field(const, sampler)
    torch.manual_seed(3)
    got = head.predict_action(vl_embeds=torch.randn(2, 4, HIDDEN))
    sigma_0 = head._inference_time_grid(STEPS)[0]
    want = seen["x"][0] - sigma_0 * const(got, None)
    assert torch.allclose(got, want, atol=1e-5)


def test_default_is_euler_and_unipc_guards():
    head = _tiny_net().action_dit
    head.eval()
    assert head.config.inference_sampler == "euler"
    vl = torch.randn(2, 4, HIDDEN)
    head.config.inference_sampler = "unipc"  # on the default uniform grid
    with pytest.raises(AssertionError, match="inference_time_schedule='shift'"):
        head.predict_action(vl_embeds=vl)
    head.config.inference_sampler = "dpm"
    with pytest.raises(ValueError, match="unknown inference_sampler"):
        head.predict_action(vl_embeds=vl)
