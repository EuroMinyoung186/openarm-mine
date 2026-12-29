# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""CPU tests for fred_selfdistill.py (FRED self-distillation heads, not upstream code)."""

import pytest
import torch
import torch.nn as nn

from cosmos_framework.model.generator.action_expert.fred_selfdistill import (
    FredSelfDistill,
    SelfDistillStudentHead,
    SelfDistillTeacherHead,
    independent_noise_like,
)

D, H, B, K = 16, 32, 8, 24


def _sd(layers=(3,), grad_accum=1, **kw):
    torch.manual_seed(0)
    sd = FredSelfDistill(list(layers), in_dim=D, num_prototypes=K, hidden_dim=H, bottleneck_dim=B, grad_accum=grad_accum, **kw)
    sd.reset_parameters()
    return sd


def test_student_last_layer_matches_torch_weight_norm():
    torch.manual_seed(0)
    s = SelfDistillStudentHead(D, H, B, K)
    ref = nn.utils.weight_norm(nn.Linear(B, K, bias=False))
    with torch.no_grad():
        ref.weight_v.copy_(s.last_v)
        ref.weight_g.copy_(s.last_g)
    x = torch.nn.functional.normalize(torch.randn(5, B), dim=-1)
    w = s.last_g * s.last_v / s.last_v.norm(dim=1, keepdim=True)
    assert torch.allclose(torch.nn.functional.linear(x, w), ref(x), atol=1e-6)


def test_teacher_starts_equal_to_student_and_stays_fp32():
    sd = _sd()
    x = torch.randn(2, 7, D)
    assert torch.allclose(sd.fred_sd_student[0](x).float(), sd.fred_sd_teacher[0](x), atol=1e-5)
    sd.to(torch.bfloat16)
    t = sd.fred_sd_teacher[0]
    assert all(getattr(t, n).dtype == torch.float32 for n in ("w1", "last_v", "last_g", "center"))
    assert sd.fred_sd_student[0].fc1.weight.dtype == torch.bfloat16


def test_teacher_is_not_a_parameter():
    sd = _sd()
    names = [n for n, _ in sd.named_parameters()]
    assert names and all(n.startswith("fred_sd_student.") for n in names)
    assert "fred_sd_teacher.0.center" in dict(sd.named_buffers())


def test_loss_grads_reach_student_only_and_center_and_ema_move():
    sd = _sd(center_momentum=0.9, head_ema_momentum=0.5)
    stu = torch.randn(2, 5, D, requires_grad=True)
    tea = torch.randn(2, 5, D)
    w_before = sd.fred_sd_teacher[0].w1.clone()
    loss, ent = sd([stu], [tea], update=True)
    assert loss.ndim == 0 and torch.isfinite(loss) and len(ent) == 1
    loss.backward()
    assert stu.grad is not None and sd.fred_sd_student[0].fc1.weight.grad is not None
    # center moved by 0.1 x the teacher-logit batch mean
    assert sd.fred_sd_teacher[0].center.abs().sum() > 0
    # head EMA with m=0.5 from an equal start leaves the teacher equal to the (unchanged) student
    assert torch.allclose(sd.fred_sd_teacher[0].w1, w_before)
    with torch.no_grad():
        sd.fred_sd_student[0].fc1.weight.add_(1.0)
    sd([stu.detach()], [tea], update=True)
    assert torch.allclose(sd.fred_sd_teacher[0].w1, w_before + 0.5, atol=1e-5)


def test_no_update_leaves_buffers_alone():
    sd = _sd()
    before = {n: b.clone() for n, b in sd.named_buffers()}
    sd([torch.randn(2, 5, D)], [torch.randn(2, 5, D)], update=False)
    assert all(torch.equal(before[n], b) for n, b in sd.named_buffers())


def test_grad_accum_updates_once_on_the_step_mean():
    sd1, sd2 = _sd(grad_accum=1), _sd(grad_accum=2)
    tea_a, tea_b = torch.randn(2, 5, D), torch.randn(2, 5, D)
    stu = torch.randn(2, 5, D)
    sd2([stu], [tea_a], update=True)
    assert torch.equal(sd2.fred_sd_teacher[0].center, torch.zeros(K))  # first micro-batch: no update yet
    sd2([stu], [tea_b], update=True)
    sd1([torch.cat([stu, stu])], [torch.cat([tea_a, tea_b])], update=True)  # same rows, one micro-batch
    assert torch.allclose(sd1.fred_sd_teacher[0].center, sd2.fred_sd_teacher[0].center, atol=1e-6)


def test_layer_mean_over_multiple_layers():
    sd = _sd(layers=(0, 4, 9))
    stu = [torch.randn(1, 3, D) for _ in range(3)]
    tea = [torch.randn(1, 3, D) for _ in range(3)]
    loss, ent = sd(stu, tea, update=False)
    assert len(ent) == 3 and loss.ndim == 0


def test_rejects_unsorted_layers():
    with pytest.raises(AssertionError):
        FredSelfDistill([5, 2], in_dim=D, num_prototypes=K, hidden_dim=H, bottleneck_dim=B)


def test_teacher_head_ignores_autocast_dtype():
    t = SelfDistillTeacherHead(D, H, B, K)
    assert t(torch.randn(2, 3, D, dtype=torch.bfloat16)).dtype == torch.float32


def test_independent_noise_leaves_the_training_rng_alone():
    torch.manual_seed(0)
    eps = [torch.randn(1, 4, 3, 2, 2), torch.randn(1, 4, 5, 2, 2).to(torch.bfloat16)]
    state = torch.get_rng_state()
    gen = torch.Generator().manual_seed(7)
    draw = independent_noise_like(eps, gen)
    assert torch.equal(torch.get_rng_state(), state), "the training RNG stream must not move"
    assert [d.shape for d in draw] == [e.shape for e in eps] and [d.dtype for d in draw] == [e.dtype for e in eps]
    assert not torch.equal(draw[0], eps[0])
    again = independent_noise_like(eps, torch.Generator().manual_seed(7))
    assert all(torch.equal(a, b) for a, b in zip(draw, again)), "same seed, same draw"
    assert not torch.equal(independent_noise_like(eps, gen)[0], draw[0]), "the generator advances between steps"
