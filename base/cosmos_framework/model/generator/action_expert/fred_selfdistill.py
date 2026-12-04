# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""FRED self-distillation on the Cosmos3 backbone (not upstream code).

Port of ``fred/model/modules/self_distill.py`` + ``fred/model/wam/fred_model.py::_compute_sd_loss``.
Per distilled backbone layer L:

    student logits = head_L(h_student[L] future tokens) / tau_s            (grad on)
    teacher probs  = softmax((head_L^EMA(h_teacher[L] future tokens) - center_L) / tau_t)   (no grad)
    L_sd(L)        = CE(teacher probs, student logits), mean over future tokens
    L_sd           = mean over the distilled layers

h_student = the live net's sigma=1 forward (future latents = eps), h_teacher = net_ema's forward with
future latents = (1 - sigma_t) * x0 + sigma_t * eps, same eps (staged by the model).

Differences from the FRED module, all about FSDP2:
- The student head's last layer is a weight-normalised linear written out as two parameters (v, g)
  instead of ``nn.utils.weight_norm`` (a forward-pre-hook parametrisation that does not compose with
  sharded DTensor parameters). Same math: W = g * v / ||v||_row, g initialised to 1.
- The teacher heads hold their weights as fp32 BUFFERS, not parameters. FSDP2 all-gathers a unit's
  parameters into one buffer and refuses mixed dtypes, and the net is bf16; buffers are not sharded,
  so the teacher stays fp32 (its EMA increments, (1-m) = 4e-3, would underflow in bf16) and is
  replicated on every rank (~56 MB per layer). The EMA update reads the student's full tensors.
- Center and head-EMA updates fire once per optimizer step: ``grad_accum`` micro-batches are
  averaged first (``MicroBatchMeanAccumulator``), as in FRED.
"""

from __future__ import annotations

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

_MLP_NAMES = ("w1", "b1", "w2", "b2", "w3", "b3", "last_v", "last_g")


def _full(t: torch.Tensor) -> torch.Tensor:
    """Full (unsharded) value of a parameter that may be an FSDP2 DTensor shard."""
    return t.full_tensor() if hasattr(t, "full_tensor") else t


class SelfDistillStudentHead(nn.Module):
    """in -> 2048 -> GELU -> 2048 -> GELU -> 256, L2-normalised, then weight-normalised 256 -> K (no bias)."""

    def __init__(self, in_dim: int, hidden_dim: int, bottleneck_dim: int, out_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, bottleneck_dim)
        self.last_v = nn.Parameter(torch.empty(out_dim, bottleneck_dim))
        self.last_g = nn.Parameter(torch.empty(out_dim, 1))
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        for fc in (self.fc1, self.fc2, self.fc3):
            nn.init.trunc_normal_(fc.weight, std=0.02)
            nn.init.zeros_(fc.bias)
        nn.init.trunc_normal_(self.last_v, std=0.02)
        self.last_g.fill_(1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.fc1.weight.dtype)
        x = F.gelu(self.fc1(x))
        x = F.gelu(self.fc2(x))
        x = F.normalize(self.fc3(x), dim=-1, p=2)
        w = self.last_g * self.last_v / self.last_v.norm(dim=1, keepdim=True)
        return F.linear(x, w)

    def full_weights(self) -> dict[str, torch.Tensor]:
        """Unsharded weights in the teacher's naming (an all-gather under FSDP2)."""
        return dict(
            w1=_full(self.fc1.weight), b1=_full(self.fc1.bias),
            w2=_full(self.fc2.weight), b2=_full(self.fc2.bias),
            w3=_full(self.fc3.weight), b3=_full(self.fc3.bias),
            last_v=_full(self.last_v), last_g=_full(self.last_g),
        )


class SelfDistillTeacherHead(nn.Module):
    """EMA copy of a student head plus the center of its logits. fp32 buffers only (see module doc)."""

    def __init__(self, in_dim: int, hidden_dim: int, bottleneck_dim: int, out_dim: int):
        super().__init__()
        shapes = dict(
            w1=(hidden_dim, in_dim), b1=(hidden_dim,), w2=(hidden_dim, hidden_dim), b2=(hidden_dim,),
            w3=(bottleneck_dim, hidden_dim), b3=(bottleneck_dim,), last_v=(out_dim, bottleneck_dim), last_g=(out_dim, 1),
        )
        for name, shape in shapes.items():
            self.register_buffer(name, torch.zeros(shape, dtype=torch.float32), persistent=True)
        self.register_buffer("center", torch.zeros(out_dim, dtype=torch.float32), persistent=True)

    def _apply(self, fn, recurse=True):
        # A whole-model .to(bf16) must not demote the EMA weights or the center.
        super()._apply(fn, recurse)
        for name in _MLP_NAMES + ("center",):
            buf = getattr(self, name)
            if buf.is_floating_point() and buf.dtype != torch.float32:
                setattr(self, name, buf.float())
        return self

    @torch.no_grad()
    def init_from(self, student: SelfDistillStudentHead) -> None:
        for name, value in student.full_weights().items():
            getattr(self, name).copy_(value.float())

    @torch.no_grad()
    def ema_update(self, student: SelfDistillStudentHead, m: float) -> None:
        for name, value in student.full_weights().items():
            getattr(self, name).mul_(m).add_(value.detach().float(), alpha=1.0 - m)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float()
        x = F.gelu(F.linear(x, self.w1, self.b1))
        x = F.gelu(F.linear(x, self.w2, self.b2))
        x = F.normalize(F.linear(x, self.w3, self.b3), dim=-1, p=2)
        w = self.last_g * self.last_v / self.last_v.norm(dim=1, keepdim=True)
        return F.linear(x, w)


def independent_noise_like(tensors: list[torch.Tensor], generator: torch.Generator) -> list[torch.Tensor]:
    """Standard-normal tensors shaped and typed like ``tensors``, drawn from ``generator`` alone.

    The self-distillation pair's noise: FRED draws its sigma-1 extraction noise apart from the flow-matching noise
    (and gives the teacher the same draw). Drawing from a generator of its own leaves the training RNG stream exactly
    as it is with FRED off."""
    return [
        torch.randn(t.shape, generator=generator, device=t.device, dtype=torch.float32).to(t.dtype) for t in tensors
    ]


class MicroBatchMeanAccumulator:
    """Mean over the micro-batches of one optimizer step (FRED's, verbatim semantics)."""

    def __init__(self) -> None:
        self.reset()

    def add(self, mean: torch.Tensor, rows: int) -> None:
        assert rows > 0, f"rows must be > 0, got {rows}"
        assert self._rows in (None, rows), f"unequal micro-batch sizes within one optimizer step ({self._rows} vs {rows})"
        self._rows = rows
        self._sum = mean if self._sum is None else self._sum + mean
        self._n += 1

    def pop(self) -> torch.Tensor:
        assert self._n > 0, "nothing accumulated"
        out = self._sum / self._n if self._n > 1 else self._sum
        self.reset()
        return out

    def reset(self) -> None:
        self._sum = None
        self._n = 0
        self._rows = None


class FredSelfDistill(nn.Module):
    """One student/teacher head pair per distilled backbone layer.

    ``layers`` are backbone layer indices; heads are keyed by position in that list. Parameter names
    carry ``fred_sd_student`` (the optimizer key that selects them) and never ``action_dit`` (the
    optimizer, the 5x lr rule and the frozen-backbone rule all match that substring).
    """

    def __init__(
        self,
        layers: list[int],
        in_dim: int,
        num_prototypes: int = 4096,
        hidden_dim: int = 2048,
        bottleneck_dim: int = 256,
        tau_student: float = 0.1,
        tau_teacher: float = 0.04,
        center_momentum: float = 0.9,
        head_ema_momentum: float = 0.996,
        grad_accum: int = 1,
    ):
        super().__init__()
        assert len(layers) >= 1 and list(layers) == sorted(set(layers)), f"layers must be sorted and unique: {layers}"
        self.layers = [int(x) for x in layers]
        self.tau_student = float(tau_student)
        self.tau_teacher = float(tau_teacher)
        self.center_momentum = float(center_momentum)
        self.head_ema_momentum = float(head_ema_momentum)
        self.grad_accum = int(grad_accum)
        assert self.grad_accum >= 1
        dims = (in_dim, hidden_dim, bottleneck_dim, num_prototypes)
        self.fred_sd_student = nn.ModuleList([SelfDistillStudentHead(*dims) for _ in self.layers])
        self.fred_sd_teacher = nn.ModuleList([SelfDistillTeacherHead(*dims) for _ in self.layers])
        self._acc = [MicroBatchMeanAccumulator() for _ in self.layers]
        self._micro = 0

    @torch.no_grad()
    def reset_parameters(self) -> None:
        """Fresh init (after a meta-device build): student random, teacher := student, center 0."""
        for s, t in zip(self.fred_sd_student, self.fred_sd_teacher):
            s.reset_parameters()
            t.init_from(s)
            t.center.zero_()
        for acc in self._acc:
            acc.reset()
        self._micro = 0

    def num_student_params(self) -> int:
        return sum(p.numel() for p in self.fred_sd_student.parameters())

    def forward(
        self, student_feats: list[torch.Tensor], teacher_feats: list[torch.Tensor], update: bool
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """student_feats / teacher_feats: one [B, S, D] tensor per distilled layer (future tokens).

        Returns (L_sd averaged over layers, per-layer teacher entropy). ``update`` = training step
        (center + head EMA advance); False leaves every buffer untouched.
        """
        assert len(student_feats) == len(self.layers) == len(teacher_feats)
        self._micro += 1 if update else 0
        step_end = update and self._micro == self.grad_accum
        assert self._micro <= self.grad_accum, (
            f"[FRED-SD] {self._micro} micro-batches in one optimizer step but grad_accum={self.grad_accum}"
        )
        losses, entropies = [], []
        for i, (s_head, t_head) in enumerate(zip(self.fred_sd_student, self.fred_sd_teacher)):
            stu, tea = student_feats[i], teacher_feats[i]
            assert stu.shape == tea.shape, f"[FRED-SD] layer {self.layers[i]}: student {tuple(stu.shape)} vs teacher {tuple(tea.shape)}"
            student_logits = s_head(stu).float() / self.tau_student
            with torch.no_grad():
                teacher_logits = t_head(tea)
                teacher_probs = torch.softmax((teacher_logits - t_head.center) / self.tau_teacher, dim=-1)
                if update:
                    rows = int(teacher_logits.shape[0] * teacher_logits.shape[1])
                    self._acc[i].add(teacher_logits.mean(dim=(0, 1)).float(), rows=rows)
                    if step_end:
                        batch_mean = self._acc[i].pop()
                        if dist.is_available() and dist.is_initialized():
                            dist.all_reduce(batch_mean)
                            batch_mean = batch_mean / dist.get_world_size()
                        t_head.center.mul_(self.center_momentum).add_(batch_mean, alpha=1.0 - self.center_momentum)
            losses.append(-(teacher_probs * torch.log_softmax(student_logits, dim=-1)).sum(-1).mean())
            entropies.append((-(teacher_probs * (teacher_probs + 1e-9).log()).sum(-1).mean()).detach())
        if step_end:
            # FRED order: the head EMA reads the student weights of the step that is about to be
            # updated (this forward's weights), after the center has moved.
            with torch.no_grad():
                for s_head, t_head in zip(self.fred_sd_student, self.fred_sd_teacher):
                    t_head.ema_update(s_head, self.head_ema_momentum)
            self._micro = 0
        return torch.stack(losses).mean(), entropies
