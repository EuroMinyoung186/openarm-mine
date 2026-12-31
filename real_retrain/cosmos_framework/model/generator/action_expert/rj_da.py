"""rj21 12-29 (user: "domain adaptation은 render token을 구분 못하게 하면 될거 같아"): a small discriminator on the RENDER
tokens the action expert reads (the gen V of a few backbone layers, rgb rows already dropped by block_action_rgb) tells real
rollouts (label 1) from their sim twins (label 0: the same robot motion replayed in the reconstructed scene, so the robot
render and the actions are identical and only the rgb domain differs). Its gradient is reversed (x da_lambda, ramped up over
the first 20 % of the run) before it reaches the backbone. da_lambda = 0: the same discriminator on detached features, i.e. a
probe that changes nothing in the model -> the "no DA" runs report the same accuracy number.
Samples without a label (-1: generic sim, unpaired rollouts) take no part.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class _Rev(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


class RenderDomainHead(nn.Module):
    def __init__(self, layers: list[int], dim: int, hidden: int = 256):
        super().__init__()
        self.layers = list(layers)
        self.dim = dim
        self.inp = nn.ModuleList([nn.Linear(dim, hidden) for _ in self.layers])
        self.out = nn.ModuleList([nn.Linear(hidden, 1) for _ in self.layers])

    def init_weights(self):
        with torch.no_grad():
            for m in [*self.inp, *self.out]:
                nn.init.trunc_normal_(m.weight, std=m.in_features**-0.5)
                nn.init.zeros_(m.bias)

    def forward(self, taps: dict, cu: torch.Tensor, labels, lam: float) -> dict:
        """taps: layer -> [N, dim] (all samples' render rows in order), cu: [B+1] row offsets, labels: [B] in {-1,0,1}."""
        cu = cu.long()
        n = cu[1:] - cu[:-1]
        B = n.numel()
        dev = cu.device
        y = torch.full((B,), -1.0, device=dev) if labels is None else torch.as_tensor(labels).reshape(-1).to(dev).float()
        assert y.numel() == B, (y.numel(), B)
        row = torch.repeat_interleave(torch.arange(B, device=dev), n)
        w = (y >= 0).float()
        t = y.clamp(min=0)
        loss = cu.new_zeros((), dtype=torch.float32)
        right = cu.new_zeros((), dtype=torch.float32)
        for k, li in enumerate(self.layers):
            x = taps[li]
            assert x.shape[0] == int(row.numel()), (x.shape, row.numel())
            x = _Rev.apply(x, lam) if lam > 0 else x.detach()
            x = F.layer_norm(x.float(), (self.dim,)).to(self.inp[k].weight.dtype)
            z = self.out[k](F.gelu(self.inp[k](x))).float().squeeze(-1)  # [N]
            ce = F.binary_cross_entropy_with_logits(z, t[row], reduction="none")
            per = torch.zeros(B, device=dev).index_add_(0, row, ce) / n.clamp(min=1)
            loss = loss + (per * w).sum()
            zs = torch.zeros(B, device=dev).index_add_(0, row, z.detach()) / n.clamp(min=1)
            right = right + (((zs > 0).float() == t).float() * w).sum()
        # labelled samples are ~ half of a batch in expectation; a fixed divisor keeps every rank's graph and scale equal
        L = len(self.layers)
        return dict(loss=loss / (L * max(1.0, 0.5 * B)), right=right / L, n=w.sum(), n_real=(w * t).sum())
