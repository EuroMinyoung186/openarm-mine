# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.
"""
rgb block for the OpenArm Cosmos Policy (CP_BLOCK_RGB=1) -- 2026-12-27.

The counterpart of ``block_action_rgb`` in the RLDX-2 render runs (`oursie`): the action may not read the rgb. There the
action expert skips the rgb rows of the backbone's keys/values; here everything is one sequence of 9 latent frames,

    0 blank | 1 proprio | 2 rgb | 3 render | 4 action | 5 future proprio | 6 future rgb | 7 future render | 8 value

so the rule is applied in the self-attention of every DiT block:
  * the non-image frames (0, 1, 4, 5, 8) attend to everything except the rgb frames 2 and 6. All of them, not only the
    action, because the action reads the others and would get the rgb through them after one more block.
  * the image frames (2, 3, 6, 7) attend to everything, as before. The render has no objects in it, so where the object is
    reaches the action only as rgb -> render -> action, which is what the RLDX-2 runs do too.

No attention mask: two calls with fewer keys / queries give the same result and keep the fast attention kernels.
"""

from __future__ import annotations

import os

import torch

FRAMES, RGB = 9, (2, 6)
RGB_BLOCK_INFO = "latent frames 0,1,4,5,8 (blank, proprio, action, future proprio, value) do not read frames 2,6 (rgb)"
LAYOUT = {"current_proprio": 1, "current_image": 2, "current_image2": 3, "action": 4, "future_proprio": 5,
          "future_image": 6, "future_image2": 7, "value": 8}  # fmt: skip


def block_rgb_enabled() -> bool:
    return os.environ.get("CP_BLOCK_RGB", "0") == "1"


def allowed_mask(n: int, device=None) -> torch.Tensor:
    """[S, S] bool, query x key, n tokens per latent frame. Reference only (used by the check)."""
    m = torch.ones(FRAMES, FRAMES, dtype=torch.bool, device=device)
    for q in (0, 1, 4, 5, 8):
        m[q, list(RGB)] = False
    return m.repeat_interleave(n, 0).repeat_interleave(n, 1)


def rgb_blocked(attention):
    """Wrap ``attention(q, k, v)`` ([B, S, H, D], S = 9 frames x n tokens) with the rule above."""

    def attn(q, k, v):
        n, r = divmod(q.shape[1], FRAMES)
        assert r == 0 and k.shape[1] == q.shape[1], f"rgb block expects {FRAMES} latent frames, got {tuple(q.shape)}"

        def cut(x, *spans):
            return torch.cat([x[:, a * n : b * n] for a, b in spans], dim=1)

        other = attention(cut(q, (0, 2), (4, 6), (8, 9)), cut(k, (0, 2), (3, 6), (7, 9)), cut(v, (0, 2), (3, 6), (7, 9)))
        image = attention(cut(q, (2, 4), (6, 8)), k, v)
        # back to the order 0 1 | 2 3 | 4 5 | 6 7 | 8
        return torch.cat(
            [other[:, : 2 * n], image[:, : 2 * n], other[:, 2 * n : 4 * n], image[:, 2 * n :], other[:, 4 * n :]], dim=1
        )

    attn.rgb_blocked = True
    return attn


def _self_attn_ops(net):
    for blk in net.blocks.children():
        yield getattr(blk, "_checkpoint_wrapped_module", blk).self_attn.attn_op


def install_rgb_block(net) -> int:
    n = 0
    for op in _self_attn_ops(net):
        assert hasattr(op, "local_attn"), f"rgb block needs the minimal_a2a attention backend, got {type(op)}"
        if not getattr(op.local_attn, "rgb_blocked", False):
            op.local_attn = rgb_blocked(op.local_attn)
        n += 1
    assert n > 0
    return n


def check_rgb_block(net, device, dtype) -> str:
    """Every self-attention has the block, and its output equals plain attention with an explicit mask."""
    ops = list(_self_attn_ops(net))
    assert ops and all(getattr(op.local_attn, "rgb_blocked", False) for op in ops), "a self-attention has no rgb block"
    g = torch.Generator(device=device).manual_seed(0)
    n = 196
    q, k, v = (torch.randn(1, FRAMES * n, 4, 64, device=device, dtype=dtype, generator=g) for _ in range(3))
    with torch.no_grad():
        out = ops[0].local_attn(q, k, v).float()
        ref = torch.nn.functional.scaled_dot_product_attention(
            *(x.float().transpose(1, 2) for x in (q, k, v)), attn_mask=allowed_mask(n, device)
        ).transpose(1, 2)
        k2, v2 = k.clone(), v.clone()
        for f in RGB:  # other rgb content: the non-image frames must not move at all
            k2[:, f * n : (f + 1) * n] = torch.randn_like(k2[:, : n])
            v2[:, f * n : (f + 1) * n] = torch.randn_like(v2[:, : n])
        out2 = ops[0].local_attn(q, k2, v2).float()
    std = float(ref.std())
    err = float((out - ref).abs().mean()) / std
    move = (out2 - out).abs().amax((0, 2, 3)).view(FRAMES, n).amax(1)
    side = [float(move[f]) for f in (0, 1, 4, 5, 8)]
    img = [float(move[f]) for f in (2, 3, 6, 7)]
    assert err < 0.1, f"rgb block differs from the masked attention: {err}"
    assert max(side) < 1e-3 * std < min(img), f"rgb still reaches the action side: {side} {img}"
    return f"rgb block check OK: {len(ops)} layers, mean error vs masked attention {err:.1e} std, new rgb moves the action side by {max(side):.1e}, the images by {min(img):.1e}"


def check_layout(batch: dict) -> None:
    for name, want in LAYOUT.items():
        got = torch.as_tensor(batch[f"{name}_latent_idx"]).unique().tolist()
        assert got == [want], f"{name} is at latent frame {got}, the rgb block assumes {want}"
