# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""Attention for the action expert: per-sample self-attention over action
tokens merged (via LSE, same pattern as ``three_way_attention``) with
cross-attention onto the frozen backbone's captured gen/und K/V.

The backbone never attends to action tokens (one-way coupling), so this module
only computes the action-query side.
"""

import torch

from cosmos_framework.model.attention import attention, merge_attentions


def action_joint_attention(
    q_act: torch.Tensor,
    k_act: torch.Tensor,
    v_act: torch.Tensor,
    gen_k: torch.Tensor,
    gen_v: torch.Tensor,
    und_k: torch.Tensor | None,
    und_v: torch.Tensor | None,
    *,
    cu_seqlens_act: torch.Tensor,
    cu_seqlens_gen: torch.Tensor,
    cu_seqlens_und: torch.Tensor | None,
    max_seqlen_act: int,
    max_seqlen_gen: int,
    max_seqlen_und: int,
    include_self: bool = True,
    include_cross: bool = True,
) -> torch.Tensor:
    """Merged attention output for action queries.

    Args:
        q_act: [1, N_act, H, D] action queries (RoPE applied).
        k_act / v_act: [1, N_act, H_kv, D] action keys/values (RoPE applied).
        gen_k / gen_v: [1, N_gen, H_kv, D] captured backbone gen K/V.
        und_k / und_v: [1, N_und, H_kv, D] captured backbone und K/V, or None
            (cross_kv_source="gen_only").
        cu_seqlens_*: int32 cumulative per-sample lengths for each stream; all
            streams must pack the same samples in the same order.
        max_seqlen_*: max per-sample length of each stream.

    Returns:
        [N_act, H * D] merged attention output.
    """
    # Throughput patch AE5 (UPSTREAM.md): GQA as MHA over the KV heads. The G query heads that share a KV head become
    # G rows per token ([1,N_act,H,D] -> [1,N_act*G,H_kv,D], row t*G+j of KV head h is query head h*G+j). No mask, so
    # every query row is still scored against the same keys with the same per-row math (forward bit-identical), but
    # each attention call runs H_kv heads with G-times-longer queries: a sample's ~33 action rows fill an M tile G
    # times better, K/V are read once per KV head, and the backward writes dK/dV directly instead of summing G
    # per-head partials.
    _, n_act, num_heads, head_dim = q_act.shape
    num_kv_heads = (k_act if k_act is not None else gen_k).shape[2]
    group = num_heads // num_kv_heads
    q_act = (
        q_act.view(n_act, num_kv_heads, group, head_dim)
        .transpose(1, 2)
        .reshape(1, n_act * group, num_kv_heads, head_dim)
    )  # [1,N_act*G,H_kv,D]
    cu_seqlens_q = cu_seqlens_act * group
    max_seqlen_q = max_seqlen_act * group

    outputs, lses = [], []

    # ``include_self`` False (a CROSS block under block_attention='interleaved') drops the
    # action-to-action branch: that block attends the backbone alone. k_act/v_act are None
    # there — the projections that would have produced them are not built.
    if include_self:
        assert k_act is not None and v_act is not None, (
            "action_joint_attention(include_self=True) needs the action's own k/v"
        )
        out_self, lse_self = attention(
            q_act,
            k_act,
            v_act,
            cumulative_seqlen_Q=cu_seqlens_q,
            cumulative_seqlen_KV=cu_seqlens_act,
            max_seqlen_Q=max_seqlen_q,
            max_seqlen_KV=max_seqlen_act,
            return_lse=True,
        )  # [1,N_act*G,H_kv,D], [1,N_act*G,H_kv]
        outputs.append(out_self)
        lses.append(lse_self)

    # ``include_cross`` False (a self block under block_attention='interleaved') skips the
    # backbone entirely: that block only mixes the action rows with each other.
    if include_cross:
        out_gen, lse_gen = attention(
            q_act,
            gen_k,
            gen_v,
            cumulative_seqlen_Q=cu_seqlens_q,
            cumulative_seqlen_KV=cu_seqlens_gen,
            max_seqlen_Q=max_seqlen_q,
            max_seqlen_KV=max_seqlen_gen,
            return_lse=True,
        )  # [1,N_act*G,H_kv,D], [1,N_act*G,H_kv]
        outputs.append(out_gen)
        lses.append(lse_gen)

    if include_cross and und_k is not None:
        assert und_v is not None and cu_seqlens_und is not None
        out_und, lse_und = attention(
            q_act,
            und_k,
            und_v,
            cumulative_seqlen_Q=cu_seqlens_q,
            cumulative_seqlen_KV=cu_seqlens_und,
            max_seqlen_Q=max_seqlen_q,
            max_seqlen_KV=max_seqlen_und,
            return_lse=True,
        )  # [1,N_act*G,H_kv,D], [1,N_act*G,H_kv]
        outputs.append(out_und)
        lses.append(lse_und)

    # Assert on the FLAGS, not on ``outputs``: dynamo evaluates the truthiness of a list of
    # tensors by trying to build a fake scalar tensor from it, which fails to compile
    # (caught by test_one_way_expert_forward_under_torch_compile). The flags are plain
    # Python bools, so the same precondition costs nothing at trace time.
    assert include_self or include_cross, (
        "action_joint_attention was asked for neither the self nor the cross branch"
    )
    if len(outputs) == 1:
        # One branch only: the LSE merge is the identity there, and skipping it keeps a
        # self-only or cross-only block on exactly the path a plain attention would take.
        merged = outputs[0]  # [1,N_act*G,H_kv,D]
    else:
        merged, _ = merge_attentions(outputs=outputs, lse_tensors=lses, torch_compile=False)  # [1,N_act*G,H_kv,D]
    # Back to head order h*G+j per token (AE5).
    return merged.view(n_act, group, num_kv_heads, head_dim).transpose(1, 2).reshape(n_act, num_heads * head_dim)
