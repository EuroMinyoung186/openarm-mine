# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""Per-layer bidirectional coupling (``coupling='joint'``): the backbone's gen
attention additionally reads the expert's layer-L action K/V while the expert
co-steps one block per backbone layer.

Mechanics (no backbone-loop changes — everything rides the MemoryState hooks):

- ``read_for_layer(L)`` finishes expert block L-1 (its attention needs the
  backbone K/V written at L-1), runs block L's pre-attention projections on the
  resulting hidden state, and returns their K/V as an ``ActionJointMemoryValue``.
- The dispatch shim (``install_capture_shim``) routes that value to
  ``two_way_attention_with_action_kv``: the standard two-way attention with the
  action K/V LSE-merged into the gen (full) part only — und/text queries never
  see action.
- ``write_for_layer(L)`` stores the backbone K/V exactly like the one-way
  capture; ``finalize()`` finishes the last block and applies the output head.

Both sides therefore attend K/V computed from the *same layer's input* — true
joint-attention semantics — and the whole thing is one autograd graph, so the
video loss reaches the expert and the action loss reaches the gen tower.
"""

from dataclasses import dataclass

import torch

from cosmos_framework.data.generator.sequence_packing.runtime import (
    from_mode_splits,
    get_all_seq,
    get_causal_seq,
    get_full_only_seq,
)
from cosmos_framework.model.attention import attention, merge_attentions
from cosmos_framework.model.attention.masks import CausalType
from cosmos_framework.model.generator.action_expert.packing import ActionExpertBatch
from cosmos_framework.model.generator.utils.memory import KVToStore, MemoryState, MemoryValue


@dataclass
class ActionJointMemoryValue(MemoryValue):
    """Expert layer-L action K/V for the backbone's gen attention to merge."""

    action_k: torch.Tensor  # [N_act,num_kv_heads,head_dim] (RoPE + k_norm applied)
    action_v: torch.Tensor  # [N_act,num_kv_heads,head_dim]
    cu_seqlens_act: torch.Tensor  # [B+1] int32 over all samples
    max_seqlen_act: int


def two_way_attention_with_action_kv(
    packed_query_states,
    packed_key_states,
    packed_value_states,
    memory_value: ActionJointMemoryValue,
    packed_key_states_normalized=None,
):
    """``two_way_attention`` with the expert's action K/V LSE-merged into the
    gen (full) part. The causal (und/text) part is untouched."""
    packed_key_normalized = (
        packed_key_states_normalized if packed_key_states_normalized is not None else packed_key_states
    )

    causal_q, causal_q_offsets = get_causal_seq(packed_query_states)
    causal_k, causal_k_offsets = get_causal_seq(packed_key_states)
    causal_v, _ = get_causal_seq(packed_value_states)
    full_q, full_q_offsets = get_full_only_seq(packed_query_states)
    sample_offsets = packed_query_states["sample_offsets"]

    use_dont_care_mask = causal_q_offsets is causal_k_offsets

    causal_res = attention(
        causal_q.unsqueeze(0),
        causal_k.unsqueeze(0),
        causal_v.unsqueeze(0),
        is_causal=True,
        causal_type=CausalType.DontCare if use_dont_care_mask else CausalType.TopLeft,
        cumulative_seqlen_Q=causal_q_offsets,
        cumulative_seqlen_KV=causal_k_offsets,
        max_seqlen_Q=packed_query_states["max_causal_len"],
        max_seqlen_KV=packed_query_states["max_causal_len"],
    )  # [1,N_und,heads,head_dim]
    causal_out = causal_res.squeeze(0).flatten(-2, -1)  # [N_und,heads*head_dim]

    full_res, full_lse = attention(
        full_q.unsqueeze(0),
        get_all_seq(packed_key_normalized).unsqueeze(0),
        get_all_seq(packed_value_states).unsqueeze(0),
        cumulative_seqlen_Q=full_q_offsets,
        cumulative_seqlen_KV=sample_offsets,
        max_seqlen_Q=packed_query_states["max_full_len"],
        max_seqlen_KV=packed_query_states["max_sample_len"],
        return_lse=True,
    )  # [1,N_full,heads,head_dim], [1,N_full,heads]

    action_res, action_lse = attention(
        full_q.unsqueeze(0),
        memory_value.action_k.unsqueeze(0),
        memory_value.action_v.unsqueeze(0),
        cumulative_seqlen_Q=full_q_offsets,
        cumulative_seqlen_KV=memory_value.cu_seqlens_act,
        max_seqlen_Q=packed_query_states["max_full_len"],
        max_seqlen_KV=memory_value.max_seqlen_act,
        return_lse=True,
    )  # [1,N_full,heads,head_dim], [1,N_full,heads]

    merged, _ = merge_attentions(
        outputs=[full_res, action_res], lse_tensors=[full_lse, action_lse], torch_compile=False
    )  # [1,N_full,heads,head_dim]
    full_out = merged.squeeze(0).flatten(-2, -1)  # [N_full,heads*head_dim]

    return from_mode_splits(causal_out, full_out, packed_query_states)


class ActionJointMemoryState(MemoryState):
    """Co-steps the ActionDiT one block per backbone layer (see module docstring).

    Requires ``layer_mapping='identity'`` (one expert block per backbone layer,
    enforced by the config validator)."""

    def __init__(self, action_dit, batch: ActionExpertBatch):
        self.action_dit = action_dit
        self.batch = batch
        self.captured: dict[int, KVToStore] = {}
        self.cu_seqlens_gen: torch.Tensor | None = None
        self.cu_seqlens_und: torch.Tensor | None = None
        self.max_seqlen_gen: int = 0
        self.max_seqlen_und: int = 0
        self._x: torch.Tensor | None = None
        self._t_mod: torch.Tensor | None = None
        self._cos: torch.Tensor | None = None
        self._sin: torch.Tensor | None = None
        self._pending: dict | None = None
        self._pending_layer: int = -1
        self._finalized = False

    def init(self, hidden_states, device) -> None:
        self.captured.clear()
        self.cu_seqlens_und = hidden_states["_causal_seq_offsets"]
        self.cu_seqlens_gen = hidden_states["_full_only_seq_offsets"]
        self.max_seqlen_und = int(hidden_states["max_causal_len"])
        self.max_seqlen_gen = int(hidden_states["max_full_len"])
        batch = self.batch
        self._x, self._t_mod, self._cos, self._sin = self.action_dit.prepare(
            batch.tokens, batch.domain_ids, batch.timesteps, batch.noisy_token_mask, batch.position_ids
        )
        self._pending = None
        self._pending_layer = -1
        self._finalized = False

    def _seq_meta(self) -> dict:
        use_und = self.action_dit.config.cross_kv_source == "gen_und"
        return dict(
            cu_seqlens_act=self.batch.cu_seqlens_act,
            cu_seqlens_gen=self.cu_seqlens_gen,
            cu_seqlens_und=self.cu_seqlens_und if use_und else None,
            max_seqlen_act=self.batch.max_seqlen_act,
            max_seqlen_gen=self.max_seqlen_gen,
            max_seqlen_und=self.max_seqlen_und,
        )

    def _finish_block(self, layer_idx: int) -> None:
        assert self._pending is not None and self._pending_layer == layer_idx
        use_und = self.action_dit.config.cross_kv_source == "gen_und"
        gen_k, gen_v, und_k, und_v = self.captured[layer_idx]
        layer_kv = (gen_k, gen_v, und_k if use_und else None, und_v if use_und else None)
        self._x = self.action_dit.blocks[layer_idx].finish(self._x, self._pending, layer_kv, self._seq_meta())
        self._pending = None

    def read_for_layer(self, layer_idx: int) -> MemoryValue:
        if layer_idx > 0:
            self._finish_block(layer_idx - 1)
        block = self.action_dit.blocks[layer_idx]
        self._pending = block.begin(self._x, self._t_mod, self._cos, self._sin)
        self._pending_layer = layer_idx
        return ActionJointMemoryValue(
            action_k=self._pending["k"],
            action_v=self._pending["v"],
            cu_seqlens_act=self.batch.cu_seqlens_act,
            max_seqlen_act=self.batch.max_seqlen_act,
        )

    def write_for_layer(self, layer_idx: int, kv_to_store: KVToStore) -> None:
        self.captured[layer_idx] = kv_to_store

    def finalize(self) -> torch.Tensor:
        """Finish the last block and return the expert predictions [N_act,action_dim]."""
        assert not self._finalized, "finalize() called twice"
        self._finish_block(len(self.action_dit.blocks) - 1)
        self._finalized = True
        return self.action_dit.head(self._x, self.batch.domain_ids)

    def is_gen_only(self) -> bool:
        return False
