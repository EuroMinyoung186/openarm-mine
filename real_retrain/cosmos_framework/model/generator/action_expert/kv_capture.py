# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""Per-layer backbone K/V capture for the external action expert.

The frozen backbone already returns ``kv_to_store = (gen_k, gen_v, und_k,
und_v)`` from every ``PackedAttentionMoT.forward`` when a ``memory_value`` is
present (``unified_mot.py``), and ``_impl_forward`` writes it back through
``MemoryState.write_for_layer`` — all outside the compile boundary.  We reuse
that path unchanged:

- ``KVCaptureMemoryState`` is a trivial ``MemoryState`` that collects the
  per-layer tuples (RoPE and QK-norm already applied, exactly what the action
  expert's cross-attention needs).
- ``install_capture_shim`` wraps each layer's ``dispatch_attention_fn`` so the
  marker ``MemoryValue`` never reaches the base ``dispatch_attention`` (which
  asserts ``memory_value is None``); attention math is untouched and outputs
  are bit-identical to a plain forward (verified by the milestone-1 spike and
  ``action_expert_test.py``).

Not compatible with context-parallel dispatch wrappers; the action recipes run
without CP (``context_parallel_shard_degree=1``).

Visibility window (``ActionExpertConfig.visible_video_latents``): a capture built with
``hidden_index`` (:func:`hidden_video_latent_index`) drops those gen-stream tokens from every
layer's K/V as it is written and recomputes the per-sample gen offsets, so the action queries
attend only the first N video latents of each clip while the backbone forward itself is
untouched. Text rides the und stream and is never dropped.
"""

from dataclasses import dataclass

import torch

from cosmos_framework.data.generator.sequence_packing.types import PackedSequence
from cosmos_framework.model.generator.mot.attention import dispatch_attention
from cosmos_framework.model.generator.utils.memory import KVToStore, MemoryState, MemoryValue


@dataclass
class KVCaptureMemoryValue(MemoryValue):
    """Marker value: its presence makes PackedAttentionMoT emit kv_to_store."""

    @property
    def observes_only(self) -> bool:
        # The shim strips the marker before attention (throughput patches W1 / Y1, UPSTREAM.md).
        return True


class KVCaptureMemoryState(MemoryState):
    """Collects per-layer (gen_k, gen_v, und_k, und_v) during a standard forward.

    Also snapshots the pack's per-sample sequence offsets at ``init`` so the
    action expert can run varlen cross-attention against the captured K/V:
    ``cu_seqlens_gen`` / ``cu_seqlens_und`` are the cumulative per-sample
    lengths of the gen (full) and und (causal) sequences.

    ``hidden_index`` (global pack indexes, see :func:`hidden_video_latent_index`): those gen
    tokens are compacted out of every layer's gen K/V on write, and ``cu_seqlens_gen`` /
    ``max_seqlen_gen`` describe the compacted stream. None (default) = capture everything.

    ``layers``: only these backbone layers are stored (the ones an expert block reads; a shallow
    expert leaves the deepest unread). None (default) = every layer.
    """

    def __init__(self, hidden_index: torch.Tensor | None = None, layers: list[int] | None = None, on_layer=None,
                 gen_exclude: torch.Tensor | None = None):
        # rj block_action_rgb (11-25 port onto release-2026-11): global (backbone-pack) indexes of gen tokens the
        # expert must not read (the rgb item). Merged with the release's visibility window (hidden_index): both drop
        # gen tokens by global index, so init() keeps the rows in neither set and recomputes the per-sample offsets.
        self.gen_exclude = gen_exclude
        self.captured: dict[int, KVToStore] = {}
        # Throughput patch AE2 (UPSTREAM.md): ``on_layer(layer_idx, kv)``, when set, consumes each layer's K/V as the
        # backbone produces it (the action expert runs its blocks for that layer right away) instead of collecting
        # them.
        self.on_layer = on_layer
        self.cu_seqlens_gen: torch.Tensor | None = None
        self.cu_seqlens_und: torch.Tensor | None = None
        self.max_seqlen_gen: int = 0
        self.max_seqlen_und: int = 0
        self.hidden_index = hidden_index
        self.layers = None if layers is None else frozenset(layers)
        self._keep_gen: torch.Tensor | None = None  # gen-stream positions kept, set by init

    def init(self, hidden_states, device) -> None:
        self.captured.clear()
        self.cu_seqlens_und = hidden_states["_causal_seq_offsets"]
        self.cu_seqlens_gen = hidden_states["_full_only_seq_offsets"]
        self.max_seqlen_und = int(hidden_states["max_causal_len"])
        self.max_seqlen_gen = int(hidden_states["max_full_len"])
        self._keep_gen = None
        drop = [t for t in (self.hidden_index, self.gen_exclude) if t is not None]
        if drop:
            # Gen stream position p is global pack index _full_indices[p] (unpadded, in split order).
            full_index = hidden_states["_full_indices"].long()
            excl = torch.cat([t.to(device=full_index.device, dtype=torch.long) for t in drop])
            keep = ~torch.isin(full_index, excl)
            kept_before = torch.zeros(keep.numel() + 1, dtype=torch.long, device=keep.device)
            kept_before[1:] = keep.cumsum(0)
            before = self.cu_seqlens_gen.long()
            self.cu_seqlens_gen = kept_before[before].to(torch.int32)
            counts = self.cu_seqlens_gen[1:] - self.cu_seqlens_gen[:-1]
            assert int(counts.min()) > 0, "visibility window / block_action_rgb left a sample with no gen rows"
            self.max_seqlen_gen = int(counts.max())
            self._keep_gen = keep.nonzero().squeeze(1)
            if self.gen_exclude is not None and not getattr(KVCaptureMemoryState, "_rj_logged", False):
                KVCaptureMemoryState._rj_logged = True
                print(f"[rj] block_action_rgb: expert gen rows per sample {(before[1:] - before[:-1]).tolist()} -> "
                      f"{counts.tolist()} (excluded {int(self.gen_exclude.numel())} rgb tokens)", flush=True)

    def read_for_layer(self, layer_idx: int) -> MemoryValue:
        return KVCaptureMemoryValue()

    def write_for_layer(self, layer_idx: int, kv_to_store: KVToStore) -> None:
        if self.layers is not None and layer_idx not in self.layers:
            return
        if self._keep_gen is not None:
            gen_k, gen_v, und_k, und_v = kv_to_store  # gen_*: [1,N_gen,H_kv,D]
            kv_to_store = (gen_k[:, self._keep_gen], gen_v[:, self._keep_gen], und_k, und_v)
        if self.on_layer is not None:  # after the layer filter and the visibility window: the K/V the plain path stores
            self.on_layer(layer_idx, kv_to_store)
            return
        self.captured[layer_idx] = kv_to_store

    def detach_(self) -> None:
        """Detach every captured tensor in place (ablation: action-loss grads
        must not reach the backbone through the cache). No-op if the capture
        already ran under no_grad."""
        self.captured = {
            layer_idx: tuple(t.detach() if t is not None else None for t in kv)
            for layer_idx, kv in self.captured.items()
        }

    def is_gen_only(self) -> bool:
        return False

    def observes_only(self) -> bool:
        # The capture changes nothing the forward computes (throughput patches W1 / Y1 / UG, UPSTREAM.md).
        return True


def hidden_video_latent_index(backbone_seq: PackedSequence, visible_video_latents: int) -> torch.Tensor:
    """Global pack indexes of the vision tokens whose latent index is >= ``visible_video_latents``.

    Per vision item (one per sample in the action recipes): its tokens are frame-major with
    ``h*w`` per latent (``pack_vision_tokens``), so latent ``i`` owns item tokens
    ``[i*h*w, (i+1)*h*w)``. Latent 0 is the first latent of the packed clip (clean history
    latents, when a recipe has them, count). A clip with <= N latents loses nothing.
    """
    vision = backbone_seq.vision
    assert vision is not None and isinstance(vision.sequence_indexes, torch.Tensor), "visibility window needs vision"
    parts, offset = [], 0
    for t, h, w in vision.token_shapes:
        parts.append(vision.sequence_indexes[offset + min(visible_video_latents, t) * h * w : offset + t * h * w])
        offset += t * h * w
    assert offset == vision.sequence_indexes.numel(), (offset, vision.sequence_indexes.numel())
    return torch.cat(parts)


def install_capture_shim(language_model: torch.nn.Module) -> None:
    """Wrap each decoder layer's dispatch for the action expert. Idempotent.

    - ``KVCaptureMemoryValue`` (one-way): marker stripped, base attention runs
      untouched — outputs bit-identical to a plain forward.
    - ``ActionJointMemoryValue`` (coupling='joint'): the expert's action K/V is
      LSE-merged into the gen (full) attention part.
    """

    def make_shim():
        def shim(q, k, v, mask, natten_metadata=None, memory_value=None, packed_key_states_normalized=None):
            # Local import: joint.py imports packing.py; keep kv_capture leaf-free.
            from cosmos_framework.model.generator.action_expert.joint import (
                ActionJointMemoryValue,
                two_way_attention_with_action_kv,
            )

            if isinstance(memory_value, ActionJointMemoryValue):
                assert natten_metadata is None and not mask.is_three_way, (
                    "coupling='joint' supports plain two_way attention only (no natten/three_way)"
                )
                output = two_way_attention_with_action_kv(
                    q,
                    k,
                    v,
                    memory_value,
                    packed_key_states_normalized=packed_key_states_normalized,
                )
                return output, None
            return dispatch_attention(
                q,
                k,
                v,
                mask,
                natten_metadata=natten_metadata,
                memory_value=None,
                packed_key_states_normalized=packed_key_states_normalized,
            )

        shim._is_kv_capture_shim = True
        return shim

    for layer in language_model.layers:
        current = layer.self_attn.dispatch_attention_fn
        if getattr(current, "_is_kv_capture_shim", False):
            continue
        assert current is dispatch_attention, (
            "install_capture_shim expects the base dispatch_attention (no CP/AR dispatch wrappers); "
            f"found {current!r}"
        )
        layer.self_attn.dispatch_attention_fn = make_shim()
