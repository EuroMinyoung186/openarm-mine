# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""Cosmos3 VFM network variant for the external action expert (option B).

The frozen backbone runs a standard (action-less) forward under ``no_grad``
while a ``KVCaptureMemoryState`` collects per-layer gen/und K/V; the ActionDiT
then denoises the action tokens against that cache.  The backbone never sees
action tokens (its config must have ``action_gen=False`` so the inline
``action2llm``/``llm2action`` pathway does not exist), yet the returned
``preds_action`` plugs into the unchanged ``OmniMoTModel`` loss path.
"""

import contextlib
import copy
import os

import torch
from torch.distributed.fsdp import FSDPModule

from cosmos_framework.data.generator.sequence_packing.runtime import get_causal_seq, get_gen_seq
from cosmos_framework.data.generator.sequence_packing.types import PackedSequence
from cosmos_framework.model.generator.action_expert import cuda_graphs
from cosmos_framework.model.generator.action_expert.action_dit import ActionDiT
from cosmos_framework.model.generator.action_expert.config import ActionExpertConfig
from cosmos_framework.model.generator.action_expert.fred_selfdistill import FredSelfDistill
from cosmos_framework.model.generator.action_expert.joint import ActionJointMemoryState
from cosmos_framework.model.generator.action_expert.kv_capture import (
    KVCaptureMemoryState,
    hidden_video_latent_index,
    install_capture_shim,
)
from cosmos_framework.model.generator.action_expert.packing import (
    ActionExpertBatch,
    build_action_expert_batch,
    strip_action_tokens,
)
from cosmos_framework.model.generator.mot.cosmos3_vfm_network import Cosmos3VFMNetwork, Cosmos3VFMNetworkConfig
from cosmos_framework.model.generator.mot.unified_mot import wam_qk_dtype_align
from cosmos_framework.model.generator.omni_mot_model import stage_timer


class _DIT4DITExtractEarlyExit(Exception):
    """``dit4dit_extract_early_exit`` sentinel — raised by a forward hook on the
    capture layer to abort the extraction forward right after the capture, so the
    remaining blocks plus norm/head never run. Only thrown on the forward whose
    return value is discarded, which is why the feature stays bit-identical. A
    dedicated type keeps the narrow ``except`` from swallowing unrelated errors."""


def _dit4dit_exit_hook(_mod, _inp, _out):
    """Early-exit hook, registered LAST (after the capture hook) so the capture is
    already done when it fires. Registration itself is the gate — with the knob
    off the hook does not exist, so the path is byte-identical."""
    raise _DIT4DITExtractEarlyExit


class ActionExpertVFMNetwork(Cosmos3VFMNetwork):
    def __init__(
        self,
        language_model,
        config: Cosmos3VFMNetworkConfig,
        action_expert_config: ActionExpertConfig,
    ):
        assert not config.action_gen, (
            "ActionExpertVFMNetwork replaces the inline action pathway; build the backbone "
            "network config with action_gen=False (model-level action_gen stays True)."
        )
        assert not config.video_temporal_causal, "temporal-causal supertokens are not supported (option B)"
        super().__init__(language_model, config)
        text_model = language_model.model  # Qwen3VLTextModel with .layers / .config
        self.action_expert_config = action_expert_config
        # rj 11-24 render_item_embed: [hidden] added to the render item's vision tokens (see _encode_vision)
        self.rj_render_item_embed = (
            torch.nn.Parameter(torch.zeros(self.hidden_size))
            if getattr(action_expert_config, "render_item_embed", False)
            else None
        )
        # rj21 12-29: domain discriminator on the render tokens the expert reads (rj_da.py)
        self.rj_da_head = None
        self._rj_da_labels = None
        self._rj_da_ramp = 0.0
        if getattr(action_expert_config, "da_layers", None):
            from cosmos_framework.model.generator.action_expert.rj_da import RenderDomainHead

            assert action_expert_config.block_action_rgb, "rj_da taps the render rows: block_action_rgb must be on"
            self.rj_da_head = RenderDomainHead(
                list(action_expert_config.da_layers),
                action_expert_config.num_key_value_heads * action_expert_config.head_dim,
            )
        # Query rotation for the WAM head (dit4dit + query_rope); every other coupling
        # leaves it None, so the attribute is always safe to read.
        self.dit4dit_rotary = None
        if action_expert_config.coupling == "dit4dit":
            # WAM head: cross-attends the layer-L hidden state at the backbone width.
            # No K/V capture, so the attention-geometry asserts and the layer-mapping
            # validation (both ActionDiT contracts) do not apply here.
            assert action_expert_config.dit4dit_feature_layer < self.num_hidden_layers, (
                f"dit4dit_feature_layer={action_expert_config.dit4dit_feature_layer} out of range "
                f"for a {self.num_hidden_layers}-layer backbone"
            )
            from cosmos_framework.model.generator.action_expert.wam_action_head import (
                WAMDiT4DiTActionHead,
                WAMDiT4DiTActionHeadConfig,
            )

            head_overrides = dict(action_expert_config.dit4dit_head or {})
            head_overrides.setdefault("backbone_embedding_dim", text_model.config.hidden_size)
            head_overrides.setdefault("max_action_dim", action_expert_config.action_dim)
            # One knob, two sides: dit4dit_cross_kv_source decides what the network
            # captures, and the head only needs to know whether to build the stream
            # marker for it. Kept as a setdefault so an explicit dit4dit_head entry
            # still wins (e.g. a probe that wants the marker without the text).
            head_overrides.setdefault(
                "cross_kv_modality_embed",
                action_expert_config.dit4dit_cross_kv_source == "gen_und",
            )
            # Same one-knob-two-sides deal for the K/V STAGE: the network decides what to
            # capture, the head decides how to consume it. Under 'attn_kv' the head also
            # has to match the backbone's attention geometry exactly (it attends those keys
            # without reprojecting them), so the two numbers come from the backbone rather
            # than from a recipe that could drift out of sync with it.
            head_overrides.setdefault("cross_kv_stage", action_expert_config.dit4dit_cross_kv_stage)
            if action_expert_config.dit4dit_cross_kv_stage == "attn_kv":
                head_overrides.setdefault("kv_num_heads", self.num_kv_heads)
                head_overrides.setdefault("kv_head_dim", self.head_dim)
                # Rotated keys with unrotated queries is the one failure mode of this arm
                # that still trains and still serves, so the default is ON; an explicit
                # dit4dit_head={'query_rope':'none'} is the ablation that isolates it.
                head_overrides.setdefault("query_rope", "mrope_shared")
            # Named `action_dit` ON PURPOSE: the optimizer keys_to_select, the 5x
            # lr_multiplier and the train_backbone=False freeze rule all match on
            # the substring "action_dit" — keeping the name keeps them working.
            self.action_dit = WAMDiT4DiTActionHead(WAMDiT4DiTActionHeadConfig(**head_overrides))
            # Proprio state is not wired on this port: the head always registers its
            # state_encoder (so the parameter set, names and registration order stay
            # identical to the WAM fork), but an unused trainable module becomes an
            # FSDP/optimizer unused-parameter hazard — freeze it explicitly.
            if getattr(self.action_dit, "state_encoder", None) is not None:
                self.action_dit.state_encoder.requires_grad_(False)
            # Multi-layer conditioning: one tap per CROSS block, not per block — the head
            # interleaves self-attention, so a 16-layer head reads the backbone 8 times.
            # Checked here because only now are both configs known.
            _taps = action_expert_config.dit4dit_feature_layers
            if _taps is not None:
                assert len(_taps) == self.action_dit.num_cross_blocks, (
                    f"dit4dit_feature_layers has {len(_taps)} taps but the head has "
                    f"{self.action_dit.num_cross_blocks} cross-attention blocks "
                    f"({self.action_dit.model.config.num_layers} layers, "
                    f"interleave_self_attention={self.action_dit.model.config.interleave_self_attention})"
                )
                assert _taps[-1] < self.num_hidden_layers, (
                    f"dit4dit_feature_layers deepest tap {_taps[-1]} out of range for a "
                    f"{self.num_hidden_layers}-layer backbone"
                )
            # Query rotation lives on the NETWORK, not the head: the rotary is the
            # backbone's own (same class, same config, same mrope_section as the ActionDiT
            # arms build), and the head is deliberately backbone-config-free. Only built
            # when an arm asks for it, so no existing checkpoint grows a buffer.
            if self.action_dit.query_rope == "mrope_shared":
                from cosmos_framework.model.generator.reasoner.qwen3_vl.qwen3_vl import (
                    Qwen3VLTextRotaryEmbedding,
                )

                self.dit4dit_rotary = Qwen3VLTextRotaryEmbedding(text_model.config)
                self.dit4dit_rotary.float()
        else:
            assert action_expert_config.num_attention_heads == self.num_heads
            assert action_expert_config.num_key_value_heads == self.num_kv_heads
            assert action_expert_config.head_dim == self.head_dim
            action_expert_config.num_backbone_layers(self.num_hidden_layers)  # validate layer mapping
            self.action_dit = ActionDiT(action_expert_config, text_model.config)

        # FRED self-distillation heads (fred_selfdistill.py). None unless fred_sd_layers is set, so
        # every other arm builds exactly the parameter set it always had.
        self.fred = None
        if action_expert_config.fred_sd_layers is not None:
            assert action_expert_config.fred_sd_layers[-1] < self.num_hidden_layers, (
                f"fred_sd_layers {action_expert_config.fred_sd_layers} out of range for a "
                f"{self.num_hidden_layers}-layer backbone"
            )
            self.fred = FredSelfDistill(
                layers=list(action_expert_config.fred_sd_layers),
                in_dim=text_model.config.hidden_size,
                num_prototypes=action_expert_config.fred_sd_num_prototypes,
                tau_student=action_expert_config.fred_sd_tau_student,
                tau_teacher=action_expert_config.fred_sd_tau_teacher,
                center_momentum=action_expert_config.fred_sd_center_momentum,
                head_ema_momentum=action_expert_config.fred_sd_head_ema_momentum,
                grad_accum=action_expert_config.fred_sd_grad_accum,
            )
        # Staged per training step by ActionExpertMoTModel._add_noise_to_input (x0, eps, net_ema);
        # None outside a training step, which turns the FRED path off (eval / sampling).
        self._fred_ctx = None
        # Set only around net_ema's teacher forward: forward() then runs the plain video forward.
        self._fred_plain_forward = False

    def init_weights(self, buffer_device: torch.device | None):
        super().init_weights(buffer_device)
        if self.rj_render_item_embed is not None:
            # meta build + to_empty() left it uninitialised; same init as the VFM's action_modality_embed
            std = self.hidden_size**-0.5
            with torch.no_grad():
                torch.nn.init.trunc_normal_(self.rj_render_item_embed, std=std, a=-3 * std, b=3 * std)
        if self.rj_da_head is not None:
            self.rj_da_head.init_weights()
        if self.fred is not None:
            # Meta-device build + to_empty() left the heads uninitialised (teacher := student).
            self.fred.reset_parameters()
        if self.action_expert_config.coupling == "dit4dit":
            # The meta-device build + to_empty() wiped the constructed weights; the
            # head re-applies its own (scratch) init. Skipping this leaves garbage.
            self.action_dit.init_weights()
            if self.dit4dit_rotary is not None:
                # inv_freq is a non-persistent buffer: to_empty() left it uninitialised,
                # exactly like the ActionDiT rotary two lines below. fp32 is not optional
                # (the rotary asserts it).
                self.dit4dit_rotary.init_weights(buffer_device)
                self.dit4dit_rotary.float()
            return
        self.action_dit.rotary_emb.init_weights(buffer_device)
        self.action_dit.rotary_emb.float()
        self.action_dit.init_weights()

    def _new_capture(self, backbone_seq: PackedSequence, on_layer=None) -> KVCaptureMemoryState:
        """The one_way capture the ActionDiT reads, in training and serving alike: the backbone layers its blocks read,
        restricted to the first ``visible_video_latents`` latents of each clip when that key is set. ``on_layer``: the
        interleaved forward's consumer (throughput patch AE2), handed each layer's K/V after that restriction, so both
        forwards read the same K/V."""
        layers = self.action_expert_config.num_backbone_layers(self.num_hidden_layers)
        n = self.action_expert_config.visible_video_latents
        # rj (11-25 port): the rgb item's tokens the expert must not read (block_action_rgb); also stamps the render
        # item-embed indexes for this pack in eager code (_rj_gen_exclude), so it runs before every backbone forward.
        gx = self._rj_gen_exclude(backbone_seq)
        if n is None or backbone_seq.vision is None:  # no vision: nothing to hide
            return KVCaptureMemoryState(layers=layers, on_layer=on_layer, gen_exclude=gx)
        return KVCaptureMemoryState(hidden_video_latent_index(backbone_seq, n), layers=layers, on_layer=on_layer,
                                    gen_exclude=gx)

    def _forward_interleaved(self, backbone_seq: PackedSequence, expert_batch: ActionExpertBatch):
        """Backbone forward with each expert block run as soon as its backbone layer has produced its K/V
        (throughput patch AE2).

        The expert's ops and inputs are those of the plain path (block j reads its layer's K/V and block j-1's
        output); only their place in the launch order moves, so the expert's short kernels are queued while the
        backbone's large GEMMs keep the GPU busy instead of after the whole backbone. Autograd records the blocks
        between the layers, so their backward interleaves the same way. Blocks are run in order: when layer L's K/V
        arrive, every next block that reads layer L (or a self block paired with it) runs.
        """
        expert_config = self.action_expert_config
        action_dit = self.action_dit
        x, t_mod, cos, sin = action_dit.prepare(
            expert_batch.tokens,
            expert_batch.domain_ids,
            expert_batch.timesteps,
            expert_batch.noisy_token_mask,
            expert_batch.position_ids,
        )
        layers = expert_config.num_backbone_layers(self.num_hidden_layers)
        blocks = list(action_dit.blocks)
        state = {"x": x, "seq_meta": None, "static_meta": None, "next": 0}
        # Throughput patch AE7: the blocks as CUDA graphs on K/V padded to fixed capacities (cuda_graphs.py), in a
        # forward with grad (training; dropout already keeps this whole path off).
        graphs = cuda_graphs.enabled() and torch.is_grad_enabled() and not expert_config.dropout
        if graphs:
            torch.compiler.cudagraph_mark_step_begin()
            static_kv = self.__dict__.setdefault("_ae_static_kv", cuda_graphs.StaticKV())
            reader = next(b for b in blocks if b.reads_backbone)  # the und filter of cross_kv_source

        da_taps = {}
        da_layers = set(self.rj_da_head.layers) if self.rj_da_head is not None and self.training else set()
        assert da_layers <= set(layers), (sorted(da_layers), layers)

        def on_layer(layer_idx: int, kv) -> None:
            if layer_idx in da_layers:  # before the detach: gen V of the render rows only
                da_taps[layer_idx] = kv[1].flatten(2)[0]
            if expert_config.detach_backbone_kv:
                kv = tuple(t.detach() if t is not None else None for t in kv)
            while state["next"] < len(blocks) and layers[state["next"]] == layer_idx:
                if state["seq_meta"] is None:
                    state["seq_meta"] = action_dit.seq_meta(
                        capture, expert_batch.cu_seqlens_act, expert_batch.max_seqlen_act
                    )
                    if graphs:
                        state["static_meta"] = static_kv.seq_meta(state["seq_meta"], action_dit.layer_kv(reader, kv))
                block = blocks[state["next"]]
                layer_kv = action_dit.layer_kv(block, kv)
                args = (state["x"], t_mod, cos, sin)
                if graphs and cuda_graphs.enabled():  # a failed first-block check turns them off mid-forward
                    out = cuda_graphs.graphed(block)(*args, static_kv.layer_kv(layer_kv), state["static_meta"])
                    if not cuda_graphs.first_block_checked():
                        plain = block(*args, layer_kv, state["seq_meta"])
                        out = out if cuda_graphs.check_first_block(out, plain) else plain
                else:
                    out = block(*args, layer_kv, state["seq_meta"])
                state["x"] = out
                state["next"] += 1

        # The same capture as the plain forward's (_new_capture: the visibility window and the layers read), consuming
        # each layer as it arrives.
        capture = self._new_capture(backbone_seq, on_layer=on_layer)
        try:
            output_dict = super().forward(backbone_seq, memory=capture)
        finally:
            # on_layer closes over capture: drop the reference cycle now. With gc disabled and only gen-1 manual
            # collections (the RoboDojo experiment's manual_gc), the cycle -- and the step's last block output, t_mod,
            # cos/sin and the expert batch it holds -- would survive every step, and a CUDA-graph output kept alive
            # stops the graph pool from being reused.
            capture.on_layer = None
        if da_layers:
            lam = float(expert_config.da_lambda) * float(self._rj_da_ramp)
            output_dict["rj_da"] = self.rj_da_head(da_taps, capture.cu_seqlens_gen, self._rj_da_labels, lam)
            da_taps.clear()
        x = state.pop("x")
        assert state["next"] == len(blocks), f"ran {state['next']} of {len(blocks)} expert blocks"
        return output_dict, action_dit.head(x, expert_batch.domain_ids)  # [N_act,action_dim]

    def install_kv_capture(self) -> None:
        """Install the dispatch shim on the backbone layers. Idempotent; call
        after any dispatch-overriding setup (parallelize etc.)."""
        install_capture_shim(self.language_model.model)

    def _rj_gen_exclude(self, seq: PackedSequence) -> torch.Tensor | None:
        """rj block_action_rgb: global indexes (in ``seq``) of every rgb vision token -- item 0 of each sample's
        [rgb, render] pair -- for KVCaptureMemoryState to drop from what the expert reads. Host-side (the vision
        spans and the host copy of the remapped sequence indexes), so no device read."""
        # 11-25: _encode_vision runs fullgraph-compiled at inference (no graph breaks, eval 366525 / 366542), so the
        # render token indexes are computed here, in eager code, right before every backbone forward of this pack.
        self._rj_ie_idx = (
            self._rj_render_token_indexes(seq)
            if getattr(self, "rj_render_item_embed", None) is not None and seq.vision is not None
            else None
        )
        if not getattr(self.action_expert_config, "block_action_rgb", False) or seq.vision is None:
            return None
        vis = seq.vision
        n_samples = len(seq.sample_lens)
        n_items = len(vis.tokens)
        assert n_items == 2 * n_samples, (
            f"block_action_rgb expects [rgb, render] per sample, got {n_items} vision items for {n_samples} samples"
        )
        rgb_payloads = set(range(0, n_items, 2))
        host = getattr(vis, "host_sequence_indexes", None)
        host = host if host is not None else vis.sequence_indexes.cpu()
        parts, offset = [], 0
        for span in vis.spans:
            if span.payload_index in rgb_payloads:
                parts.append(host[offset : offset + span.sequence_len])
            offset += span.sequence_len
        assert offset == host.numel(), (offset, host.numel())
        excl = torch.cat(parts).to(torch.long)
        return excl.to(vis.sequence_indexes.device, non_blocking=True)

    def _rj_render_token_indexes(self, seq: PackedSequence) -> torch.Tensor:
        """rj render_item_embed: indexes (in the packed sequence) of every render vision token -- item 1 of each
        sample's [rgb, render] pair, i.e. the odd payloads (the order _rj_gen_exclude relies on). Host-side."""
        vis = seq.vision
        n_samples, n_items = len(seq.sample_lens), len(vis.tokens)
        assert n_items == 2 * n_samples, (
            f"render_item_embed expects [rgb, render] per sample, got {n_items} vision items for {n_samples} samples"
        )
        host = getattr(vis, "host_sequence_indexes", None)
        host = host if host is not None else vis.sequence_indexes.cpu()
        parts, offset = [], 0
        for span in vis.spans:
            if span.payload_index % 2 == 1:
                parts.append(host[offset : offset + span.sequence_len])
            offset += span.sequence_len
        assert offset == host.numel(), (offset, host.numel())
        idx = torch.cat(parts).to(torch.long)
        if not getattr(type(self), "_rj_ie_logged", False):
            type(self)._rj_ie_logged = True
            print(f"[rj] render_item_embed: +embed on {idx.numel()} render tokens of {n_items // 2} render items "
                  f"(of {host.numel()} vision tokens)", flush=True)
        return idx.to(vis.sequence_indexes.device, non_blocking=True)

    def _encode_vision(self, packed_seq: PackedSequence, packed_sequence: torch.Tensor, target_dtype: torch.dtype):
        out = super()._encode_vision(packed_seq, packed_sequence, target_dtype)
        if self.rj_render_item_embed is not None and out is not None:
            idx = getattr(self, "_rj_ie_idx", None)   # set by _rj_gen_exclude on this pack (eager)
            if idx is None:
                assert not torch.compiler.is_compiling(), "render_item_embed: indexes must be precomputed in eager"
                idx = self._rj_render_token_indexes(packed_seq)
            emb = self.rj_render_item_embed.to(packed_sequence.dtype).view(1, -1).expand(idx.numel(), -1)
            packed_sequence.index_add_(0, idx, emb)
        return out

    def _rj_log_once(self, seq: PackedSequence) -> None:
        if getattr(type(self), "_rj_logged", False) or seq.vision is None:
            return
        type(self)._rj_logged = True
        vis = seq.vision
        # first-frame position ids (t, h, w) of item 0 and item 1, and of item 0's / 1's last frame: equal t = shared grid
        try:
            host = getattr(vis, "host_sequence_indexes", None)
            host = host if host is not None else vis.sequence_indexes.cpu()
            pos, off, firsts = seq.position_ids, 0, {}
            for span in vis.spans:
                if span.payload_index in (0, 1):
                    firsts.setdefault(span.payload_index, []).append(pos[:, int(host[off])].tolist())
                off += span.sequence_len
            print(f"[rj] positions (t,h,w) per frame start: item0 {firsts.get(0)} item1 {firsts.get(1)}", flush=True)
        except Exception as e:  # logging only
            print(f"[rj] positions: n/a ({e})", flush=True)
        print(f"[rj] pack: samples {len(seq.sample_lens)}, vision items {len(vis.tokens)}, shapes {vis.token_shapes[:4]}, "
              f"vision tokens {int(vis.sequence_indexes.numel())}, loss tokens {int(vis.mse_loss_indexes.numel())}, "
              f"block_action_rgb={getattr(self.action_expert_config, 'block_action_rgb', False)}", flush=True)

    def forward(self, packed_seq: PackedSequence, memory=None) -> dict:
        self._rj_log_once(packed_seq)
        if self._fred_plain_forward:
            # FRED teacher forward on net_ema: the plain video forward, entered through __call__ so
            # the FSDP root pre/post-forward hooks run (see _fred_tap_forward).
            return super().forward(packed_seq, memory=memory)
        assert memory is None, "action-expert training does not compose with an external MemoryState"

        expert_config = self.action_expert_config
        if expert_config.coupling == "dit4dit":
            dit_dtype = next(self.action_dit.parameters()).dtype
        else:
            dit_dtype = self.action_dit.norm_out.weight.dtype

        has_action = packed_seq.action is not None and packed_seq.action.tokens is not None
        if has_action:
            expert_batch = build_action_expert_batch(packed_seq)
            expert_batch.tokens = expert_batch.tokens.to(dit_dtype)
            backbone_seq = strip_action_tokens(packed_seq)
        else:
            expert_batch = None
            backbone_seq = packed_seq

        # coupling='dit4dit' (WAM head): extraction forward (a) + video forward (b)
        # + the external head. Covers the no-action-rank case internally.
        if expert_config.coupling == "dit4dit":
            raw_action_dim = packed_seq.action.raw_action_dim if has_action else None
            return self._forward_dit4dit(backbone_seq, expert_batch, raw_action_dim)

        # coupling='joint': the expert co-steps one block per backbone layer via
        # the MemoryState hooks — the backbone's gen attention reads the
        # expert's action K/V and vice versa, all in one autograd graph (the
        # video loss reaches the expert). Runs grad-enabled regardless of
        # train_backbone; freezing is a requires_grad concern.
        if has_action and expert_config.coupling == "joint":
            joint_state = ActionJointMemoryState(self.action_dit, expert_batch)
            output_dict = super().forward(backbone_seq, memory=joint_state)
            preds = joint_state.finalize()  # [N_act,action_dim]
            output_dict["preds_action"] = _unpack_action_preds(preds, expert_batch)
            return output_dict

        # coupling='one_way' (default): backbone forward (co_denoise: it
        # denoises the noisy video latents) while capturing per-layer K/V.
        # train_backbone=True trains the gen tower on the video loss (grad on);
        # False is the frozen ablation.
        capture = self._new_capture(backbone_seq)
        # capture_sigma_future: take the capture from a SEPARATE extraction forward whose
        # future latents are pure noise at that sigma, instead of from the video-training
        # forward. That is what serving does every time (prefill_backbone_kv(
        # stamp_future_sigma=1.0)), so without this the expert trains on a conditioning
        # distribution it never sees at serve time. detach_backbone_kv does not help here:
        # it cuts the gradient, not the value. Same (a)+(b) split _dit4dit_forward has had
        # all along. It runs on every rank, also one without action rows: FSDP all-gathers each
        # layer's parameters per forward, so a rank that skipped (a) would fall out of step with
        # the others' collectives.
        extract = expert_config.capture_sigma_future is not None
        # Throughput patch AE2 (UPSTREAM.md): run each expert block right after its backbone layer. Only on the plain
        # one-way training forward (the capture rides the video forward, the backbone trains); off with dropout (its
        # RNG draws would move between the backbone's kernels; not checked bit for bit) and for a layer mapping that
        # is not non-decreasing.
        interleave = (
            expert_batch is not None
            and isinstance(self.action_dit, ActionDiT)
            and expert_config.train_backbone
            and not extract
            and not expert_config.dropout
            and _interleave_enabled()
            and _non_decreasing(expert_config.num_backbone_layers(self.num_hidden_layers))
        )
        # Stage split (COSMOS_STAGE_PROFILE=1): the backbone forward and the
        # expert forward are strictly sequential under one_way, so attributing
        # a slow denoise step between them needs a timer on each. Zero-cost
        # when the profile flag is off (stage_timer yields immediately).
        with stage_timer("ae_backbone_fwd"):
            if interleave:
                output_dict, interleaved_preds = self._forward_interleaved(backbone_seq, expert_batch)
            elif extract:
                # ---- forward (a) FIRST. no_grad (default), so its activations are freed before (b) allocates the
                #   ones it has to keep for the backward, and the capture is detached. capture_grad: with grad, the
                #   capture stays in the graph and the action loss reaches the backbone through it.
                grad_a = bool(expert_config.capture_grad)
                # a pack without vision (a rank with neither actions nor video) has no future latents to noise; its
                # (a) only keeps this rank's collectives in step with the others, nothing reads its capture
                seq_a = (
                    backbone_seq
                    if backbone_seq.vision is None
                    else self._stamp_future_noise(backbone_seq, float(expert_config.capture_sigma_future))
                )
                with contextlib.nullcontext() if grad_a else torch.no_grad():
                    output_a = super().forward(seq_a, memory=capture)
                if not grad_a:
                    capture.detach_()
            # ---- forward (b): the video-training forward. memory=None when (a) already
            #   filled the capture — passing `capture` again would overwrite it with the
            #   scheduler-sigma K/V, i.e. silently undo (a). The interleaved path (AE2) was that forward.
            if interleave:
                pass
            elif expert_config.train_backbone:
                output_dict = super().forward(backbone_seq, memory=None if extract else capture)
                if not extract and expert_config.detach_backbone_kv:
                    capture.detach_()
            elif extract and backbone_seq.vision is not None:
                # FROZEN BACKBONE + (a) => (b) IS DEAD COMPUTE. No backbone param has
                # requires_grad, so the video loss reaches nothing, and it is a full
                # backbone forward — roughly half the step. Skip it and mark the video
                # loss not-measured rather than log a fabricated number
                # (ActionExpertMoTModel._compute_losses backs the term out on this flag).
                # preds_vision must still be present and correctly shaped for the loss
                # path; zeros_like over the pack's own latents is exact, not a guess.
                # This is the dit4dit frozen arm's arrangement, verbatim.
                output_dict = {
                    "preds_vision": [torch.zeros_like(tok) for tok in backbone_seq.vision.tokens],
                    "video_forward_skipped": True,
                }
            elif extract:
                # a visionless pack under a frozen backbone: (a) ran on the pack as it is, i.e. it was the plain
                # forward, so its outputs are reused (another forward here would put this rank's collectives out
                # of step with the vision ranks, which run (a) only)
                output_dict = output_a
            else:
                with torch.no_grad():
                    output_dict = super().forward(backbone_seq, memory=capture)

        if self._fred_ctx is not None:
            # FRED (MoT arm): a separate sigma=1 student forward (grad on) taps the distilled
            # layers; the K/V capture above is untouched.
            with stage_timer("fred_sd"):
                output_dict.update(self._fred_sd_loss(backbone_seq, self._fred_student_taps(backbone_seq)))

        if expert_batch is None:
            # No action data on this rank: keep every expert param in the autograd
            # graph so FSDP/DDP gradient reduction stays collective-consistent.
            dummy = 0.0 * sum(p.sum() for p in self.action_dit.parameters())
            if extract and expert_config.capture_grad:
                # (a) ran with grad here too: a zero through its capture gives it the backward (and the
                # gradient reduction) the ranks with action rows run.
                dummy = dummy + 0.0 * sum(t.sum() for kv in capture.captured.values() for t in kv if t is not None)
            output_dict["preds_action"] = [dummy.unsqueeze(0).unsqueeze(0)]  # [1,1]
            return output_dict

        if interleave:
            output_dict["preds_action"] = _unpack_action_preds(interleaved_preds, expert_batch)
            return output_dict

        with stage_timer("ae_expert_fwd"):
            preds = self.action_dit(
                action_tokens=expert_batch.tokens,
                domain_ids=expert_batch.domain_ids,
                timesteps=expert_batch.timesteps,
                noisy_token_mask=expert_batch.noisy_token_mask,
                position_ids=expert_batch.position_ids,
                cu_seqlens_act=expert_batch.cu_seqlens_act,
                max_seqlen_act=expert_batch.max_seqlen_act,
                capture=capture,
                backbone_num_layers=self.num_hidden_layers,
            )  # [N_act,action_dim]
        output_dict["preds_action"] = _unpack_action_preds(preds, expert_batch)
        return output_dict

    # ---- one_way serving fast path -------------------------------------------
    # The one-way invariant is that the backbone output does not depend on the action
    # tokens (they are stripped from its pack), so the captured per-layer K/V are a
    # function of the video and text ALONE. That makes them reusable across action
    # denoising steps: prefill once, integrate the expert as many times as you like.
    # The joint sampler cannot exploit this — it re-runs the whole net per step, which
    # forces video and action onto ONE step count. These two methods are what a serving
    # loop needs to run the video generator for a single step while the action takes
    # several, and they are serving-only (no grad, no loss).

    def prefill_backbone_kv(
        self,
        backbone_seq: PackedSequence,
        stamp_future_sigma: float | None = None,
        generator: torch.Generator | list[torch.Generator] | None = None,
    ) -> KVCaptureMemoryState:
        """Run the backbone ONCE; return the per-layer gen/und K/V capture, detached.

        ``backbone_seq`` must already have its action tokens stripped
        (``strip_action_tokens``), exactly as ``forward`` does — the capture shim is
        installed on the language model at build time either way, so passing a pack that
        still carries action rows would silently change what the backbone attends to.

        ``stamp_future_sigma`` (serving) replaces the FUTURE video latents with pure noise
        at that sigma and stamps the vision timesteps to match, via the same
        ``_stamp_future_noise`` the WAM head's extraction forward uses. Pass 1.0 to put
        the video generator on a SINGLE denoising step evaluated at the start of its
        trajectory — the state the backbone is in when it has not denoised anything yet.
        Leave it None to capture whatever noise level the pack already carries (what the
        joint sampler does at each of its steps).
        """
        assert self.action_expert_config.coupling == "one_way", (
            f"prefill_backbone_kv is the one_way fast path; coupling="
            f"{self.action_expert_config.coupling!r} recomputes the K/V per step "
            f"(joint) or captures a different tensor (dit4dit, see _dit4dit_capture)."
        )
        if stamp_future_sigma is not None:
            backbone_seq = self._stamp_future_noise(backbone_seq, float(stamp_future_sigma), generator)
        capture = self._new_capture(backbone_seq)
        with torch.no_grad():
            super().forward(backbone_seq, memory=capture)
        capture.detach_()
        return capture

    def action_velocity(self, expert_batch: ActionExpertBatch, capture: KVCaptureMemoryState) -> torch.Tensor:
        """One ActionDiT forward against an already-prefilled capture. [N_act,action_dim].

        Returns the rectified-flow velocity at the batch's own ``timesteps``; the caller
        owns the integration. ``expert_batch.timesteps`` is on the pack's scale (sigma /
        ``action_expert.timestep_scale``, i.e. sigma x 1000 by default) — the same tensor
        the packer stamps during training, so a serving loop must stamp it the same way.
        """
        return self.action_dit(
            action_tokens=expert_batch.tokens,
            domain_ids=expert_batch.domain_ids,
            timesteps=expert_batch.timesteps,
            noisy_token_mask=expert_batch.noisy_token_mask,
            position_ids=expert_batch.position_ids,
            cu_seqlens_act=expert_batch.cu_seqlens_act,
            max_seqlen_act=expert_batch.max_seqlen_act,
            capture=capture,
            backbone_num_layers=self.num_hidden_layers,
        )


def _dit4dit_forward(
    self, backbone_seq: PackedSequence, expert_batch: ActionExpertBatch | None, raw_action_dim=None
) -> dict:
    """coupling='dit4dit' — WAM head on the Cosmos3 backbone.

    Two backbone forwards per step:
      (a) extraction — no_grad, the FUTURE latents replaced by fresh pure noise
          (sigma = dit4dit_sigma_future, 1.0) while the conditioning frames stay
          clean via their condition_mask. One mid-layer block output
          (dit4dit_feature_layer) is captured with a forward hook.
      (b) video training — the ordinary forward on the scheduler's own t, which
          produces the video loss. Untouched by (a).
    The captured feature (detached by construction) is the cross-attention K/V of
    the external head, which samples its own flow-matching t and returns its own
    loss, exposed as ``output_dict["loss_action_dit4dit"]`` for the model to fold in.

    Data contract: dataset mode='forward_dynamics' (all action frames conditioning)
    so the pack's action tokens are CLEAN and the framework's action noising/loss is
    structurally inert. Asserted below — a noisy action row means double noising.
    """
    cfg = self.action_expert_config

    if expert_batch is not None:
        # ---- single t-owner assert: the framework action path must be inert.
        assert not bool(expert_batch.noisy_token_mask.any().item()), (
            "coupling='dit4dit' requires CLEAN action tokens (dataset mode='forward_dynamics' "
            "-> all action frames conditioning); found framework-noised action rows — that is "
            "double noising (the WAM head samples its own t)."
        )
        assert bool((expert_batch.timesteps == 0).all().item()), (
            "coupling='dit4dit': pack action timesteps must be 0 on every row (clean)."
        )

    # ---- forward (a) FIRST: no_grad, so its activations are freed before (b)
    #   allocates the ones it has to keep for the backward.
    feats_packed, text_capture = None, None
    fred_student = None
    if self._fred_ctx is not None:
        # FRED: forward (a) runs with grad on and future = the staged eps (sigma = 1), and its
        # layer-L output feeds both the head (detached: the action loss still never reaches the
        # backbone) and the self-distillation student (grad on). Every rank runs it, action rows
        # or not, so the SD collectives line up.
        fred_student = self._fred_student_taps(backbone_seq)
        if expert_batch is not None:
            feats_packed = self._fred_last_gen_tap.detach()
        self._fred_last_gen_tap = None
    elif expert_batch is not None:
        # [N_backbone, hidden] detached (+ the same block's und/text stream when
        # dit4dit_cross_kv_source='gen_und').
        feats_packed, text_capture = self._dit4dit_capture(backbone_seq)

    # ---- forward (b): video-training forward, scheduler t untouched, memory-free.
    #   FROZEN BACKBONE SKIPS IT ENTIRELY. With train_backbone=False the video loss
    #   produces no gradient anywhere (every backbone param has requires_grad=False and
    #   the forward would run under no_grad), so the whole pass is dead compute — and it
    #   is a FULL backbone forward, i.e. roughly half the step. The head only ever needs
    #   forward (a). What is lost is the video-loss NUMBER as a diagnostic, so we mark it
    #   as not-measured rather than let a fabricated value be logged as if it were real
    #   (ActionExpertMoTModel._compute_losses neutralizes the term on this flag).
    #   preds_vision has to be present and correctly shaped for the loss path either way;
    #   zeros_like over the pack's own latents is exact, not a guess.
    if cfg.train_backbone:
        output_dict = super(ActionExpertVFMNetwork, self).forward(backbone_seq, memory=None)
    else:
        output_dict = {
            "preds_vision": [torch.zeros_like(tok) for tok in backbone_seq.vision.tokens],
            "video_forward_skipped": True,
        }
    if fred_student is not None:
        with stage_timer("fred_sd"):
            output_dict.update(self._fred_sd_loss(backbone_seq, fred_student))

    if expert_batch is None:
        # No action data on this rank: keep every head param in the autograd graph
        # so FSDP gradient reduction stays collective-consistent (one_way precedent).
        dummy = 0.0 * sum(p.sum() for p in self.action_dit.parameters())
        output_dict["preds_action"] = [dummy.unsqueeze(0).unsqueeze(0)]  # [1,1]
        output_dict["loss_action_dit4dit"] = dummy
        return output_dict

    # One densifier for every capture shape: a hidden tap, a list of hidden taps (multi-
    # layer conditioning), or the backbone's (k, v) pairs under cross_kv_stage='attn_kv'.
    vl, n_future = _dit4dit_dense_cross(feats_packed, backbone_seq)
    acts, act_mask = _dit4dit_dense_actions(expert_batch, raw_action_dim)  # [B,T,A],[B,T,A]

    # The head's training forward accepts any T (its pos embed is built per call), but
    # predict_action always generates exactly action_horizon rows starting at index 0.
    # So a T that is not the horizon trains a row layout inference cannot reproduce, and
    # nothing downstream would notice. The way this happens in practice is a dataset that
    # PREPENDS a conditioning row to the action stream — GR1's state_prefix puts the
    # current proprio state at row 0 (T = chunk + 1), which the head would learn as an
    # action and then never emit. Fail here rather than train a silently shifted chunk.
    horizon = self.action_dit.action_horizon
    assert acts.shape[1] == horizon, (
        f"coupling='dit4dit': got T={acts.shape[1]} action rows per sample but the head's "
        f"action_horizon={horizon}. A prepended conditioning row (e.g. GR1_STATE_PREFIX=1, "
        "which puts the 29D state at row 0) is not supported by this port — the head has no "
        "way to tell it apart from an action. Turn the prefix off, or set "
        "action_expert.dit4dit_head={'action_horizon': ...} if the chunk length really changed."
    )

    head_dtype = next(self.action_dit.parameters()).dtype
    text_kv, text_mask = (None, None)
    if text_capture is not None:
        text_kv, text_mask = _dit4dit_dense_text(text_capture, len(backbone_seq.sample_lens))
        text_kv = text_kv.to(head_dtype)

    # Query rotation (attn_kv arms): the keys arrive already rotated, so the queries have
    # to be rotated in the same frame or the pairing is silently meaningless.
    q_rope = None
    if self.dit4dit_rotary is not None:
        cos, sin = self._dit4dit_action_rope(expert_batch)
        q_rope = (cos.to(head_dtype), sin.to(head_dtype))

    head_out = self.action_dit(
        vl_embeds=_dit4dit_cross_to_dtype(vl, head_dtype),
        actions=acts,
        action_mask=act_mask,
        state=None,  # proprio state is not wired on this port (head-only knob upstream)
        # Vision K/V needs no mask (uniform S per sample is asserted in the unpacker);
        # the text half brings its own, built inside the head from text_mask.
        encoder_attention_mask=None,
        text_embeds=text_kv,
        text_mask=text_mask,
        q_rope=q_rope,
    )
    output_dict["loss_action_dit4dit"] = head_out["loss"]

    # Model-side action FM loss stays structurally inert: every action row is clean,
    # has_noisy_tokens() is False, so _compute_flow_matching_loss reduces to
    # 0.0 * sum(preds) — constant zeros keep that exact contract.
    tok = expert_batch.tokens
    output_dict["preds_action"] = [
        torch.zeros((shape[0], tok.shape[1]), device=tok.device, dtype=tok.dtype) for shape in expert_batch.token_shapes
    ]

    if not ActionExpertVFMNetwork._DIT4DIT_LOGGED:
        ActionExpertVFMNetwork._DIT4DIT_LOGGED = True
        vision = backbone_seq.vision
        kv_note = (
            f"text={tuple(text_kv.shape)} real_tokens/sample={text_mask.sum(1).tolist()}"
            if text_kv is not None
            else "vision only"
        )
        # Multi-layer arms carry one tap per cross block: report the tap list and the
        # shared per-tap shape, not `.shape` on the list itself. Under attn_kv a tap is a
        # (k, v) pair, so neither is a tensor — name the shape of one half.
        layer_note = (
            f"layers={list(cfg.dit4dit_feature_layers)}"
            if cfg.dit4dit_feature_layers is not None
            else f"layer=L{cfg.dit4dit_feature_layer}"
        )

        def _shape_note(x):
            if isinstance(x, list):
                return f"{len(x)}x{_shape_note(x[0])}"
            if isinstance(x, tuple):
                return f"k/v {tuple(x[0].shape)}"
            return f"{tuple(x.shape)}"

        feats_note = f"feats={_shape_note(vl)}"
        rope_note = (
            f"q_rope={self.action_dit.query_rope}"
            if self.action_dit.cross_kv_stage == "attn_kv"
            else "no q_rope"
        )
        print(
            f"[DIT4DIT] {layer_note} sigma_future={cfg.dit4dit_sigma_future} "
            f"cross_kv_stage={cfg.dit4dit_cross_kv_stage} ({rope_note}) "
            f"(stamp={cfg.dit4dit_sigma_future / self.timestep_scale:.1f}) cond=clean(sigma=0) | "
            f"{feats_note} future_tokens/sample={n_future} | "
            f"cross_kv={cfg.dit4dit_cross_kv_source} ({kv_note}) | "
            f"actions={tuple(acts.shape)} clean=True head_t=internal | "
            f"forward(b) scheduler-t untouched: vision.timesteps[:4]="
            f"{vision.timesteps[:4].tolist() if vision.timesteps.numel() >= 4 else vision.timesteps.tolist()}",
            flush=True,
        )
    return output_dict


def _dit4dit_extract(self, backbone_seq: PackedSequence) -> torch.Tensor:
    """Gen-axis view of the layer-L capture. [N_backbone_tokens, hidden], detached.

    Hidden stage only — under cross_kv_stage='attn_kv' the capture is a (k, v) pair, so use
    ``_dit4dit_capture`` (+ ``_dit4dit_dense_cross``) instead of this convenience wrapper."""
    assert getattr(self.action_expert_config, "dit4dit_cross_kv_stage", "hidden") == "hidden", (
        "_dit4dit_extract returns a hidden-state tensor; the attn_kv stage captures (k, v)"
    )
    return self._dit4dit_capture(backbone_seq)[0]


def _stamp_future_noise(
    self,
    backbone_seq: PackedSequence,
    sigma: float,
    generator: torch.Generator | list[torch.Generator] | None = None,
) -> PackedSequence:
    """A shallow copy of ``backbone_seq`` whose FUTURE video latents are pure noise at
    ``sigma``, with the vision timesteps stamped to match.

    Only sigma == 1.0 is meaningful today: the future slots are overwritten with a fresh
    ``randn`` unconditionally, which IS x_t at sigma 1 but would misdescribe any other
    value (the RF interpolation x_t = (1-sigma)*x0 + sigma*eps is not implemented — see
    ActionExpertConfig.dit4dit_sigma_future).

    Shared by two callers that need the same backbone state for different reasons:
      * ``_dit4dit_capture`` — the WAM head's extraction forward, where "the future is
        unknown" is the head's whole conditioning contract;
      * ``prefill_backbone_kv`` — one_way serving with the video generator on a SINGLE
        denoising step, where sigma 1 is simply where that one step is evaluated.
    Keeping one implementation is what makes those two arms' conditioning comparable.

    ``generator`` seeds the draw so a classifier-free-guidance pair (captioned /
    caption-dropped) can replay the SAME future noise and differ only in the caption.
    A list holds one generator per vision item (serving a batch: item i's noise is
    drawn from its own generator, so it does not depend on the other items); a list of
    one is the single generator.
    """
    vision = backbone_seq.vision
    gens = generator if isinstance(generator, (list, tuple)) else [generator] * len(vision.tokens)
    assert len(gens) == len(vision.tokens), f"{len(gens)} generators for {len(vision.tokens)} vision items"
    va = copy.copy(backbone_seq)
    va_vision = copy.copy(vision)
    new_tokens = []
    for tok, nfi, shape, gen in zip(vision.tokens, vision.noisy_frame_indexes, vision.token_shapes, gens):
        if nfi.numel() > 0:
            # The frame axis is NOT dim 0: latents are stored [1, C, T, H, W] and
            # token_shapes = (T, H, W), so the frame axis is third from the end
            # (indexing dim 0 dies in a device-side assert).
            frame_axis = tok.dim() - 3
            assert tok.shape[frame_axis] == shape[0], (
                f"[DIT4DIT] frame-axis mismatch: tok.shape={tuple(tok.shape)}, "
                f"token_shape={tuple(shape)}, frame_axis={frame_axis}"
            )
            t2 = tok.clone()
            idx = (slice(None),) * frame_axis + (nfi,)
            # sigma=1.0 => x_t = pure epsilon (fresh draw, or a replayable one under a
            # caller-supplied generator — see the docstring on the CFG pair).
            if gen is None:
                t2[idx] = torch.randn_like(t2[idx])
            else:
                t2[idx] = torch.randn(
                    t2[idx].shape,
                    generator=gen,
                    device=gen.device,
                    dtype=torch.float32,
                ).to(dtype=t2.dtype, device=t2.device)
            new_tokens.append(t2)
        else:
            new_tokens.append(tok)
    va_vision.tokens = new_tokens
    # Timestep stamp for sigma: the packer writes sigma * num_train_timesteps and the
    # network consumes timesteps * timestep_scale — so sigma / timestep_scale is the
    # exact value the packer would have written (timestep_scale = 1/num_train_timesteps).
    va_vision.timesteps = torch.full_like(
        vision.timesteps.to(torch.float32), float(sigma) / float(self.timestep_scale)
    )
    va.vision = va_vision
    return va


def _dit4dit_capture(
    self, backbone_seq: PackedSequence, generator: torch.Generator | list[torch.Generator] | None = None
):
    """Forward (a): extraction forward with our sigma map; returns the layer-L capture,
    detached, as ``(gen_feats, text_capture)``.

    ``gen_feats`` is the packed gen axis [N_backbone_tokens, hidden] under
    ``dit4dit_cross_kv_stage='hidden'``, and the layer's own ``(k, v)`` — each
    [N_backbone_tokens, num_kv_heads, head_dim], mrope and QK-norm already applied — under
    'attn_kv'. Either becomes a per-tap list when multi-layer conditioning is on.
    ``text_capture``
    is None under dit4dit_cross_kv_source='gen_only' and ``(und_seq, und_offsets)``
    under 'gen_und' — the SAME block's und/causal stream, i.e. the text tokens at the
    same depth, still packed (offsets are cu_seqlens over the causal sub-sequences).

    ``generator`` seeds the future-latent noise draw. Training leaves it None and keeps
    the unseeded ``randn_like`` it always had. Serving passes a generator so that the two
    captures of a classifier-free-guidance pair (captioned / caption dropped) draw the
    SAME future noise — otherwise the cond-uncond difference the guidance extrapolates
    would carry a fresh noise draw on top of the caption, and the guidance would amplify
    noise. Same seed in, same draw out: the tensors are visited in a fixed order.
    """
    cfg = self.action_expert_config
    want_text = cfg.dit4dit_cross_kv_source == "gen_und"
    # Read off the ORIGINAL pack: _stamp_future_noise only replaces vision tokens and
    # timesteps, so sequence_indexes (used for the unpack alignment check below) is the
    # same object either way — taking it from here keeps that obvious.
    vision = backbone_seq.vision
    va = self._stamp_future_noise(backbone_seq, float(cfg.dit4dit_sigma_future), generator)

    # Multi-layer conditioning: one tap per cross-attention block, ascending, so the
    # head's deeper blocks read deeper backbone layers (the ActionDiT identity mapping's
    # arrangement). Single-layer arms keep exactly one hook on dit4dit_feature_layer.
    taps = list(cfg.dit4dit_feature_layers) if cfg.dit4dit_feature_layers else [cfg.dit4dit_feature_layer]
    multi = cfg.dit4dit_feature_layers is not None
    n_backbone = len(self.language_model.model.layers)
    assert taps[-1] < n_backbone, (
        f"[DIT4DIT] capture layer {taps[-1]} out of range for a {n_backbone}-layer backbone"
    )
    layer_l = taps[-1]  # deepest tap: where the early-exit sentinel goes
    layer = self.language_model.model.layers[layer_l]
    grabbed: dict = {}
    # 'attn_kv' takes the backbone's own per-layer k/v instead of the block output, so it
    # rides the SAME MemoryState the one_way/ActionDiT path uses (the dispatch shim is
    # already installed for every coupling — model.py calls install_kv_capture()
    # unconditionally). No block-output hook is registered in that mode; the early-exit
    # sentinel still is, and still fires after the layer's attention has written its K/V.
    stage = getattr(cfg, "dit4dit_cross_kv_stage", "hidden")
    kv_capture = KVCaptureMemoryState() if stage == "attn_kv" else None

    def _hook(_mod, _inp, out):
        grabbed["h"] = get_gen_seq(out[0])
        if want_text:
            # Same pack, same block output — only the other stream. get_causal_seq
            # returns (tokens, cu_seqlens); the tokens tensor may carry cuda-graph
            # padding past the last offset, which the dense unpacker slices off.
            und, und_offsets = get_causal_seq(out[0])
            grabbed["und"] = und
            grabbed["und_offsets"] = und_offsets

    # Early exit: train-only, and only on this forward whose return value is dropped.
    # Eval always runs full depth so no new branch enters the serving path.
    _ee_on = bool(cfg.dit4dit_extract_early_exit) and bool(self.training)
    # One hook per tap. The deepest tap's hook is the one above (it also carries the text
    # capture, which only the single-layer gen_und arm uses); shallower taps get a small
    # capture-only hook each. Registration order does not matter — the blocks run in
    # depth order — but the sentinel must stay LAST on the deepest layer.
    tap_handles = []
    if multi and kv_capture is None:
        def _make_tap_hook(i):
            def _tap_hook(_mod, _inp, out):
                grabbed[f"tap{i}"] = get_gen_seq(out[0])
            return _tap_hook
        for i, li in enumerate(taps[:-1]):
            tap_handles.append(
                self.language_model.model.layers[li].register_forward_hook(_make_tap_hook(i))
            )
    handle = layer.register_forward_hook(_hook) if kv_capture is None else None
    # The sentinel is registered AFTER the capture hook — PyTorch runs forward hooks in
    # registration order, so it fires only once this block's capture is done. (FSDP2's
    # post-forward reshard hook is installed at fully_shard time, ahead of both of ours,
    # so the layer is already resharded when the exception is raised.)
    exit_handle = layer.register_forward_hook(_dit4dit_exit_hook) if _ee_on else None
    try:
        with torch.no_grad():
            # Unbound `.forward()` call on purpose: it bypasses __call__, so the root
            # FSDP pre/post hooks never engage and the early-exit exception leaves no
            # state behind.
            try:
                super(ActionExpertVFMNetwork, self).forward(va, memory=kv_capture)
            except _DIT4DITExtractEarlyExit:
                pass
    finally:
        if handle is not None:
            handle.remove()
        for h in tap_handles:
            h.remove()
        if exit_handle is not None:
            exit_handle.remove()

    if _ee_on and not ActionExpertVFMNetwork._DIT4DIT_EE_LOGGED:
        ActionExpertVFMNetwork._DIT4DIT_EE_LOGGED = True
        n_layers = len(self.language_model.model.layers)
        print(
            f"[DIT4DIT] extract_early_exit ENGAGED: forward stops after layer L{layer_l} hook "
            f"capture — {n_layers - 1 - layer_l}/{n_layers} blocks + head skipped "
            f"(feature bit-identical; forward (b) keeps full depth).",
            flush=True,
        )

    if kv_capture is not None:
        # One (k, v) pair per tap, gen stream only. Shapes come out of the backbone as
        # [1, N_gen, num_kv_heads, head_dim]; the batch axis is the pack (always 1), so it
        # is squeezed here and the per-sample split happens in _dit4dit_dense_future.
        missing = [li for li in taps if li not in kv_capture.captured]
        assert not missing, (
            f"[DIT4DIT] cross_kv_stage='attn_kv': layers {missing} wrote no K/V — the dispatch "
            "shim is not installed on this backbone (model.py calls net.install_kv_capture())"
        )
        kv_feats = []
        for li in taps:
            gen_k, gen_v, _und_k, _und_v = kv_capture.captured[li]
            k = gen_k.squeeze(0).detach()
            v = gen_v.squeeze(0).detach()
            assert k.dim() == 3 and k.shape == v.shape, (
                f"[DIT4DIT] expected [N,kv_heads,head_dim] gen K/V at L{li}, got {tuple(k.shape)}"
            )
            assert not k.requires_grad and not v.requires_grad
            kv_feats.append((k, v))
        return (kv_feats if multi else kv_feats[0]), None

    feats = grabbed["h"].detach()
    if multi:
        # Ascending by construction (validate() enforces a sorted tap list): tap i is
        # layers[i], and the deepest one is the "h" capture above.
        missing = [i for i in range(len(taps) - 1) if f"tap{i}" not in grabbed]
        assert not missing, f"[DIT4DIT] taps {missing} never fired — layers {taps} not all reached"
        feats = [grabbed[f"tap{i}"].detach() for i in range(len(taps) - 1)] + [feats]
    n_vis = int(vision.sequence_indexes.numel())
    # The gen stream carries gen-modality tokens only — text rides the und/causal
    # stream, action is already stripped and there is no sound — so the gen axis is
    # the vision tokens in pack order. A runtime that hands back the full packed axis
    # is equally consistent, so both are allowed and anything else dies here.
    for f in (feats if multi else [feats]):
        assert f.shape[0] in (backbone_seq.sequence_length, n_vis), (
            f"[DIT4DIT] gen hidden axis ({f.shape[0]}) matches neither packed length "
            f"({backbone_seq.sequence_length}) nor vision token count ({n_vis}) — unpack alignment broken"
        )
        # detach + no_grad: backbone receives zero action-loss gradient by construction.
        assert not f.requires_grad
    if not want_text:
        return feats, None
    assert "und" in grabbed, (
        "[DIT4DIT] dit4dit_cross_kv_source='gen_und' but the capture hook saw no und stream — "
        "the pack has no causal tokens (text-free batch?), which this arm cannot serve"
    )
    text = grabbed["und"].detach()
    assert not text.requires_grad
    return feats, (text, grabbed["und_offsets"])


def _dit4dit_dense_future(feats: torch.Tensor, backbone_seq: PackedSequence):
    """Slice FUTURE (noisy-frame) vision tokens per sample and stack dense.

    Returns ([B, S, *feature_dims], S) — ``[B,S,hidden]`` for a captured hidden state and
    ``[B,S,kv_heads,head_dim]`` for a captured backbone key or value, which differ only in
    how many trailing axes ride along. Requires a uniform future-token count per sample —
    the ported head ignores encoder_attention_mask (source behavior), so instead of
    silently attending padding we assert uniformity (true for the robocasa recipe:
    same chunk/resolution/layout for every sample).
    """
    vision = backbone_seq.vision
    mse = vision.mse_loss_indexes  # [N_f] ascending global positions of noisy vision tokens
    device = mse.device
    bounds = torch.tensor(backbone_seq.sample_lens, dtype=torch.long, device=device).cumsum(0)
    sample_of = torch.bucketize(mse, bounds, right=True)  # [N_f]
    counts = torch.bincount(sample_of, minlength=len(backbone_seq.sample_lens))  # [B]
    assert counts.numel() > 0 and bool((counts == counts[0]).all().item()), (
        f"[DIT4DIT] non-uniform future-token counts per sample: {counts.tolist()} — the WAM "
        f"head ignores encoder_attention_mask, refusing to pad silently"
    )
    s = int(counts[0].item())
    if feats.shape[0] == backbone_seq.sequence_length:
        sel = feats[mse]  # full pack axis (mse ascending => per-sample order preserved)
    else:
        # gen axis = vision tokens only, in pack order => map mse positions to their
        # rank within the vision stream.
        seq_idx = vision.sequence_indexes
        ranks = torch.searchsorted(seq_idx, mse)
        assert bool(torch.equal(seq_idx[ranks], mse)), (
            "[DIT4DIT] mse_loss_indexes not a subset of vision.sequence_indexes — layout drift"
        )
        sel = feats[ranks]
    return sel.view(len(backbone_seq.sample_lens), s, *feats.shape[1:]), s


def _dit4dit_dense_cross(feats, backbone_seq):
    """``_dit4dit_dense_future`` over whatever ``_dit4dit_capture`` returned.

    Four shapes reach this: one hidden tap, a list of hidden taps, one (k, v) pair, a list
    of (k, v) pairs. Training and serving both go through here so the two cannot drift.
    Returns ``(cross, S)`` in the layout the head's ``vl_embeds`` argument expects.
    """
    def _one(f):
        if isinstance(f, tuple):  # (k, v) — densify each half on the same token selection
            k, n = _dit4dit_dense_future(f[0], backbone_seq)
            v, _ = _dit4dit_dense_future(f[1], backbone_seq)
            return (k, v), n
        return _dit4dit_dense_future(f, backbone_seq)

    if isinstance(feats, list):
        dense = [_one(f) for f in feats]
        return [d[0] for d in dense], dense[0][1]
    return _one(feats)


def _dit4dit_cross_to_dtype(cross, dtype):
    """Cast the head's cross-attention input to the head dtype, whatever its shape."""
    if isinstance(cross, list):
        return [_dit4dit_cross_to_dtype(c, dtype) for c in cross]
    if isinstance(cross, tuple):
        return tuple(t.to(dtype) for t in cross)
    return cross.to(dtype)


def _dit4dit_action_rope(self, expert_batch: ActionExpertBatch):
    """(cos, sin) for the head's action queries, at the packer's mrope ids.

    ``query_rope='mrope_shared'`` is only meaningful if the queries are rotated in the same
    frame as the keys, and the keys are the backbone's own — rotated by the pack's
    position_embeddings at the VIDEO tokens' ids. The action rows have ids in that very
    same pack (the packer lays out [text | vision | action] per sample and assigns mrope
    ids across the whole thing), and ``build_action_expert_batch`` carries them over
    verbatim: ``position_ids=packed_seq.position_ids[:, action.sequence_indexes]``. That is
    the same tensor the ActionDiT rotates with (rope_style='mrope_shared'), so this is not
    a new convention — it is the existing one, reused by a head that until now had none.

    Returns cos/sin at [B,T,head_dim], i.e. dense per sample, because the head runs dense
    (the pack's varlen axis is unpacked before it, see _dit4dit_dense_actions).
    """
    assert self.dit4dit_rotary is not None, "query_rope is off on this arm"
    pos = expert_batch.position_ids  # [3,N_act] long
    cu = expert_batch.cu_seqlens_act
    b = cu.numel() - 1
    lens = (cu[1:] - cu[:-1]).tolist()
    assert len(set(lens)) == 1 and lens[0] > 0, (
        f"[DIT4DIT] query_rope needs a uniform action-row count per sample, got {lens} — the "
        "head runs dense, so a ragged action stream has no dense mrope layout"
    )
    t = int(lens[0])
    dense_pos = pos.view(pos.shape[0], b, t)  # [3,B,T] — samples are contiguous in the pack
    meta = torch.tensor([], dtype=torch.float32, device=pos.device)
    cos, sin = self.dit4dit_rotary(meta, position_ids=dense_pos)  # [B,T,head_dim] each
    return cos, sin


def _dit4dit_dense_text(text_capture, batch_size: int):
    """Pad the per-sample und (text) tokens to dense [B, L, H] + a [B, L] bool keep-mask.

    Unlike the future vision tokens, text length varies per sample (different prompts),
    so this one really does pad — and the mask is not decorative: it is threaded all the
    way into the head's cross-attention SDPA call, without which the head would attend to
    zero rows as if they were tokens.
    """
    und, offsets = text_capture
    offsets = offsets.to(device=und.device, dtype=torch.long)
    assert offsets.numel() == batch_size + 1, (
        f"[DIT4DIT] causal-stream offsets have {offsets.numel()} entries for {batch_size} samples — "
        "this unpacker assumes exactly ONE causal (text) segment per sample, which is the layout "
        "every action recipe packs; a multi-segment und stream needs a real segment->sample map"
    )
    lens = offsets[1:] - offsets[:-1]  # [B]
    assert int(lens.min().item()) > 0, (
        f"[DIT4DIT] sample(s) with zero text tokens: {lens.tolist()} — an all-masked row makes "
        "softmax over an empty key set (NaN), so refuse rather than emit NaN actions"
    )
    max_len = int(lens.max().item())
    ar = torch.arange(max_len, device=und.device)
    mask = ar[None, :] < lens[:, None]  # [B, L] True = real token
    # Gather with clamped indices, then zero the padding: reading a valid-but-wrong row is
    # harmless because the mask drops it, and it keeps this a single vectorized gather.
    idx = (offsets[:-1][:, None] + ar[None, :]).clamp_(max=und.shape[0] - 1)
    dense = und[idx] * mask[..., None].to(und.dtype)
    return dense, mask


def _dit4dit_dense_actions(expert_batch: ActionExpertBatch, raw_action_dim=None):
    """Pad packed CLEAN action tokens to dense [B, T, A] + a [B, T, A] mask.

    The WAM head's loss masks PER DIMENSION (GR00T convention) — the pack pads
    actions to max_action_dim, and ``raw_action_dim`` marks how many leading dims
    are real; padded dims are excluded from the loss.
    """
    cu = expert_batch.cu_seqlens_act
    b = cu.numel() - 1
    t_max = int(expert_batch.max_seqlen_act)
    tok = expert_batch.tokens
    a = tok.shape[1]
    acts = tok.new_zeros((b, t_max, a))
    mask = torch.zeros((b, t_max, a), dtype=torch.bool, device=tok.device)
    # raw_action_dim lists the action-bearing samples only (it is read with x0_action), while the pack rows here
    # include samples without actions: index it by the action sample, unless it has an entry for every row.
    per_row = isinstance(raw_action_dim, (list, tuple)) and len(raw_action_dim) == b
    j = 0
    for i in range(b):
        lo, hi = int(cu[i].item()), int(cu[i + 1].item())
        n = hi - lo
        if n > 0:
            acts[i, :n] = tok[lo:hi]
            if isinstance(raw_action_dim, (list, tuple)):
                rd = raw_action_dim[i if per_row else j]
            else:
                rd = raw_action_dim
            j += 1
            if rd is None:
                # raw_action_dim entries are optional ("when action-channel masking is
                # disabled", types.py:69) — fall back to full-width supervision.
                mask[i, :n, :] = True
            else:
                mask[i, :n, : int(rd.item() if hasattr(rd, "item") else rd)] = True
    return acts, mask


# ---- FRED self-distillation (FRED arms; not upstream) -----------------------------------------


def _fred_future_pack(self, backbone_seq: PackedSequence, sigma: float) -> PackedSequence:
    """Shallow copy of ``backbone_seq`` whose FUTURE latents are (1 - sigma) * x0 + sigma * eps from the
    staged context, with the vision timesteps stamped to sigma. sigma = 1 is the student's input (pure
    eps), fred_sd_teacher_sigma the teacher's; both use the same eps. Conditioning frames keep the
    pack's clean latents (sigma_eff = 0 there)."""
    ctx = self._fred_ctx
    x0, eps = ctx["x0"], ctx["eps"]
    vision = backbone_seq.vision
    assert len(x0) == len(eps) == len(vision.tokens), (
        f"[FRED-SD] staged x0/eps ({len(x0)}/{len(eps)}) do not match the pack's {len(vision.tokens)} vision items"
    )
    va = copy.copy(backbone_seq)
    va_vision = copy.copy(vision)
    new_tokens = []
    for i, (tok, nfi) in enumerate(zip(vision.tokens, vision.noisy_frame_indexes)):
        if nfi.numel() == 0:
            new_tokens.append(tok)
            continue
        assert tuple(x0[i].shape) == tuple(tok.shape) == tuple(eps[i].shape), (
            f"[FRED-SD] item {i}: x0 {tuple(x0[i].shape)} / eps {tuple(eps[i].shape)} / pack {tuple(tok.shape)}"
        )
        frame_axis = tok.dim() - 3  # latents are [1, C, T, H, W]
        idx = (slice(None),) * frame_axis + (nfi,)
        t2 = tok.clone()
        t2[idx] = ((1.0 - sigma) * x0[i][idx].float() + sigma * eps[i][idx].float()).to(t2.dtype)
        new_tokens.append(t2)
    va_vision.tokens = new_tokens
    va_vision.timesteps = torch.full_like(vision.timesteps.to(torch.float32), float(sigma) / float(self.timestep_scale))
    va.vision = va_vision
    return va


def _fred_tap_forward(self, target, pack: PackedSequence, backbone_seq: PackedSequence, teacher: bool) -> list:
    """Run ``target``'s backbone on ``pack`` and return the distilled layers' FUTURE tokens, one dense
    [B, S, hidden] tensor per layer.

    Student (target is self): grad on, an unbound forward inside the outer training forward, like
    the dit4dit extraction. Teacher (target is net_ema): no grad, bf16 autocast over the fp32 EMA
    weights with the P2 q/k dtype scope, entered through ``target.__call__`` (the _fred_plain_forward
    escape) so FSDP's root hooks unshard and the reshard sweep afterwards returns the parameters.
    """
    layers = self.fred.layers
    grabbed: dict = {}

    def _make_hook(li):
        def _hook(_mod, _inp, out):
            grabbed[li] = get_gen_seq(out[0])

        return _hook

    handles = [target.language_model.model.layers[li].register_forward_hook(_make_hook(li)) for li in layers]
    try:
        if teacher:
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16), wam_qk_dtype_align():
                target._fred_plain_forward = True
                try:
                    target(pack, memory=None)
                finally:
                    target._fred_plain_forward = False
        else:
            super(ActionExpertVFMNetwork, self).forward(pack, memory=None)
    finally:
        for h in handles:
            h.remove()
    if teacher:
        for m in target.modules():
            if isinstance(m, FSDPModule):
                m.reshard()
    missing = [li for li in layers if li not in grabbed]
    assert not missing, f"[FRED-SD] layers {missing} never fired in the {'teacher' if teacher else 'student'} forward"
    if not teacher and self.action_expert_config.coupling == "dit4dit":
        # The head's conditioning tap is the same block output (validate() pins layers == [L]).
        self._fred_last_gen_tap = grabbed[self.action_expert_config.dit4dit_feature_layer]
    dense = []
    for li in layers:
        d, _ = _dit4dit_dense_future(grabbed[li], backbone_seq)
        assert teacher or d.requires_grad, f"[FRED-SD] student tap L{li} carries no grad"
        dense.append(d)
    return dense


def _fred_student_taps(self, backbone_seq: PackedSequence) -> list:
    return self._fred_tap_forward(self, self._fred_future_pack(backbone_seq, 1.0), backbone_seq, teacher=False)


def _fred_sd_loss(self, backbone_seq: PackedSequence, student: list) -> dict:
    cfg = self.action_expert_config
    ctx = self._fred_ctx
    teacher_net = ctx["teacher_net"]
    assert teacher_net is not self, "[FRED-SD] the teacher must be net_ema, not the live net"
    teacher = self._fred_tap_forward(
        teacher_net, self._fred_future_pack(backbone_seq, float(cfg.fred_sd_teacher_sigma)), backbone_seq, teacher=True
    )
    loss, entropies = self.fred(student, teacher, update=self.training)
    out = {
        "loss_fred_sd": loss,
        "fred_sd_teacher_entropy": torch.stack(entropies).mean(),
    }
    if not ActionExpertVFMNetwork._FRED_SD_LOGGED:
        ActionExpertVFMNetwork._FRED_SD_LOGGED = True
        vision = backbone_seq.vision
        n_t = int(vision.token_shapes[0][0])
        n_future = int(vision.noisy_frame_indexes[0].numel())
        print(
            f"[FRED-SD] coupling={cfg.coupling} layers={self.fred.layers} gamma={cfg.fred_sd_gamma} "
            f"teacher_sigma={cfg.fred_sd_teacher_sigma} K={cfg.fred_sd_num_prototypes} "
            f"tau_s/t={cfg.fred_sd_tau_student}/{cfg.fred_sd_tau_teacher} grad_accum={cfg.fred_sd_grad_accum} | "
            f"student_head_params={self.fred.num_student_params()} | latents/sample={n_t} "
            f"(cond {n_t - n_future} + future {n_future}) student={tuple(student[0].shape)} "
            f"teacher={tuple(teacher[0].shape)} teacher_dtype={teacher[0].dtype} "
            f"teacher_is_net_ema={teacher_net is not self} | loss={loss.item():.4f} "
            f"teacher_entropy={[round(e.item(), 3) for e in entropies[:3]]}",
            flush=True,
        )
    return out

ActionExpertVFMNetwork._forward_dit4dit = _dit4dit_forward
ActionExpertVFMNetwork._dit4dit_extract = _dit4dit_extract
ActionExpertVFMNetwork._dit4dit_capture = _dit4dit_capture
ActionExpertVFMNetwork._stamp_future_noise = _stamp_future_noise
ActionExpertVFMNetwork._dit4dit_action_rope = _dit4dit_action_rope
ActionExpertVFMNetwork._DIT4DIT_LOGGED = False
ActionExpertVFMNetwork._DIT4DIT_EE_LOGGED = False


def _interleave_enabled() -> bool:
    """``COSMOS_AE_INTERLEAVE=1``: run each expert block right after its backbone layer (throughput patch AE2; read per
    step). Default on; ``COSMOS_AE_INTERLEAVE=0`` runs the whole backbone first and the expert after it."""
    return os.environ.get("COSMOS_AE_INTERLEAVE", "1") == "1"


def _non_decreasing(layers: list[int]) -> bool:
    return all(a <= b for a, b in zip(layers, layers[1:]))


def _unpack_action_preds(preds: torch.Tensor, expert_batch: ActionExpertBatch) -> list[torch.Tensor]:
    """Per-sample ``[T,action_dim]`` tensors with predictions at noisy rows,
    zeros at clean rows — the format ``_compute_flow_matching_loss`` expects
    (same as ``Cosmos3VFMNetwork.unpack_action``)."""
    unpacked: list[torch.Tensor] = []
    offset = 0
    for shape, noisy_frame_indexes in zip(expert_batch.token_shapes, expert_batch.noisy_frame_indexes):
        num_frames = shape[0]
        sample = torch.zeros((num_frames, preds.shape[1]), device=preds.device, dtype=preds.dtype)
        if noisy_frame_indexes.numel() > 0:
            sample[noisy_frame_indexes] = preds[offset + noisy_frame_indexes]
        unpacked.append(sample)
        offset += num_frames
    return unpacked


ActionExpertVFMNetwork._fred_future_pack = _fred_future_pack
ActionExpertVFMNetwork._fred_tap_forward = _fred_tap_forward
ActionExpertVFMNetwork._fred_student_taps = _fred_student_taps
ActionExpertVFMNetwork._fred_sd_loss = _fred_sd_loss
ActionExpertVFMNetwork._fred_last_gen_tap = None
ActionExpertVFMNetwork._FRED_SD_LOGGED = False
