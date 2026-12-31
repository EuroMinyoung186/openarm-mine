# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""Configuration for the external action-expert DiT (option B design).

Every deliberate deviation from cosmos3 conventions is an explicit ablation
factor here; see ``docs/action_expert_design.md`` for the full matrix,
defaults, and coupling constraints.
"""

from dataclasses import dataclass, field, replace


@dataclass
class ActionExpertConfig:
    # ---- sizing -----------------------------------------------------------
    hidden_size: int = 1024
    num_layers: int = 36
    intermediate_size: int = 4096
    # ---- backbone geometry (must match the frozen backbone for KV concat) --
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    # ---- action I/O --------------------------------------------------------
    action_dim: int = 64  # max_action_dim (zero-padded), same as the backbone pathway
    num_embodiment_domains: int = 32
    action_io: str = "domain_aware"  # "domain_aware" | "shared_linear"
    add_modality_embed: bool = False
    # ---- ablation factors (see docs/action_expert_design.md) ---------------
    timestep_conditioning: str = "adaln_zero"  # "adaln_zero" | "additive"
    modulation_granularity: str = "per_token"  # "per_token" | "per_sample"
    # WHERE the adaLN modulation is projected from the timestep embedding.
    # "shared" (default): ONE Linear(d, 6d) on the trunk produces t_mod for every block,
    # and each block adds its own zero-init (6, d) bias — 1.57M + 3K x num_layers at
    # d=512. "per_block": every block owns a Linear(d, 6d) of its own, which is what the
    # WAM head does (norm1.linear per block, 18.9M of its 188.4M). One axis, and an
    # expensive one: 18 blocks at d=512 adds ~28M.
    modulation_source: str = "shared"  # "shared" | "per_block"
    # HOW self- and cross-attention are arranged across blocks.
    # "fused" (default): every block does both at once — action_joint_attention LSE-merges
    # self over the action rows with cross onto the backbone K/V in a single op.
    # "interleaved": they are SPLIT into alternating blocks — even blocks cross-attend the
    # backbone (no action k/v at all), odd blocks self-attend the action rows (and never
    # read the capture). That is the WAM head's arrangement
    # (interleave_self_attention=True), and it is why a 16-layer head has only 8 taps.
    # Here num_layers counts REAL blocks, so 36 interleaved blocks = 18 cross + 18 self and
    # the tap count stays at 18 — the head's structure at this arm's conditioning density,
    # rather than at half of it.
    block_attention: str = "fused"  # "fused" | "interleaved"
    ffn_type: str = "swiglu"  # "swiglu" | "gelu_tanh"
    norm_type: str = "rmsnorm"  # "rmsnorm" | "layernorm"
    qk_norm: str = "per_head_rms"  # "per_head_rms" | "full_width_rms" | "none"
    rope_style: str = "mrope_shared"  # "mrope_shared" | "rope_1d"
    final_head: str = "plain"  # "plain" | "adaln_final"
    # Dropout inside every expert block; 0 = upstream (the expert has no dropout anywhere).
    # Placed where the Cosmos3 action head (wam_action_head.py: dropout + final_dropout) puts it,
    # so the MoT and Decoupled DiT arms carry the same regularization: on the attention output
    # twice (the attention's own output dropout, then the block's final dropout), on the SwiGLU
    # hidden, and on the MLP output. Active in train mode only.
    dropout: float = 0.0
    timestep_scale: float = 0.001  # cosmos3 backbone convention (t * 0.001 before embedding)
    cross_kv_source: str = "gen_und"  # "gen_und" | "gen_only"
    # Which backbone layer each expert block reads K/V from. The strides spread the blocks
    # over the whole backbone depth (identity = block j reads layer j, stride2 = layer 2j).
    # "constant" points EVERY block at ``constant_backbone_layer`` instead — the WAM head's
    # single-tap conditioning expressed on the ActionDiT, and the direct test of whether
    # per-layer conditioning is what makes the 155M h512stride2 arm competitive with the
    # 842.6M one. Unlike the strides it puts no divisibility constraint on num_layers.
    layer_mapping: str = "identity"  # "identity" | "stride2" | "stride3" | "constant"
    # Only read when layer_mapping="constant". 21/36 = relative depth 0.58, the same tap
    # the WAM head uses (dit4dit_feature_layer), so the two arms read the same depth.
    constant_backbone_layer: int = 21
    init: str = "interp_from_gen"  # "interp_from_gen" | "scratch"
    # ---- backbone coupling ----------------------------------------------------
    # "one_way" (default): backbone never reads action; expert reads captured
    # K/V after the full backbone forward. "joint": per-layer bidirectional —
    # the backbone's gen attention additionally reads the expert's layer-L
    # action K/V (LSE merge) while the expert co-steps layer by layer; the
    # video loss then reaches the expert. Joint gives up the one-way
    # invariants (backbone output independent of action, KV-prefill fast path).
    # "dit4dit" (WAM head): the external ActionDiT is replaced by a DiT-B class
    # action head that cross-attends ONE mid-layer backbone hidden state. Two
    # backbone forwards per step — (a) a no_grad extraction forward whose future
    # latents are replaced by pure noise (sigma=1.0) while the conditioning
    # frames stay clean, and (b) the normal video-training forward on the
    # scheduler's own t. The head owns its flow-matching t; the framework's
    # action noising must be inert (dataset mode='forward_dynamics'), so the
    # backbone trains on the video loss alone. Ported from the WAM fork.
    coupling: str = "one_way"  # "one_way" | "joint" | "dit4dit"
    # True (default): the backbone forward runs WITH grad — the gen tower + VFM
    # heads co-train on the video loss (fastwam-joint style), and action-loss
    # gradients also reach the gen tower through the captured K/V. False: frozen
    # backbone ablation — backbone runs under no_grad (pair with an optimizer
    # keys_to_select of ["action_dit"] only).
    train_backbone: bool = True
    # Ablation (only meaningful with train_backbone=True): detach the captured
    # K/V before the expert consumes them, so the gen tower is trained by the
    # video loss alone and the action loss shapes only the expert.
    detach_backbone_kv: bool = False
    # Sigma at which the capture the expert reads is TAKEN, during training.
    # None (default): the capture rides the video-training forward, so it carries whatever
    # sigma the scheduler drew that step (waver+shift3 => median 0.750, P(sigma>=0.99)=1.3%).
    # A float: a SEPARATE no_grad extraction forward runs first with the FUTURE video
    # latents replaced by pure noise at that sigma, and the expert reads THAT capture
    # instead. Only 1.0 is implemented (_stamp_future_noise injects fresh randn
    # unconditionally), which is exactly what --action-prefill-steps serving does:
    # prefill_backbone_kv(stamp_future_sigma=1.0). This closes the train/serve gap on the
    # conditioning the expert reads, which detach_backbone_kv does NOT touch (it cuts the
    # gradient, not the value). Same arrangement the WAM head has always had
    # (_dit4dit_forward forwards (a)+(b)); one_way just never had the (a) half.
    # Cost: one extra backbone forward, no_grad. With train_backbone=False the video
    # forward (b) is skipped entirely (dead compute — no grad reaches anything), so a
    # frozen arm runs ONE no_grad forward and is CHEAPER than today's trainable one.
    capture_sigma_future: float | None = None
    # Gradient through that extraction forward (only with capture_sigma_future). False (default): it runs under
    # no_grad and its capture is detached, so the action loss trains the expert only and the backbone learns from
    # the video loss alone. True: it runs with grad and the capture stays in the graph, so the action loss also
    # reaches the backbone through the sigma-1 K/V. Cost: a second backbone forward that keeps activations.
    capture_grad: bool = False
    # Visibility window. None (default) = the action queries read every captured vision token. N = each sample's gen
    # K/V keeps only the vision tokens of its first N video latents (the conditioning latent is latent 0); the later
    # latents are still denoised and trained by the video loss, they are only compacted out of the K/V the expert reads
    # (KVCaptureMemoryState hidden_index). Text (und) is untouched. one_way only: the training forward (plain and
    # interleaved), the serving joint sampler (the same forward) and the action-only capture all build their capture
    # through ActionExpertVFMNetwork._new_capture, and the key rides config.yaml to the server.
    visible_video_latents: int | None = None
    # ---- dit4dit (WAM head) -------------------------------------------------
    # Backbone layer whose block output feeds the head. 21/36 = relative depth
    # 0.58, matching the WAM precedents (Cosmos2.5 L17/28, Wan2.2 L18/30).
    dit4dit_feature_layer: int = 21
    # MULTI-LAYER conditioning: one captured backbone layer PER CROSS-ATTENTION BLOCK of
    # the head, ascending, instead of the single dit4dit_feature_layer everywhere. None
    # (default) keeps the one-layer arm. The head cross-attends in only half its blocks
    # (interleave_self_attention), so a 16-layer head takes EIGHT taps, not sixteen — the
    # count is checked against head.num_cross_blocks at build time, where the head config
    # is known. Recommended grid for the 36-layer backbone: [1,5,9,13,17,21,25,29] —
    # stride 4 shifted to pass through L21 (the single-layer arm's tap, so the arms stay
    # comparable) and stopping at L29, inside the 58-83% band the capture-layer ladder
    # measured (L21 ~ L27 within SE) and clear of the video-velocity tail at L31-35.
    dit4dit_feature_layers: list[int] | None = None
    # Sigma stamped on the FUTURE latents in the extraction forward. Only 1.0 is
    # implemented: the forward injects fresh randn unconditionally, so any other
    # value would stamp a timestep the latents do not actually carry.
    dit4dit_sigma_future: float = 1.0
    # Which streams of the layer-L pack feed the head's cross-attention K/V.
    # "gen_only" (default, the WAM fork's behavior): the FUTURE vision tokens
    # alone — language reaches the head only as whatever the first L+1 blocks
    # folded into those tokens, since text rides the und/causal stream and is
    # dropped by the gen-axis capture. "gen_und": the same layer's und (text)
    # hidden states are padded, masked and concatenated onto the K/V, which is
    # the text path the ActionDiT arms have had all along (cross_kv_source
    # above, default "gen_und") — same layer for both streams, so the head's
    # single to_k/to_v sees one depth.
    dit4dit_cross_kv_source: str = "gen_only"  # "gen_only" | "gen_und"
    # Which STAGE of the captured layer feeds the head's cross-attention K/V.
    # "hidden" (default, the ported behavior): the block OUTPUT hidden state, which the
    # head re-projects with its own to_k/to_v. Nothing the backbone did to its keys comes
    # along — in particular the mrope rotation, which is applied to k AFTER k_proj and
    # k_norm (unified_mot.PackedAttentionMoT.forward) and therefore lives in the key
    # tensor, not in the block output.
    # "attn_kv": the backbone's OWN k/v for that layer, exactly what the ActionDiT arms
    # consume (kv_capture.py: "RoPE and QK-norm already applied"). The head then has no
    # to_k/to_v at all — its cross blocks attend the backbone's keys directly, which only
    # works if the head's attention geometry matches the backbone's (head_dim, and a head
    # count that is a multiple of num_key_value_heads: see the head's build assert), and
    # only MEANS anything if the head rotates its queries in the same mrope frame
    # (dit4dit_head={'query_rope': 'mrope_shared'}, which the network turns on by default
    # for this stage — rotated keys against unrotated queries is a silent mismatch).
    dit4dit_cross_kv_stage: str = "hidden"  # "hidden" | "attn_kv"
    # Kwarg overrides for WAMDiT4DiTActionHeadConfig; None keeps its defaults
    # (DiT-B: 16 layers, inner 768, cross-attn K/V at the backbone width).
    dit4dit_head: dict | None = None
    # Stop the extraction forward right after the layer-L capture, skipping the
    # remaining blocks plus norm/head (14 of 36 at the default layer). The
    # captured feature is bit-identical — the forward's return value is dropped
    # either way. Train-only; eval always runs full depth.
    dit4dit_extract_early_exit: bool = False
    # ---- FRED self-distillation (fred_selfdistill.py; not upstream) ----
    # Backbone layers whose FUTURE tokens are distilled: the live net's sigma=1 forward (future = eps,
    # grad on) against net_ema's forward on (1 - fred_sd_teacher_sigma) * x0 + fred_sd_teacher_sigma * eps
    # (same eps, drawn apart from the flow-matching noise as in FRED). None = off; every other fred_sd_* knob is then ignored. dit4dit takes exactly
    # [dit4dit_feature_layer] (the head's own tap); one_way takes any sorted subset (all 36 = arm 4).
    fred_sd_layers: list[int] | None = None
    # Weight on the layer-mean SD loss in the total. Cosmos3 scales video and action losses by 10
    # (loss_scale), so 0.1 keeps FRED's SD:video ratio of 0.01:1.
    fred_sd_gamma: float = 0.1
    fred_sd_num_prototypes: int = 4096
    fred_sd_tau_student: float = 0.1
    fred_sd_tau_teacher: float = 0.04
    fred_sd_center_momentum: float = 0.9
    fred_sd_head_ema_momentum: float = 0.996
    fred_sd_teacher_sigma: float = 0.25
    # Micro-batches per optimizer step (= trainer.grad_accum_iter): center and head EMA move once per step.
    fred_sd_grad_accum: int = 1
    # ---- FRED augmentation, hue step on the GPU (not upstream) ----
    # The RoboCasa dataset leaves the hue step of image_aug to the model (the experiment config passes this value to
    # the dataset's image_aug_hue_on_gpu), and ActionExpertMoTModel applies each clip's factor to its frames on the
    # GPU before encoding. Training only; a training batch without the factors, or with them while this is off, fails.
    image_aug_hue_on_gpu: bool = False
    # ---- InternW0-Delta colour jitter on the GPU (not upstream) ----
    # The RoboDojo / RoboTwin datasets skip their per-view colour jitter (same factor draws) and send each clip's
    # factors and canvas tile boxes (the experiment config passes this value to the dataset's
    # image_color_jitter_on_gpu); ActionExpertMoTModel jitters each tile on the GPU before the uint8 -> [-1, 1]
    # normalization (color_jitter.apply_deferred_color_jitter). Training only; a training batch without the factors
    # while this is on, or with them while it is off, fails. Independent of image_aug_hue_on_gpu: each hook reads its
    # own flag and its own batch keys.
    image_color_jitter_on_gpu: bool = False
    # ---- rj: robot render stream (flux3a/rj port, 2026-11-20) ----
    # block_action_rgb: the expert's cross-attention skips the rgb vision item's gen K/V rows (current + future),
    # reading the render item + text only (F3A block_action_rgb). Needs samples with [rgb, render] vision items.
    block_action_rgb: bool = False
    # rgb_future: 'predict' = rgb and render futures both denoised (F3A Ours / both); 'given' = rgb clip fully
    # clean (no loss), render future denoised (F3A rgb gt). Read by ActionExpertMoTModel when render is present.
    rgb_future: str = "predict"
    # rj 11-24: learned embedding added to the robot render item's vision tokens (odd items of the [rgb, render]
    # pairs). rgb and render share one (t,h,w) mRoPE grid and, both denoised, one timestep: without it the two
    # items differ only by content (F3A gave the render its own id axis, render_l). The parameter name
    # (rj_render_item_embed) matches no default optimizer key: the experiment adds it to keys_to_select.
    render_item_embed: bool = False
    # rj21 12-29: render-token domain discriminator (rj_da.py). None = off; layers = backbone layers it taps.
    da_layers: list[int] | None = None
    da_lambda: float = 0.0  # gradient reversal strength; 0 = probe on detached features
    da_weight: float = 1.0  # weight of the discriminator loss in the total
    # ---- implemented-subset guard ------------------------------------------
    # Factors whose non-default branches are not implemented yet raise in
    # validate() instead of silently misbehaving.
    _IMPLEMENTED: dict = field(
        default_factory=lambda: {
            "ffn_type": {"swiglu"},
            "norm_type": {"rmsnorm"},
            "qk_norm": {"per_head_rms"},
            "rope_style": {"mrope_shared"},
            "final_head": {"plain"},
        },
        repr=False,
    )

    def num_backbone_layers(self, backbone_num_layers: int) -> list[int]:
        """Resolve layer_mapping to the backbone layer index each expert block reads.

        Fused blocks under a stride read the FIRST num_layers taps of that stride over the backbone (block j reads
        tap j). As many blocks as taps spans the whole backbone depth; fewer is a shallow ActionDiT, which reads only
        the first backbone layers and leaves the deepest unread (the backbone still runs all of them for the video).
        More blocks than taps is refused.
        """
        # Interleaved blocks: only the EVEN (cross) blocks consume a tap, so the stride is
        # resolved over num_layers // 2 and each tap is repeated for the self block that
        # follows it. Keeping one entry per block preserves the zip(blocks, indices)
        # contract every caller relies on; the self blocks simply never read theirs.
        if self.block_attention == "interleaved":
            cross_blocks = self.num_layers // 2
            if self.layer_mapping == "constant":
                taps = [self.constant_backbone_layer] * cross_blocks
            else:
                stride = {"identity": 1, "stride2": 2, "stride3": 3}[self.layer_mapping]
                taps = list(range(0, backbone_num_layers, stride))
                assert len(taps) == cross_blocks, (
                    f"layer_mapping={self.layer_mapping} over {backbone_num_layers} backbone layers "
                    f"yields {len(taps)} taps, but interleaved num_layers={self.num_layers} needs "
                    f"{cross_blocks} (one per cross block)"
                )
            assert max(taps) < backbone_num_layers, (
                f"tap {max(taps)} out of range for a {backbone_num_layers}-layer backbone"
            )
            return [taps[j // 2] for j in range(self.num_layers)]
        if self.layer_mapping == "constant":
            # Every block reads the SAME backbone layer — the WAM head's single-tap
            # conditioning expressed on the ActionDiT. Not a stride, so it does not have
            # to divide the backbone depth and num_layers is free.
            assert 0 <= self.constant_backbone_layer < backbone_num_layers, (
                f"constant_backbone_layer={self.constant_backbone_layer} out of range for a "
                f"{backbone_num_layers}-layer backbone"
            )
            return [self.constant_backbone_layer] * self.num_layers
        stride = {"identity": 1, "stride2": 2, "stride3": 3}[self.layer_mapping]
        taps = list(range(0, backbone_num_layers, stride))
        assert self.num_layers <= len(taps), (
            f"layer_mapping={self.layer_mapping} over {backbone_num_layers} backbone layers "
            f"yields {len(taps)} taps, but num_layers={self.num_layers} expert blocks need one each "
            f"(fewer blocks read the first taps)"
        )
        if self.coupling == "joint":
            # The co-step runs one expert block inside every backbone layer (joint.py), so the depths must match.
            assert self.num_layers == len(taps), (
                f"coupling='joint' co-steps one expert block per backbone layer: num_layers must be the "
                f"{backbone_num_layers}-layer backbone depth (got {self.num_layers}); a shallow expert is "
                f"one_way only"
            )
        return taps[: self.num_layers]

    def validate(self) -> None:
        assert isinstance(self.num_layers, int) and self.num_layers >= 1, (
            f"num_layers must be a positive int, got {self.num_layers!r}"
        )
        assert 0.0 <= self.dropout < 1.0, f"dropout must be in [0, 1), got {self.dropout}"
        assert self.timestep_conditioning in ("adaln_zero", "additive")
        assert self.modulation_granularity in ("per_token", "per_sample")
        assert self.modulation_source in ("shared", "per_block")
        if self.modulation_source == "per_block":
            assert self.timestep_conditioning == "adaln_zero", (
                "modulation_source='per_block' moves the adaLN projection into the blocks; "
                f"timestep_conditioning={self.timestep_conditioning!r} has no adaLN projection "
                "to move (the additive path adds the timestep embedding straight onto x)."
            )
        assert self.block_attention in ("fused", "interleaved")
        if self.block_attention == "interleaved":
            assert self.coupling == "one_way", (
                f"block_attention='interleaved' splits self and cross into separate blocks; "
                f"coupling={self.coupling!r} does not have that structure to split "
                "('joint' co-steps every block with the backbone, 'dit4dit' is the head)."
            )
            assert self.num_layers % 2 == 0, (
                f"block_attention='interleaved' pairs each cross block with a self block, so "
                f"num_layers must be even (got {self.num_layers}); the tap count is num_layers // 2."
            )

        assert self.action_io in ("domain_aware", "shared_linear")
        assert self.cross_kv_source in ("gen_und", "gen_only")
        assert self.layer_mapping in ("identity", "stride2", "stride3", "constant")
        if self.layer_mapping == "constant":
            assert isinstance(self.constant_backbone_layer, int) and self.constant_backbone_layer >= 0, (
                f"constant_backbone_layer must be a non-negative int, got {self.constant_backbone_layer!r}"
            )
            assert self.coupling != "dit4dit", (
                "layer_mapping is an ActionDiT knob; the WAM head's tap is dit4dit_feature_layer "
                "(or dit4dit_feature_layers). Setting it here would read like an axis and do nothing."
            )
        assert self.init in ("interp_from_gen", "scratch")
        assert isinstance(self.train_backbone, bool) and isinstance(self.detach_backbone_kv, bool)
        assert self.coupling in ("one_way", "joint", "dit4dit")
        assert isinstance(self.capture_grad, bool)
        if self.capture_grad:
            assert self.capture_sigma_future is not None, (
                "capture_grad is the gradient through the capture_sigma_future extraction forward; set capture_sigma_future"
            )
            assert self.train_backbone and not self.detach_backbone_kv, (
                "capture_grad sends the action loss into the backbone; train_backbone=False or detach_backbone_kv contradicts it"
            )
        if self.capture_sigma_future is not None:
            assert self.coupling == "one_way", (
                "capture_sigma_future is the one_way extraction forward; coupling='dit4dit' already "
                "runs one (dit4dit_sigma_future) and coupling='joint' re-evaluates the backbone at "
                "every step, so there is no single capture to re-take."
            )
            assert float(self.capture_sigma_future) == 1.0, (
                f"capture_sigma_future={self.capture_sigma_future!r}: only 1.0 is implemented — "
                "_stamp_future_noise overwrites the future latents with fresh randn unconditionally, "
                "which IS x_t at sigma 1 but would misdescribe any other value."
            )
        if self.visible_video_latents is not None:
            n = self.visible_video_latents
            assert isinstance(n, int) and not isinstance(n, bool) and n >= 1, (
                f"visible_video_latents must be an int >= 1 (or None = all), got {n!r}"
            )
            assert self.coupling == "one_way", (
                f"visible_video_latents restricts the one_way K/V capture; coupling={self.coupling!r} reads the "
                "backbone elsewhere ('joint': inside the backbone's own attention, 'dit4dit': a hidden-state "
                "capture), so the key would do nothing there."
            )
        if self.coupling == "dit4dit":
            assert self.init == "scratch", (
                "coupling='dit4dit' uses the WAM action head (not the ActionDiT); "
                "interp_from_gen warm start does not apply — set init='scratch'"
            )
            assert self.dit4dit_feature_layer >= 0, "dit4dit_feature_layer must be a valid backbone layer index"
            if self.dit4dit_feature_layers is not None:
                layers = list(self.dit4dit_feature_layers)
                assert len(layers) >= 1 and all(isinstance(x, int) and x >= 0 for x in layers), (
                    f"dit4dit_feature_layers must be non-negative ints, got {layers}"
                )
                assert layers == sorted(set(layers)), (
                    f"dit4dit_feature_layers must be strictly ascending and unique, got {layers} — "
                    "cross block j reads tap j, so the order IS the depth assignment"
                )
                assert self.dit4dit_cross_kv_source == "gen_only", (
                    "multi-layer K/V is gen_only: the text (und) stream is captured for one "
                    "layer only, so a gen_und tap set would silently reuse it at every depth"
                )
            assert self.dit4dit_sigma_future == 1.0, (
                "dit4dit_sigma_future != 1.0 is not implemented: the extraction forward replaces "
                "future latents with fresh pure noise (randn) unconditionally, so a fractional sigma "
                "would stamp a timestep the latents don't have. Implement the RF interpolation "
                "x_t = (1-sigma)*x0 + sigma*eps before relaxing this."
            )
            assert isinstance(self.dit4dit_extract_early_exit, bool)
            assert self.dit4dit_cross_kv_source in ("gen_only", "gen_und")
            assert self.dit4dit_cross_kv_stage in ("hidden", "attn_kv"), (
                f"dit4dit_cross_kv_stage={self.dit4dit_cross_kv_stage!r} (expected 'hidden' or 'attn_kv')"
            )
            if self.dit4dit_cross_kv_stage == "attn_kv":
                assert self.dit4dit_cross_kv_source == "gen_only", (
                    "dit4dit_cross_kv_stage='attn_kv' is gen_only: the und (text) half would have to "
                    "arrive as the backbone's und k/v with its own per-sample padding and mask, which "
                    "the capture does not build. Use the 'hidden' stage for the gen_und arm."
                )
        elif self.dit4dit_cross_kv_source != "gen_only":
            # one_way/joint read the ActionDiT's own cross_kv_source; a dit4dit-only
            # knob set on them would look effective and do nothing.
            raise AssertionError(
                f"dit4dit_cross_kv_source={self.dit4dit_cross_kv_source!r} is only meaningful with "
                f"coupling='dit4dit' (got coupling={self.coupling!r}); the ActionDiT path is "
                f"configured by cross_kv_source."
            )
        if self.coupling != "dit4dit" and self.dit4dit_cross_kv_stage != "hidden":
            # Same trap as the knob above: one_way/joint ALWAYS read the backbone's k/v
            # (that is what the capture is), so a stage knob set on them reads like an
            # axis and changes nothing.
            raise AssertionError(
                f"dit4dit_cross_kv_stage={self.dit4dit_cross_kv_stage!r} is only meaningful with "
                f"coupling='dit4dit' (got coupling={self.coupling!r}); the ActionDiT path consumes "
                f"the backbone k/v unconditionally."
            )
        if self.dit4dit_extract_early_exit:
            # Fail loud rather than silently ignoring the knob: the early-exit
            # sentinel is installed inside the dit4dit extraction forward, which
            # one_way/joint never call.
            assert self.coupling == "dit4dit", (
                "dit4dit_extract_early_exit=True is only meaningful with coupling='dit4dit' — "
                "the early-exit sentinel lives in the extraction forward, which one_way/joint never call."
            )
        if self.fred_sd_layers is not None:
            layers = list(self.fred_sd_layers)
            assert len(layers) >= 1 and all(isinstance(x, int) and x >= 0 for x in layers), (
                f"fred_sd_layers must be non-negative layer indices, got {self.fred_sd_layers!r}"
            )
            assert layers == sorted(set(layers)), f"fred_sd_layers must be sorted and unique, got {layers}"
            assert self.coupling in ("dit4dit", "one_way"), (
                f"fred_sd_layers is implemented for coupling dit4dit / one_way, got {self.coupling!r}"
            )
            assert self.train_backbone, "fred_sd_layers distils into the backbone; train_backbone must be True"
            assert self.fred_sd_gamma > 0 and self.fred_sd_tau_student > 0 and self.fred_sd_tau_teacher > 0
            assert 0.0 < self.fred_sd_teacher_sigma < 1.0, (
                f"fred_sd_teacher_sigma must be in (0, 1), got {self.fred_sd_teacher_sigma}"
            )
            assert 0.0 <= self.fred_sd_center_momentum < 1.0 and 0.0 <= self.fred_sd_head_ema_momentum < 1.0
            assert isinstance(self.fred_sd_grad_accum, int) and self.fred_sd_grad_accum >= 1
            if self.coupling == "dit4dit":
                # The student tap IS the head's conditioning tap (one grad-on extraction forward).
                assert layers == [self.dit4dit_feature_layer] and self.dit4dit_feature_layers is None, (
                    f"dit4dit + FRED distils the head's own tap: fred_sd_layers must be "
                    f"[{self.dit4dit_feature_layer}] with single-layer conditioning, got {layers}"
                )
                assert self.dit4dit_cross_kv_stage == "hidden" and self.dit4dit_cross_kv_source == "gen_only", (
                    "dit4dit + FRED is implemented for the hidden-stage, gen_only head"
                )
                assert not self.dit4dit_extract_early_exit, (
                    "dit4dit + FRED runs the extraction forward with grad on; early exit is not wired for it"
                )
        if self.coupling == "joint":
            assert not self.detach_backbone_kv, (
                "coupling='joint' shares one autograd graph both ways; detach_backbone_kv is contradictory"
            )
            assert self.layer_mapping == "identity", (
                "coupling='joint' co-steps one expert block per backbone layer; layer_mapping must be 'identity'"
            )

        for factor, implemented in self._IMPLEMENTED.items():
            value = getattr(self, factor)
            if value not in implemented:
                raise NotImplementedError(
                    f"ActionExpertConfig.{factor}={value!r} is a declared ablation factor but only "
                    f"{sorted(implemented)} is implemented so far (see docs/action_expert_design.md)."
                )

        # Coupling constraint: interpolation warm-start requires the block
        # internals to be module-isomorphic to the backbone gen tower.
        if self.init == "interp_from_gen":
            assert self.ffn_type == "swiglu" and self.norm_type == "rmsnorm" and self.qk_norm == "per_head_rms", (
                "init='interp_from_gen' requires ffn_type='swiglu', norm_type='rmsnorm', "
                "qk_norm='per_head_rms' (block must be module-isomorphic to the gen tower); "
                "use init='scratch' for fastwam-style block internals."
            )


ACTION_EXPERT_PRESETS: dict[str, dict] = {
    # cosmos3-native conventions everywhere (additive timestep, shared-schedule friendly).
    "cosmos3_native": dict(timestep_conditioning="additive"),
    # fastwam-style conventions (adaLN-Zero; block internals stay cosmos3-isomorphic
    # while init='interp_from_gen' — switch init='scratch' to ablate gelu/layernorm too).
    "fastwam": dict(timestep_conditioning="adaln_zero"),
}


def make_action_expert_config(preset: str | None = None, **overrides) -> ActionExpertConfig:
    config = ActionExpertConfig()
    if preset is not None:
        config = replace(config, **ACTION_EXPERT_PRESETS[preset])
    if overrides:
        config = replace(config, **overrides)
    config.validate()
    return config
