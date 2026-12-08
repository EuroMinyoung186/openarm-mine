# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""External action-expert DiT over a frozen cosmos3 backbone (option B).

A narrow-residual transformer (default 1024) whose attention head geometry
matches the backbone (32 Q heads / 8 KV heads x 128), so every block can run
joint attention over its own action tokens plus the backbone's captured
per-layer gen/und K/V.  The backbone never sees action tokens; all
conditioning (text, vision, proprio/state prefix) reaches the expert through
the captured K/V.

Block internals are module-isomorphic to the backbone gen tower (SwiGLU MLP,
RMSNorm, per-head QK norm) so ``init='interp_from_gen'`` can warm-start them
from the ``*_moe_gen`` weights; adaLN-Zero modulation is an *additional*
zero-initialized module and does not disturb that warm start.  See
``docs/action_expert_design.md`` for the ablation matrix.
"""

import math

import torch
from torch import nn

from cosmos_framework.model.generator.action_expert.attention import action_joint_attention
from cosmos_framework.model.generator.action_expert.config import ActionExpertConfig
from cosmos_framework.model.generator.action_expert.kv_capture import KVCaptureMemoryState
from cosmos_framework.model.generator.mot.domain_aware_linear import DomainAwareLinear
from cosmos_framework.model.generator.mot.modeling_utils import TimestepEmbedder
from cosmos_framework.model.generator.reasoner.qwen3_vl.qwen3_vl import (
    Qwen3VLTextMLP,
    Qwen3VLTextRMSNorm,
    Qwen3VLTextRotaryEmbedding,
    apply_rotary_pos_emb,
)


class _BlockConfig:
    """Minimal config shim for Qwen3VLTextMLP at the expert's width."""

    def __init__(self, hidden_size: int, intermediate_size: int, hidden_act: str = "silu"):
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.hidden_act = hidden_act


class ActionExpertAttention(nn.Module):
    """Attention projections at expert width, head geometry at backbone width.

    Module names mirror the gen tower (``q_proj``/``k_proj``/``v_proj``/
    ``o_proj``/``q_norm``/``k_norm``) so interp warm-start is a plain
    name-and-resize mapping from the ``*_moe_gen`` weights.
    """

    def __init__(self, config: ActionExpertConfig, needs_action_kv: bool = True):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim

        d = config.hidden_size
        # k/v are the ACTION's own keys/values, read only by the self-attention branch of
        # action_joint_attention (and, under coupling='joint', by the backbone). A CROSS
        # block under block_attention='interleaved' has no such branch, and an unused
        # trainable module is an FSDP/optimizer hazard — so they are not built at all.
        # The action's own k/v exist for every block EXCEPT a cross block under
        # block_attention='interleaved', which attends the backbone alone. Nothing would
        # read them there, and an unused trainable module is an FSDP/optimizer hazard.
        self.self_attn_on = needs_action_kv
        self.q_proj = nn.Linear(d, self.num_heads * self.head_dim, bias=False)
        if self.self_attn_on:
            self.k_proj = nn.Linear(d, self.num_kv_heads * self.head_dim, bias=False)
            self.v_proj = nn.Linear(d, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, d, bias=False)
        self.q_norm = Qwen3VLTextRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        if self.self_attn_on:
            # Only the action's own keys go through k_norm; with the self branch off there
            # are none (the backbone's keys arrive already QK-normed).
            self.k_norm = Qwen3VLTextRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        # Projections are applied by ActionExpertBlock.begin / .finish (split so
        # the joint co-step can hand K/V to the backbone mid-layer); this module
        # only owns the parameters.


class ActionExpertBlock(nn.Module):
    """One expert block, split into ``begin`` (pre-attention projections — the
    K/V the backbone reads under ``coupling='joint'``) and ``finish`` (the
    attention itself + MLP). ``forward`` = begin + finish, used by the one-way
    path; the joint co-step interleaves them with the backbone layers."""

    def __init__(self, config: ActionExpertConfig, block_idx: int = 0):
        super().__init__()
        # 'fused' blocks do self and cross at once. 'interleaved' splits them: even blocks
        # cross-attend the backbone, odd blocks self-attend the action rows. The role
        # decides which projections exist and which attention branches run.
        if config.block_attention == "interleaved":
            self.block_role = "cross" if block_idx % 2 == 0 else "self"
        else:
            self.block_role = "fused"
        self.reads_backbone = self.block_role != "self"
        self.use_adaln = config.timestep_conditioning == "adaln_zero"
        self.mod_per_block = config.modulation_source == "per_block"
        self.hidden_size = config.hidden_size
        d = config.hidden_size
        self.self_attn = ActionExpertAttention(config, needs_action_kv=self.block_role != "cross")
        self.mlp = Qwen3VLTextMLP(_BlockConfig(d, config.intermediate_size))
        # config.dropout > 0: the Cosmos3 action head's dropout positions (see ActionExpertConfig).
        # None at 0 so the upstream path runs unchanged.
        p = config.dropout
        self.attn_dropout = nn.Dropout(p) if p > 0 else None
        self.attn_final_dropout = nn.Dropout(p) if p > 0 else None
        self.mlp_hidden_dropout = nn.Dropout(p) if p > 0 else None
        self.mlp_out_dropout = nn.Dropout(p) if p > 0 else None
        self.input_layernorm = Qwen3VLTextRMSNorm(d, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3VLTextRMSNorm(d, eps=config.rms_norm_eps)
        if self.use_adaln:
            # Per-block learnable modulation bias, added to the shared t_mod
            # (fastwam DiTBlock pattern); zero-init for adaLN-Zero.
            self.modulation = nn.Parameter(torch.zeros(6, d))
            if self.mod_per_block:
                # modulation_source='per_block': this block owns the projection from the
                # timestep embedding instead of reading the trunk's shared t_mod — the WAM
                # head's arrangement (a norm1.linear per block). ``prepare`` then hands
                # blocks the raw t_emb.
                self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(d, 6 * d))

    def begin(
        self,
        x: torch.Tensor,  # [N_act,d]
        t_mod: torch.Tensor | None,  # [N_act,6,d] when adaln, else None
        cos: torch.Tensor,  # [N_act,head_dim]
        sin: torch.Tensor,  # [N_act,head_dim]
    ) -> dict:
        """Pre-attention projections from the block input (RoPE + QK-norm
        applied), plus the modulation tensors ``finish`` needs later."""
        attn = self.self_attn
        if self.use_adaln:
            assert t_mod is not None
            # 'shared': t_mod is already [N_act,6,d] from the trunk. 'per_block': t_mod is
            # the raw [N_act,d] timestep embedding and this block projects it itself.
            base = (
                self.time_projection(t_mod).view(-1, 6, self.hidden_size)
                if self.mod_per_block
                else t_mod
            )
            mod = base + self.modulation.unsqueeze(0)  # [N_act,6,d]
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mod.unbind(dim=1)
            h = self.input_layernorm(x) * (1 + scale_msa) + shift_msa
        else:
            gate_msa = shift_mlp = scale_mlp = gate_mlp = None
            h = self.input_layernorm(x)

        q = attn.q_norm(attn.q_proj(h).view(-1, attn.num_heads, attn.head_dim))
        if attn.self_attn_on:
            k = attn.k_norm(attn.k_proj(h).view(-1, attn.num_kv_heads, attn.head_dim))
            v = attn.v_proj(h).view(-1, attn.num_kv_heads, attn.head_dim)
            q, k = apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1)
        else:
            # No action k/v to rotate; the queries still need the same mrope frame as the
            # backbone keys they will attend, so rotate q against itself and drop the copy.
            k = v = None
            q, _ = apply_rotary_pos_emb(q, q, cos, sin, unsqueeze_dim=1)
        return dict(q=q, k=k, v=v, gate_msa=gate_msa, shift_mlp=shift_mlp, scale_mlp=scale_mlp, gate_mlp=gate_mlp)

    def finish(
        self,
        x: torch.Tensor,  # [N_act,d] (the same block input passed to begin)
        state: dict,
        layer_kv: tuple,
        seq_meta: dict,
    ) -> torch.Tensor:
        attn = self.self_attn
        gen_k, gen_v, und_k, und_v = layer_kv
        attn_out = action_joint_attention(
            state["q"].unsqueeze(0),
            state["k"].unsqueeze(0) if state["k"] is not None else None,
            state["v"].unsqueeze(0) if state["v"] is not None else None,
            gen_k,
            gen_v,
            und_k,
            und_v,
            cu_seqlens_act=seq_meta["cu_seqlens_act"],
            cu_seqlens_gen=seq_meta["cu_seqlens_gen"],
            cu_seqlens_und=seq_meta["cu_seqlens_und"],
            max_seqlen_act=seq_meta["max_seqlen_act"],
            max_seqlen_gen=seq_meta["max_seqlen_gen"],
            max_seqlen_und=seq_meta["max_seqlen_und"],
            include_self=attn.self_attn_on,
            include_cross=self.reads_backbone,
        )  # [N_act,num_heads*head_dim]
        attn_out = attn.o_proj(attn_out)  # [N_act,d]
        if self.attn_dropout is not None:
            attn_out = self.attn_final_dropout(self.attn_dropout(attn_out))

        if self.use_adaln:
            x = x + state["gate_msa"] * attn_out
            h = self.post_attention_layernorm(x) * (1 + state["scale_mlp"]) + state["shift_mlp"]
            x = x + state["gate_mlp"] * self._mlp(h)
        else:
            x = x + attn_out
            x = x + self._mlp(self.post_attention_layernorm(x))
        return x

    def _mlp(self, h: torch.Tensor) -> torch.Tensor:
        if self.mlp_hidden_dropout is None:
            return self.mlp(h)
        m = self.mlp
        hidden = self.mlp_hidden_dropout(m.act_fn(m.gate_proj(h)) * m.up_proj(h))
        return self.mlp_out_dropout(m.down_proj(hidden))

    def forward(
        self,
        x: torch.Tensor,  # [N_act,d]
        t_mod: torch.Tensor | None,  # [N_act,6,d] when adaln, else None
        cos: torch.Tensor,
        sin: torch.Tensor,
        layer_kv,
        seq_meta: dict,
    ) -> torch.Tensor:
        # Throughput patch AE7: training replays this block as CUDA graphs by default (``cuda_graphs.py``;
        # ``COSMOS_AE_CUDA_GRAPHS=0`` turns them off): keep it free of data-dependent shapes and host reads, and read
        # the captured K/V only inside ``cu_seqlens`` (the rows past them are zero padding). Run
        # ``test_cuda_graph_blocks_match_compiled_blocks`` after changing it.
        state = self.begin(x, t_mod, cos, sin)
        return self.finish(x, state, layer_kv, seq_meta)


class ActionDiT(nn.Module):
    """Action-expert trunk consuming packed action tokens + captured backbone K/V.

    Inputs follow the packed 1-D convention of the backbone: N_act action
    tokens across all samples, with int32 cumulative per-sample offsets.
    """

    def __init__(self, config: ActionExpertConfig, backbone_text_config):
        super().__init__()
        config.validate()
        self.config = config
        d = config.hidden_size

        if config.action_io == "domain_aware":
            self.action_in = DomainAwareLinear(config.action_dim, d, config.num_embodiment_domains)
            self.action_out = DomainAwareLinear(d, config.action_dim, config.num_embodiment_domains)
        else:
            self.action_in = nn.Linear(config.action_dim, d)
            self.action_out = nn.Linear(d, config.action_dim)
        if config.add_modality_embed:
            self.action_modality_embed = nn.Parameter(torch.zeros(d))

        self.time_embedder = TimestepEmbedder(d)
        if config.timestep_conditioning == "adaln_zero" and config.modulation_source == "shared":
            self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(d, 6 * d))

        self.blocks = nn.ModuleList(ActionExpertBlock(config, i) for i in range(config.num_layers))
        self.norm_out = Qwen3VLTextRMSNorm(d, eps=config.rms_norm_eps)

        # Same rotary as the backbone so mrope position ids from the packer
        # are shared verbatim (rope_style="mrope_shared").
        self.rotary_emb = Qwen3VLTextRotaryEmbedding(backbone_text_config)
        self.rotary_emb.float()

        # Under the meta-device build path (OmniMoTModel.build_net) real init runs
        # later via ActionExpertVFMNetwork.init_weights, after to_empty().
        if not next(self.parameters()).is_meta:
            self.init_weights()

    def init_weights(self) -> None:
        """Full (re)initialization of every parameter this module owns.

        Under the meta-device build path this runs after ``to_empty()``, when
        every tensor holds uninitialized memory — the values set in ``__init__``
        (e.g. the ``torch.zeros`` modulation) are gone, so nothing may be left
        out here.  The trunk init below is the ``init='scratch'`` starting
        point; ``init='interp_from_gen'`` overwrites the trunk from the gen
        tower afterwards (checkpoint-load time), but never the adaLN
        modulation / time / action-I/O modules.
        """
        if isinstance(self.action_in, DomainAwareLinear):
            std = 1.0 / math.sqrt(self.config.action_dim)
            nn.init.trunc_normal_(self.action_in.fc.weight, std=std, a=-3 * std, b=3 * std)
            nn.init.zeros_(self.action_in.bias.weight)
            std = 1.0 / math.sqrt(self.config.hidden_size)
            nn.init.trunc_normal_(self.action_out.fc.weight, std=std, a=-3 * std, b=3 * std)
            nn.init.zeros_(self.action_out.bias.weight)
        else:
            # action_io='shared_linear': plain nn.Linear in/out, initialized the same way (to_empty() left them
            # uninitialized like everything else).
            std = 1.0 / math.sqrt(self.config.action_dim)
            nn.init.trunc_normal_(self.action_in.weight, std=std, a=-3 * std, b=3 * std)
            nn.init.zeros_(self.action_in.bias)
            std = 1.0 / math.sqrt(self.config.hidden_size)
            nn.init.trunc_normal_(self.action_out.weight, std=std, a=-3 * std, b=3 * std)
            nn.init.zeros_(self.action_out.bias)
        self.time_embedder._init_weights()
        if self.config.timestep_conditioning == "adaln_zero" and self.config.modulation_source == "shared":
            # adaLN-Zero: modulation is exactly zero at init, so every block is
            # an identity map and the trunk output is independent of attention.
            nn.init.zeros_(self.time_projection[1].weight)
            nn.init.zeros_(self.time_projection[1].bias)
        if self.config.add_modality_embed:
            nn.init.zeros_(self.action_modality_embed)

        std = 0.02
        for block in self.blocks:
            if block.use_adaln:
                nn.init.zeros_(block.modulation)
                if block.mod_per_block:
                    # Same adaLN-Zero contract, just per block.
                    nn.init.zeros_(block.time_projection[1].weight)
                    nn.init.zeros_(block.time_projection[1].bias)
            attn = block.self_attn
            _attn_linears = (
                (attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj)
                if attn.self_attn_on
                else (attn.q_proj, attn.o_proj)
            )
            for linear in _attn_linears:
                nn.init.trunc_normal_(linear.weight, std=std, a=-3 * std, b=3 * std)
            for linear in (block.mlp.gate_proj, block.mlp.up_proj, block.mlp.down_proj):
                nn.init.trunc_normal_(linear.weight, std=std, a=-3 * std, b=3 * std)
            _norms = (
                (attn.q_norm, attn.k_norm) if attn.self_attn_on else (attn.q_norm,)
            )
            for norm in (*_norms, block.input_layernorm, block.post_attention_layernorm):
                nn.init.ones_(norm.weight)
        nn.init.ones_(self.norm_out.weight)

    def _rope_cos_sin(self, position_ids: torch.Tensor, device, dtype):
        # position_ids: [3,N_act] mrope ids from the packer; follow the
        # _impl_forward convention of injecting the batch dim in the middle.
        meta = torch.tensor([], dtype=dtype, device=device)
        cos, sin = self.rotary_emb(meta, position_ids=position_ids.unsqueeze(1))
        return cos.squeeze(0), sin.squeeze(0)  # [N_act,head_dim] each

    def prepare(
        self,
        action_tokens: torch.Tensor,  # [N_act,action_dim] noised (clean rows already blended)
        domain_ids: torch.Tensor,  # [N_act] long, per-token embodiment domain
        timesteps: torch.Tensor,  # [N_act] float, per-token (0 for clean rows)
        noisy_token_mask: torch.Tensor,  # [N_act] bool, True where tokens are noised
        position_ids: torch.Tensor,  # [3,N_act] mrope ids (packer output)
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor]:
        """Token embedding + timestep conditioning + rope tables → (x, t_mod, cos, sin)."""
        config = self.config
        if isinstance(self.action_in, DomainAwareLinear):
            x = self.action_in(action_tokens, domain_ids)  # [N_act,d]
        else:
            x = self.action_in(action_tokens)  # [N_act,d]
        if config.add_modality_embed:
            x = x + self.action_modality_embed.view(1, -1)

        # Timesteps embed in fp32 for numerical stability (backbone convention).
        with torch.autocast("cuda", enabled=True, dtype=torch.float32):
            t_emb = self.time_embedder(timesteps.to(torch.float32) * config.timestep_scale)  # [N_act,d]
        t_emb = t_emb.to(x.dtype)

        t_mod = None
        if config.timestep_conditioning == "adaln_zero":
            # 'per_block' hands the blocks the raw embedding and lets each project it.
            t_mod = (
                t_emb
                if config.modulation_source == "per_block"
                else self.time_projection(t_emb).view(-1, 6, config.hidden_size)  # [N_act,6,d]
            )
        else:
            x = torch.where(noisy_token_mask.unsqueeze(-1), x + t_emb, x)

        cos, sin = self._rope_cos_sin(position_ids, device=x.device, dtype=x.dtype)
        return x, t_mod, cos.to(x.dtype), sin.to(x.dtype)

    def head(self, x: torch.Tensor, domain_ids: torch.Tensor) -> torch.Tensor:
        x = self.norm_out(x)
        if isinstance(self.action_out, DomainAwareLinear):
            return self.action_out(x, domain_ids)  # [N_act,action_dim]
        return self.action_out(x)  # [N_act,action_dim]

    def forward(
        self,
        action_tokens: torch.Tensor,  # [N_act,action_dim] noised (clean rows already blended)
        domain_ids: torch.Tensor,  # [N_act] long, per-token embodiment domain
        timesteps: torch.Tensor,  # [N_act] float, per-token (0 for clean rows)
        noisy_token_mask: torch.Tensor,  # [N_act] bool, True where tokens are noised
        position_ids: torch.Tensor,  # [3,N_act] mrope ids (packer output)
        cu_seqlens_act: torch.Tensor,  # [B+1] int32
        max_seqlen_act: int,
        capture: KVCaptureMemoryState,
        backbone_num_layers: int,
    ) -> torch.Tensor:
        config = self.config
        x, t_mod, cos, sin = self.prepare(action_tokens, domain_ids, timesteps, noisy_token_mask, position_ids)
        seq_meta = self.seq_meta(capture, cu_seqlens_act, max_seqlen_act)

        layer_indices = config.num_backbone_layers(backbone_num_layers)
        for block, backbone_layer_idx in zip(self.blocks, layer_indices):
            layer_kv = self.layer_kv(block, capture.captured[backbone_layer_idx] if block.reads_backbone else None)
            x = block(x, t_mod, cos, sin, layer_kv, seq_meta)

        return self.head(x, domain_ids)

    def seq_meta(self, capture: KVCaptureMemoryState, cu_seqlens_act: torch.Tensor, max_seqlen_act: int) -> dict:
        """Varlen offsets of the action stream and the captured backbone streams (shared by the plain forward and
        the interleaved one, throughput patch AE2)."""
        use_und = self.config.cross_kv_source == "gen_und"
        return dict(
            cu_seqlens_act=cu_seqlens_act,
            cu_seqlens_gen=capture.cu_seqlens_gen,
            cu_seqlens_und=capture.cu_seqlens_und if use_und else None,
            max_seqlen_act=max_seqlen_act,
            max_seqlen_gen=capture.max_seqlen_gen,
            max_seqlen_und=capture.max_seqlen_und,
        )

    def layer_kv(self, block: nn.Module, kv: tuple | None) -> tuple:
        """The (gen K, gen V, und K, und V) ``block`` reads from one backbone layer's capture, und dropped under
        ``gen_only``. A self block under 'interleaved' never reads the capture; its entry in the layer mapping exists
        only to keep the zip aligned."""
        if not block.reads_backbone:
            return (None, None, None, None)
        gen_k, gen_v, und_k, und_v = kv
        use_und = self.config.cross_kv_source == "gen_und"
        return gen_k, gen_v, und_k if use_und else None, und_v if use_und else None
