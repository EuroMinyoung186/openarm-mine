# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""WAM DiT4DiT action head — torch-only vendored port for cosmos3.

Ported verbatim from the GR00T-based WAM DiT4DiT action head
(``gr00t/model/wam_dit4dit/action_head.py``) for coupling='dit4dit'; numerics
unchanged; torch-only.

Inlined dependencies (all byte-equivalent to what the source head builds):
  - ``gr00t/model/modules/dit.py``: ``DiT``, ``BasicTransformerBlock``,
    ``AdaLayerNorm``, ``TimestepEncoder`` (diffusers ModelMixin/ConfigMixin
    scaffolding replaced by ``nn.Module`` + a plain namespace ``self.config``
    holding the identical constructor args — same submodules, same init,
    same forward math).
  - diffusers 0.37.1 helpers used by those modules: ``Attention`` (default
    ``AttnProcessor2_0`` SDPA path), ``FeedForward`` + ``GELU``/``GEGLU``
    activations, ``Timesteps``/``get_timestep_embedding``,
    ``TimestepEmbedding``, ``SinusoidalPositionalEmbedding``.

The HF ``PretrainedConfig`` subclass (``WAMDiT4DiTConfig``) is replaced by the
plain ``@dataclass`` ``WAMDiT4DiTActionHeadConfig`` below, restricted to the
fields the head actually reads; defaults copied from
``gr00t/configs/model/wam_dit4dit.py`` (DiT4DiT paper recipe, DiT-B).

Flow-matching convention (DiT4DiT / CogACT — preserved verbatim):
    t ~ Beta(alpha=1.5, beta=1.0) / noise_s
    noisy    = (1 - t) * actions + t * noise
    velocity = noise - actions                (training target)
    inference: Euler from t=1 -> 0, actions = actions - dt * pred_velocity

Cross-attention K/V dim == ``config.backbone_embedding_dim`` — the backbone
features (``vl_embeds``) are consumed at backbone width directly, WITHOUT any
projector (4096 for Cosmos3-Nano; Wan2.2 fed 3072 the same way).

Scratch init is intended (no ``interp_from_gen``): all modules use default
PyTorch init except ``position_embedding`` (normal std=0.02), exactly as the
source.
"""

import math
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Beta

# =====================================================================
# Inlined diffusers 0.37.1 helpers (diffusers/models/embeddings.py,
# activations.py, attention.py, attention_processor.py) — reduced to the
# code paths the DiT below actually exercises; numerics identical.
# =====================================================================


def get_timestep_embedding(
    timesteps: torch.Tensor,
    embedding_dim: int,
    flip_sin_to_cos: bool = False,
    downscale_freq_shift: float = 1,
    scale: float = 1,
    max_period: int = 10000,
) -> torch.Tensor:
    """diffusers.models.embeddings.get_timestep_embedding (verbatim)."""
    assert len(timesteps.shape) == 1, "Timesteps should be a 1d-array"

    half_dim = embedding_dim // 2
    exponent = -math.log(max_period) * torch.arange(
        start=0, end=half_dim, dtype=torch.float32, device=timesteps.device
    )
    exponent = exponent / (half_dim - downscale_freq_shift)

    emb = torch.exp(exponent)
    emb = timesteps[:, None].float() * emb[None, :]

    # scale embeddings
    emb = scale * emb

    # concat sine and cosine embeddings
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)

    # flip sine and cosine embeddings
    if flip_sin_to_cos:
        emb = torch.cat([emb[:, half_dim:], emb[:, :half_dim]], dim=-1)

    # zero pad
    if embedding_dim % 2 == 1:
        emb = torch.nn.functional.pad(emb, (0, 1, 0, 0))
    return emb


class Timesteps(nn.Module):
    """diffusers.models.embeddings.Timesteps (verbatim)."""

    def __init__(
        self, num_channels: int, flip_sin_to_cos: bool, downscale_freq_shift: float, scale: int = 1
    ):
        super().__init__()
        self.num_channels = num_channels
        self.flip_sin_to_cos = flip_sin_to_cos
        self.downscale_freq_shift = downscale_freq_shift
        self.scale = scale

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        t_emb = get_timestep_embedding(
            timesteps,
            self.num_channels,
            flip_sin_to_cos=self.flip_sin_to_cos,
            downscale_freq_shift=self.downscale_freq_shift,
            scale=self.scale,
        )
        return t_emb


class TimestepEmbedding(nn.Module):
    """diffusers.models.embeddings.TimestepEmbedding — act_fn='silu' path,
    no cond_proj / out_dim / post_act (the only configuration used here)."""

    def __init__(self, in_channels: int, time_embed_dim: int):
        super().__init__()
        self.linear_1 = nn.Linear(in_channels, time_embed_dim, True)
        self.cond_proj = None
        self.act = nn.SiLU()
        self.linear_2 = nn.Linear(time_embed_dim, time_embed_dim, True)
        self.post_act = None

    def forward(self, sample: torch.Tensor) -> torch.Tensor:
        sample = self.linear_1(sample)
        sample = self.act(sample)
        sample = self.linear_2(sample)
        return sample


class SinusoidalPositionalEmbedding(nn.Module):
    """diffusers.models.embeddings.SinusoidalPositionalEmbedding (verbatim).

    Additive fixed positional table applied inside transformer blocks when
    ``positional_embeddings='sinusoidal'`` (the diffusion_model_cfg used by the
    WAM DiT4DiT recipe sets it to None, so this stays unused there — kept for
    exact structural parity with the source DiT defaults)."""

    def __init__(self, embed_dim: int, max_seq_length: int = 32):
        super().__init__()
        position = torch.arange(max_seq_length).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, embed_dim, 2) * (-math.log(10000.0) / embed_dim))
        pe = torch.zeros(1, max_seq_length, embed_dim)
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, seq_length, _ = x.shape
        x = x + self.pe[:, :seq_length]
        return x


class GELU(nn.Module):
    """diffusers.models.activations.GELU (verbatim, minus the mps/torch<2 shim)."""

    def __init__(self, dim_in: int, dim_out: int, approximate: str = "none", bias: bool = True):
        super().__init__()
        self.proj = nn.Linear(dim_in, dim_out, bias=bias)
        self.approximate = approximate

    def gelu(self, gate: torch.Tensor) -> torch.Tensor:
        return F.gelu(gate, approximate=self.approximate)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.proj(hidden_states)
        hidden_states = self.gelu(hidden_states)
        return hidden_states


class GEGLU(nn.Module):
    """diffusers.models.activations.GEGLU (verbatim, minus mps/npu shims)."""

    def __init__(self, dim_in: int, dim_out: int, bias: bool = True):
        super().__init__()
        self.proj = nn.Linear(dim_in, dim_out * 2, bias=bias)

    def gelu(self, gate: torch.Tensor) -> torch.Tensor:
        return F.gelu(gate)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.proj(hidden_states)
        hidden_states, gate = hidden_states.chunk(2, dim=-1)
        return hidden_states * self.gelu(gate)


class FeedForward(nn.Module):
    """diffusers.models.attention.FeedForward — gelu / gelu-approximate /
    geglu activations (the ones reachable from this DiT)."""

    def __init__(
        self,
        dim: int,
        dim_out: Optional[int] = None,
        mult: int = 4,
        dropout: float = 0.0,
        activation_fn: str = "geglu",
        final_dropout: bool = False,
        inner_dim: Optional[int] = None,
        bias: bool = True,
    ):
        super().__init__()
        if inner_dim is None:
            inner_dim = int(dim * mult)
        dim_out = dim_out if dim_out is not None else dim

        if activation_fn == "gelu":
            act_fn = GELU(dim, inner_dim, bias=bias)
        elif activation_fn == "gelu-approximate":
            act_fn = GELU(dim, inner_dim, approximate="tanh", bias=bias)
        elif activation_fn == "geglu":
            act_fn = GEGLU(dim, inner_dim, bias=bias)
        else:
            raise ValueError(f"Unsupported activation_fn in vendored FeedForward: {activation_fn!r}")

        self.net = nn.ModuleList([])
        # project in
        self.net.append(act_fn)
        # project dropout
        self.net.append(nn.Dropout(dropout))
        # project out
        self.net.append(nn.Linear(inner_dim, dim_out, bias=bias))
        # FF as used in Vision Transformer, MLP-Mixer, etc. have a final dropout
        if final_dropout:
            self.net.append(nn.Dropout(dropout))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        for module in self.net:
            hidden_states = module(hidden_states)
        return hidden_states


class Attention(nn.Module):
    """diffusers.models.attention_processor.Attention, reduced to the exact
    configuration BasicTransformerBlock builds (no qk_norm / group_norm /
    spatial_norm / added_kv / norm_cross; default AttnProcessor2_0), with the
    processor's SDPA math inlined into ``forward``. Same parameters, same init
    (default ``nn.Linear`` init), same forward numerics."""

    def __init__(
        self,
        query_dim: int,
        cross_attention_dim: Optional[int] = None,
        heads: int = 8,
        dim_head: int = 64,
        dropout: float = 0.0,
        bias: bool = False,
        upcast_attention: bool = False,
        out_bias: bool = True,
    ):
        super().__init__()
        self.inner_dim = dim_head * heads
        self.query_dim = query_dim
        self.use_bias = bias
        self.is_cross_attention = cross_attention_dim is not None
        self.cross_attention_dim = (
            cross_attention_dim if cross_attention_dim is not None else query_dim
        )
        self.upcast_attention = upcast_attention  # unused by the SDPA processor (parity attr)
        self.rescale_output_factor = 1.0
        self.residual_connection = False
        self.dropout = dropout
        self.out_dim = query_dim
        self.scale = dim_head**-0.5  # scale_qk=True default (== SDPA's default scale)
        self.heads = heads

        self.to_q = nn.Linear(query_dim, self.inner_dim, bias=bias)
        self.to_k = nn.Linear(self.cross_attention_dim, self.inner_dim, bias=bias)
        self.to_v = nn.Linear(self.cross_attention_dim, self.inner_dim, bias=bias)
        self.to_out = nn.ModuleList([])
        self.to_out.append(nn.Linear(self.inner_dim, self.out_dim, bias=out_bias))
        self.to_out.append(nn.Dropout(dropout))

    def prepare_attention_mask(
        self, attention_mask: torch.Tensor, target_length: int, batch_size: int, out_dim: int = 3
    ) -> torch.Tensor:
        """Verbatim (non-mps path) diffusers Attention.prepare_attention_mask."""
        head_size = self.heads
        if attention_mask is None:
            return attention_mask

        current_length: int = attention_mask.shape[-1]
        if current_length != target_length:
            attention_mask = F.pad(attention_mask, (0, target_length), value=0.0)

        if out_dim == 3:
            if attention_mask.shape[0] < batch_size * head_size:
                attention_mask = attention_mask.repeat_interleave(
                    head_size, dim=0, output_size=attention_mask.shape[0] * head_size
                )
        elif out_dim == 4:
            attention_mask = attention_mask.unsqueeze(1)
            attention_mask = attention_mask.repeat_interleave(
                head_size, dim=1, output_size=attention_mask.shape[1] * head_size
            )

        return attention_mask

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # AttnProcessor2_0.__call__ (3D-input path), inlined verbatim.
        batch_size, sequence_length, _ = (
            hidden_states.shape if encoder_hidden_states is None else encoder_hidden_states.shape
        )

        if attention_mask is not None:
            attention_mask = self.prepare_attention_mask(attention_mask, sequence_length, batch_size)
            # scaled_dot_product_attention expects attention_mask shape to be
            # (batch, heads, source_length, target_length)
            attention_mask = attention_mask.view(batch_size, self.heads, -1, attention_mask.shape[-1])

        query = self.to_q(hidden_states)

        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states

        key = self.to_k(encoder_hidden_states)
        value = self.to_v(encoder_hidden_states)

        inner_dim = key.shape[-1]
        head_dim = inner_dim // self.heads

        query = query.view(batch_size, -1, self.heads, head_dim).transpose(1, 2)
        key = key.view(batch_size, -1, self.heads, head_dim).transpose(1, 2)
        value = value.view(batch_size, -1, self.heads, head_dim).transpose(1, 2)

        # the output of sdp = (batch, num_heads, seq_len, head_dim)
        hidden_states = F.scaled_dot_product_attention(
            query, key, value, attn_mask=attention_mask, dropout_p=0.0, is_causal=False
        )

        hidden_states = hidden_states.transpose(1, 2).reshape(
            batch_size, -1, self.heads * head_dim
        )
        hidden_states = hidden_states.to(query.dtype)

        # linear proj
        hidden_states = self.to_out[0](hidden_states)
        # dropout
        hidden_states = self.to_out[1](hidden_states)

        hidden_states = hidden_states / self.rescale_output_factor

        return hidden_states


class ExternalKVCrossAttention(nn.Module):
    """Cross-attention over K/V the BACKBONE already computed (``cross_kv_stage='attn_kv'``).

    The ``Attention`` above owns to_q/to_k/to_v and re-projects backbone hidden states into
    its own space. This one owns to_q and to_out only: k and v arrive as
    ``[B,S,kv_num_heads,kv_head_dim]`` straight out of the backbone's attention, where
    k_proj -> k_norm -> mrope rotation have already run (kv_capture.py). Re-projecting them
    would throw the rotation away, which is the whole point of this path.

    Consequences, all of them checked at build time:
      - the query must be cut into ``kv_head_dim``-wide heads, so ``dim % kv_head_dim == 0``;
      - the backbone is GQA (32 q heads over 8 kv heads), so the head count must be a whole
        multiple of ``kv_num_heads`` and k/v are repeated to match (``n_rep``);
      - SDPA's default scale is ``kv_head_dim ** -0.5``, the backbone's own scale, so the
        logits land on the same footing the keys were trained with.

    ``q_rope`` is ``(cos, sin)`` at ``[B,T,kv_head_dim]``, built by the caller from the
    ACTION tokens' mrope ids. Keys are already rotated; leaving the queries unrotated is a
    silent frame mismatch, so passing None here is an explicit ablation, not a default.
    """

    def __init__(
        self,
        query_dim: int,
        kv_num_heads: int,
        kv_head_dim: int,
        dropout: float = 0.0,
        bias: bool = False,
        out_bias: bool = True,
    ):
        super().__init__()
        assert query_dim % kv_head_dim == 0, (
            f"cross_kv_stage='attn_kv': head inner dim {query_dim} is not a whole number of "
            f"kv_head_dim={kv_head_dim} heads — the query cannot be cut to the backbone's key "
            f"width. Size the head at heads x {kv_head_dim} (e.g. 8 x 128 = 1024)."
        )
        heads = query_dim // kv_head_dim
        assert heads % kv_num_heads == 0, (
            f"cross_kv_stage='attn_kv': {heads} query heads is not a multiple of the backbone's "
            f"kv_num_heads={kv_num_heads}, so the GQA repeat is not an integer."
        )
        self.heads = heads
        self.kv_num_heads = kv_num_heads
        self.dim_head = kv_head_dim
        self.n_rep = heads // kv_num_heads
        self.inner_dim = query_dim
        self.query_dim = query_dim
        self.to_q = nn.Linear(query_dim, self.inner_dim, bias=bias)
        self.to_out = nn.ModuleList([])
        self.to_out.append(nn.Linear(self.inner_dim, query_dim, bias=out_bias))
        self.to_out.append(nn.Dropout(dropout))

    def forward(
        self,
        hidden_states: torch.Tensor,  # [B,T,dim]
        kv: tuple,                    # (k, v), each [B,S,kv_num_heads,kv_head_dim]
        q_rope: Optional[tuple] = None,  # (cos, sin), each [B,T,kv_head_dim]
    ) -> torch.Tensor:
        # Local import: qwen3_vl pulls transformers, and this module is imported by the
        # CPU smoke path too — keep the cost on the arm that actually uses it.
        from cosmos_framework.model.generator.reasoner.qwen3_vl.qwen3_vl import apply_rotary_pos_emb

        k, v = kv
        b, t, _ = hidden_states.shape
        assert k.shape == v.shape and k.shape[0] == b, f"k{tuple(k.shape)} v{tuple(v.shape)} vs B={b}"
        assert k.shape[2:] == (self.kv_num_heads, self.dim_head), (
            f"cross_kv_stage='attn_kv' expects [B,S,{self.kv_num_heads},{self.dim_head}] K/V, "
            f"got {tuple(k.shape)}"
        )
        query = self.to_q(hidden_states).view(b, t, self.heads, self.dim_head)
        if q_rope is not None:
            cos, sin = q_rope
            # unsqueeze_dim=2 puts the broadcast axis on the head dim of [B,T,H,D]. The
            # function rotates a q/k PAIR; the keys are already rotated, so the second
            # slot is a throwaway (the backbone does the same trick for its und keys).
            query, _ = apply_rotary_pos_emb(query, query, cos, sin, unsqueeze_dim=2)
        query = query.transpose(1, 2)  # [B,H,T,D]
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=2)
            v = v.repeat_interleave(self.n_rep, dim=2)
        key = k.transpose(1, 2)    # [B,H,S,D]
        value = v.transpose(1, 2)  # [B,H,S,D]
        out = F.scaled_dot_product_attention(
            query, key.to(query.dtype), value.to(query.dtype), attn_mask=None, dropout_p=0.0, is_causal=False
        )
        out = out.transpose(1, 2).reshape(b, t, self.heads * self.dim_head).to(query.dtype)
        out = self.to_out[0](out)
        out = self.to_out[1](out)
        return out


# =====================================================================
# Inlined gr00t/model/modules/dit.py (verbatim; ModelMixin/ConfigMixin
# replaced by nn.Module + SimpleNamespace config)
# =====================================================================


class TimestepEncoder(nn.Module):
    def __init__(self, embedding_dim, compute_dtype=torch.float32):
        super().__init__()
        self.time_proj = Timesteps(num_channels=256, flip_sin_to_cos=True, downscale_freq_shift=1)
        self.timestep_embedder = TimestepEmbedding(in_channels=256, time_embed_dim=embedding_dim)

    def forward(self, timesteps):
        dtype = next(self.parameters()).dtype
        timesteps_proj = self.time_proj(timesteps).to(dtype)
        timesteps_emb = self.timestep_embedder(timesteps_proj)  # (N, D)
        return timesteps_emb


class AdaLayerNorm(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        norm_elementwise_affine: bool = False,
        norm_eps: float = 1e-5,
        chunk_dim: int = 0,
    ):
        super().__init__()
        self.chunk_dim = chunk_dim
        output_dim = embedding_dim * 2
        self.silu = nn.SiLU()
        self.linear = nn.Linear(embedding_dim, output_dim)
        self.norm = nn.LayerNorm(output_dim // 2, norm_eps, norm_elementwise_affine)

    def forward(
        self,
        x: torch.Tensor,
        temb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        temb = self.linear(self.silu(temb))
        scale, shift = temb.chunk(2, dim=1)
        x = self.norm(x) * (1 + scale[:, None]) + shift[:, None]
        return x


class BasicTransformerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_attention_heads: int,
        attention_head_dim: int,
        dropout=0.0,
        cross_attention_dim: Optional[int] = None,
        activation_fn: str = "geglu",
        attention_bias: bool = False,
        upcast_attention: bool = False,
        norm_elementwise_affine: bool = True,
        norm_type: str = "layer_norm",  # 'layer_norm', 'ada_norm'
        norm_eps: float = 1e-5,
        final_dropout: bool = False,
        attention_type: str = "default",
        positional_embeddings: Optional[str] = None,
        num_positional_embeddings: Optional[int] = None,
        ff_inner_dim: Optional[int] = None,
        ff_bias: bool = True,
        attention_out_bias: bool = True,
        external_kv: bool = False,
        kv_num_heads: int = 8,
        kv_head_dim: int = 128,
    ):
        super().__init__()
        self.dim = dim
        self.num_attention_heads = num_attention_heads
        self.attention_head_dim = attention_head_dim
        self.dropout = dropout
        self.cross_attention_dim = cross_attention_dim
        self.activation_fn = activation_fn
        self.attention_bias = attention_bias
        self.norm_elementwise_affine = norm_elementwise_affine
        self.positional_embeddings = positional_embeddings
        self.num_positional_embeddings = num_positional_embeddings
        self.norm_type = norm_type

        if positional_embeddings and (num_positional_embeddings is None):
            raise ValueError(
                "If `positional_embedding` type is defined, `num_positition_embeddings` must also be defined."
            )

        if positional_embeddings == "sinusoidal":
            self.pos_embed = SinusoidalPositionalEmbedding(
                dim, max_seq_length=num_positional_embeddings
            )
        else:
            self.pos_embed = None

        # Define 3 blocks. Each block has its own normalization layer.
        # 1. Self-Attn
        if norm_type == "ada_norm":
            self.norm1 = AdaLayerNorm(dim)
        else:
            self.norm1 = nn.LayerNorm(dim, elementwise_affine=norm_elementwise_affine, eps=norm_eps)

        # external_kv is set on CROSS blocks only (the caller passes cross_attention_dim
        # None for the self-attention ones, which keep the vendored Attention verbatim).
        self.external_kv = bool(external_kv) and cross_attention_dim is not None
        if self.external_kv:
            self.attn1 = ExternalKVCrossAttention(
                query_dim=dim,
                kv_num_heads=kv_num_heads,
                kv_head_dim=kv_head_dim,
                dropout=dropout,
                bias=attention_bias,
                out_bias=attention_out_bias,
            )
        else:
            self.attn1 = Attention(
                query_dim=dim,
                heads=num_attention_heads,
                dim_head=attention_head_dim,
                dropout=dropout,
                bias=attention_bias,
                cross_attention_dim=cross_attention_dim,
                upcast_attention=upcast_attention,
                out_bias=attention_out_bias,
            )

        # 3. Feed-forward
        self.norm3 = nn.LayerNorm(dim, norm_eps, norm_elementwise_affine)
        self.ff = FeedForward(
            dim,
            dropout=dropout,
            activation_fn=activation_fn,
            final_dropout=final_dropout,
            inner_dim=ff_inner_dim,
            bias=ff_bias,
        )
        if final_dropout:
            self.final_dropout = nn.Dropout(dropout)
        else:
            self.final_dropout = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        encoder_attention_mask: Optional[torch.Tensor] = None,
        temb: Optional[torch.LongTensor] = None,
        q_rope: Optional[tuple] = None,
    ) -> torch.Tensor:
        # 0. Self-Attention
        if self.norm_type == "ada_norm":
            norm_hidden_states = self.norm1(hidden_states, temb)
        else:
            norm_hidden_states = self.norm1(hidden_states)

        if self.pos_embed is not None:
            norm_hidden_states = self.pos_embed(norm_hidden_states)

        if self.external_kv:
            # encoder_hidden_states is the backbone's (k, v) pair for this block. No mask:
            # the stage is gen_only and the future-token count is uniform per sample
            # (network._dit4dit_dense_future asserts it).
            assert encoder_attention_mask is None, (
                "cross_kv_stage='attn_kv' has no masked K/V half (gen_only, uniform S)"
            )
            attn_output = self.attn1(norm_hidden_states, encoder_hidden_states, q_rope=q_rope)
        else:
            attn_output = self.attn1(
                norm_hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                attention_mask=(
                    encoder_attention_mask if encoder_hidden_states is not None else attention_mask
                ),
            )
        if self.final_dropout:
            attn_output = self.final_dropout(attn_output)

        hidden_states = attn_output + hidden_states
        if hidden_states.ndim == 4:
            hidden_states = hidden_states.squeeze(1)

        # 4. Feed-forward
        norm_hidden_states = self.norm3(hidden_states)
        ff_output = self.ff(norm_hidden_states)

        hidden_states = ff_output + hidden_states
        if hidden_states.ndim == 4:
            hidden_states = hidden_states.squeeze(1)
        return hidden_states


class DiT(nn.Module):
    _supports_gradient_checkpointing = True

    def __init__(
        self,
        num_attention_heads: int = 8,
        attention_head_dim: int = 64,
        output_dim: int = 26,
        num_layers: int = 12,
        dropout: float = 0.1,
        attention_bias: bool = True,
        activation_fn: str = "gelu-approximate",
        num_embeds_ada_norm: Optional[int] = 1000,
        upcast_attention: bool = False,
        norm_type: str = "ada_norm",
        norm_elementwise_affine: bool = False,
        norm_eps: float = 1e-5,
        max_num_positional_embeddings: int = 512,
        compute_dtype=torch.float32,
        final_dropout: bool = True,
        positional_embeddings: Optional[str] = "sinusoidal",
        interleave_self_attention=False,
        cross_attention_dim: Optional[int] = None,
        external_kv: bool = False,
        kv_num_heads: int = 8,
        kv_head_dim: int = 128,
    ):
        super().__init__()

        # Plain-namespace stand-in for diffusers' @register_to_config
        # (`self.config.<field>` / attribute passthrough behave identically).
        self.config = SimpleNamespace(
            num_attention_heads=num_attention_heads,
            attention_head_dim=attention_head_dim,
            output_dim=output_dim,
            num_layers=num_layers,
            dropout=dropout,
            attention_bias=attention_bias,
            activation_fn=activation_fn,
            num_embeds_ada_norm=num_embeds_ada_norm,
            upcast_attention=upcast_attention,
            norm_type=norm_type,
            norm_elementwise_affine=norm_elementwise_affine,
            norm_eps=norm_eps,
            max_num_positional_embeddings=max_num_positional_embeddings,
            compute_dtype=compute_dtype,
            final_dropout=final_dropout,
            positional_embeddings=positional_embeddings,
            interleave_self_attention=interleave_self_attention,
            cross_attention_dim=cross_attention_dim,
            external_kv=external_kv,
            kv_num_heads=kv_num_heads,
            kv_head_dim=kv_head_dim,
        )

        self.external_kv = bool(external_kv)
        self.attention_head_dim = attention_head_dim
        self.inner_dim = self.config.num_attention_heads * self.config.attention_head_dim
        self.gradient_checkpointing = False

        # Timestep encoder
        self.timestep_encoder = TimestepEncoder(
            embedding_dim=self.inner_dim, compute_dtype=self.config.compute_dtype
        )

        all_blocks = []
        for idx in range(self.config.num_layers):
            use_self_attn = idx % 2 == 1 and interleave_self_attention
            curr_cross_attention_dim = cross_attention_dim if not use_self_attn else None

            all_blocks += [
                BasicTransformerBlock(
                    self.inner_dim,
                    self.config.num_attention_heads,
                    self.config.attention_head_dim,
                    dropout=self.config.dropout,
                    activation_fn=self.config.activation_fn,
                    attention_bias=self.config.attention_bias,
                    upcast_attention=self.config.upcast_attention,
                    norm_type=norm_type,
                    norm_elementwise_affine=self.config.norm_elementwise_affine,
                    norm_eps=self.config.norm_eps,
                    positional_embeddings=positional_embeddings,
                    num_positional_embeddings=self.config.max_num_positional_embeddings,
                    final_dropout=final_dropout,
                    cross_attention_dim=curr_cross_attention_dim,
                    external_kv=external_kv,
                    kv_num_heads=kv_num_heads,
                    kv_head_dim=kv_head_dim,
                )
            ]
        self.transformer_blocks = nn.ModuleList(all_blocks)

        # Output blocks
        self.norm_out = nn.LayerNorm(self.inner_dim, elementwise_affine=False, eps=1e-6)
        self.proj_out_1 = nn.Linear(self.inner_dim, 2 * self.inner_dim)
        self.proj_out_2 = nn.Linear(self.inner_dim, self.config.output_dim)
        print(
            "Total number of DiT parameters: ",
            sum(p.numel() for p in self.parameters() if p.requires_grad),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,  # Shape: (B, T, D)
        encoder_hidden_states,  # (B, S, D), or one such tensor PER CROSS BLOCK
        timestep: Optional[torch.LongTensor] = None,
        encoder_attention_mask: Optional[torch.Tensor] = None,
        return_all_hidden_states: bool = False,
        q_rope: Optional[tuple] = None,
    ):
        # Encode timesteps
        temb = self.timestep_encoder(timestep)

        # Process through transformer blocks - single pass through the blocks
        hidden_states = hidden_states.contiguous()
        if self.external_kv:
            # cross_kv_stage='attn_kv': encoder_hidden_states is ONE (k, v) pair per cross
            # block — the head normalises it to that shape (a single tap is broadcast), so
            # there is no tensor-vs-list ambiguity to resolve against the (k, v) tuple.
            multi_kv = True
            assert isinstance(encoder_hidden_states, (list, tuple)) and all(
                isinstance(e, tuple) and len(e) == 2 for e in encoder_hidden_states
            ), "external K/V expects a list of (k, v) pairs, one per cross block"
            encoder_hidden_states = [
                (k.contiguous(), v.contiguous()) for k, v in encoder_hidden_states
            ]
        else:
            # A list means multi-layer conditioning: cross block j reads its OWN backbone
            # layer (network._dit4dit_capture built one K/V per tap, in ascending layer
            # order, so deeper blocks see deeper features — the ActionDiT identity mapping's
            # arrangement). A single tensor is the one-layer arm, unchanged.
            multi_kv = isinstance(encoder_hidden_states, (list, tuple))
            if multi_kv:
                encoder_hidden_states = [e.contiguous() for e in encoder_hidden_states]
            else:
                encoder_hidden_states = encoder_hidden_states.contiguous()
        cross_idx = 0

        all_hidden_states = [hidden_states]

        # Process through transformer blocks
        for idx, block in enumerate(self.transformer_blocks):
            if idx % 2 == 1 and self.config.interleave_self_attention:
                hidden_states = block(
                    hidden_states,
                    attention_mask=None,
                    encoder_hidden_states=None,
                    encoder_attention_mask=None,
                    temb=temb,
                )
            else:
                kv = encoder_hidden_states[cross_idx] if multi_kv else encoder_hidden_states
                cross_idx += 1
                hidden_states = block(
                    hidden_states,
                    attention_mask=None,
                    encoder_hidden_states=kv,
                    # Source passed None here and the caller never had a mask to give;
                    # with a two-stream K/V the padded text slots MUST be masked, so the
                    # argument is now threaded through. None (every existing arm) keeps
                    # the previous numerics exactly.
                    encoder_attention_mask=encoder_attention_mask,
                    temb=temb,
                    q_rope=q_rope,
                )
            all_hidden_states.append(hidden_states)
        assert not multi_kv or cross_idx == len(encoder_hidden_states), (
            f"multi-layer K/V: {len(encoder_hidden_states)} taps for {cross_idx} cross blocks"
        )

        # Output processing
        conditioning = temb
        shift, scale = self.proj_out_1(F.silu(conditioning)).chunk(2, dim=1)
        hidden_states = self.norm_out(hidden_states) * (1 + scale[:, None]) + shift[:, None]
        if return_all_hidden_states:
            return self.proj_out_2(hidden_states), all_hidden_states
        else:
            return self.proj_out_2(hidden_states)


# =====================================================================
# Plain-dataclass config (replaces the HF PretrainedConfig subclass
# WAMDiT4DiTConfig; only the fields the action head reads, defaults from
# gr00t/configs/model/wam_dit4dit.py — DiT4DiT paper recipe / DiT-B)
# =====================================================================


@dataclass
class WAMDiT4DiTActionHeadConfig:
    # Action-head architecture
    action_head_model_type: str = "dit"
    hidden_size: int = 2560               # action_decoder / state_encoder MLP hidden
    input_embedding_dim: int = 768        # DiT-B inner_dim (12 x 64)
    backbone_embedding_dim: int = 2048    # cross-attn KV dim (4096 for Cosmos3-Nano)
    max_action_dim: int = 32
    action_horizon: int = 16
    max_state_dim: int = 64               # 0/None disables the state encoder
    add_pos_embed: bool = True
    max_seq_len: int = 1024
    # Build the 2-row stream marker added to the cross-attention K/V (row 0 = the
    # backbone's gen/vision tokens, row 1 = its und/text tokens) so one to_k/to_v can
    # tell the two apart — they come from different MoT experts, so they are two
    # distributions, not one. Zero-initialised: the arm starts out reading exactly the
    # raw backbone hiddens and learns a separation only if it pays. Off by default,
    # which also keeps the module (and the state dict) identical for existing arms.
    # The network sets this from action_expert.dit4dit_cross_kv_source.
    cross_kv_modality_embed: bool = False
    # Position identity for the vision half of the cross-attention K/V.
    # "none" (default) = the ported behavior: the future vision tokens carry no explicit
    # position, so the head attends them as a set. "learned" adds a zero-initialised
    # per-slot embedding at the backbone width, added before to_k/to_v — the cheapest way
    # to give the head "which future frame / which patch is this", which the ActionDiT
    # arms get for free from the backbone's RoPE-applied k/v.
    kv_pos_embed: str = "none"  # "none" | "learned"
    max_kv_seq_len: int = 1024  # rows in the K/V position table (must cover S)
    # WHICH TENSOR the cross-attention treats as K/V.
    # "hidden" (default, the ported behavior): the backbone's block-output hidden states,
    # re-projected here by to_k/to_v at backbone_embedding_dim -> inner dim.
    # "attn_kv": the backbone's OWN k/v for that layer (k_proj -> k_norm -> mrope already
    # applied), handed in as [B,S,kv_num_heads,kv_head_dim]. The cross blocks then have no
    # to_k/to_v — they attend those keys directly, which is what the ActionDiT arms do.
    # Requires the head's cross geometry to line up with the backbone's: inner dim must be
    # a whole number of kv_head_dim-wide heads, and that head count a multiple of
    # kv_num_heads (GQA repeat). With the DiT-B default (12 x 64) it does NOT — this stage
    # is meant to run on the 8 x 128 head, which is why the two ship as one pair of arms.
    cross_kv_stage: str = "hidden"  # "hidden" | "attn_kv"
    kv_num_heads: int = 8    # attn_kv: the backbone's num_key_value_heads
    kv_head_dim: int = 128   # attn_kv: the backbone's head_dim
    # Rotary on the head's cross-attention QUERIES. "none" leaves them unrotated, which is
    # the only correct choice against "hidden" K/V (nothing on that side is rotated).
    # "mrope_shared" rotates them with the backbone's own rotary at the ACTION tokens'
    # mrope ids — the packer's ids, the same ones the ActionDiT reads (rope_style=
    # 'mrope_shared'), so query and key share one coordinate frame and q.k carries relative
    # position across the action/video boundary. The caller supplies (cos, sin); the head
    # never builds them, because only the network/server side owns the pack they come from.
    query_rope: str = "none"  # "none" | "mrope_shared"

    # Flow matching (DiT4DiT convention: t=1 noise, t=0 clean)
    noise_beta_alpha: float = 1.5
    noise_beta_beta: float = 1.0
    noise_s: float = 0.999
    # Training time density. "beta" (source) draws t ~ Beta(alpha, beta)/noise_s.
    # "waver" swaps in the video tower's own sampler (cosmos TrainTimeSampler), which
    # is legitimate because the two parameterizations are IDENTICAL: cosmos writes
    # x_t = noise*t + clean*(1-t) with target noise-clean, and so does this head — so
    # sigma and t are the same variable and no conversion is needed.
    # "logitnormal" [FRED 4-arm addition] is the framework's ACTION sampler, verbatim: with
    # train_time_shift=5 it is exactly what the one_way/joint arms put on their action stream
    # (rectified_flow_training_config.train_time_action_distribution=logitnormal, shift_action=5),
    # so a dit4dit arm and a MoT arm train their action heads on the same time density.
    train_time_schedule: str = "beta"  # "beta" | "waver" | "logitnormal"
    train_time_shift: float = 1.0
    """Shift warp applied to the waver / logitnormal sample: sigma = s*t / (1 + (s-1)*t). 1.0 = none.
    The RoboCasa video tower trains at shift 3 for the "256" resolution bucket (the
    320x192 canvas), which is what the sharedsched arms put on their action stream."""
    num_timestep_buckets: int = 1000
    num_inference_timesteps: int = 4
    # Inference time grid. "uniform" (source behavior) spaces the Euler steps evenly
    # over t in [1,0]; "beta" places them at quantiles of the TRAINING time density
    # Beta(noise_beta_alpha, noise_beta_beta), so the steps land where the head was
    # actually supervised — the same reallocation UniPC's `shift` does for the
    # ActionDiT arms, which serve at shift 5.0 while this head had no equivalent.
    # "shift" is the UniPC grid every ActionDiT arm serves on: a uniform grid warped by
    # sigma = s*u / (1 + (s-1)*u), identical to FlowUniPCMultistepScheduler.set_timesteps.
    inference_time_schedule: str = "uniform"  # "uniform" | "beta" | "shift"
    inference_time_shift: float = 5.0
    """UniPC shift for inference_time_schedule='shift'. 5.0 = the action-policy serving
    default (--shift), so a head served this way sits on the same grid as the ActionDiT
    arms. Note those arms TRAIN at 3 for the "256" bucket and still serve at 5."""
    inference_sampler: str = "euler"  # "euler" | "unipc"
    """Integrator over the time grid. "euler" (source behavior): actions -= dt * v at each node.
    "unipc": the FlowUniPCMultistepScheduler the MoT action expert is sampled with at serving
    (solver_order 2, bh2, x0-prediction with corrector, lower_order_final; built as omni_mot_model
    builds it — sampler shift 1, then set_timesteps(shift=inference_time_shift)), with its state in
    fp32 like the serving noise and the model fed / answering in its own dtype like the MoT velocity_fn. Its sigmas ARE the 'shift' grid, so it requires
    inference_time_schedule='shift'. Eval-only: training never reads it."""

    # Training toggles
    tune_projector: bool = True
    tune_diffusion_model: bool = True

    # DiT-B preset + paper's diffusion_model_cfg overrides
    diffusion_model_cfg: dict = field(default_factory=lambda: {
        "num_attention_heads": 12,        # DiT-B
        "attention_head_dim": 64,         # DiT-B
        "num_layers": 16,                 # paper
        "output_dim": 2560,               # paper
        "dropout": 0.2,                   # paper
        "final_dropout": True,            # paper
        "interleave_self_attention": True,  # paper
        "norm_type": "ada_norm",          # paper
        "positional_embeddings": None,    # paper (no sinusoidal on DiT side)
    })


# =====================================================================
# Ported verbatim from gr00t/model/wam_dit4dit/action_head.py
# =====================================================================


def swish(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(x)


class SinusoidalPositionalEncoding(nn.Module):
    """Sinusoidal embedding of timesteps. Matches DiT4DiT's reference impl in
    DiT4DiT/model/modules/action_model/flow_matching_head/action_encoder.py.

    Expects `timesteps` of shape (B, T) and returns (B, T, embedding_dim).
    """

    def __init__(self, embedding_dim: int):
        super().__init__()
        self.embedding_dim = embedding_dim

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        timesteps = timesteps.float()
        half_dim = self.embedding_dim // 2
        device = timesteps.device
        exponent = -torch.arange(half_dim, dtype=torch.float, device=device) * (
            torch.log(torch.tensor(10000.0)) / half_dim
        )
        freqs = timesteps.unsqueeze(-1) * exponent.exp()
        return torch.cat([torch.sin(freqs), torch.cos(freqs)], dim=-1)


class MLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.layer2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer2(F.relu(self.layer1(x)))


class ActionEncoder(nn.Module):
    """Single-embodiment action encoder (DiT4DiT style).

    Inputs:
        actions:   (B, T, action_dim)
        timesteps: (B,)   discretized scalar per batch item
    Returns:
        (B, T, hidden_size)
    """

    def __init__(self, action_dim: int, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.action_dim = action_dim
        self.layer1 = nn.Linear(action_dim, hidden_size)
        self.layer2 = nn.Linear(2 * hidden_size, hidden_size)
        self.layer3 = nn.Linear(hidden_size, hidden_size)
        self.pos_encoding = SinusoidalPositionalEncoding(hidden_size)

    def forward(self, actions: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        B, T, _ = actions.shape
        if timesteps.dim() != 1 or timesteps.shape[0] != B:
            raise ValueError(
                f"Expected timesteps shape (B,) where B={B}, got {tuple(timesteps.shape)}"
            )
        # broadcast tau across action horizon
        timesteps = timesteps.unsqueeze(1).expand(-1, T)

        a_emb = self.layer1(actions)
        tau_emb = self.pos_encoding(timesteps).to(dtype=a_emb.dtype)
        x = torch.cat([a_emb, tau_emb], dim=-1)
        x = swish(self.layer2(x))
        x = self.layer3(x)
        return x


class WAMDiT4DiTActionHead(nn.Module):
    """Cross-attention DiT action head with the DiT4DiT philosophy.

    DiT4DiT-strict design choices:
      - Single embodiment (plain MLP / ActionEncoder; no CategorySpecific*).
      - No VGLN inside the action head, no state dropout, no state additive noise.
      - Flow matching convention follows DiT4DiT (CogACT):
            noisy    = (1 - t) * actions + t * noise
            velocity = noise - actions          (target)
            inference: actions = actions - dt * pred_velocity (Euler from t=1→0)
      - Cross-attention DiT only — MMDiT path is removed.
    """

    supports_gradient_checkpointing = True

    def init_weights(self) -> None:
        """Re-apply construction-time init after a meta-device build.

        cosmos3 builds nets on the meta device, then ``to_empty()`` — which wipes
        every parameter AND buffer to uninitialized memory — then calls
        ``init_weights``. Rather than hand-replicating every initializer in this
        file (and silently missing a custom one, e.g. adaLN zero-init), we build a
        fresh CPU head from the same config and copy its fully-initialized state
        over: ``load_state_dict`` covers params + persistent buffers, and the
        explicit loop below covers non-persistent buffers, which ``to_empty()``
        also wiped but ``state_dict`` does not carry.
        """
        fresh = type(self)(self.config)
        # FSDP2 build order: fully_shard runs before init_weights, so the parameters can already be sharded DTensors
        #   here on a multi-GPU run (a 1-GPU run holds a single shard and never shows it). Loading the full-tensor
        #   state_dict as is would not match the local shard shapes, so each parameter and buffer is copied one by
        #   one, and a DTensor is laid out to its own placement with distribute_tensor.
        try:
            from torch.distributed.tensor import DTensor, distribute_tensor
        except ImportError:  # older torch without torch.distributed.tensor
            DTensor, distribute_tensor = None, None

        fresh_state = dict(fresh.state_dict())
        with torch.no_grad():
            for name, dst in list(self.named_parameters()) + list(self.named_buffers()):
                src = fresh_state.get(name)
                if src is None:
                    continue
                if DTensor is not None and isinstance(dst, DTensor):
                    dst.copy_(
                        distribute_tensor(
                            src.to(dtype=dst.dtype), dst.device_mesh, dst.placements
                        )
                    )
                else:
                    dst.copy_(src.to(device=dst.device, dtype=dst.dtype))
        # Objects that hold non-parameter tensors are replaced too. build_net runs __init__ under the meta device, so
        #   the concentrations of self.beta_dist stay meta tensors; state_dict does not cover distribution objects, and
        #   the first sample_time() would then fail in _sample_dirichlet with "no Meta kernel". fresh was built on a
        #   real device, so its distribution is valid.
        self.beta_dist = fresh.beta_dist
        # Non-persistent buffers are not in state_dict: copy them from fresh's named_buffers.
        fresh_buf = dict(fresh.named_buffers())
        with torch.no_grad():
            for name, buf in self.named_buffers():
                if buf is None or name not in fresh_buf or name in fresh_state:
                    continue
                src = fresh_buf[name]
                if DTensor is not None and isinstance(buf, DTensor):
                    buf.copy_(distribute_tensor(src.to(dtype=buf.dtype), buf.device_mesh, buf.placements))
                else:
                    buf.data.copy_(src.to(device=buf.device, dtype=buf.dtype))
        del fresh, fresh_state

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.input_embedding_dim = config.input_embedding_dim

        if config.action_head_model_type != "dit":
            raise ValueError(
                f"WAMDiT4DiTActionHead requires action_head_model_type='dit', "
                f"got {config.action_head_model_type!r}"
            )
        diffusion_cfg = dict(config.diffusion_model_cfg)
        # The action stream is embedded at input_embedding_dim and consumed by the DiT at
        # num_attention_heads x attention_head_dim. The source kept them equal by hand
        # (DiT-B: 768 = 12 x 64) and nothing checked it, so a width arm that moves one and
        # forgets the other dies deep inside a matmul instead of here.
        inner_dim = int(diffusion_cfg["num_attention_heads"]) * int(diffusion_cfg["attention_head_dim"])
        assert inner_dim == self.input_embedding_dim, (
            f"input_embedding_dim={self.input_embedding_dim} must equal the DiT inner dim "
            f"({diffusion_cfg['num_attention_heads']} heads x {diffusion_cfg['attention_head_dim']} "
            f"= {inner_dim}) — the action/state encoders write the former and the blocks read the latter"
        )
        self.cross_kv_stage = getattr(config, "cross_kv_stage", "hidden")
        assert self.cross_kv_stage in ("hidden", "attn_kv"), (
            f"cross_kv_stage={self.cross_kv_stage!r} (expected 'hidden' or 'attn_kv')"
        )
        self.query_rope = getattr(config, "query_rope", "none")
        assert self.query_rope in ("none", "mrope_shared"), (
            f"query_rope={self.query_rope!r} (expected 'none' or 'mrope_shared')"
        )
        if self.cross_kv_stage == "attn_kv":
            # Both of these act at the BACKBONE WIDTH on hidden states, before a to_k that
            # no longer exists here. Silently ignoring them would leave dead parameters in
            # the state dict and a config that reads like an axis.
            assert config.kv_pos_embed == "none", (
                "cross_kv_stage='attn_kv' has no to_k to add a K/V position table before, and the "
                "backbone's keys already carry mrope — set kv_pos_embed='none' and use query_rope"
            )
            assert not config.cross_kv_modality_embed, (
                "cross_kv_stage='attn_kv' is gen_only: there is no second stream to mark"
            )
        else:
            assert self.query_rope == "none", (
                "query_rope only means something against 'attn_kv' K/V: the hidden-state stage "
                "re-projects the backbone features with to_k, so the keys carry no rotation for a "
                "rotated query to pair with."
            )
        self.model = DiT(
            **diffusion_cfg,
            cross_attention_dim=config.backbone_embedding_dim,
            external_kv=self.cross_kv_stage == "attn_kv",
            kv_num_heads=config.kv_num_heads,
            kv_head_dim=config.kv_head_dim,
        )

        self.action_dim = config.max_action_dim
        self.action_horizon = config.action_horizon
        self.num_inference_timesteps = config.num_inference_timesteps

        self.state_encoder = (
            MLP(
                input_dim=config.max_state_dim,
                hidden_dim=self.hidden_size,
                output_dim=self.input_embedding_dim,
            )
            if config.max_state_dim
            else None
        )
        self.action_encoder = ActionEncoder(
            action_dim=self.action_dim,
            hidden_size=self.input_embedding_dim,
        )
        self.action_decoder = MLP(
            input_dim=self.model.config.output_dim,
            hidden_dim=self.hidden_size,
            output_dim=self.action_dim,
        )

        if config.add_pos_embed:
            self.position_embedding = nn.Embedding(config.max_seq_len, self.input_embedding_dim)
            nn.init.normal_(self.position_embedding.weight, mean=0.0, std=0.02)

        # Stream marker for a two-stream K/V (vision + text). Zero init => the first
        # step's K/V is bit-identical to the raw backbone hiddens.
        self.kv_modality_embed = (
            nn.Embedding(2, config.backbone_embedding_dim)
            if config.cross_kv_modality_embed
            else None
        )
        if self.kv_modality_embed is not None:
            nn.init.zeros_(self.kv_modality_embed.weight)

        # Position identity for the VISION half of the cross-attention K/V. The head has
        # no RoPE and its own position_embedding covers only its action tokens, so the
        # backbone's future vision tokens arrive as an unordered set — the head cannot
        # tell which future frame or which patch a token came from except through
        # whatever position leaked into the hidden state itself. ActionDiT never has this
        # problem: it consumes the backbone's k/v with RoPE already applied and rotates
        # its own queries in the same mrope frame.
        # One row per K/V slot (the recipe guarantees a uniform future-token count per
        # sample — _dit4dit_dense_future asserts it), zero-initialised so step 0 is
        # bit-identical to the arm without it and position is learned only if it pays.
        self.kv_position_embedding = (
            nn.Embedding(config.max_kv_seq_len, config.backbone_embedding_dim)
            if config.kv_pos_embed == "learned"
            else None
        )
        if self.kv_position_embedding is not None:
            nn.init.zeros_(self.kv_position_embedding.weight)

        self.beta_dist = Beta(config.noise_beta_alpha, config.noise_beta_beta)
        self.num_timestep_buckets = config.num_timestep_buckets

        self.set_trainable_parameters(
            config.tune_projector, config.tune_diffusion_model
        )

    def set_trainable_parameters(self, tune_projector: bool, tune_diffusion_model: bool):
        self.tune_projector = tune_projector
        self.tune_diffusion_model = tune_diffusion_model
        for p in self.parameters():
            p.requires_grad = True
        if not tune_projector:
            if self.state_encoder is not None:
                self.state_encoder.requires_grad_(False)
            self.action_encoder.requires_grad_(False)
            self.action_decoder.requires_grad_(False)
            if self.config.add_pos_embed:
                self.position_embedding.requires_grad_(False)
            if self.kv_modality_embed is not None:
                self.kv_modality_embed.requires_grad_(False)
            if self.kv_position_embedding is not None:
                self.kv_position_embedding.requires_grad_(False)
        if not tune_diffusion_model:
            self.model.requires_grad_(False)

    def set_frozen_modules_to_eval_mode(self):
        if self.training:
            if not self.tune_projector:
                if self.state_encoder is not None:
                    self.state_encoder.eval()
                self.action_encoder.eval()
                self.action_decoder.eval()
                if self.config.add_pos_embed:
                    self.position_embedding.eval()
                if self.kv_modality_embed is not None:
                    self.kv_modality_embed.eval()
            if not self.tune_diffusion_model:
                self.model.eval()

    def sample_time(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        schedule = getattr(self.config, "train_time_schedule", "beta")
        if schedule in ("waver", "logitnormal"):
            # The video tower's sampler, verbatim — same class the gen stream trains with,
            # so this arm differs from the stock head in the time density ONLY. Constructed
            # per call: TrainTimeSampler holds just a distribution name (no buffers, no RNG
            # state), so there is nothing to keep on the module — which also avoids the
            # meta-tensor hazard that the Beta distribution needs a workaround for below.
            from cosmos_framework.model.generator.diffusion.rectified_flow import TrainTimeSampler

            shift = float(self.config.train_time_shift)
            shifts = (
                torch.full((batch_size,), shift, dtype=torch.float32) if shift != 1.0 else None
            )
            return TrainTimeSampler(schedule)(batch_size, device=device, dtype=dtype, shifts=shifts)
        if schedule != "beta":
            raise ValueError(
                f"unknown train_time_schedule={schedule!r} (expected 'beta', 'waver' or 'logitnormal')"
            )
        sample = self.beta_dist.sample([batch_size]).to(device, dtype=dtype)
        return sample / self.config.noise_s

    def _inference_time_grid(self, num_steps: int) -> list[float]:
        """Descending time grid [1.0, ..., 0.0] with num_steps+1 entries.

        "uniform" reproduces the source's even spacing exactly (1, 0.75, 0.5, 0.25, 0).
        "beta" puts the grid at quantiles of the training density Beta(a, b): the k-th
        node is F^-1(1 - k/N). Beta(a, 1) has CDF x^a in closed form, so the node is
        (1 - k/N)^(1/a) — for a=1.5, N=4: 1.000, 0.825, 0.630, 0.397, 0. Training draws
        t ~ Beta(1.5, 1) (density rising toward t=1), so this spends more steps in the
        high-noise region the head saw most and shortens the early strides, while the
        final stride to clean grows. Euler then integrates with the LOCAL dt per step,
        so the total displacement is unchanged; only where the velocity is evaluated moves.

        noise_s (0.999) is deliberately NOT applied: training divides the Beta sample by
        it, which would put the first node at t=1.001 and start integration outside the
        [1,0] range the noise draw represents. The 0.1% shift is immaterial next to the
        grid reallocation this knob is testing.
        """
        schedule = getattr(self.config, "inference_time_schedule", "uniform")
        if schedule == "uniform":
            return [1.0 - k / float(num_steps) for k in range(num_steps + 1)]
        if schedule == "beta":
            b = float(self.config.noise_beta_beta)
            assert b == 1.0, (
                f"inference_time_schedule='beta' uses the closed-form Beta(a, 1) quantile; "
                f"noise_beta_beta={b} != 1.0 would need a real inverse CDF"
            )
            a = float(self.config.noise_beta_alpha)
            return [(1.0 - k / float(num_steps)) ** (1.0 / a) for k in range(num_steps + 1)]
        if schedule == "shift":
            # FlowUniPCMultistepScheduler.set_timesteps: sigmas = linspace(sigma_max,
            # sigma_min, N+1)[:-1] warped by s*sigma/(1+(s-1)*sigma), plus a final 0.
            # sigma_max is 1 - 1/num_train_timesteps (0.999), NOT 1.0 — the scheduler
            # builds its sigmas from alphas = linspace(1, 1/T, T)[::-1], so the first node
            # sits one bucket below pure noise. Matching that exactly is the point of this
            # mode; a test compares the result against the real scheduler node for node.
            # Reproduced rather than imported because the scheduler also owns multistep
            # solver state this head has no use for.
            s = float(self.config.inference_time_shift)
            sigma_max = 1.0 - 1.0 / float(self.config.num_timestep_buckets)
            nodes = [
                s * u / (1.0 + (s - 1.0) * u)
                for u in (sigma_max * (1.0 - k / float(num_steps)) for k in range(num_steps))
            ]
            return nodes + [0.0]
        raise ValueError(
            f"unknown inference_time_schedule={schedule!r} (expected 'uniform', 'beta' or 'shift')"
        )

    def prepare_input(self, batch: dict) -> dict:
        # Source returned transformers' BatchFeature(data=batch) (a dict
        # subclass); torch-only port returns the plain dict — same mapping
        # semantics for every downstream access.
        return dict(batch)

    def _check_q_rope(self, q_rope) -> None:
        """One place for the two ways query rotation can be silently wrong.

        Missing when configured: the arm would train/serve unrotated queries against rotated
        keys and still converge to something, so nothing downstream would notice.
        Present when not configured: the caller believes it is rotating and the head is
        dropping it on the floor (the hidden stage never forwards it to a to_q it owns)."""
        if self.query_rope == "none":
            assert q_rope is None, (
                "q_rope passed to a head built with query_rope='none' — it would be ignored"
            )
            return
        assert q_rope is not None and len(q_rope) == 2, (
            f"query_rope={self.query_rope!r} needs (cos, sin) for the ACTION tokens; the caller "
            "owns the pack the mrope ids come from (network._dit4dit_action_rope)"
        )
        cos, sin = q_rope
        assert cos.shape == sin.shape and cos.shape[-1] == self.config.kv_head_dim, (
            f"q_rope cos/sin must be [B,T,{self.config.kv_head_dim}] (the backbone head_dim), "
            f"got {tuple(cos.shape)}"
        )

    @property
    def num_cross_blocks(self) -> int:
        """How many blocks actually read the backbone — the number of K/V taps a
        multi-layer arm must supply. With interleave_self_attention (the paper recipe,
        and every arm here) only the even blocks cross-attend, so this is num_layers/2."""
        n = self.model.config.num_layers
        return (n + 1) // 2 if self.model.config.interleave_self_attention else n

    def _build_cross_kv_taps(
        self,
        vl_embeds,
        text_embeds: Optional[torch.Tensor],
        text_mask: Optional[torch.Tensor],
        encoder_attention_mask: Optional[torch.Tensor],
    ):
        """``_build_cross_kv`` over one tap or over a per-cross-block list.

        The list form is multi-layer conditioning: one captured backbone layer per cross
        block, ascending, so block j reads tap j. Each tap goes through the same builder,
        which means the K/V position table (when enabled) is SHARED across taps — the slot
        geometry is identical at every depth, so a per-tap table would only split the same
        signal across more parameters.

        ``cross_kv_stage='attn_kv'`` takes a different route: there is nothing to build (the
        backbone's k/v arrive finished), so this only normalises the input to ONE (k, v)
        pair per cross block, broadcasting a single tap. Doing it here rather than in the
        DiT is what keeps a (k, v) tuple from being mistaken for a two-tap list."""
        if self.cross_kv_stage == "attn_kv":
            assert text_embeds is None and text_mask is None and encoder_attention_mask is None, (
                "cross_kv_stage='attn_kv' is gen_only and unmasked"
            )
            taps = list(vl_embeds) if isinstance(vl_embeds, list) else [vl_embeds]
            for kv in taps:
                assert isinstance(kv, tuple) and len(kv) == 2, (
                    f"cross_kv_stage='attn_kv' expects (k, v) pairs, got {type(kv).__name__}"
                )
            if len(taps) == 1:
                taps = taps * self.num_cross_blocks
            assert len(taps) == self.num_cross_blocks, (
                f"external K/V: {len(taps)} taps for {self.num_cross_blocks} cross blocks"
            )
            return taps, None
        if not isinstance(vl_embeds, (list, tuple)):
            return self._build_cross_kv(vl_embeds, text_embeds, text_mask, encoder_attention_mask)
        assert text_embeds is None and text_mask is None, (
            "multi-layer K/V is gen_only: a two-stream (gen_und) tap set is not built by "
            "_dit4dit_capture and would need a per-tap text capture too"
        )
        assert len(vl_embeds) == self.num_cross_blocks, (
            f"multi-layer K/V: {len(vl_embeds)} taps for {self.num_cross_blocks} cross blocks"
        )
        built = [
            self._build_cross_kv(v, None, None, encoder_attention_mask) for v in vl_embeds
        ]
        return [b[0] for b in built], built[0][1]

    def _build_cross_kv(
        self,
        vl_embeds: torch.Tensor,
        text_embeds: Optional[torch.Tensor],
        text_mask: Optional[torch.Tensor],
        encoder_attention_mask: Optional[torch.Tensor],
    ):
        """Cross-attention K/V for one step: vision alone, or vision ++ text.

        With ``text_embeds=None`` this returns its inputs untouched, so every existing
        arm is bit-identical. With text, the two streams get their marker row, are
        concatenated on the sequence axis, and the returned mask covers BOTH halves
        (vision is always real; text carries the pad mask) — one mask for one K/V, so
        the head can never attend a padded text slot.

        The K/V position table (kv_pos_embed='learned') is added HERE, to the vision half
        only and before any marker or concat, because this is the one place both the
        training forward and predict_action assemble the K/V — adding it in either caller
        alone would silently train and serve different conditioning. The text half is
        excluded on purpose: its rows are padded per sample, so a slot index would mean a
        different token in different samples.
        """
        if self.kv_position_embedding is not None:
            s = vl_embeds.shape[1]
            assert s <= self.kv_position_embedding.num_embeddings, (
                f"[DIT4DIT] {s} future vision tokens exceed the K/V position table "
                f"({self.kv_position_embedding.num_embeddings} rows) — raise "
                f"dit4dit_head.max_kv_seq_len for this layout"
            )
            vl_embeds = vl_embeds + self.kv_position_embedding.weight[:s].to(vl_embeds.dtype)
        if text_embeds is None:
            assert text_mask is None, "text_mask given without text_embeds"
            return vl_embeds, encoder_attention_mask
        assert self.kv_modality_embed is not None, (
            "text_embeds passed to a head built with cross_kv_modality_embed=False — the two "
            "streams would be concatenated with no way to tell them apart. Set "
            "action_expert.dit4dit_cross_kv_source='gen_und' (which sets the head flag)."
        )
        assert text_mask is not None, "text_embeds requires text_mask (text length varies per sample)"
        assert encoder_attention_mask is None, (
            "encoder_attention_mask is built here when text is present; passing one too would "
            "silently drop it"
        )
        marker = self.kv_modality_embed.weight.to(vl_embeds.dtype)
        kv = torch.cat(
            [vl_embeds + marker[0], text_embeds.to(vl_embeds.dtype) + marker[1]], dim=1
        )
        vision_mask = torch.ones(
            vl_embeds.shape[:2], dtype=torch.bool, device=vl_embeds.device
        )
        mask = torch.cat([vision_mask, text_mask.to(vl_embeds.device)], dim=1)
        return kv, mask

    def forward(
        self,
        vl_embeds: torch.Tensor,
        actions: torch.Tensor,
        action_mask: torch.Tensor,
        state: Optional[torch.Tensor] = None,
        encoder_attention_mask: Optional[torch.Tensor] = None,
        text_embeds: Optional[torch.Tensor] = None,
        text_mask: Optional[torch.Tensor] = None,
        q_rope: Optional[tuple] = None,
    ) -> dict:
        """Training forward (flow matching velocity prediction).

        Args:
            vl_embeds:   (B, S, D_kv) backbone features used as cross-attention KV, or a
                         list of one such tensor per cross block (multi-layer K/V)
            actions:     (B, T, action_dim) ground-truth actions
            action_mask: (B, T, action_dim) 1 for valid entries
            state:       (B, 1, state_dim) or None
            text_embeds: (B, L, D_kv) und-stream (text) features at the same backbone
                         layer, padded; None keeps the vision-only K/V
            text_mask:   (B, L) bool, True on real text tokens
        Returns:
            dict with `loss`, `action_mse_loss`, `action_l1_loss`, `action_t`.
        """
        self.set_frozen_modules_to_eval_mode()
        # A multi-layer arm passes one K/V per cross block; take the device off tap 0.
        first = vl_embeds[0] if isinstance(vl_embeds, (list, tuple)) else vl_embeds
        if isinstance(first, tuple):  # attn_kv: tap 0 is a (k, v) pair
            first = first[0]
        device = first.device
        self._check_q_rope(q_rope)
        vl_embeds, encoder_attention_mask = self._build_cross_kv_taps(
            vl_embeds, text_embeds, text_mask, encoder_attention_mask
        )

        noise = torch.randn(actions.shape, device=device, dtype=actions.dtype)
        t = self.sample_time(actions.shape[0], device=device, dtype=actions.dtype)
        t = t[:, None, None]
        noisy_trajectory = (1 - t) * actions + t * noise
        velocity = noise - actions

        t_discretized = (t[:, 0, 0] * self.num_timestep_buckets).long()
        action_features = self.action_encoder(noisy_trajectory, t_discretized)

        state_features = None
        if state is not None and self.state_encoder is not None:
            state_features = self.state_encoder(state)

        if self.config.add_pos_embed:
            pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=device)
            pos_embs = self.position_embedding(pos_ids).unsqueeze(0)
            action_features = action_features + pos_embs

        sa_embs = (
            torch.cat((state_features, action_features), dim=1)
            if state_features is not None
            else action_features
        )

        model_output = self.model(
            hidden_states=sa_embs,
            encoder_hidden_states=vl_embeds,
            timestep=t_discretized,
            encoder_attention_mask=encoder_attention_mask,
            q_rope=q_rope,
        )

        pred = self.action_decoder(model_output)
        pred_velocity = pred[:, -actions.shape[1]:]

        squared = (pred_velocity - velocity) ** 2 * action_mask
        loss = squared.sum() / action_mask.sum()
        action_l1 = (F.l1_loss(pred_velocity, velocity, reduction="none") * action_mask).sum() / action_mask.sum()

        return {
            "loss": loss,
            "action_mse_loss": loss.detach(),
            "action_l1_loss": action_l1.detach(),
            "action_t": t.squeeze(-1).squeeze(-1).detach(),
        }

    @torch.inference_mode()
    def predict_action(
        self,
        vl_embeds: torch.Tensor,
        state: Optional[torch.Tensor] = None,
        encoder_attention_mask: Optional[torch.Tensor] = None,
        text_embeds: Optional[torch.Tensor] = None,
        text_mask: Optional[torch.Tensor] = None,
        vl_embeds_uncond: Optional[torch.Tensor] = None,
        text_embeds_uncond: Optional[torch.Tensor] = None,
        text_mask_uncond: Optional[torch.Tensor] = None,
        guidance: float = 1.0,
        q_rope: Optional[tuple] = None,
    ) -> torch.Tensor:
        """Inference: Euler-integrate from noise (t=1) toward clean (t=0).

        Classifier-free guidance (``guidance`` != 1.0 with ``vl_embeds_uncond``): the
        caller supplies a SECOND cross-attention K/V captured from a backbone forward whose
        caption was dropped, and every Euler step extrapolates in velocity space,

            v = v_uncond + guidance * (v_cond - v_uncond),

        which is what the ActionDiT arms serve with (text-only drop, vision kept). The head
        never saw a guidance scale in training and needs none: the dataset's
        cfg_dropout_rate=0.1 empties the caption for 1 sample in 10, so the captured
        features it conditions on are already the unconditional ones for those samples.
        Both branches share ONE action trajectory (the noise is drawn once, below), so the
        difference between them is the caption and nothing else — provided the caller also
        made the two captures share their future-latent noise (see
        ``_dit4dit_capture(generator=...)``).

        guidance == 1.0 (or no uncond K/V) skips the second forward entirely and is
        bit-identical to the pre-CFG path.
        """
        # A multi-layer arm passes one K/V per cross block; take the shape off tap 0.
        first = vl_embeds[0] if isinstance(vl_embeds, (list, tuple)) else vl_embeds
        if isinstance(first, tuple):  # attn_kv: tap 0 is a (k, v) pair
            first = first[0]
        batch_size = first.shape[0]
        device = first.device
        self._check_q_rope(q_rope)
        vl_embeds, encoder_attention_mask = self._build_cross_kv_taps(
            vl_embeds, text_embeds, text_mask, encoder_attention_mask
        )
        do_cfg = guidance != 1.0 and vl_embeds_uncond is not None
        vl_uncond, mask_uncond = (None, None)
        if do_cfg:
            vl_uncond, mask_uncond = self._build_cross_kv_taps(
                vl_embeds_uncond, text_embeds_uncond, text_mask_uncond, None
            )

        sampler = getattr(self.config, "inference_sampler", "euler")
        if sampler not in ("euler", "unipc"):
            raise ValueError(f"unknown inference_sampler={sampler!r} (expected 'euler' or 'unipc')")
        if sampler == "unipc":
            schedule = getattr(self.config, "inference_time_schedule", "uniform")
            assert schedule == "shift", (
                f"inference_sampler='unipc' samples on the UniPC sigma grid; set "
                f"inference_time_schedule='shift' (got {schedule!r}) so the two cannot disagree"
            )

        actions = torch.randn(
            (batch_size, self.action_horizon, self.action_dim),
            # `first` = tap 0 under multi-layer conditioning; the UniPC state is fp32 like the
            # serving sampler's noise (omni_mot_model draws it with tensor_kwargs_fp32).
            dtype=torch.float32 if sampler == "unipc" else first.dtype,
            device=device,
        )

        state_features = None
        if state is not None and self.state_encoder is not None:
            state_features = self.state_encoder(state)

        num_steps = self.num_inference_timesteps
        grid = self._inference_time_grid(num_steps)  # [num_steps+1] descending, 1.0 -> 0.0

        if sampler == "unipc":
            from cosmos_framework.model.generator.diffusion.samplers.fm_solvers_unipc import (
                FlowUniPCMultistepScheduler,
            )

            unipc = FlowUniPCMultistepScheduler(num_train_timesteps=self.num_timestep_buckets, shift=1)
            unipc.set_timesteps(num_steps, device=device, shift=float(self.config.inference_time_shift))

        for step in range(num_steps):
            t_cont = grid[step]
            dt = t_cont - grid[step + 1]
            if sampler == "unipc":
                # The scheduler's own timestep (int(sigma * T)) — the bucket the grid test pins
                # int(t * 1000) to — and the one the MoT expert is handed at this step.
                tau = unipc.timesteps[step]
                t_discretized = int(tau)
                actions_in = actions.to(first.dtype)
            else:
                t_discretized = int(t_cont * self.num_timestep_buckets)
                actions_in = actions
            timesteps_tensor = torch.full(
                (batch_size,), t_discretized, device=device, dtype=torch.long
            )

            action_features = self.action_encoder(actions_in, timesteps_tensor)
            if self.config.add_pos_embed:
                pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=device)
                pos_embs = self.position_embedding(pos_ids).unsqueeze(0)
                action_features = action_features + pos_embs

            sa_embs = (
                torch.cat((state_features, action_features), dim=1)
                if state_features is not None
                else action_features
            )

            model_output = self.model(
                hidden_states=sa_embs,
                encoder_hidden_states=vl_embeds,
                timestep=timesteps_tensor,
                encoder_attention_mask=encoder_attention_mask,
                q_rope=q_rope,
            )
            pred = self.action_decoder(model_output)
            pred_velocity = pred[:, -self.action_horizon:]
            if do_cfg:
                # Same sa_embs, same t — only the cross K/V differs (captioned vs not).
                model_output_u = self.model(
                    hidden_states=sa_embs,
                    encoder_hidden_states=vl_uncond,
                    timestep=timesteps_tensor,
                    encoder_attention_mask=mask_uncond,
                    q_rope=q_rope,
                )
                v_uncond = self.action_decoder(model_output_u)[:, -self.action_horizon:]
                pred_velocity = v_uncond + guidance * (pred_velocity - v_uncond)
            if sampler == "unipc":
                # As the MoT serving loop does: model-dtype inputs (actions_in above) and the model's own
                # velocity dtype in, fp32 sampler state; the scheduler's arithmetic promotes from there.
                actions = unipc.step(
                    model_output=pred_velocity, timestep=tau, sample=actions, return_dict=False
                )[0]
            else:
                actions = actions - dt * pred_velocity

        return actions.to(first.dtype) if sampler == "unipc" else actions

    @property
    def device(self) -> torch.device:
        return next(iter(self.parameters())).device

    @property
    def dtype(self) -> torch.dtype:
        return next(iter(self.parameters())).dtype


# =====================================================================
# CPU smoke self-test
# =====================================================================

if __name__ == "__main__":
    torch.manual_seed(0)

    # --- smoke config: hidden 1024 / backbone_embedding_dim 4096 / small dims ---
    smoke_cfg = WAMDiT4DiTActionHeadConfig(
        hidden_size=1024,
        input_embedding_dim=256,          # must equal DiT inner_dim = 4 heads x 64
        backbone_embedding_dim=4096,      # Cosmos3-Nano cross-attn KV width
        max_action_dim=8,
        action_horizon=8,
        max_state_dim=16,
        diffusion_model_cfg={
            "num_attention_heads": 4,
            "attention_head_dim": 64,
            "num_layers": 4,
            "output_dim": 1024,
            "dropout": 0.2,
            "final_dropout": True,
            "interleave_self_attention": True,
            "norm_type": "ada_norm",
            "positional_embeddings": None,
        },
    )
    head = WAMDiT4DiTActionHead(smoke_cfg)

    B, S = 2, 37
    vl_embeds = torch.randn(B, S, smoke_cfg.backbone_embedding_dim)
    actions = torch.randn(B, smoke_cfg.action_horizon, smoke_cfg.max_action_dim)
    action_mask = torch.ones_like(actions)
    state = torch.randn(B, 1, smoke_cfg.max_state_dim)

    out = head(vl_embeds, actions, action_mask, state=state)
    smoke_params = sum(p.numel() for p in head.parameters())
    print(f"[smoke] loss = {float(out['loss']):.6f}")
    print(f"[smoke] keys = {sorted(out.keys())}")
    print(f"[smoke] head param count = {smoke_params:,}")

    head.eval()
    pred_actions = head.predict_action(vl_embeds, state=state)
    assert pred_actions.shape == (B, smoke_cfg.action_horizon, smoke_cfg.max_action_dim)
    print(f"[smoke] predict_action out shape = {tuple(pred_actions.shape)}")

    # --- standard config (DiT4DiT paper recipe, DiT-B) parameter count ---
    std_head = WAMDiT4DiTActionHead(WAMDiT4DiTActionHeadConfig())
    std_params = sum(p.numel() for p in std_head.parameters())
    std_dit_params = sum(p.numel() for p in std_head.model.parameters())
    print(f"[standard] total head param count = {std_params:,}")
    print(f"[standard] DiT-only param count   = {std_dit_params:,} (expected ~152M)")
    print("SELF-TEST PASSED")
