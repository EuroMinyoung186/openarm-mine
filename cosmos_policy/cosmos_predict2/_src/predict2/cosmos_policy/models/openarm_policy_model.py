# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.
"""
Cosmos Policy (Predict2.5, rectified flow) for OpenArm -- 2026-12-23.

Adds to ``CosmosPolicyVideo2WorldModelRectifiedFlow``:
  * text table on the GPU: the batch carries ``text_id``; ``t5_text_embeddings`` [B,512,D] is gathered here from
    ``CP_TEXT_TABLE`` (torch file {"captions", "emb" [N,512,D]}) instead of being collated by the dataloader.
  * torch.compile per DiT block (``CP_COMPILE=block``, the default): each block's inner module is compiled
    (dynamic=False, the shapes are fixed), *inside* its activation-checkpoint wrapper, so Dynamo never traces the
    SAC ``context_fn`` (that is what killed the whole-net compile with SAC block_wise in the Render-JAM runs).
    ``CP_COMPILE=net`` uses the stock ``use_torch_compile`` path (needs SAC off); ``CP_COMPILE=0`` = eager.
  * rgb block (``CP_BLOCK_RGB=1``, 12-27): the action side cannot read the rgb, see ``models/openarm_rgb_block.py``.
  * speed log every ``CP_LOG_EVERY`` iterations: step time, tokens/s, TFLOPS per GPU, MFU
    (FLOPs/token = 6 N + 12 L S d, the attention term kept -- S = tokens per sample).
"""

from __future__ import annotations

import os
import time

import torch
import torch.distributed as dist

from cosmos_predict2._src.imaginaire.utils import log
from cosmos_predict2._src.predict2.cosmos_policy.models.policy_video2world_model_rectified_flow import (
    CosmosPolicyVideo2WorldModelRectifiedFlow,
)
from cosmos_predict2._src.predict2.cosmos_policy.models.openarm_rgb_block import (
    RGB_BLOCK_INFO,
    block_rgb_enabled,
    check_layout,
    check_rgb_block,
    install_rgb_block,
)

_PEAK_BF16 = {"A100": 312e12, "H100": 989e12, "H200": 989e12}


def _peak_flops() -> float:
    name = torch.cuda.get_device_name()
    for k, v in _PEAK_BF16.items():
        if k in name:
            return v
    return 989e12


class OpenArmCosmosPolicyModel(CosmosPolicyVideo2WorldModelRectifiedFlow):
    # ---- rgb block ----------------------------------------------------------------------------------------------
    def build_net(self, keep_on_cpu: bool = False):
        net = super().build_net(keep_on_cpu=keep_on_cpu)  # called for net and for net_ema
        if block_rgb_enabled():
            n = install_rgb_block(net)
            log.info(f"[openarm-cp] rgb block ON in {n} self-attention layers: {RGB_BLOCK_INFO}")
        else:
            log.info("[openarm-cp] rgb block off: the action reads the rgb directly")
        return net

    # ---- text table ---------------------------------------------------------------------------------------------
    def _text_table(self) -> torch.Tensor:
        tab = self.__dict__.get("_cp_text_table")
        if tab is None:
            path = os.environ.get("CP_TEXT_TABLE", "")
            assert path, "CP_TEXT_TABLE (torch file {'captions', 'emb' [N,512,D]}) is required"
            obj = torch.load(path, map_location="cpu", weights_only=False)
            tab = obj["emb"].to(device="cuda", dtype=torch.bfloat16).contiguous()
            self.__dict__["_cp_text_table"] = tab
            log.info(f"[openarm-cp] text table {path}: {tuple(tab.shape)} captions={obj['captions']}")
        return tab

    def _fill_text(self, data_batch: dict) -> None:
        if "text_id" not in data_batch:
            return
        ids = torch.as_tensor(data_batch["text_id"], device="cuda").long().view(-1)
        emb = self._text_table()[ids]  # [B, 512, D]
        data_batch["t5_text_embeddings"] = emb
        data_batch["t5_text_mask"] = torch.ones(emb.shape[0], emb.shape[1], dtype=torch.int64, device="cuda")

    # ---- compile --------------------------------------------------------------------------------------------------
    def on_train_start(self, memory_format: torch.memory_format = torch.preserve_format) -> None:
        super().on_train_start(memory_format)
        if block_rgb_enabled():  # stop here rather than train 40k steps without the block
            log.info(f"[openarm-cp] {check_rgb_block(self.net, device='cuda', dtype=torch.bfloat16)}")
        mode = os.environ.get("CP_COMPILE", "block")
        if mode != "block":
            log.info(f"[openarm-cp] CP_COMPILE={mode} (block compile off)")
            return
        torch._dynamo.config.accumulated_cache_size_limit = 256
        n = 0
        for name, blk in self.net.blocks.named_children():
            inner = getattr(blk, "_checkpoint_wrapped_module", None)
            if inner is not None:  # SAC wrapper: compile what it wraps
                blk._checkpoint_wrapped_module = torch.compile(inner, dynamic=False)
            else:
                self.net.blocks.register_module(name, torch.compile(blk, dynamic=False))
            n += 1
        log.info(f"[openarm-cp] torch.compile on {n} DiT blocks (dynamic=False, inside the checkpoint wrappers)")

    # ---- training step + speed log --------------------------------------------------------------------------------
    def get_data_and_condition(self, data_batch):
        """Timed (VAE encode of the 33 frames + latent injection + conditioning) when CP_TIMING=1."""
        if os.environ.get("CP_TIMING", "1") != "1":
            return super().get_data_and_condition(data_batch)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = super().get_data_and_condition(data_batch)
        torch.cuda.synchronize()
        self.__dict__.setdefault("_cp_tm", {}).setdefault("encode", []).append(time.perf_counter() - t0)
        return out

    def training_step(self, data_batch: dict, iteration: int):
        tm = self.__dict__.setdefault("_cp_tm", {})
        t_in = time.perf_counter()
        if "_t_out" in self.__dict__:  # time outside training_step = dataloader wait + backward/optimizer of trainer
            tm.setdefault("outside", []).append(t_in - self.__dict__["_t_out"])
        self._fill_text(data_batch)
        if block_rgb_enabled() and "_cp_layout_ok" not in self.__dict__:
            check_layout(data_batch)
            self.__dict__["_cp_layout_ok"] = True
        out = super().training_step(data_batch, iteration)
        if os.environ.get("CP_TIMING", "1") == "1":
            torch.cuda.synchronize()
        tm.setdefault("in_step", []).append(time.perf_counter() - t_in)
        self._speed_log(data_batch, iteration)
        self.__dict__["_t_out"] = time.perf_counter()
        return out

    def _speed_log(self, data_batch: dict, iteration: int) -> None:
        every = int(os.environ.get("CP_LOG_EVERY", "10"))
        st = self.__dict__.setdefault("_cp_speed", {"t": None, "it": None})
        now = time.perf_counter()
        if st["t"] is None or iteration % every != 0:
            if st["t"] is None:
                st["t"], st["it"] = now, iteration
            return
        torch.cuda.synchronize()
        now = time.perf_counter()
        steps = max(1, iteration - st["it"])
        dt = (now - st["t"]) / steps
        st["t"], st["it"] = now, iteration
        B, _, T, H, W = data_batch["video"].shape
        # latent tokens per sample: (1 + (T-1)/4) latent frames x (H/8/2) x (W/8/2) patches
        S = (1 + (T - 1) // 4) * (H // 16) * (W // 16)
        N = getattr(self, "_param_count", None) or sum(p.numel() for p in self.net.parameters())
        L = len(self.net.blocks)
        d = getattr(self.net, "model_channels", 2048)
        flops_tok = 6 * N + 12 * L * S * d
        tok_s = B * S / dt
        tflops = flops_tok * tok_s / 1e12
        mfu = flops_tok * tok_s / _peak_flops() * 100
        tm = self.__dict__.get("_cp_tm", {})
        parts = " | ".join(f"{k} {sum(v) / len(v):.3f}s" for k, v in tm.items() if v)
        self.__dict__["_cp_tm"] = {}
        if not dist.is_initialized() or dist.get_rank() == 0:
            log.info(
                f"[openarm-cp speed] it {iteration} step {dt:.3f}s | B/gpu {B} tok/sample {S} | "
                f"{tok_s:,.0f} tok/s/gpu | {tflops:.1f} TFLOPS/gpu | MFU {mfu:.1f}% | "
                f"mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB | split: {parts}"
            )
