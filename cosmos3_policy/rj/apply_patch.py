"""Render-joint (F3A "Ours") changes for RLDX-2-VWAM, applied in place to a clone (2026-11-20).

What it changes, mirroring flux3a/rj (FLUX 3 Action + robot render stream):

  1. A second vision item per sample: the robot render clip, next to the rgb clip, sharing the rgb clip's
     temporal mRoPE grid (SequencePlan.share_vision_temporal_positions, Cosmos3's controlnet-style path).
     ``SequencePlan.generate_all_vision_items`` (new) makes every item follow the plan's conditioning frames
     (Ours: rgb and render futures both denoised with the window's sigma). Without it Cosmos3's rule holds:
     every item but the last is fully clean (rgb gt: the rgb future is given, the render future is denoised).
  2. ``ActionExpertConfig.block_action_rgb`` (new): the ActionDiT's cross-attention onto the backbone gen K/V
     skips the rgb item's rows (current and future), so the action reads the render + text only -- F3A's
     block_action_rgb. The backbone itself is one-way (it never reads the action), so this is the only cell.
  3. Data plumbing for ``render_video`` (resize alongside ``video``, list collate) and an ``an320`` resolution
     tier = 512x320 (an24's ActionNet-camera canvas, 16x10 tokens per latent frame, as in flux3a an24).

Every edit asserts its anchor, so a changed upstream file fails loudly instead of being half-patched.
Usage: python rj/apply_patch.py  (from the clone's root)
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CF = ROOT / "cosmos_framework"


def edit(rel: str, old: str, new: str, count: int = 1) -> None:
    p = CF / rel
    s = p.read_text()
    # most edits insert after their anchor, so the anchor is still there once applied: test for the new text
    if new in s:
        print(f"[skip] {rel}: already applied")
        return
    n = s.count(old)
    assert n == count, f"{rel}: anchor found {n} times (want {count}):\n{old}"
    p.write_text(s.replace(old, new))
    print(f"[ok]   {rel}")


# ---- 1. SequencePlan.generate_all_vision_items -------------------------------------------------------------
for rel in ("data/generator/sequence_packing/sequence.py", "data/generator/sequence_packing/types.py"):
    edit(
        rel,
        "    share_vision_temporal_positions: bool = False\n",
        "    share_vision_temporal_positions: bool = False\n"
        "    # rj (render-joint, 2026-11-20): every vision item follows condition_frame_indexes_vision instead of the\n"
        "    # multi-item default (all items but the last fully clean). rgb + render both denoised = F3A \"Ours\".\n"
        "    generate_all_vision_items: bool = False\n",
    )
    edit(
        rel,
        '            "share_vision_temporal_positions": self.share_vision_temporal_positions,\n',
        '            "share_vision_temporal_positions": self.share_vision_temporal_positions,\n'
        '            "generate_all_vision_items": self.generate_all_vision_items,\n',
    )

edit(
    "data/generator/sequence_packing/packers.py",
    "                    if num_vis > 1 and item_idx < num_vis - 1:\n",
    "                    if (\n"
    "                        num_vis > 1\n"
    "                        and item_idx < num_vis - 1\n"
    "                        and not getattr(sequence_plan, \"generate_all_vision_items\", False)\n"
    "                    ):\n",
)

# ---- 3. render_video plumbing + an320 tier -----------------------------------------------------------------
edit(
    "data/generator/action/transforms.py",
    '        if "strict_history_video" in data_dict and "strict_history_video" not in pad_keys:\n'
    '            pad_keys = [*pad_keys, "strict_history_video"]\n',
    '        if "strict_history_video" in data_dict and "strict_history_video" not in pad_keys:\n'
    '            pad_keys = [*pad_keys, "strict_history_video"]\n'
    "        # rj: the robot render clip shares the rgb clip's H,W and target canvas.\n"
    '        if data_dict.get("render_video") is not None and "render_video" not in pad_keys:\n'
    '            pad_keys = [*pad_keys, "render_video"]\n',
)
edit(
    "data/generator/joint_dataloader.py",
    '        "strict_history_video",\n        "action",\n',
    '        "strict_history_video",\n        # rj: robot render clip, per-sample [C,T,H,W] like "video".\n        "render_video",\n        "action",\n',
)
edit(
    "data/generator/utils.py",
    "VIDEO_RES_SIZE_INFO: dict[str, dict[str, tuple[int, int]]] = {\n",
    "VIDEO_RES_SIZE_INFO: dict[str, dict[str, tuple[int, int]]] = {\n"
    '    # rj (2026-11-20): an24 ActionNet-camera canvas, 512x320 -> 16x10 tokens per latent frame (flux3a an24).\n'
    '    "an320": {"16,10": (512, 320)},\n',
)
edit(
    "model/generator/tokenizers/wan2pt2_vae_4x16x16.py",
    '            encode_chunk_frames = {"256": 68, "480": 24, "720": 12}\n',
    '            encode_chunk_frames = {"256": 68, "480": 24, "720": 12, "an320": 68}  # rj: an320 tier, as 256\n',
)
edit(
    "configs/base/experiment/sft/models/nano_model_config.py",
    '        encode_chunk_frames={"256": 68, "480": 24, "720": 12},\n',
    '        encode_chunk_frames={"256": 68, "480": 24, "720": 12, "an320": 68},  # rj: an320 tier, as 256\n',
)
# experiments register by import in the base config
edit(
    "configs/base/config.py",
    "    import cosmos_framework.configs.base.experiment.action.posttrain_config.action_expert_robotwin_nano  # noqa: F401\n",
    "    import cosmos_framework.configs.base.experiment.action.posttrain_config.action_expert_robotwin_nano  # noqa: F401\n"
    "    import cosmos_framework.configs.base.experiment.action.posttrain_config.action_expert_an24_rj_nano  # noqa: F401\n",
)

# ---- 2. ActionExpertConfig knobs ---------------------------------------------------------------------------
edit(
    "model/generator/action_expert/config.py",
    "    image_color_jitter_on_gpu: bool = False\n",
    "    image_color_jitter_on_gpu: bool = False\n"
    "    # ---- rj: robot render stream (flux3a/rj port, 2026-11-20) ----\n"
    "    # block_action_rgb: the expert's cross-attention skips the rgb vision item's gen K/V rows (current + future),\n"
    "    # reading the render item + text only (F3A block_action_rgb). Needs samples with [rgb, render] vision items.\n"
    "    block_action_rgb: bool = False\n"
    "    # rgb_future: 'predict' = rgb and render futures both denoised (F3A Ours / both); 'given' = rgb clip fully\n"
    "    # clean (no loss), render future denoised (F3A rgb gt). Read by ActionExpertMoTModel when render is present.\n"
    "    rgb_future: str = \"predict\"\n",
)

# kv_capture: optional gen-row exclusion
edit(
    "model/generator/action_expert/kv_capture.py",
    "    def __init__(self, on_layer=None):\n"
    "        self.captured: dict[int, KVToStore] = {}\n",
    "    def __init__(self, on_layer=None, gen_exclude: torch.Tensor | None = None):\n"
    "        # rj block_action_rgb: global (backbone-pack) indexes of gen tokens the expert must not read; init() turns\n"
    "        # them into kept full-only rows + new per-sample offsets, write_for_layer() gathers those rows.\n"
    "        self.gen_exclude = gen_exclude\n"
    "        self._gen_keep_rows: torch.Tensor | None = None\n"
    "        self.captured: dict[int, KVToStore] = {}\n",
)
edit(
    "model/generator/action_expert/kv_capture.py",
    '        self.max_seqlen_gen = int(hidden_states["max_full_len"])\n\n'
    "    def read_for_layer(self, layer_idx: int) -> MemoryValue:\n"
    "        return KVCaptureMemoryValue()\n",
    '        self.max_seqlen_gen = int(hidden_states["max_full_len"])\n'
    "        self._gen_keep_rows = None\n"
    "        if self.gen_exclude is not None:\n"
    "            self._plan_gen_keep(hidden_states)\n\n"
    "    def _plan_gen_keep(self, hidden_states) -> None:\n"
    '        """rj: keep the full-only rows whose global index is not excluded; recompute cu_seqlens / max for them.\n'
    "        Row j of the gen K/V is global token ``_full_indices[j]`` (runtime.init_sequence_pack).\"\"\"\n"
    '        full_idx = hidden_states["_full_indices"].to(torch.long)  # [N_full]\n'
    "        excl = self.gen_exclude.to(device=full_idx.device, dtype=torch.long, non_blocking=True)\n"
    "        keep = ~torch.isin(full_idx, excl)  # [N_full]\n"
    "        keep_rows = keep.nonzero(as_tuple=False).squeeze(1)  # [N_keep]\n"
    "        cu = self.cu_seqlens_gen.to(torch.long)  # [B+1]\n"
    "        rows = torch.arange(full_idx.numel(), device=full_idx.device)\n"
    "        sample_of_row = torch.searchsorted(cu[1:], rows, right=True)  # [N_full]\n"
    "        counts = torch.bincount(sample_of_row[keep_rows], minlength=cu.numel() - 1)  # [B]\n"
    "        assert int(counts.min().item()) > 0, \"block_action_rgb left a sample with no gen rows to read\"\n"
    "        self.cu_seqlens_gen = torch.cat([counts.new_zeros(1), counts.cumsum(0)]).to(torch.int32)\n"
    "        self.max_seqlen_gen = int(counts.max().item())\n"
    "        self._gen_keep_rows = keep_rows\n"
    "        if not getattr(KVCaptureMemoryState, \"_rj_logged\", False):\n"
    "            KVCaptureMemoryState._rj_logged = True\n"
    "            before = (cu[1:] - cu[:-1]).tolist()\n"
    "            print(f\"[rj] block_action_rgb: expert gen rows per sample {before} -> {counts.tolist()} \"\n"
    "                  f\"(excluded {int(excl.numel())} rgb tokens)\", flush=True)\n\n"
    "    def _filter_gen(self, kv_to_store):\n"
    "        if self._gen_keep_rows is None:\n"
    "            return kv_to_store\n"
    "        gen_k, gen_v, und_k, und_v = kv_to_store\n"
    "        # gen K/V are [..., N_full(+pad), H_kv, D]: the token axis is -3 either way\n"
    "        gen_k = gen_k.index_select(gen_k.dim() - 3, self._gen_keep_rows)\n"
    "        gen_v = gen_v.index_select(gen_v.dim() - 3, self._gen_keep_rows)\n"
    "        return (gen_k, gen_v, und_k, und_v)\n\n"
    "    def read_for_layer(self, layer_idx: int) -> MemoryValue:\n"
    "        return KVCaptureMemoryValue()\n",
)
edit(
    "model/generator/action_expert/kv_capture.py",
    "    def write_for_layer(self, layer_idx: int, kv_to_store: KVToStore) -> None:\n"
    "        if self.on_layer is not None:\n",
    "    def write_for_layer(self, layer_idx: int, kv_to_store: KVToStore) -> None:\n"
    "        kv_to_store = self._filter_gen(kv_to_store)\n"
    "        if self.on_layer is not None:\n",
)

# network: pass the exclusion at every capture construction site of the action expert
edit(
    "model/generator/action_expert/network.py",
    "        capture = KVCaptureMemoryState(on_layer=on_layer)\n",
    "        capture = KVCaptureMemoryState(on_layer=on_layer, gen_exclude=self._rj_gen_exclude(backbone_seq))\n",
)
edit(
    "model/generator/action_expert/network.py",
    "        capture = KVCaptureMemoryState()\n",
    "        capture = KVCaptureMemoryState(gen_exclude=self._rj_gen_exclude(backbone_seq))\n",
    count=2,
)
edit(
    "model/generator/action_expert/network.py",
    "    def forward(self, packed_seq: PackedSequence, memory=None) -> dict:\n",
    "    def _rj_gen_exclude(self, seq: PackedSequence) -> torch.Tensor | None:\n"
    '        """rj block_action_rgb: global indexes (in ``seq``) of every rgb vision token -- item 0 of each sample\'s\n'
    "        [rgb, render] pair -- for KVCaptureMemoryState to drop from what the expert reads. Host-side (the vision\n"
    "        spans and the host copy of the remapped sequence indexes), so no device read.\"\"\"\n"
    '        if not getattr(self.action_expert_config, "block_action_rgb", False) or seq.vision is None:\n'
    "            return None\n"
    "        vis = seq.vision\n"
    "        n_samples = len(seq.sample_lens)\n"
    "        n_items = len(vis.tokens)\n"
    "        assert n_items == 2 * n_samples, (\n"
    '            f"block_action_rgb expects [rgb, render] per sample, got {n_items} vision items for {n_samples} samples"\n'
    "        )\n"
    "        rgb_payloads = set(range(0, n_items, 2))\n"
    '        host = getattr(vis, "host_sequence_indexes", None)\n'
    "        host = host if host is not None else vis.sequence_indexes.cpu()\n"
    "        parts, offset = [], 0\n"
    "        for span in vis.spans:\n"
    "            if span.payload_index in rgb_payloads:\n"
    "                parts.append(host[offset : offset + span.sequence_len])\n"
    "            offset += span.sequence_len\n"
    "        assert offset == host.numel(), (offset, host.numel())\n"
    "        excl = torch.cat(parts).to(torch.long)\n"
    "        return excl.to(vis.sequence_indexes.device, non_blocking=True)\n\n"
    "    def _rj_log_once(self, seq: PackedSequence) -> None:\n"
    "        if getattr(type(self), \"_rj_logged\", False) or seq.vision is None:\n"
    "            return\n"
    "        type(self)._rj_logged = True\n"
    "        vis = seq.vision\n"
    "        # first-frame position ids (t, h, w) of item 0 and item 1, and of item 0's / 1's last frame: equal t = shared grid\n"
    "        try:\n"
    "            host = getattr(vis, \"host_sequence_indexes\", None)\n"
    "            host = host if host is not None else vis.sequence_indexes.cpu()\n"
    "            pos, off, firsts = seq.position_ids, 0, {}\n"
    "            for span in vis.spans:\n"
    "                if span.payload_index in (0, 1):\n"
    "                    firsts.setdefault(span.payload_index, []).append(pos[:, int(host[off])].tolist())\n"
    "                off += span.sequence_len\n"
    "            print(f\"[rj] positions (t,h,w) per frame start: item0 {firsts.get(0)} item1 {firsts.get(1)}\", flush=True)\n"
    "        except Exception as e:  # logging only\n"
    "            print(f\"[rj] positions: n/a ({e})\", flush=True)\n"
    "        print(f\"[rj] pack: samples {len(seq.sample_lens)}, vision items {len(vis.tokens)}, shapes {vis.token_shapes[:4]}, \"\n"
    "              f\"vision tokens {int(vis.sequence_indexes.numel())}, loss tokens {int(vis.mse_loss_indexes.numel())}, \"\n"
    "              f\"block_action_rgb={getattr(self.action_expert_config, 'block_action_rgb', False)}\", flush=True)\n\n"
    "    def forward(self, packed_seq: PackedSequence, memory=None) -> dict:\n"
    "        self._rj_log_once(packed_seq)\n",
)

# model: merge render_video into a per-sample [rgb, render] list before the inherited encode/pack
edit(
    "model/generator/action_expert/model.py",
    "    def training_step(self, data_batch: dict, iteration: int):\n",
    "    def get_data_and_condition(self, data_batch, iteration: int = 1, vision_condition_indexes=None):\n"
    "        merged = self._rj_merge_render(data_batch)\n"
    "        if not merged or data_batch.get(\"image_size\") is None:\n"
    "            return super().get_data_and_condition(data_batch, iteration, vision_condition_indexes)\n"
    "        # the latent padding crop reads image_size per vision ITEM; training_step's shift lookup reads it per\n"
    "        # SAMPLE afterwards, so it is per item only during the encode\n"
    "        per_sample = data_batch[\"image_size\"]\n"
    "        data_batch[\"image_size\"] = [s for s in per_sample for _ in range(2)]\n"
    "        try:\n"
    "            return super().get_data_and_condition(data_batch, iteration, vision_condition_indexes)\n"
    "        finally:\n"
    "            data_batch[\"image_size\"] = per_sample\n\n"
    "    def _rj_merge_render(self, data_batch: dict) -> bool:\n"
    '        """rj: a batch with ``render_video`` becomes a two-item vision batch [rgb, render] per sample, normalized\n'
    "        to [-1, 1] here (the multi-item path expects preprocessed clips), with plans that share the rgb grid and,\n"
    "        for rgb_future='predict', denoise both items. Idempotent (the key is popped).\"\"\"\n"
    '        render = data_batch.pop("render_video", None)\n'
    "        cfg = self.net.action_expert_config\n"
    "        if render is None:\n"
    '            assert not getattr(cfg, "block_action_rgb", False), "block_action_rgb needs render_video in the batch"\n'
    "            return False\n"
    "        key = self.input_video_key\n"
    "        videos = data_batch[key]\n"
    "        assert len(videos) == len(render), (len(videos), len(render))\n"
    "\n"
    "        def norm(x):\n"
    "            # PackingDataLoader keeps 'video' as one-element lists per sample (list[list[Tensor]])\n"
    "            while isinstance(x, (list, tuple)):\n"
    "                assert len(x) == 1, f\"expected one clip per sample, got {len(x)}\"\n"
    "                x = x[0]\n"
    "            x = x if x.dim() == 4 else x.squeeze(0)  # [C,T,H,W]\n"
    "            assert x.dtype == torch.uint8, x.dtype\n"
    "            return x.to(**self.tensor_kwargs_fp32) / 127.5 - 1.0\n"
    "\n"
    "        data_batch[key] = [[norm(v), norm(r)] for v, r in zip(videos, render, strict=True)]\n"
    '        predict = getattr(cfg, "rgb_future", "predict") == "predict"\n'
    "        # in place: OmniMoTModel.training_step reads the plan list BEFORE get_data_and_condition, so new plan objects\n"
    "        # would never reach the packer (seen in the 11-20 smoke: Ours packed like rgb gt, 640 loss tokens not 1280)\n"
    '        for p in data_batch["sequence_plan"]:\n'
    "            p.share_vision_temporal_positions = True\n"
    "            p.generate_all_vision_items = predict\n"
    "        return True\n\n"
    "    def training_step(self, data_batch: dict, iteration: int):\n",
)

print("done")
