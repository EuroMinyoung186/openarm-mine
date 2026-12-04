"""rj 11-27 (user "reasoner 부분에 rgb 현재 장면 이미지, rgb 위 물체 박스 텍스트 -- 코드만 미리"): patch a VWAM tree so the
reasoner (Qwen3-VL und tower) gets the current rgb frame as image tokens and the object boxes as text.
rj 11-30 (user "더 맞는 세팅으로"): Qwen3-VL image positions, deepstack, CFG keeps image + boxes (text-only drop), ViT in
the network forward (FSDP2), und K/V cache off with images, boxes cropped like the rgb aug. See rj_reasoner_image.py.
Both are OFF unless the env asks for them, so an applied tree trains exactly as before:
  OA_REASONER_RGB=1      the current rgb frame -> frozen Qwen3-VL ViT -> <|image_pad|> rows of the prompt
  OA_BOXES_ROOT=<dir>    "Objects in the current image (...): bottle [x1, y1, x2, y2]; ..." after the task caption
                         (files from rj/reasoner/boxes_sim.py / boxes_real.py)
    python rj/reasoner/apply_patch_reasoner.py [tree=/rlwrld-unified-checkpoints/minyoung/vwam/vwam_rj3]
Anchors are asserted (exactly once); re-running on a patched tree is a no-op (marker "rj reasoner").
"""
import shutil
import sys
from pathlib import Path

TREE = Path(sys.argv[1] if len(sys.argv) > 1 else "/rlwrld-unified-checkpoints/minyoung/vwam/vwam_rj3")
HERE = Path(__file__).resolve().parent
MARK = "rj reasoner"
H = "cosmos_framework.model.generator.rj_reasoner_image"


def patch(rel, pairs):
    f = TREE / rel
    s = f.read_text()
    if MARK in s:
        print(f"[skip] {rel} (already patched)")
        return
    for old, new in pairs:
        n = s.count(old)
        assert n == 1, f"{rel}: anchor found {n}x:\n{old}"
        s = s.replace(old, new)
    f.write_text(s)
    print(f"[ok]   {rel}")


# 0. helpers
shutil.copy(HERE / "rj_reasoner_image.py", TREE / "cosmos_framework/model/generator/rj_reasoner_image.py")
print("[ok]   cosmos_framework/model/generator/rj_reasoner_image.py")

# 1. data worker: boxes text after the CFG drop (observation, kept), then patchify + <|image_pad|> run
patch("cosmos_framework/data/generator/augmentors/text_tokenizer.py", [
    ("        text_ids = self._processor.tokenize_text(\n"
     "            input_caption,\n"
     "            is_video=False,\n",
     "        _bx = data_dict.pop(\"rj_boxes_text\", \"\")  # rj reasoner: object boxes are an observation -> kept under CFG\n"
     "        if _bx:\n"
     "            input_caption = input_caption + _bx\n"
     "        text_ids = self._processor.tokenize_text(\n"
     "            input_caption,\n"
     "            is_video=False,\n"),
    ("        # This will take care of wierd edge cases where we generate extremely long captions\n"
     "        data_dict[self.output_keys[0]] = torch.tensor(text_ids)  # [N_tokens]\n",
     "        # This will take care of wierd edge cases where we generate extremely long captions\n"
     "        _img = data_dict.pop(\"reasoner_image\", None)  # rj reasoner: current rgb frame -> image tokens\n"
     "        if _img is not None:\n"
     f"            from {H} import insert_image_tokens, n_image_tokens, patchify\n"
     "            _pv, _g = patchify(_img)\n"
     "            text_ids = insert_image_tokens(list(text_ids), n_image_tokens(_g))\n"
     "            data_dict[\"reasoner_pixel_values\"], data_dict[\"reasoner_image_grid_thw\"] = _pv, _g\n"
     "        data_dict[self.output_keys[0]] = torch.tensor(text_ids)  # [N_tokens]\n"),
])

# 2. packer: Qwen3-VL (t, h, w) positions for the image pads
patch("cosmos_framework/data/generator/sequence_packing/sequence.py", [(
    "        )  # position_ids: [3,split_len]\n\n"
    "        span_start, _ = self.append_text_span(span_token_ids, position_ids)\n",
    "        )  # position_ids: [3,split_len]\n"
    f"        from {H} import qwen_image_positions  # rj reasoner: Qwen3-VL image mRoPE\n"
    "        position_ids, self._mrope_temporal_offset = qwen_image_positions(\n"
    "            span_token_ids, position_ids, self._mrope_temporal_offset)\n\n"
    "        span_start, _ = self.append_text_span(span_token_ids, position_ids)\n")])

# 3. network: ViT (inside the FSDP root forward) -> pad rows; deepstack rows; no und K/V cache with images
patch("cosmos_framework/model/generator/mot/cosmos3_vfm_network.py", [
    ("        packed_text_embedding = self.language_model.model.embed_tokens(packed_seq.text_ids)  # [N_text,hidden_size]\n",
     "        packed_text_embedding = self.language_model.model.embed_tokens(packed_seq.text_ids)  # [N_text,hidden_size]\n"
     f"        from {H} import scatter_image_features  # rj reasoner\n"
     "        packed_text_embedding = scatter_image_features(self, packed_seq.text_ids, packed_text_embedding)\n"),
    ("        und_detached = (\n"
     "            torch.is_grad_enabled()\n",
     f"        from {H} import set_deepstack  # rj reasoner: Qwen3-VL deepstack rows of the und stream\n"
     "        set_deepstack(self, packed_seq, input_pack)\n"
     "        und_detached = (\n"
     "            torch.is_grad_enabled()\n"),
    ("        probe_every = int(os.environ.get(\"COSMOS_UND_KV_PROBE\", \"0\") or 0)\n",
     "        if getattr(self, \"_rj_pad_mask\", None) is not None:  # rj reasoner: image pads share ids -> no prompt cache\n"
     "            return\n"
     "        probe_every = int(os.environ.get(\"COSMOS_UND_KV_PROBE\", \"0\") or 0)\n"),
])

# 4. MoT layer loop: deepstack after layers 0..2
patch("cosmos_framework/model/generator/mot/unified_mot.py", [(
    "        # MemoryState: store K/V produced by this layer (outside compile)\n",
    f"        from {H} import apply_deepstack  # rj reasoner\n"
    "        apply_deepstack(self, hidden_states, i, und_kv_mode)\n"
    "        # MemoryState: store K/V produced by this layer (outside compile)\n")])

# 5. model: hand the patches to the network (training); inference prompts like training (boxes + image in both)
patch("cosmos_framework/model/generator/omni_mot_model.py", [
    ("        input_text_tokens = data_batch[\"text_token_ids\"]\n"
     "        host = _host_text_tokens(input_text_tokens)  # throughput patch HS\n",
     f"        from {H} import stash_image_inputs  # rj reasoner\n"
     "        stash_image_inputs(self.net, data_batch)\n"
     "        input_text_tokens = data_batch[\"text_token_ids\"]\n"
     "        host = _host_text_tokens(input_text_tokens)  # throughput patch HS\n"),
    ("        cond_tokens = self._tokenize_captions(\n"
     "            data_batch[self.input_caption_key],\n",
     "        _rj_bx = data_batch.get(\"rj_boxes_text\")  # rj reasoner: boxes after the caption, in cond and uncond\n"
     "        _rj_caps = list(data_batch[self.input_caption_key])\n"
     "        if _rj_bx is not None:\n"
     "            _rj_caps = [c + b for c, b in zip(_rj_caps, _rj_bx)]\n"
     "        cond_tokens = self._tokenize_captions(\n"
     "            _rj_caps,\n"),
    ("        uncond_tokens = self._tokenize_captions(\n"
     "            uncond_captions,\n",
     "        if _rj_bx is not None:\n"
     "            uncond_captions = [c + b for c, b in zip(uncond_captions, _rj_bx)]\n"
     "        uncond_tokens = self._tokenize_captions(\n"
     "            uncond_captions,\n"),
    ("        return cond_tokens, uncond_tokens\n",
     "        if data_batch.get(\"reasoner_pixel_values\") is not None:  # rj reasoner: the same image pads in both\n"
     f"            from {H} import insert_image_tokens, n_image_tokens, stash_image_inputs\n"
     "            _g = data_batch[\"reasoner_image_grid_thw\"]\n"
     "            _gs = list(_g) if isinstance(_g, (list, tuple)) else [_g[i] for i in range(len(_g))]\n"
     "            cond_tokens = [insert_image_tokens(list(t), n_image_tokens(g)) for t, g in zip(cond_tokens, _gs)]\n"
     "            uncond_tokens = [insert_image_tokens(list(t), n_image_tokens(g)) for t, g in zip(uncond_tokens, _gs)]\n"
     "            stash_image_inputs(self.net, data_batch)\n"
     "        return cond_tokens, uncond_tokens\n"),
])

# 6. dataset: boxes of the current frame (cropped like the rgb) as their own text; the current frame for the ViT
patch("cosmos_framework/data/generator/action/datasets/openarm_render_dataset.py", [
    ("        sample = {\n"
     "            \"ai_caption\": ep[\"caption\"],\n",
     "        _bx = \"\"\n"
     "        if os.environ.get(\"OA_BOXES_ROOT\"):  # rj reasoner: object boxes of the current frame\n"
     f"            from {H} import boxes_for, boxes_text, crop_boxes\n"
     "            _rp = Path(rgb_path)                      # <lerobot>/videos/chunk-*/<cam>/episode_XXXXXX.mp4\n"
     "            _objs = boxes_for(os.environ[\"OA_BOXES_ROOT\"], str(_rp.parents[3]), int(_rp.stem.split(\"_\")[-1]), start)\n"
     "            _objs = crop_boxes(_objs, prm if self._rgb_aug == \"crop_weak\" else None, rgb.shape[-2], rgb.shape[-1])\n"
     "            _bx = boxes_text(_objs)\n"
     "        sample = {\n"
     "            \"ai_caption\": ep[\"caption\"],\n"),
    ("        if self._use_render:\n"
     "            render = letterbox(",
     "        if _bx:\n"
     "            sample[\"rj_boxes_text\"] = _bx\n"
     "        if os.environ.get(\"OA_REASONER_RGB\") == \"1\":  # rj reasoner: current rgb frame (after the rgb aug) for the ViT\n"
     "            sample[\"reasoner_image\"] = rgb_u8[:, 0].contiguous()\n"
     "        if self._use_render:\n"
     "            render = letterbox("),
])

# 7. experiment: build the ViT (include_visual) and do not expect it in the checkpoint
patch("cosmos_framework/configs/base/experiment/action/posttrain_config/action_expert_openarm_rj_nano.py", [(
    "_c[\"model\"][\"config\"][\"action_expert\"][\"render_item_embed\"] = _IE\n",
    "_c[\"model\"][\"config\"][\"action_expert\"][\"render_item_embed\"] = _IE\n"
    "if os.environ.get(\"OA_REASONER_RGB\") == \"1\":  # rj reasoner: frozen Qwen3-VL ViT on the und side (HF weights)\n"
    "    _c[\"model\"][\"config\"][\"vlm_config\"][\"model_instance\"][\"config\"][\"include_visual\"] = True\n"
    "    _c[\"checkpoint\"][\"keys_to_skip_loading\"] = [*_c[\"checkpoint\"][\"keys_to_skip_loading\"], \"visual.\"]\n")])
print("done; OFF by default -- set OA_REASONER_RGB=1 and/or OA_BOXES_ROOT to use it")
