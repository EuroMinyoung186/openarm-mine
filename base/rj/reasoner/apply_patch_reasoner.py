"""rj 11-27 (user "reasoner 부분에 rgb 현재 장면 이미지, rgb 위 물체 박스 텍스트 -- 코드만 미리"): patch a VWAM tree so the
reasoner (Qwen3-VL und tower) gets the current rgb frame as image tokens and the object boxes as text.
Both are OFF unless the env asks for them, so an applied tree trains exactly as before:
  OA_REASONER_RGB=1      the current rgb frame -> frozen Qwen3-VL ViT -> <|image_pad|> rows of the prompt
  OA_BOXES_ROOT=<dir>    "Objects in the current image (...): bottle [x1, y1, x2, y2]; ..." appended to the caption
                         (files from rj/reasoner/boxes_sim.py / boxes_real.py)
    python rj/reasoner/apply_patch_reasoner.py [tree=/rlwrld-unified-checkpoints/minyoung/vwam/vwam_rj2]
Anchors are asserted (exactly once); re-running on a patched tree is a no-op (marker "rj reasoner").
"""
import shutil
import sys
from pathlib import Path

TREE = Path(sys.argv[1] if len(sys.argv) > 1 else "/rlwrld-unified-checkpoints/minyoung/vwam/vwam_rj2")
HERE = Path(__file__).resolve().parent
MARK = "rj reasoner"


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

# 1. data worker: patchify + <|image_pad|> run in the tokenized prompt
patch("cosmos_framework/data/generator/augmentors/text_tokenizer.py", [(
    "        # This will take care of wierd edge cases where we generate extremely long captions\n"
    "        data_dict[self.output_keys[0]] = torch.tensor(text_ids)  # [N_tokens]\n",
    "        # This will take care of wierd edge cases where we generate extremely long captions\n"
    "        _img = data_dict.pop(\"reasoner_image\", None)  # rj reasoner: current rgb frame -> image tokens\n"
    "        if _img is not None:\n"
    "            from cosmos_framework.model.generator.rj_reasoner_image import (insert_image_tokens, n_image_tokens,\n"
    "                                                                           patchify)\n"
    "            _pv, _g = patchify(_img)\n"
    "            text_ids = insert_image_tokens(list(text_ids), n_image_tokens(_g))\n"
    "            data_dict[\"reasoner_pixel_values\"], data_dict[\"reasoner_image_grid_thw\"] = _pv, _g\n"
    "        data_dict[self.output_keys[0]] = torch.tensor(text_ids)  # [N_tokens]\n")])

# 2. network: ViT features into the <|image_pad|> rows
patch("cosmos_framework/model/generator/mot/cosmos3_vfm_network.py", [(
    "        packed_text_embedding = self.language_model.model.embed_tokens(packed_seq.text_ids)  # [N_text,hidden_size]\n",
    "        packed_text_embedding = self.language_model.model.embed_tokens(packed_seq.text_ids)  # [N_text,hidden_size]\n"
    "        from cosmos_framework.model.generator.rj_reasoner_image import scatter_image_features  # rj reasoner\n"
    "        packed_text_embedding = scatter_image_features(self, packed_seq.text_ids, packed_text_embedding)\n")])

# 3. model: run the ViT once per step (training) / per call (inference, where captions are re-tokenized here)
patch("cosmos_framework/model/generator/omni_mot_model.py", [
    ("        input_text_tokens = data_batch[\"text_token_ids\"]\n"
     "        host = _host_text_tokens(input_text_tokens)  # throughput patch HS\n",
     "        from cosmos_framework.model.generator.rj_reasoner_image import stash_image_features  # rj reasoner\n"
     "        stash_image_features(self.net, data_batch)\n"
     "        input_text_tokens = data_batch[\"text_token_ids\"]\n"
     "        host = _host_text_tokens(input_text_tokens)  # throughput patch HS\n"),
    ("        cond_tokens = self._tokenize_captions(\n"
     "            data_batch[self.input_caption_key],\n"
     "            use_system_prompt=use_system_prompt,\n"
     "            system_prompt=system_prompt,\n"
     "            is_video=False,\n"
     "        )\n",
     "        cond_tokens = self._tokenize_captions(\n"
     "            data_batch[self.input_caption_key],\n"
     "            use_system_prompt=use_system_prompt,\n"
     "            system_prompt=system_prompt,\n"
     "            is_video=False,\n"
     "        )\n"
     "        if data_batch.get(\"reasoner_pixel_values\") is not None:  # rj reasoner: the same image pads as training\n"
     "            from cosmos_framework.model.generator.rj_reasoner_image import (insert_image_tokens, n_image_tokens,\n"
     "                                                                           stash_image_features)\n"
     "            _g = data_batch[\"reasoner_image_grid_thw\"]\n"
     "            _gs = list(_g) if isinstance(_g, (list, tuple)) else [_g[i] for i in range(len(_g))]\n"
     "            cond_tokens = [insert_image_tokens(list(t), n_image_tokens(g)) for t, g in zip(cond_tokens, _gs)]\n"
     "            stash_image_features(self.net, data_batch)\n"),
])

# 4. dataset: boxes text + the current frame
patch("cosmos_framework/data/generator/action/datasets/openarm_render_dataset.py", [
    ("        sample = {\n"
     "            \"ai_caption\": ep[\"caption\"],\n",
     "        _cap = ep[\"caption\"]\n"
     "        _os = __import__(\"os\")\n"
     "        if _os.environ.get(\"OA_BOXES_ROOT\"):  # rj reasoner: object boxes of the current frame as text\n"
     "            from cosmos_framework.model.generator.rj_reasoner_image import boxes_for, boxes_text\n"
     "            _rp = Path(rgb_path)                      # <lerobot>/videos/chunk-*/<cam>/episode_XXXXXX.mp4\n"
     "            _cap = _cap + boxes_text(boxes_for(_os.environ[\"OA_BOXES_ROOT\"], str(_rp.parents[3]),\n"
     "                                               int(_rp.stem.split(\"_\")[-1]), start))\n"
     "        sample = {\n"
     "            \"ai_caption\": _cap,\n"),
    ("        if self._use_render:\n"
     "            render = letterbox(",
     "        if _os.environ.get(\"OA_REASONER_RGB\") == \"1\":  # rj reasoner: current rgb frame (after the rgb aug) for the ViT\n"
     "            sample[\"reasoner_image\"] = rgb_u8[:, 0].contiguous()\n"
     "        if self._use_render:\n"
     "            render = letterbox("),
])

# 5. experiment: build the ViT (include_visual) and do not expect it in the checkpoint
patch("cosmos_framework/configs/base/experiment/action/posttrain_config/action_expert_openarm_rj_nano.py", [(
    "_c[\"model\"][\"config\"][\"action_expert\"][\"render_item_embed\"] = _IE\n",
    "_c[\"model\"][\"config\"][\"action_expert\"][\"render_item_embed\"] = _IE\n"
    "if os.environ.get(\"OA_REASONER_RGB\") == \"1\":  # rj reasoner: frozen Qwen3-VL ViT on the und side (HF weights)\n"
    "    _c[\"model\"][\"config\"][\"vlm_config\"][\"model_instance\"][\"config\"][\"include_visual\"] = True\n"
    "    _c[\"checkpoint\"][\"keys_to_skip_loading\"] = [*_c[\"checkpoint\"][\"keys_to_skip_loading\"], \"visual.\"]\n")])
print("done; OFF by default -- set OA_REASONER_RGB=1 and/or OA_BOXES_ROOT to use it")
