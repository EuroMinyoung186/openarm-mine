"""rj 11-24 (user: "render pred 자체가 이상하네 ... RoPE 제대로 되어있나"): the rgb and render vision items of a sample
share one (t,h,w) mRoPE grid (share_vision_temporal_positions) and, with both futures denoised, one timestep, so the
backbone cannot tell a render token from the rgb token at the same place except by content -- the decoded render
prediction carries the rgb table texture. F3A gave the render its own id axis (flux3a/rj policy.py: ids[..., 3] =
render_l). User's choice (11-24): a learned item embedding added to the render item's tokens.

ActionExpertConfig.render_item_embed (default False: old runs / rgb-only unchanged) -> ActionExpertVFMNetwork gets
``rj_render_item_embed`` [hidden], added in ``_encode_vision`` to the tokens of every odd vision item ([rgb, render]
pairs, payload order as _rj_gen_exclude). Variants ``oursie`` / ``rgbcurie`` of action_expert_openarm_rj_nano turn it on
and add the key to the optimizer's keys_to_select and the warm start's keys_to_skip_loading.
Run from the vwam_rj clone root:  python3 rj/patch_item_embed_1124.py
"""
import re
from pathlib import Path

R = Path("cosmos_framework")


def edit(path, old, new, count=1):
    p = R / path if not path.startswith("rj/") else Path(path)
    s = p.read_text()
    n = s.count(old)
    assert n == count, f"{path}: expected {count} match(es), got {n}: {old[:80]!r}"
    if new in s and old not in new:
        raise AssertionError(f"{path}: already patched?")
    p.write_text(s.replace(old, new))
    print(f"[ok] {path}")


# 1. config knob
edit(
    "model/generator/action_expert/config.py",
    '    rgb_future: str = "predict"\n',
    '    rgb_future: str = "predict"\n'
    "    # rj 11-24: learned embedding added to the robot render item's vision tokens (odd items of the [rgb, render]\n"
    "    # pairs). rgb and render share one (t,h,w) mRoPE grid and, both denoised, one timestep: without it the two\n"
    "    # items differ only by content (F3A gave the render its own id axis, render_l). The parameter name\n"
    "    # (rj_render_item_embed) matches no default optimizer key: the experiment adds it to keys_to_select.\n"
    "    render_item_embed: bool = False\n",
)

# 2. network: parameter, init, encode
net = "model/generator/action_expert/network.py"
edit(
    net,
    "        self.action_expert_config = action_expert_config\n",
    "        self.action_expert_config = action_expert_config\n"
    "        # rj 11-24 render_item_embed: [hidden] added to the render item's vision tokens (see _encode_vision)\n"
    "        self.rj_render_item_embed = (\n"
    "            torch.nn.Parameter(torch.zeros(self.hidden_size))\n"
    '            if getattr(action_expert_config, "render_item_embed", False)\n'
    "            else None\n"
    "        )\n",
)
edit(
    net,
    "    def init_weights(self, buffer_device: torch.device | None):\n"
    "        super().init_weights(buffer_device)\n",
    "    def init_weights(self, buffer_device: torch.device | None):\n"
    "        super().init_weights(buffer_device)\n"
    "        if self.rj_render_item_embed is not None:\n"
    "            # meta build + to_empty() left it uninitialised; same init as the VFM's action_modality_embed\n"
    "            std = self.hidden_size**-0.5\n"
    "            with torch.no_grad():\n"
    "                torch.nn.init.trunc_normal_(self.rj_render_item_embed, std=std, a=-3 * std, b=3 * std)\n",
)
edit(
    net,
    "    def _rj_log_once(self, seq: PackedSequence) -> None:\n",
    "    def _rj_render_token_indexes(self, seq: PackedSequence) -> torch.Tensor:\n"
    '        """rj render_item_embed: indexes (in the packed sequence) of every render vision token -- item 1 of each\n'
    "        sample's [rgb, render] pair, i.e. the odd payloads (the order _rj_gen_exclude relies on). Host-side.\"\"\"\n"
    "        vis = seq.vision\n"
    "        n_samples, n_items = len(seq.sample_lens), len(vis.tokens)\n"
    "        assert n_items == 2 * n_samples, (\n"
    '            f"render_item_embed expects [rgb, render] per sample, got {n_items} vision items for {n_samples} samples"\n'
    "        )\n"
    '        host = getattr(vis, "host_sequence_indexes", None)\n'
    "        host = host if host is not None else vis.sequence_indexes.cpu()\n"
    "        parts, offset = [], 0\n"
    "        for span in vis.spans:\n"
    "            if span.payload_index % 2 == 1:\n"
    "                parts.append(host[offset : offset + span.sequence_len])\n"
    "            offset += span.sequence_len\n"
    "        assert offset == host.numel(), (offset, host.numel())\n"
    "        idx = torch.cat(parts).to(torch.long)\n"
    '        if not getattr(type(self), "_rj_ie_logged", False):\n'
    "            type(self)._rj_ie_logged = True\n"
    '            print(f"[rj] render_item_embed: +embed on {idx.numel()} render tokens of {n_items // 2} render items "\n'
    '                  f"(of {host.numel()} vision tokens)", flush=True)\n'
    "        return idx.to(vis.sequence_indexes.device, non_blocking=True)\n\n"
    "    def _encode_vision(self, packed_seq: PackedSequence, packed_sequence: torch.Tensor, target_dtype: torch.dtype):\n"
    "        out = super()._encode_vision(packed_seq, packed_sequence, target_dtype)\n"
    "        if self.rj_render_item_embed is not None and out is not None:\n"
    "            idx = self._rj_render_token_indexes(packed_seq)\n"
    "            emb = self.rj_render_item_embed.to(packed_sequence.dtype).view(1, -1).expand(idx.numel(), -1)\n"
    "            packed_sequence.index_add_(0, idx, emb)\n"
    "        return out\n\n"
    "    def _rj_log_once(self, seq: PackedSequence) -> None:\n",
)

# 3. experiment variants
exp = "configs/base/experiment/action/posttrain_config/action_expert_openarm_rj_nano.py"
edit(
    exp,
    '    "rgbgt": (True, True, "given"),\n}\n',
    '    "rgbgt": (True, True, "given"),\n'
    "    # rj 11-24: ours / rgbcur + a learned render item embedding (rgb and render share one mRoPE grid)\n"
    '    "oursie": (True, True, "predict"),\n'
    '    "rgbcurie": (True, True, "current"),\n}\n',
)
edit(
    exp,
    '_c["model"]["config"]["action_expert"]["rgb_future"] = _RGB_FUTURE\n',
    '_c["model"]["config"]["action_expert"]["rgb_future"] = _RGB_FUTURE\n'
    '_IE = _VARIANT.endswith("ie")\n'
    '_c["model"]["config"]["action_expert"]["render_item_embed"] = _IE\n'
    "if _IE:  # train it, and do not look for it in the base checkpoint\n"
    '    _c["optimizer"]["keys_to_select"] = [*_c["optimizer"]["keys_to_select"], "rj_render_item_embed"]\n'
    '    _c["checkpoint"]["keys_to_skip_loading"] = [*_c["checkpoint"]["keys_to_skip_loading"], "rj_render_item_embed"]\n',
)

# 4. launcher
sh = Path("rj/train_openarm.sh")
s = sh.read_text()
old_case = "case \"$RJ_VARIANT\" in norender | ours | rgbcur | both | rgbgt) ;;"
assert s.count(old_case) == 1, "train_openarm.sh case"
s = s.replace(old_case, "case \"$RJ_VARIANT\" in norender | ours | rgbcur | both | rgbgt | oursie | rgbcurie) ;;")
old_dur = '[[ "$RJ_VARIANT" == rgbcur ]] && DURATIONS'
assert s.count(old_dur) == 1, "train_openarm.sh durations"
s = s.replace(old_dur, '[[ "$RJ_VARIANT" == rgbcur* ]] && DURATIONS')
sh.write_text(s)
print("[ok] rj/train_openarm.sh")
print("done")
