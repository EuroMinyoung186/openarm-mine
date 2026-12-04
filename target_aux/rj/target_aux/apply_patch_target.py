"""rj 11-30 (user: target aux loss -- render tokens -> target box 8 corners in the render image, DexWM-style heatmaps):
patch a VWAM tree (default vwam_rj3) with rj_target_aux.py. OFF unless the env asks:
  OA_TARGET_AUX=1            build the head (trained; not in the base checkpoint) and add its loss
  OA_TARGET_ROOT=<dir>       labels (rj/target_aux/project_targets.py run): <dir>/<lerobot key>/targets.npz
  OA_TARGET_AUX_W=100        loss weight (DexWM lambda);  OA_TARGET_SIGMA=1.0  Gaussian sigma in heatmap cells (4 px)
    python rj/target_aux/apply_patch_target.py [tree]
Anchors asserted exactly once; re-running is a no-op (marker "rj target aux").
"""
import shutil
import sys
from pathlib import Path

TREE = Path(sys.argv[1] if len(sys.argv) > 1 else "/rlwrld-unified-checkpoints/minyoung/vwam/vwam_rj3")
HERE = Path(__file__).resolve().parent
MARK = "rj target aux"
M = "cosmos_framework.model.generator.rj_target_aux"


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


shutil.copy(HERE / "rj_target_aux.py", TREE / "cosmos_framework/model/generator/rj_target_aux.py")
print("[ok]   cosmos_framework/model/generator/rj_target_aux.py")

# 1. network: the head, its init after the meta build, and a forward wrapper that runs it on the render tokens
patch("cosmos_framework/model/generator/action_expert/network.py", [
    ("        # Query rotation for the WAM head (dit4dit + query_rope); every other coupling\n",
     "        # rj target aux: heatmap head on the render tokens (OA_TARGET_AUX=1)\n"
     f"        from {M} import RjTargetHead\n"
     "        self.rj_target_head = RjTargetHead(self.hidden_size) if os.environ.get(\"OA_TARGET_AUX\") == \"1\" else None\n"
     "        # Query rotation for the WAM head (dit4dit + query_rope); every other coupling\n"),
    ("    def init_weights(self, buffer_device: torch.device | None):\n"
     "        super().init_weights(buffer_device)\n",
     "    def init_weights(self, buffer_device: torch.device | None):\n"
     "        super().init_weights(buffer_device)\n"
     "        if getattr(self, \"rj_target_head\", None) is not None:  # rj target aux: meta build + to_empty() -> re-init\n"
     "            self.rj_target_head.reset_parameters()\n"),
    ("    def forward(self, packed_seq: PackedSequence, memory=None) -> dict:\n"
     "        self._rj_log_once(packed_seq)\n",
     "    def forward(self, packed_seq: PackedSequence, memory=None) -> dict:  # rj target aux: wraps the forward below\n"
     "        out = self._rj_forward_orig(packed_seq, memory=memory)\n"
     "        if (getattr(self, \"rj_target_head\", None) is not None and not self._fred_plain_forward\n"
     "                and isinstance(out, dict) and out.get(\"last_hidden_state\") is not None and packed_seq.vision is not None):\n"
     f"            from {M} import target_head_forward\n"
     "            out[\"rj_target_heat\"] = target_head_forward(self, packed_seq, out[\"last_hidden_state\"])\n"
     "        return out\n\n"
     "    def _rj_forward_orig(self, packed_seq: PackedSequence, memory=None) -> dict:\n"
     "        self._rj_log_once(packed_seq)\n"),
])

# 2. model: labels of this step, and the loss
patch("cosmos_framework/model/generator/action_expert/model.py", [
    ("        loss_sd = out_net.get(\"loss_fred_sd\")\n",
     "        heat = out_net.get(\"rj_target_heat\")  # rj target aux\n"
     "        lab = getattr(self, \"_rj_target_labels\", None)\n"
     "        if heat is not None and lab is not None and lab[0] is not None:\n"
     f"            from {M} import target_loss\n"
     "            l_t, px_t, n_t = target_loss(heat, *lab)\n"
     "            total_loss = total_loss + l_t * float(__import__(\"os\").environ.get(\"OA_TARGET_AUX_W\", \"100\"))\n"
     "            losses_dict[\"rj_target_aux_loss\"] = l_t.detach()\n"
     "            losses_dict[\"rj_target_px_err\"] = px_t\n"
     "        loss_sd = out_net.get(\"loss_fred_sd\")\n"),
    ("    def training_step(self, data_batch: dict, iteration: int):\n"
     "        self._in_training_step = True\n",
     "    def training_step(self, data_batch: dict, iteration: int):\n"
     "        self._rj_target_labels = (data_batch.get(\"rj_target_kp\"), data_batch.get(\"rj_target_vis\"))  # rj target aux\n"
     "        self._in_training_step = True\n"),
])

# 3. dataset: labels at the clip's frames
patch("cosmos_framework/data/generator/action/datasets/openarm_render_dataset.py", [(
    "        if self._use_render:\n"
    "            render = letterbox(",
    "        if os.environ.get(\"OA_TARGET_ROOT\"):  # rj target aux: target box corners in the render image\n"
    f"            from {M} import target_labels\n"
    "            _rp2 = Path(rgb_path)\n"
    "            sample[\"rj_target_kp\"], sample[\"rj_target_vis\"] = target_labels(\n"
    "                os.environ[\"OA_TARGET_ROOT\"], str(_rp2.parents[3]), int(_rp2.stem.split(\"_\")[-1]), frames)\n"
    "        if self._use_render:\n"
    "            render = letterbox(")])

# 4. experiment: train the head, do not look for it in the checkpoint
patch("cosmos_framework/configs/base/experiment/action/posttrain_config/action_expert_openarm_rj_nano.py", [(
    "_c[\"model\"][\"config\"][\"action_expert\"][\"render_item_embed\"] = _IE\n",
    "_c[\"model\"][\"config\"][\"action_expert\"][\"render_item_embed\"] = _IE\n"
    "if os.environ.get(\"OA_TARGET_AUX\") == \"1\":  # rj target aux: the render-token heatmap head\n"
    "    assert _USE_RENDER, \"OA_TARGET_AUX needs a render variant\"\n"
    "    _c[\"optimizer\"][\"keys_to_select\"] = [*_c[\"optimizer\"][\"keys_to_select\"], \"rj_target_head\"]\n"
    "    _c[\"checkpoint\"][\"keys_to_skip_loading\"] = [*_c[\"checkpoint\"][\"keys_to_skip_loading\"], \"rj_target_head\"]\n")])
print("done; OFF by default -- OA_TARGET_AUX=1 + OA_TARGET_ROOT=<labels> to use it")
