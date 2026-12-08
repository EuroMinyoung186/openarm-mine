# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""Canvas geometry, domain registration and stats shape of the RoboDojo / RoboTwin loaders, and the augmentation GPU
switches their experiments default to.

Torch-free on purpose (it sits outside ``datasets/`` because that package's ``__init__`` imports torch): the tile
constants are read from the dataset module with ``ast`` instead of importing it, the experiment's switch helper is
compiled from its source alone, and the bucket choice re-states ``transforms.find_closest_target_size`` (closest H/W
ratio in ``VIDEO_RES_SIZE_INFO``).
"""

import ast
import json
import os
from pathlib import Path

from cosmos_framework.data.generator.action.domain_utils import (
    EMBODIMENT_TO_DOMAIN_ID,
    get_action_dim,
    get_domain_id,
)
from cosmos_framework.data.generator.utils import VIDEO_RES_SIZE_INFO

_HERE = Path(__file__).parent
_EXPERIMENT = _HERE.parents[2] / "configs/base/experiment/action/posttrain_config/action_expert_robodojo_nano.py"
_TOKEN_PX = 32  # 16x VAE spatial compression x patch_spatial 2


def _consts(module: str, *names: str) -> dict:
    tree = ast.parse((_HERE / "datasets" / module).read_text())
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets = node.targets
        else:
            targets = [node.target] if isinstance(node, ast.AnnAssign) else []
        for t in targets:
            if isinstance(t, ast.Name) and t.id in names:
                out[t.id] = ast.literal_eval(node.value)
    assert set(out) == set(names), f"{module}: missing {set(names) - set(out)}"
    return out


def _bucket(h: int, w: int) -> tuple[int, int]:
    """(h, w) of the tier-256 bucket find_closest_target_size picks."""
    cw, ch = min(VIDEO_RES_SIZE_INFO["256"].values(), key=lambda wh: abs(h / w - wh[1] / wh[0]))
    return ch, cw


def _check_lands_exactly(h: int, w: int, tiles: list[tuple[int, int, int, int]]) -> None:
    assert _bucket(h, w) == (h, w), "canvas must BE a bucket: scale 1.0, no reflection pad"
    assert (h // _TOKEN_PX) * (w // _TOKEN_PX) == 80
    covered = set()
    for x, y, tw, th in tiles:
        assert x % _TOKEN_PX == y % _TOKEN_PX == tw % _TOKEN_PX == th % _TOKEN_PX == 0, "tile off the token grid"
        cells = {(i, j) for i in range(x, x + tw, _TOKEN_PX) for j in range(y, y + th, _TOKEN_PX)}
        assert not cells & covered, "tiles overlap"
        covered |= cells
    assert len(covered) == 80, "tiles must cover the canvas"


def test_t320_canvas():
    top_w, top_h, wr_w, wr_h = _consts("robodojo_lerobot_dataset.py", "_CANVAS_LAYOUTS")["_CANVAS_LAYOUTS"]["t320"]
    # RoboTwin's 320x240 and RoboDojo's 640x480 head views are both 4:3: the head tile keeps their aspect.
    assert top_w * 240 == top_h * 320 and top_w * 480 == top_h * 640
    assert 2 * wr_w == top_w
    _check_lands_exactly(top_h + wr_h, top_w, [(0, 0, top_w, top_h), (0, top_h, wr_w, wr_h), (wr_w, top_h, wr_w, wr_h)])


def test_domains():
    assert (get_domain_id("aloha_agilex"), get_action_dim("aloha_agilex")) == (18, 14)
    assert (get_domain_id("robodojo"), get_action_dim("robodojo")) == (22, 14)
    assert all(list(EMBODIMENT_TO_DOMAIN_ID.values()).count(i) == 1 for i in (18, 22))


def test_stats_files():
    stats_dir = _HERE / "normalizer_stats"
    for name, dim in [("robotwin_lerobot", 14), ("robodojo_lerobot", 14), ("robodojo_ee_lerobot", 16)]:
        for suffix in ("stats", "state_stats"):
            s = json.loads((stats_dir / f"{name}_{suffix}.json").read_text())
            assert list(s) == ["mean", "std", "min", "max", "q01", "q99"]
            assert all(len(v) == dim for v in s.values())
            assert min(s["std"]) > 0.05, "meanstd needs every std well away from 0"


def test_gpu_switches_follow_the_augmentation(monkeypatch):
    """The experiments turn on the GPU switch of the augmentation they pick; the colour jitter's only on the recipe
    canvas, which test_t320_canvas shows reaches the model unscaled and unpadded, as the per-tile jitter needs."""
    names = {"_IMAGE_AUG_CHOICES", "_image_aug", "image_aug_on_gpu"}
    body = [
        node
        for node in ast.parse(_EXPERIMENT.read_text()).body
        if getattr(node, "name", None) in names
        or any(getattr(t, "id", None) in names for t in getattr(node, "targets", []))
    ]
    scope = {"os": os}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(_EXPERIMENT), "exec"), scope)
    recipe = ("stretch", "t320", "256")
    for aug, canvas, hue, jitter in [
        (None, recipe, False, True),  # color_jitter, the default
        ("moderate_allview", recipe, True, False),
        ("moderate_allview", ("letterbox", "t384", "480"), True, False),  # the hue step is per pixel: any canvas
        ("color_jitter", recipe, False, True),
        ("color_jitter", ("letterbox", "t320", "256"), False, False),
        ("color_jitter", ("stretch", "t384", "256"), False, False),
        ("color_jitter", ("stretch", "t320", "480"), False, False),
        ("none", recipe, False, False),
    ]:
        if aug is None:
            monkeypatch.delenv("ROBODOJO_IMAGE_AUG", raising=False)
        else:
            monkeypatch.setenv("ROBODOJO_IMAGE_AUG", aug)
        switches = scope["image_aug_on_gpu"]("ROBODOJO_IMAGE_AUG", *canvas)
        assert switches == {"image_aug_hue_on_gpu": hue, "image_color_jitter_on_gpu": jitter}, (aug, canvas)
