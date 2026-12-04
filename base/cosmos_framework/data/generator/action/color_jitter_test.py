# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""Colour jitter: the shared function, its deferred per-tile form, and the model hook that runs it.

CPU only. Needs torch (and, for the dataset staticmethods and the model hook, the modules' imports):
``python -m pytest -c /dev/null --rootdir . --noconftest -p no:cacheprovider <this file>``.
"""

from types import SimpleNamespace

import pytest
import torch

from cosmos_framework.data.generator.action.color_jitter import (
    BOXES_KEY,
    FACTORS_KEY,
    JITTER_KEYS,
    apply_color_jitter,
    apply_deferred_color_jitter,
    color_jitter_factors,
    t_stack_tile_boxes,
)

PARAMS = {"brightness": 1.17, "contrast": 0.78, "saturation": 1.22, "gamma": 0.91}
TOP_W, TOP_H, WRIST_W, WRIST_H = 16, 12, 8, 8  # a small T stack: canvas 20 x 16


def _old_inline(frames: torch.Tensor, params: dict | None) -> torch.Tensor:
    """The datasets' _apply_color_jitter before it moved to color_jitter.py, verbatim."""
    if params is None:
        return frames
    out = frames.clone()
    brightness = params["brightness"]
    contrast = params["contrast"]
    saturation = params["saturation"]
    gamma = params["gamma"]
    if brightness != 1.0:
        out.mul_(brightness)
    if contrast != 1.0:
        mean = out.mean(dim=(-3, -2, -1), keepdim=True)
        out.sub_(mean).mul_(contrast).add_(mean)
    if saturation != 1.0 and int(out.shape[-3]) == 3:
        weights = out.new_tensor((0.2989, 0.5870, 0.1140)).view(1, 3, 1, 1)
        gray = (out * weights).sum(dim=-3, keepdim=True)
        out.sub_(gray).mul_(saturation).add_(gray)
    if gamma != 1.0:
        out.clamp_(0.0, 1.0).pow_(gamma)
    return out.clamp_(0.0, 1.0)


def test_shared_function_is_the_old_inline_code_bit_for_bit():
    from cosmos_framework.data.generator.action.datasets.robodojo_lerobot_dataset import RoboDojoLeRobotDataset

    g = torch.Generator().manual_seed(0)
    frames = torch.rand(5, 3, 31, 47, generator=g)
    draws = [None, PARAMS, dict.fromkeys(JITTER_KEYS, 1.0), {**PARAMS, "contrast": 1.0, "gamma": 1.0}]
    draws += [{k: float(0.6 + 0.8 * torch.rand(1, generator=g)) for k in JITTER_KEYS} for _ in range(8)]
    for params in draws:
        want = _old_inline(frames, params)
        for fn in (apply_color_jitter, RoboDojoLeRobotDataset._apply_color_jitter):
            assert torch.equal(fn(frames, params), want), (fn, params)


def _tiles(t: int = 3) -> dict[str, torch.Tensor]:
    """Three ``[T, C, h, w]`` uint8 views at different brightness, so a canvas-wide contrast mean would differ."""
    g = torch.Generator().manual_seed(1)
    shapes = {"top": (TOP_H, TOP_W), "left": (WRIST_H, WRIST_W), "right": (WRIST_H, WRIST_W)}
    lo = {"top": 120, "left": 10, "right": 200}
    return {
        k: torch.randint(lo[k], lo[k] + 50, (t, 3, *hw), generator=g, dtype=torch.uint8)
        for k, hw in shapes.items()
    }


def _compose(tiles: dict[str, torch.Tensor]) -> torch.Tensor:
    """T stack ``[T, C, H, W]`` -> ``[C, T, H, W]``, as the loaders lay it out."""
    return torch.cat([tiles["top"], torch.cat([tiles["left"], tiles["right"]], dim=-1)], dim=-2).permute(1, 0, 2, 3)


def _cpu_reference(tiles: dict[str, torch.Tensor], params: dict) -> torch.Tensor:
    """The switch-off path: jitter each view as float, compose, truncate to uint8 (``_build_result``)."""
    jittered = {k: apply_color_jitter(v.float() / 255.0, params) for k, v in tiles.items()}
    return (_compose(jittered) * 255.0).clamp(0.0, 255.0).to(torch.uint8)


def _batch(clips: list[torch.Tensor], factors: list[dict | None], nested: bool) -> dict:
    """A training batch as the plain collate (tensor keys stacked) or the packing loader (lists of [1, ...])
    builds it."""
    f = torch.stack([color_jitter_factors(p) for p in factors])
    b = torch.stack([t_stack_tile_boxes(TOP_W, TOP_H, WRIST_W, WRIST_H)] * len(clips))
    h, w = clips[0].shape[-2:]
    sizes = [torch.tensor([h, w, h, w]).float() for _ in clips]
    if nested:
        return {"video": [[c.clone()] for c in clips], FACTORS_KEY: list(f[:, None]), BOXES_KEY: list(b[:, None]),
                "image_size": [s[None] for s in sizes]}
    return {"video": [c.clone() for c in clips], FACTORS_KEY: f, BOXES_KEY: b, "image_size": sizes}


def test_tile_boxes_are_fractions_of_the_canvas():
    boxes = t_stack_tile_boxes(TOP_W, TOP_H, WRIST_W, WRIST_H)
    h, w = TOP_H + WRIST_H, TOP_W
    px = (boxes * torch.tensor([h, h, w, w])).round().int().tolist()
    assert px == [[0, TOP_H, 0, TOP_W], [TOP_H, h, 0, WRIST_W], [TOP_H, h, WRIST_W, 2 * WRIST_W]]
    assert boxes.dtype == torch.float32 and color_jitter_factors(None).tolist() == [1.0] * 4


@pytest.mark.parametrize("nested", [False, True])
def test_deferred_per_tile_matches_cpu_jitter_before_composition(nested):
    tiles = _tiles()
    canvas = _compose(tiles)
    batch = _batch([canvas, canvas], [PARAMS, None], nested)
    assert apply_deferred_color_jitter(batch, "video", expected=True) == 1
    first, second = (v[0] if nested else v for v in batch["video"])
    assert isinstance(batch["video"][0], list) == nested and first.dtype == torch.uint8
    want = _cpu_reference(tiles, PARAMS)
    assert int((first.int() - want.int()).abs().max()) <= 1, "per tile on the canvas == per view before composing"
    assert int((first.int() - canvas.int()).abs().max()) > 10, "the jitter did run"
    assert torch.equal(second, canvas), "1.0 factors leave the clip untouched"
    whole = (apply_color_jitter(canvas.permute(1, 0, 2, 3).float() / 255.0, PARAMS) * 255.0).round().to(torch.uint8)
    assert int((first.int() - whole.permute(1, 0, 2, 3).int()).abs().max()) > 2, "the contrast mean is per tile"
    once = first.clone()
    assert apply_deferred_color_jitter(batch, "video", expected=True) == 0, "never twice"
    assert torch.equal(batch["video"][0][0] if nested else batch["video"][0], once)


def test_tensor_and_nested_batches_agree():
    tiles = _tiles()
    canvas = _compose(tiles)
    plain, packed = _batch([canvas] * 2, [PARAMS, PARAMS], False), _batch([canvas] * 2, [PARAMS, PARAMS], True)
    assert apply_deferred_color_jitter(plain, "video", True) == apply_deferred_color_jitter(packed, "video", True) == 2
    assert all(torch.equal(a, b[0]) for a, b in zip(plain["video"], packed["video"]))


def test_refuses_to_train_without_it_or_twice():
    canvas = _compose(_tiles())
    with pytest.raises(ValueError, match="is False"):  # factors present, switch off
        apply_deferred_color_jitter(_batch([canvas], [PARAMS], True), "video", expected=False)
    missing = _batch([canvas], [PARAMS], True)
    del missing[FACTORS_KEY]
    with pytest.raises(ValueError, match="no image_color_jitter"):  # switch on, factors missing
        apply_deferred_color_jitter(missing, "video", expected=True)
    normalized = _batch([canvas], [PARAMS], True)
    normalized["is_preprocessed"] = True
    with pytest.raises(ValueError, match="normalized before"):
        apply_deferred_color_jitter(normalized, "video", expected=True)
    mismatched = _batch([canvas, canvas], [PARAMS, PARAMS], True)
    mismatched[FACTORS_KEY] = mismatched[FACTORS_KEY][:1]
    with pytest.raises(ValueError, match="1 / 2 / 2 rows for 2 clips"):
        apply_deferred_color_jitter(mismatched, "video", expected=True)
    padded = _batch([canvas], [PARAMS], False)
    padded["image_size"] = [torch.tensor([20.0, 16.0, 18.0, 16.0])]
    with pytest.raises(NotImplementedError, match="padded"):
        apply_deferred_color_jitter(padded, "video", expected=True)
    # Switch off and nothing deferred, or a batch without video: nothing to do.
    assert apply_deferred_color_jitter({"video": [canvas]}, "video", expected=False) == 0
    assert apply_deferred_color_jitter({"images": [canvas[:, 0]]}, "video", expected=True) == 0
    with pytest.raises(ValueError, match="no video"):
        apply_deferred_color_jitter({FACTORS_KEY: [color_jitter_factors(PARAMS)]}, "video", expected=True)


def test_model_applies_it_before_normalizing_in_training_steps_only(monkeypatch):
    model_mod = pytest.importorskip("cosmos_framework.model.generator.action_expert.model")
    from cosmos_framework.model.generator.omni_mot_model import OmniMoTModel

    m = model_mod.ActionExpertMoTModel.__new__(model_mod.ActionExpertMoTModel)  # the hook needs no weights
    m.input_video_key = "video"
    m.tensor_kwargs_fp32 = {"device": "cpu", "dtype": torch.float32}
    # The deferred hue hook runs first and, with its switch off and no factors in the batch, leaves the frames alone.
    m.net = SimpleNamespace(
        action_expert_config=SimpleNamespace(image_color_jitter_on_gpu=True, image_aug_hue_on_gpu=False)
    )
    # The base step stands in for get_data_and_condition: it normalizes the batch's video and nothing else.
    monkeypatch.setattr(OmniMoTModel, "training_step", lambda self, b, it: self._normalize_video_databatch_inplace(b))
    tiles = _tiles()
    canvas = _compose(tiles)

    serving = {"video": [[canvas.clone()]]}  # serving / sampling: no factors, not in a training step
    m._normalize_video_databatch_inplace(serving)
    assert torch.equal(serving["video"][0], (canvas[None].float() / 127.5 - 1.0))

    batch = _batch([canvas], [PARAMS], nested=True)
    jittered = _batch([canvas], [PARAMS], nested=True)
    apply_deferred_color_jitter(jittered, "video", expected=True)
    m.training_step(batch, 0)
    assert torch.equal(batch["video"][0], jittered["video"][0][0][None].float() / 127.5 - 1.0)
    assert batch["is_preprocessed"] is True and m._in_training_step is False


def test_model_runs_each_deferred_step_on_its_own_switch(monkeypatch):
    """The deferred hue (FRED's augmentation) and the deferred colour jitter share the hook; each one acts on its own
    switch and batch keys only."""
    model_mod = pytest.importorskip("cosmos_framework.model.generator.action_expert.model")
    from cosmos_framework.data.generator.action.image_aug import apply_deferred_hue
    from cosmos_framework.model.generator.omni_mot_model import OmniMoTModel

    m = model_mod.ActionExpertMoTModel.__new__(model_mod.ActionExpertMoTModel)
    m.input_video_key = "video"
    m.tensor_kwargs_fp32 = {"device": "cpu", "dtype": torch.float32}
    m.net = SimpleNamespace(
        action_expert_config=SimpleNamespace(image_color_jitter_on_gpu=False, image_aug_hue_on_gpu=True)
    )
    monkeypatch.setattr(OmniMoTModel, "training_step", lambda self, b, it: self._normalize_video_databatch_inplace(b))
    canvas = _compose(_tiles())

    batch = {"video": [[canvas.clone()]], "image_aug_hue": [torch.tensor([0.03])]}
    hued = {"video": [[canvas.clone()]], "image_aug_hue": [torch.tensor([0.03])]}
    assert apply_deferred_hue(hued, "video", expected=True) == 1
    m.training_step(batch, 0)
    assert torch.equal(batch["video"][0], hued["video"][0][0][None].float() / 127.5 - 1.0)

    jittered = _batch([canvas], [PARAMS], nested=True)
    jittered["image_aug_hue"] = [torch.tensor([0.0])]
    with pytest.raises(ValueError, match="image_color_jitter_on_gpu is False"):
        m.training_step(jittered, 0)


@pytest.mark.parametrize("nested", [False, True])
def test_batched_tiles_equal_tile_by_tile(monkeypatch, nested):
    """Throughput patch TJ: the tiles of all clips jittered in groups give the loop's bytes exactly, including a
    factor of 1.0 on some ops only, the exponents ``pow_`` special-cases, and an untouched clip."""
    g = torch.Generator().manual_seed(7)
    factors = [
        PARAMS,
        {"brightness": 1.0, "contrast": 1.31, "saturation": 1.0, "gamma": 0.5},
        {"brightness": 0.83, "contrast": 1.0, "saturation": 0.64, "gamma": 2.0},
        None,
        {"brightness": 1.09, "contrast": 0.93, "saturation": 1.11, "gamma": 1.0},
        {"brightness": 0.97, "contrast": 1.12, "saturation": 0.87, "gamma": 1.07},
    ]
    shapes = {k: v.shape for k, v in _tiles(5).items()}
    clips = [
        _compose({k: torch.randint(0, 256, shape, generator=g, dtype=torch.uint8) for k, shape in shapes.items()})
        for _ in factors
    ]
    out = {}
    for switch in ("0", "1"):
        monkeypatch.setenv("COSMOS_BATCHED_TILE_JITTER", switch)
        batch = _batch(clips, factors, nested)
        assert apply_deferred_color_jitter(batch, "video", expected=True) == len(factors) - 1
        out[switch] = [v[0] if nested else v for v in batch["video"]]
    for loop, batched, clip in zip(out["0"], out["1"], clips):
        assert torch.equal(loop, batched)
    assert torch.equal(out["1"][3], clips[3]), "1.0 factors leave the clip untouched"
