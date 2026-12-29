# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

import math

import pytest
import torch
import torch.nn.functional as F
from torchvision import transforms as tv_transforms
from torchvision.transforms import functional as tv_f

from cosmos_framework.data.generator.action import image_aug
from cosmos_framework.data.generator.action.image_aug import (
    apply_cosmos_hue,
    apply_cosmos_hue_batch,
    apply_cosmos_image_aug_eval,
    apply_cosmos_image_aug_train,
    apply_deferred_hue,
    sample_cosmos_aug_params,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _frames(t: int = 3, size: int = 64, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 256, (t, 3, size, size), generator=g, dtype=torch.uint8)


_GEOMETRY = dict(i=3, j=5, h=58, w=58, angle=3.5, stronger=False, moderate=True)
_PHOTOMETRY = dict(brightness=1.1, contrast=0.9, saturation=1.15, hue=0.03)


def _params(**overrides) -> dict:
    return {**_GEOMETRY, **_PHOTOMETRY, **overrides}


def _manual_chain(img: torch.Tensor, p: dict, geometry: bool = True) -> torch.Tensor:
    _, height, width = img.shape
    if geometry:
        img = tv_f.resized_crop(img, p["i"], p["j"], p["h"], p["w"], size=[height, width], antialias=True)
        img = tv_f.rotate(img, p["angle"], expand=False)
    img = tv_f.adjust_brightness(img, p["brightness"])
    img = tv_f.adjust_contrast(img, p["contrast"])
    img = tv_f.adjust_saturation(img, p["saturation"])
    return tv_f.adjust_hue(img, p["hue"])


# ---------------------------------------------------------------------------
# sample_cosmos_aug_params
# ---------------------------------------------------------------------------


@pytest.mark.L0
def test_moderate_params_ranges() -> None:
    torch.manual_seed(0)
    side = round(math.sqrt(0.9) * 256)  # 243: 0.9 of the area, square
    for _ in range(200):
        p = sample_cosmos_aug_params(256, 256, stronger=False, moderate=True)
        assert p["h"] == p["w"] == side
        assert 0 <= p["i"] <= 256 - side and 0 <= p["j"] <= 256 - side
        assert -5.0 <= p["angle"] <= 5.0
        for key in ("brightness", "contrast", "saturation"):
            assert 0.8 <= p[key] <= 1.2
        assert -0.05 <= p["hue"] <= 0.05
        assert p["moderate"] and not p["stronger"]


@pytest.mark.L0
def test_stronger_and_weak_params_ranges() -> None:
    torch.manual_seed(1)
    for _ in range(200):
        strong = sample_cosmos_aug_params(256, 256, stronger=True)
        assert -5.0 <= strong["angle"] <= 5.0
        assert 0.7 <= strong["brightness"] <= 1.3
        assert 0.6 <= strong["contrast"] <= 1.4
        assert 0.5 <= strong["saturation"] <= 1.5
        assert not strong["moderate"]
        weak = sample_cosmos_aug_params(256, 256, stronger=False, moderate=False)
        assert weak["angle"] == 0.0
        assert all(0.8 <= weak[key] <= 1.2 for key in ("brightness", "contrast", "saturation"))


@pytest.mark.L0
def test_moderate_draw_order() -> None:
    """crop -> angle -> brightness -> contrast -> saturation -> hue, all from the global torch RNG."""
    torch.manual_seed(123)
    p = sample_cosmos_aug_params(256, 256, stronger=False, moderate=True)
    torch.manual_seed(123)
    crop = tv_transforms.RandomResizedCrop.get_params(img=torch.zeros(256, 256), scale=(0.9, 0.9), ratio=(1.0, 1.0))
    angle = torch.FloatTensor(1).uniform_(-5, 5).item()
    photometric = [torch.FloatTensor(1).uniform_(lo, hi).item() for lo, hi in [(0.8, 1.2)] * 3 + [(-0.05, 0.05)]]
    assert (p["i"], p["j"], p["h"], p["w"]) == tuple(crop)
    assert p["angle"] == angle
    assert [p["brightness"], p["contrast"], p["saturation"], p["hue"]] == photometric


@pytest.mark.L0
def test_crop_keeps_a_rectangular_aspect() -> None:
    torch.manual_seed(2)
    p = sample_cosmos_aug_params(192, 320, stronger=False, moderate=True)
    assert p["h"] <= 192 and p["w"] <= 320
    assert p["w"] / p["h"] == pytest.approx(320 / 192, rel=0.02)
    assert p["h"] * p["w"] == pytest.approx(0.9 * 192 * 320, rel=0.02)


# ---------------------------------------------------------------------------
# apply_cosmos_image_aug_train / _eval
# ---------------------------------------------------------------------------


@pytest.mark.L0
def test_train_op_order_on_every_frame() -> None:
    frames = _frames(t=4)
    p = _params()
    out = apply_cosmos_image_aug_train(frames, p)
    assert out.dtype == torch.uint8 and out.shape == frames.shape
    for t in range(frames.shape[0]):
        assert torch.equal(out[t], _manual_chain(frames[t], p))
    # The order is observable: rotating before cropping gives another image.
    rotated = tv_f.rotate(frames[0], p["angle"], expand=False)
    swapped = tv_f.resized_crop(rotated, p["i"], p["j"], p["h"], p["w"], size=[64, 64], antialias=True)
    assert not torch.equal(_manual_chain(frames[0], p), _manual_chain(swapped, p, geometry=False))


@pytest.mark.L0
def test_train_same_params_on_every_frame() -> None:
    clip = _frames(t=1)[0].expand(5, -1, -1, -1).clone()
    out = apply_cosmos_image_aug_train(clip, _params())
    assert all(torch.equal(out[0], out[t]) for t in range(1, 5))


@pytest.mark.L0
def test_train_without_geometry_is_photometry_only() -> None:
    frames = _frames(t=2)
    p = _params()
    out = apply_cosmos_image_aug_train(frames, p, do_crop=False, do_rotate=False)
    for t in range(2):
        assert torch.equal(out[t], _manual_chain(frames[t], p, geometry=False))
    assert not torch.equal(out, apply_cosmos_image_aug_train(frames, p))


@pytest.mark.L0
def test_train_rotates_only_in_the_stronger_or_moderate_regime() -> None:
    frames = _frames(t=1)
    weak = _params(moderate=False)
    no_rotation = _params(moderate=False, angle=0.0)
    assert torch.equal(apply_cosmos_image_aug_train(frames, weak), apply_cosmos_image_aug_train(frames, no_rotation))
    assert not torch.equal(apply_cosmos_image_aug_train(frames, _params()), apply_cosmos_image_aug_train(frames, weak))


@pytest.mark.L0
def test_eval_is_a_centred_crop() -> None:
    frames = _frames(t=2)
    out = apply_cosmos_image_aug_eval(frames)
    side = int(round(64 * math.sqrt(0.9)))
    top = (64 - side) // 2
    for t in range(2):
        assert torch.equal(out[t], tv_f.resized_crop(frames[t], top, top, side, side, size=[64, 64], antialias=True))
    assert apply_cosmos_image_aug_eval(frames, do_crop=False) is frames


def _torchvision_uint8_chain(frames: torch.Tensor, p: dict, do_crop: bool, do_rotate: bool, do_hue: bool):
    """The transform as torchvision's uint8 functional ops give it, one frame and one step at a time."""
    out = []
    for img in frames:
        height, width = img.shape[-2:]
        if do_crop:
            img = tv_f.resized_crop(img, p["i"], p["j"], p["h"], p["w"], size=[height, width], antialias=True)
        if do_rotate and (p["stronger"] or p["moderate"]):
            img = tv_f.rotate(img, p["angle"], expand=False)
        img = tv_f.adjust_brightness(img, p["brightness"])
        img = tv_f.adjust_contrast(img, p["contrast"])
        img = tv_f.adjust_saturation(img, p["saturation"])
        out.append(tv_f.adjust_hue(img, p["hue"]) if do_hue else img)
    return torch.stack(out)


@pytest.mark.L0
def test_train_equals_the_torchvision_uint8_chain_bit_for_bit() -> None:
    """The float32 implementation reproduces every rounding and truncation of the uint8 steps: all regimes and gates,
    square and rectangular frames, noise, smooth content and saturated regions."""
    g = torch.Generator().manual_seed(7)
    torch.manual_seed(7)
    for trial in range(24):
        height, width = [(64, 64), (48, 80), (61, 67)][trial % 3]
        frames = torch.randint(0, 256, (2, 3, height, width), generator=g, dtype=torch.uint8)
        if trial % 2:
            smooth = torch.rand(2, 3, 4, 4, generator=g)
            frames = (F.interpolate(smooth, size=(height, width), mode="bilinear") * 255).to(torch.uint8)
        frames[:, :, : height // 5] = 255
        frames[:, :, -height // 5 :] = 0
        p = sample_cosmos_aug_params(height, width, stronger=trial % 3 == 0, moderate=trial % 3 == 1)
        for gates in [(True, True, True), (True, True, False), (False, False, True), (False, True, False)]:
            reference = _torchvision_uint8_chain(frames, p, *gates)
            assert torch.equal(apply_cosmos_image_aug_train(frames, p, *gates), reference)


@pytest.mark.L0
@pytest.mark.parametrize("default_dtype", [torch.float64, torch.bfloat16])
def test_train_equals_the_torchvision_uint8_chain_under_another_default_dtype(default_dtype) -> None:
    """torchvision's uint8 blends compute in torch's default float dtype; so does the float32 implementation's."""
    g = torch.Generator().manual_seed(11)
    frames = torch.randint(0, 256, (2, 3, 40, 56), generator=g, dtype=torch.uint8)
    frames[0, :, 0, 0] = torch.tensor([153, 117, 29], dtype=torch.uint8)
    params = [
        _params(brightness=0.947881817817688, contrast=0.8107302188873291, saturation=1.0934828519821167, hue=0.03),
        sample_cosmos_aug_params(40, 56, stronger=True),
    ]
    previous = torch.get_default_dtype()
    torch.set_default_dtype(default_dtype)
    try:
        for p in params:
            for gates in [(False, False, False), (True, True, True)]:
                reference = _torchvision_uint8_chain(frames, p, *gates)
                assert torch.equal(apply_cosmos_image_aug_train(frames, p, *gates), reference)
    finally:
        torch.set_default_dtype(previous)


@pytest.mark.L0
def test_float_frames_are_refused() -> None:
    with pytest.raises(AssertionError):
        apply_cosmos_image_aug_train(_frames().float() / 255.0, _params())
    with pytest.raises(AssertionError):
        apply_cosmos_image_aug_eval(_frames().float() / 255.0)
    with pytest.raises(AssertionError):
        apply_cosmos_hue(_frames().float() / 255.0, 0.03)


# ---------------------------------------------------------------------------
# hue step on its own (image_aug_hue_on_gpu)
# ---------------------------------------------------------------------------


@pytest.mark.L0
def test_hue_left_out_then_applied_equals_the_full_chain() -> None:
    frames = _frames(t=4)
    p = _params()
    without_hue = apply_cosmos_image_aug_train(frames, p, do_hue=False)
    for t in range(4):  # hue is the last step, so it is exactly what is left
        assert torch.equal(tv_f.adjust_hue(without_hue[t], p["hue"]), _manual_chain(frames[t], p))
    # apply_cosmos_hue takes all frames in one call and gives the per-frame result.
    assert torch.equal(apply_cosmos_hue(without_hue, p["hue"]), apply_cosmos_image_aug_train(frames, p))


@pytest.mark.L0
@pytest.mark.parametrize("pixels_per_pass", [image_aug._HUE_BATCH_PIXELS, 3 * 32 * 32])
def test_hue_batch_equals_each_clip_alone(monkeypatch, pixels_per_pass) -> None:
    """Clips of two sizes and several lengths, each with its own factor (0.0, the range ends, in between), grey and
    saturated pixels, one single-channel clip; also with passes of 3 frames, which split clips across passes."""
    monkeypatch.setattr(image_aug, "_HUE_BATCH_PIXELS", pixels_per_pass)
    g = torch.Generator().manual_seed(3)
    clips = []
    for k, (t, size, hue) in enumerate([(3, 32, 0.03), (1, 32, -0.05), (2, 24, 0.5), (4, 32, 0.0), (2, 24, -0.5),
                                        (5, 32, 0.0123), (2, 24, -0.0371)]):
        frames = torch.randint(0, 256, (t, 3, size, size), generator=g, dtype=torch.uint8)
        frames[:, :, :4] = frames[:, :1, :4]  # grey rows: equal channels
        frames[:, :, -4:, :4] = 255
        clips.append((frames, hue))
    clips.append((torch.randint(0, 256, (2, 1, 32, 32), generator=g, dtype=torch.uint8), 0.04))
    clips += [(torch.zeros(2, 3, 0, 32, dtype=torch.uint8), 0.02), (torch.zeros(0, 3, 32, 32, dtype=torch.uint8), 0.02)]
    batched = apply_cosmos_hue_batch(clips)
    for (frames, hue), out in zip(clips, batched):
        alone = frames if hue == 0.0 else apply_cosmos_hue(frames, hue)
        assert out.dtype == torch.uint8 and out.shape == frames.shape and torch.equal(out, alone)
    with pytest.raises(ValueError, match="not in"):
        apply_cosmos_hue_batch([(clips[0][0], 0.6)])
    with pytest.raises(TypeError, match="channel"):
        apply_cosmos_hue_batch([(torch.zeros(1, 2, 8, 8, dtype=torch.uint8), 0.0)])


@pytest.mark.L0
def test_hsv_to_rgb_by_gather_equals_torchvision() -> None:
    """The gather picks what torchvision's one-hot einsum sums to: every sector, its boundaries, grey (s = 0), black."""
    from torchvision.transforms import _functional_tensor as tv_ft

    g = torch.Generator().manual_seed(5)
    h = torch.cat([torch.rand(4000, generator=g), torch.arange(0, 7) / 6.0 - 1e-7, torch.arange(0, 6) / 6.0])
    h = h.clamp(0.0, 1.0 - 1e-7)
    s = torch.rand(h.numel(), generator=g)
    v = torch.rand(h.numel(), generator=g)
    s[:50], v[50:100] = 0.0, 0.0
    hsv = torch.stack((h, s, v)).view(3, 1, -1)
    assert torch.equal(image_aug._hsv2rgb(hsv), tv_ft._hsv2rgb(hsv))
    batch = hsv.unsqueeze(0).expand(2, -1, -1, -1).contiguous()  # [N, 3, H, W]
    assert torch.equal(image_aug._hsv2rgb(batch), tv_ft._hsv2rgb(batch))


def _packed_batch(hues: list[float], t: int = 3) -> dict:
    """A training batch as the packing loader builds it: one [C, T, H, W] uint8 clip nested in a list per sample, one
    [1] factor tensor per sample."""
    videos = [[_frames(t=t, seed=k).permute(1, 0, 2, 3).contiguous()] for k in range(len(hues))]
    return {"video": videos, "image_aug_hue": [torch.tensor([h]) for h in hues]}


@pytest.mark.L0
def test_deferred_hue_on_a_packed_batch() -> None:
    batch = _packed_batch([0.03, 0.0, -0.05])
    before = [item[0].clone() for item in batch["video"]]
    assert apply_deferred_hue(batch, "video", expected=True) == 2
    for k, hue in enumerate([0.03, 0.0, -0.05]):
        clip = batch["video"][k][0]  # still nested, still [C, T, H, W] uint8
        assert isinstance(batch["video"][k], list) and clip.dtype == torch.uint8 and clip.shape == before[k].shape
        if hue == 0.0:  # nothing deferred: the frames are untouched, not round-tripped through HSV
            assert torch.equal(clip, before[k])
        else:
            expected = torch.stack([tv_f.adjust_hue(f, hue) for f in before[k].permute(1, 0, 2, 3)]).permute(1, 0, 2, 3)
            assert torch.equal(clip, expected)
    empty = {"video": [[]], "image_aug_hue": [torch.tensor([0.02])]}
    original = empty["video"][0]
    assert apply_deferred_hue(empty, "video", expected=True) == 1
    assert empty["video"][0] == [] and empty["video"][0] is not original  # a new list, as the per-clip loop left
    once = [item[0].clone() for item in batch["video"]]
    assert apply_deferred_hue(batch, "video", expected=True) == 0  # applied once per batch, never twice
    assert all(torch.equal(item[0], o) for item, o in zip(batch["video"], once))


@pytest.mark.L0
def test_deferred_hue_refuses_to_train_without_the_step() -> None:
    with pytest.raises(ValueError, match="no image_aug_hue"):
        apply_deferred_hue({"video": _packed_batch([0.03])["video"]}, "video", expected=True)
    with pytest.raises(ValueError, match="is False"):
        apply_deferred_hue(_packed_batch([0.03]), "video", expected=False)
    mismatched = _packed_batch([0.03, 0.01])
    mismatched["image_aug_hue"] = mismatched["image_aug_hue"][:1]
    with pytest.raises(ValueError, match="1 factors for 2 clips"):
        apply_deferred_hue(mismatched, "video", expected=True)
    normalized = _packed_batch([0.03])
    normalized["is_preprocessed"] = True
    with pytest.raises(ValueError, match="normalized before"):
        apply_deferred_hue(normalized, "video", expected=True)
    assert apply_deferred_hue({"video": []}, "video", expected=False) == 0  # off and nothing deferred: no-op
    # An image batch (no video) has no clip to change, with the switch on as well; factors without video are an error.
    assert apply_deferred_hue({"images": [torch.zeros(3, 8, 8, dtype=torch.uint8)]}, "video", expected=True) == 0
    with pytest.raises(ValueError, match="no video"):
        apply_deferred_hue({"image_aug_hue": [torch.tensor([0.03])]}, "video", expected=True)
