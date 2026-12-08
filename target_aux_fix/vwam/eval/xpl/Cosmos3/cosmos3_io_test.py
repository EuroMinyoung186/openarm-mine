# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""The adapter's numpy request path against the training code it reproduces, on random RoboDojo (640x480) and
RoboTwin (320x240) views: the t320 canvas against the loaders' torch resize, the serving crop against
``image_aug.apply_cosmos_image_aug_eval``, and the two chained. Each may differ from torch by one uint8 level (float32
rounding); the tests print the measured difference and fail beyond one level."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cosmos3_io  # noqa: E402

from cosmos_framework.data.generator.action.image_aug import apply_cosmos_image_aug_eval  # noqa: E402

SIZES = [(640, 480), (320, 240)]  # (w, h): RoboDojo, RoboTwin


def _views(w: int, h: int, seed: int = 0) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    return [rng.integers(0, 256, (h, w, 3), dtype=np.uint8) for _ in range(3)]


def _torch_crop(v: np.ndarray) -> np.ndarray:
    t = torch.from_numpy(v).permute(2, 0, 1)[None]  # [1, C, H, W] uint8
    return apply_cosmos_image_aug_eval(t)[0].permute(1, 2, 0).numpy()


def _torch_canvas(views: list[np.ndarray]) -> np.ndarray:
    """The loaders' path: uint8 / 255 -> _fit_tile (stretch) -> T-stack -> (x * 255).clamp(0, 255).to(uint8)."""

    def tile(v, hw):
        t = torch.from_numpy(v).permute(2, 0, 1)[None].float() / 255.0
        return F.interpolate(t, size=hw, mode="bilinear", align_corners=False)

    it = iter(views)
    rows = [torch.cat([tile(next(it), hw) for hw in row], dim=-1) for row in cosmos3_io.T320]
    out = (torch.cat(rows, dim=-2) * 255.0).clamp(0, 255).to(torch.uint8)
    return out[0].permute(1, 2, 0).numpy()


def _diff(a: np.ndarray, b: np.ndarray, what: str) -> int:
    d = np.abs(a.astype(np.int64) - b.astype(np.int64))
    print(f"{what}: max_abs_diff={d.max()} pixels_off={int((d > 0).sum())}/{d.size}")
    return int(d.max())


@pytest.fixture(autouse=True)
def _one_thread():
    # DataLoader workers run one thread; the kernel's float32 summation order follows the thread count.
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


@pytest.mark.parametrize("w,h", SIZES)
def test_canvas_matches_loader(w, h):
    views = _views(w, h)
    got = cosmos3_io.canvas(views)
    assert got.shape == (320, 256, 3) and got.dtype == np.uint8
    assert _diff(got, _torch_canvas(views), f"canvas {w}x{h}") <= 1


@pytest.mark.parametrize("w,h", SIZES)
def test_eval_crop_matches_image_aug(w, h):
    for seed, v in enumerate(_views(w, h, seed=1)):
        got = cosmos3_io.eval_crop(v)
        assert got.shape == v.shape and got.dtype == np.uint8
        assert _diff(got, _torch_crop(v), f"eval_crop {w}x{h} view {seed}") <= 1


@pytest.mark.parametrize("w,h", SIZES)
def test_cropped_canvas_matches(w, h):
    views = _views(w, h, seed=2)
    got = cosmos3_io.canvas([cosmos3_io.eval_crop(v) for v in views])
    want = _torch_canvas([_torch_crop(v) for v in views])
    assert _diff(got, want, f"crop + canvas {w}x{h}") <= 1


def test_png_round_trip():
    from PIL import Image
    import io

    a = _views(64, 48)[0]
    assert np.array_equal(np.asarray(Image.open(io.BytesIO(cosmos3_io.png(a)))), a)
