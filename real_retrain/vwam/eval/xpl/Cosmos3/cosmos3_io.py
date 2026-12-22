# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""Request I/O of the Video-WAM policy server (``cosmos_framework.scripts.action_policy_server_libero``) for the
XPolicyLab adapter ``model.py``: the training canvas of the RoboDojo and RoboTwin 2.0 loaders, the serving crop, a
PNG encoder and the HTTP call. numpy and the standard library only: the adapter runs in XPolicyLab's environment,
which has no torch.

Canvas = ``robodojo_lerobot_dataset.py``'s ``t320`` T-stack (``canvas: stretch``), which the RoboTwin loader inherits:
the head view resized to 256x192 on top, left wrist | right wrist at 128x128 underneath, 320h x 256w (the tier-256
"3,4" bucket at scale 1). Sources: RoboDojo 640x480, RoboTwin 320x240. ``image_size`` = the canvas height, so the server
neither resizes nor pads. Resampling = the loaders' path: uint8 / 255 -> ``F.interpolate(bilinear,
align_corners=False)`` -> ``(x * 255).clamp(0, 255).to(uint8)`` (truncation, ``base_dataset``), with ATen's index and
weight formulas and its 4-term sum in float32. float32 rounding can still move a pixel by one level against torch
(``cosmos3_io_test.py`` measures it). Training decodes AV1 frames and the simulators hand raw renders: the codec loss is
not reproduced.

Serving crop (``eval_crop``): a checkpoint trained with FRED's image augmentation (``image_aug: moderate_allview`` in
its config.yaml) is served with the augmentation's deterministic counterpart, ``image_aug.apply_cosmos_image_aug_eval``:
every view gets a centred crop of 0.9 of its area resized back to its size, before the canvas.
"""

from __future__ import annotations

import json
import struct
import urllib.request
import zlib

import numpy as np

T320 = (((192, 256),), ((128, 128), (128, 128)))  # rows of (h, w) tiles: head / left wrist, right wrist
IMAGE_SIZE = sum(row[0][0] for row in T320)  # 320


def _taps(n_in: int, n_out: int):
    """ATen's linear-interpolation taps (align_corners=False): src = max((i + .5) * in/out - .5, 0) in float32,
    i0 = min(floor(src), n_in - 1), i1 = i0 + 1 clamped to the last index, weights (1 - l, l) with
    l = clamp(src - i0, 0, 1)."""
    s = np.float32(n_in) / np.float32(n_out)
    src = np.maximum((np.arange(n_out, dtype=np.float32) + np.float32(0.5)) * s - np.float32(0.5), np.float32(0))
    i0 = np.minimum(np.floor(src).astype(np.int64), n_in - 1)
    l1 = np.clip(src - i0.astype(np.float32), 0, 1).astype(np.float32)
    return i0, np.minimum(i0 + 1, n_in - 1), np.float32(1) - l1, l1


def bilinear(x: np.ndarray, h: int, w: int) -> np.ndarray:
    """``F.interpolate(x, (h, w), mode="bilinear", align_corners=False)`` of an HWC float32 image:
    x00 w00 + x01 w01 + x10 w10 + x11 w11 with product weights (h-weight x w-weight), summed left to right."""
    hi0, hi1, hl0, hl1 = _taps(x.shape[0], h)
    wi0, wi1, wl0, wl1 = _taps(x.shape[1], w)

    def wt(a, b):
        return (a[:, None] * b[None, :])[..., None]  # [h, w, 1]

    def px(i, j):
        return x[i][:, j]  # [h, w, C]

    return px(hi0, wi0) * wt(hl0, wl0) + px(hi0, wi1) * wt(hl0, wl1) + px(hi1, wi0) * wt(hl1, wl0) + px(hi1, wi1) * wt(hl1, wl1)


def eval_crop(view: np.ndarray) -> np.ndarray:
    """``image_aug.apply_cosmos_image_aug_eval`` of one HWC uint8 view: the centred crop of side sqrt(0.9) (each side
    rounded, as there) resized back to the view's size and rounded to uint8, as torchvision's ``resized_crop`` does.
    torchvision upsamples with its antialias kernel in two separable float32 passes; for an upsampling its weights are
    the bilinear ones above, so only float32 rounding differs."""
    h, w = view.shape[:2]
    side = 0.9**0.5
    ch, cw = int(round(h * side)), int(round(w * side))
    top, left = (h - ch) // 2, (w - cw) // 2
    crop = np.asarray(view[top : top + ch, left : left + cw], np.float32)
    return np.round(bilinear(crop, h, w)).clip(0, 255).astype(np.uint8)


def canvas(views) -> np.ndarray:
    """HWC uint8 RGB views (head, left wrist, right wrist) -> the uint8 t320 training canvas (every view stretched to
    its tile)."""

    def tile(v, hw):
        return (bilinear(np.asarray(v, np.float32) / np.float32(255), *hw) * np.float32(255)).clip(0, 255).astype(np.uint8)

    if len(views) != 3:
        raise ValueError(f"the t320 canvas takes 3 views, got {len(views)}")
    it = iter(views)
    return np.concatenate([np.concatenate([tile(next(it), hw) for hw in row], axis=1) for row in T320], axis=0)


def png(a: np.ndarray) -> bytes:
    """Lossless 8-bit RGB PNG (filter 0 on every row) with the standard library; the server decodes it with PIL."""
    h, w, _ = a.shape

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))

    raw = np.concatenate([np.zeros((h, 1), np.uint8), np.ascontiguousarray(a, np.uint8).reshape(h, -1)], axis=1).tobytes()
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, 1))
        + chunk(b"IEND", b"")
    )


def http(url: str, payload: dict | None = None, timeout: float = 300.0) -> dict:
    """GET (no payload) or POST JSON to the policy server; the decoded JSON reply."""
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())
