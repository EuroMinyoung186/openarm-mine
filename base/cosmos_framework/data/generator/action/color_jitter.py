# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""InternW0-Delta colour jitter of the RoboDojo and RoboTwin loaders (not upstream code), and its deferred (GPU) form.

:func:`apply_color_jitter` is the arithmetic on ``[T, C, H, W]`` float frames in [0, 1], on any device: brightness
(multiply) -> contrast (``(x - m) * c + m``, ``m`` the mean over C, H, W of each frame) -> saturation (BT.601 gray)
-> gamma (``clamp(0, 1).pow(g)``) -> ``clamp(0, 1)``. The loaders apply it to each view before the tile resize.

``image_color_jitter_on_gpu`` moves it to the training step: the dataset draws the same factors but skips the call,
and the sample carries them (``image_color_jitter``, float32 ``[4]`` in :data:`JITTER_KEYS` order, 1.0 each when the
clip takes no jitter) with its canvas tiles (``image_tile_boxes``, float32 ``[n_tiles, 4]`` = y0, y1, x0, x1 as
fractions of the canvas H and W). :func:`apply_deferred_color_jitter` then jitters each tile of the composed uint8
canvas on its own, so the contrast mean stays per view. The jitter now follows the tile resize and one more uint8
rounding, so the frames differ from the CPU path by a fraction of a level on average.

Nothing resizes the canvas between the dataset and the model on the recipes' layout (t320 lands on a tier-256 bucket
at scale 1.0). The bucket stage (``transforms.VideoResize``) can still downscale the canvas (fractions follow it) and
reflection-pad it bottom/right (t384, a higher resolution tier); a padded canvas has no per-tile equivalent, so
:func:`apply_deferred_color_jitter` refuses it (``image_size`` content != target).
"""

from __future__ import annotations

import os
from collections import defaultdict

import torch

from cosmos_framework.utils import host_values

# BT.601 luma weights, matching InternW0's saturation term.
_GRAY_WEIGHTS = (0.2989, 0.5870, 0.1140)
JITTER_KEYS = ("brightness", "contrast", "saturation", "gamma")  # the order of image_color_jitter
FACTORS_KEY = "image_color_jitter"
BOXES_KEY = "image_tile_boxes"
_DONE_KEY = "image_color_jitter_done"  # set on a batch once its deferred jitter ran
# Throughput patch JG (UPSTREAM.md): the gray weights per (device, dtype), built once. ``new_tensor`` of a Python
# tuple on a CUDA tensor is a pageable host-to-device copy, a stream sync, and the deferred jitter calls this once per
# canvas tile (48 per step at 16 clips).
_GRAY_WEIGHT_TENSORS: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}


def _gray_weights(like: torch.Tensor) -> torch.Tensor:
    """``like.new_tensor(_GRAY_WEIGHTS).view(1, 3, 1, 1)``, cached per device and dtype (the same values)."""
    key = (like.device, like.dtype)
    weights = _GRAY_WEIGHT_TENSORS.get(key)
    if weights is None:
        weights = _GRAY_WEIGHT_TENSORS[key] = like.new_tensor(_GRAY_WEIGHTS).view(1, 3, 1, 1)
    return weights


def apply_color_jitter(frames: torch.Tensor, params: dict[str, float] | None) -> torch.Tensor:
    """Apply sampled factors to ``[T,C,H,W]`` float frames in ``[0,1]``.

    Fixed op order, per-image contrast mean, BT.601 saturation, trailing gamma --
    InternW0-Delta's semantics, not torchvision's ColorJitter.
    """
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
        # Mean over (C,H,W) per frame -- NOT a grayscale mean, and not a clip-wide one.
        mean = out.mean(dim=(-3, -2, -1), keepdim=True)
        out.sub_(mean).mul_(contrast).add_(mean)
    if saturation != 1.0 and int(out.shape[-3]) == 3:
        weights = _gray_weights(out)
        gray = (out * weights).sum(dim=-3, keepdim=True)
        out.sub_(gray).mul_(saturation).add_(gray)
    if gamma != 1.0:
        out.clamp_(0.0, 1.0).pow_(gamma)
    return out.clamp_(0.0, 1.0)


def color_jitter_factors(params: dict[str, float] | None) -> torch.Tensor:
    """A sample's ``image_color_jitter``: float32 ``[4]`` in :data:`JITTER_KEYS` order, 1.0 each for ``None``."""
    return torch.tensor([1.0] * 4 if params is None else [params[k] for k in JITTER_KEYS], dtype=torch.float32)


def tile_boxes(boxes_px: list[tuple[int, int, int, int]], height: int, width: int) -> torch.Tensor:
    """A sample's ``image_tile_boxes``: pixel tiles ``(y0, y1, x0, x1)`` of a ``height x width`` canvas as fractions."""
    return torch.tensor([(y0 / height, y1 / height, x0 / width, x1 / width) for y0, y1, x0, x1 in boxes_px]).float()


def t_stack_tile_boxes(top_w: int, top_h: int, wrist_w: int, wrist_h: int) -> torch.Tensor:
    """The "T" stack's tiles: the top view over the left and right wrist views side by side."""
    h = top_h + wrist_h
    return tile_boxes([(0, top_h, 0, top_w), (top_h, h, 0, wrist_w), (top_h, h, wrist_w, 2 * wrist_w)], h, top_w)


def _jitter_tiles(clip: torch.Tensor, params: dict[str, float], boxes: list[float]) -> torch.Tensor:
    """``[C, T, H, W]`` uint8 canvas with each tile jittered on its own (contrast mean per tile), rounded back."""
    if clip.dtype != torch.uint8 or clip.dim() != 4:
        raise ValueError(f"image_color_jitter_on_gpu: expected a [C,T,H,W] uint8 clip, got {clip.dtype} {clip.shape}")
    out = clip.clone()
    h, w = clip.shape[-2:]
    for k in range(0, len(boxes), 4):
        y0, y1, x0, x1 = (round(f * s) for f, s in zip(boxes[k : k + 4], (h, h, w, w)))
        tile = clip[:, :, y0:y1, x0:x1].permute(1, 0, 2, 3).float() / 255.0  # [T, C, h, w]
        jittered = (apply_color_jitter(tile, params) * 255.0).round().to(torch.uint8)
        out[:, :, y0:y1, x0:x1] = jittered.permute(1, 0, 2, 3)
    return out


# Exponents ``Tensor.pow_(float)`` computes with a dedicated kernel (sqrt, square, reciprocal, ...) rather than ``pow``.
_SPECIAL_POW_EXPONENTS = (-2.0, -1.0, -0.5, 0.5, 1.0, 2.0, 3.0)


def _batched_tile_jitter_enabled() -> bool:
    """Throughput patch TJ (UPSTREAM.md), read per call: ``COSMOS_BATCHED_TILE_JITTER=0`` jitters tile by tile."""
    return os.environ.get("COSMOS_BATCHED_TILE_JITTER", "1") != "0"


def _jitter_tiles_batched(jobs: list[tuple[torch.Tensor, list[float], list[float]]]) -> list[torch.Tensor]:
    """:func:`_jitter_tiles` of every ``(clip, factors, boxes)`` job, the tiles of equal shape and active ops batched.

    The same values as tile by tile (throughput patch TJ): each element-wise op is the loop's op with the clip's factor
    as a float32 ``[G,1,1,1,1]`` operand instead of the Python scalar (both run in float32), an op skipped for a factor
    of 1.0 is skipped for the whole group (the group key holds which ops run), and the gamma ``pow`` keeps the scalar
    form for the exponents ``pow_`` special-cases. Each tile's contrast mean is still reduced on its own contiguous
    ``[T,C,h,w]`` frames, as in the loop: a reduction's split across blocks depends on how many outputs it has. The
    gray (a sum over the 3 channels) is computed once per group. Kernels: ~10 per group plus ~3 per tile, instead of
    ~10 per tile.
    """
    outs = []
    groups: dict[tuple, list[tuple[int, int, int, int, int, list[float]]]] = defaultdict(list)
    for j, (clip, f, boxes) in enumerate(jobs):
        if clip.dtype != torch.uint8 or clip.dim() != 4:
            raise ValueError(
                f"image_color_jitter_on_gpu: expected a [C,T,H,W] uint8 clip, got {clip.dtype} {clip.shape}"
            )
        outs.append(clip.clone())
        c, t, h, w = clip.shape
        for k in range(0, len(boxes), 4):
            y0, y1, x0, x1 = (round(v * s) for v, s in zip(boxes[k : k + 4], (h, h, w, w)))
            active = (f[0] != 1.0, f[1] != 1.0, f[2] != 1.0 and c == 3, f[3] != 1.0)
            special_gamma = f[3] if active[3] and f[3] in _SPECIAL_POW_EXPONENTS else None
            groups[(clip.device, c, t, y1 - y0, x1 - x0, active, special_gamma)].append((j, y0, y1, x0, x1, f))
    for (device, _, _, _, _, active, special_gamma), tiles in groups.items():
        g = len(tiles)
        # [G,T,C,h,w] float32, each tile contiguous like the loop's ``permute(1, 0, 2, 3).float()`` of the slice.
        x = (
            torch.stack([jobs[j][0][:, :, y0:y1, x0:x1].permute(1, 0, 2, 3) for j, y0, y1, x0, x1, _ in tiles]).float()
            / 255.0
        )
        factors = host_values.to_device(torch.tensor([f for *_, f in tiles], dtype=torch.float32), device)  # [G,4]
        brightness, contrast, saturation, gamma = (factors[:, i].view(g, 1, 1, 1, 1) for i in range(4))
        if active[0]:
            x.mul_(brightness)
        if active[1]:
            mean = torch.stack([x[i].mean(dim=(-3, -2, -1), keepdim=True) for i in range(g)])  # [G,T,1,1,1]
            x.sub_(mean).mul_(contrast).add_(mean)
        if active[2]:
            gray = (x * _gray_weights(x).view(1, 1, 3, 1, 1)).sum(dim=-3, keepdim=True)
            x.sub_(gray).mul_(saturation).add_(gray)
        if active[3]:
            x.clamp_(0.0, 1.0)
            x.pow_(special_gamma if special_gamma is not None else gamma)
        jittered = (x.clamp_(0.0, 1.0) * 255.0).round().to(torch.uint8)  # [G,T,C,h,w]
        for i, (j, y0, y1, x0, x1, _) in enumerate(tiles):
            outs[j][:, :, y0:y1, x0:x1] = jittered[i].permute(1, 0, 2, 3)
    return outs


def apply_deferred_color_jitter(data_batch: dict, video_key: str, expected: bool) -> int:
    """The colour jitter a training batch's dataset left to the model (``image_color_jitter_on_gpu``): each clip's
    factors applied to each of its tiles, on the ``[C, T, H, W]`` uint8 frames where they are (the GPU in training),
    before the batch is normalized. Returns the number of clips changed; all-1.0 factors leave a clip untouched.

    Raises rather than train without it, or twice: factors present while not ``expected``, missing while
    ``expected``, a count that differs from the clip count, frames already normalized, a reflection-padded canvas.
    A batch without video (an image batch) has no clip to change."""
    factors = data_batch.get(FACTORS_KEY)
    if video_key not in data_batch:
        if factors is not None:
            raise ValueError(f"the batch carries {FACTORS_KEY} but no video")
        return 0
    if not expected:
        if factors is not None:
            raise ValueError(
                f"the batch carries {FACTORS_KEY} (its dataset left the colour jitter to the model), but "
                "model.config.action_expert.image_color_jitter_on_gpu is False"
            )
        return 0
    if data_batch.get(_DONE_KEY):
        return 0
    if factors is None or BOXES_KEY not in data_batch:
        raise ValueError(
            f"model.config.action_expert.image_color_jitter_on_gpu is True but the batch has no {FACTORS_KEY} / "
            f"{BOXES_KEY}; the colour jitter would be skipped"
        )
    if data_batch.get("is_preprocessed") is True:
        raise ValueError("image_color_jitter_on_gpu: the frames were normalized before the colour jitter ran")
    if data_batch.get("strict_history_video") is not None:
        raise NotImplementedError("image_color_jitter_on_gpu does not cover strict_history_video")
    videos = data_batch[video_key]
    # One row per clip: a collated [B, ...] tensor iterates over B; the packing loader's list holds one [1, ...]
    # tensor per clip (it slices every tensor key to v[i : i + 1]). Only the flat values are read below.
    factors, boxes, sizes = list(factors), list(data_batch[BOXES_KEY]), list(data_batch.get("image_size", []))
    n = len(videos)
    if len(factors) != n or len(boxes) != n or len(sizes) not in (0, n):
        raise ValueError(
            f"{FACTORS_KEY} / {BOXES_KEY} / image_size have {len(factors)} / {len(boxes)} / {len(sizes)} rows "
            f"for {n} clips"
        )
    parts = [*factors, *boxes, *sizes]
    # Throughput patch HM (UPSTREAM.md): the values the training step already has on the host (registered from the
    # CPU batch, or read with the step's one metadata sync); otherwise one device sync for the whole batch.
    host = host_values.lookup_all(parts) if parts else None
    if host is None:
        flat = torch.cat([p.reshape(-1).double() for p in parts]).tolist()  # one device sync for the whole batch
        host, i = [], 0
        for p in parts:
            host.append(flat[i : i + p.numel()])
            i += p.numel()
    changed = 0
    batched = _batched_tile_jitter_enabled()
    jobs: list[tuple[torch.Tensor, list[float], list[float]]] = []
    placed: list[tuple[int, int]] = []  # (clip c, number of its tensors) per changed clip, in jobs order
    for c in range(n):
        if sizes and host[2 * n + c][2:4] != host[2 * n + c][0:2]:  # [target_h, target_w, content_h, content_w]
            raise NotImplementedError(f"image_color_jitter_on_gpu: clip {c} is padded (image_size {host[2 * n + c]})")
        f = host[c]
        if all(v == 1.0 for v in f):  # nothing deferred (no jitter for this clip): leave the frames exactly as they are
            continue
        item = videos[c]
        clips = item if isinstance(item, list) else [item]  # the packing loader nests each clip in a list
        if batched:
            jobs.extend((clip, f, host[n + c]) for clip in clips)
            placed.append((c, len(clips)))
        else:
            params = dict(zip(JITTER_KEYS, f))
            out = [_jitter_tiles(clip, params, host[n + c]) for clip in clips]
            videos[c] = out if isinstance(item, list) else out[0]
        changed += 1
    if jobs:
        outs, i = _jitter_tiles_batched(jobs), 0
        for c, count in placed:
            out = outs[i : i + count]
            videos[c] = out if isinstance(videos[c], list) else out[0]
            i += count
    data_batch[_DONE_KEY] = True
    return changed
