# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""uint8 multi-view decode for the LeRobot action loaders, without the full-resolution float32 clip (throughput
patch L2, UPSTREAM.md; ported from cosmos-framework-opt's ``video_decode``).

``F.interpolate(lerobot.decode_video_frames(path, ts, tol), size)`` first builds the whole clip as float32 at native
resolution: 17 x 3 x 480 x 640 x 4 B = 63 MB per camera for RoboDojo. That is above glibc's largest mmap threshold
(32 MB), so every such tensor is a fresh mmap that the kernel must fault in and zero, then munmap. With 20 workers x 4
ranks on a node this was ~6M minor faults/s and 123 cores of sys time against 19 of user time (SKT H100, 2026-10-08):
the loader burst after each step's batch starves the training processes' own threads.

Here frames stay uint8 until they are resized, and are resized one frame at a time, so no native-resolution float
clip is ever allocated. Every function returns exactly what the lerobot path returned (bit for bit): the same cached
torchcodec decoder and tolerance check, the same ``/ 255.0`` to float32 and the same bilinear resize.
uint8 -> ``/ 255.0`` -> ``* 255`` -> round -> uint8 is the identity on all 256 values.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F


def decode_video_frames_uint8(
    video_path: Path | str, timestamps: list[float], tolerance_s: float, backend: str | None = None
) -> torch.Tensor:
    """lerobot's ``decode_video_frames(..., backend)`` minus the float conversion: uint8 ``[T,C,H,W]``."""
    # lerobot is a heavy, optional ("train" extra) dependency; import lazily.
    from lerobot.datasets import video_utils

    resolved = backend or getattr(video_utils, "get_safe_default_codec", lambda: None)()
    if resolved != "torchcodec":
        # Another backend (PyAV): its float frames, back to uint8 exactly (see the module docstring).
        frames = video_utils.decode_video_frames(video_path, timestamps, tolerance_s, backend=backend)
        return (frames * 255.0).round().to(torch.uint8)

    decoder = video_utils._default_decoder_cache.get_decoder(str(video_path))
    fps = decoder.metadata.average_fps
    batch = decoder.get_frames_at(indices=[round(ts * fps) for ts in timestamps])
    query = torch.tensor(timestamps)
    loaded = batch.pts_seconds.to(query.dtype)
    dist, nearest = (query[:, None] - loaded[None, :]).abs().min(1)
    if not bool((dist < tolerance_s).all()):
        raise AssertionError(
            f"query timestamps violate the tolerance ({dist[dist >= tolerance_s]} > {tolerance_s=})"
            f"\nqueried timestamps: {query}\nloaded timestamps: {loaded}\nvideo: {video_path}"
        )
    return batch.data[nearest]


def to_float01(frames: torch.Tensor) -> torch.Tensor:
    """uint8 ``[T,C,H,W]`` -> float32 in [0,1] with lerobot's ``/ 255.0`` (float input passes through)."""
    return (frames / 255.0).type(torch.float32) if frames.dtype == torch.uint8 else frames


def resize_frames(frames: torch.Tensor, size_hw: tuple[int, int]) -> torch.Tensor:
    """``[T,C,H,W]`` uint8 (or float in [0,1]) -> float32 ``[T,C,h,w]``, bilinear, one frame at a time.

    uint8 frames get lerobot's ``/ 255.0`` first, so the result equals the batched
    ``F.interpolate(decode_video_frames(...), size_hw, mode="bilinear", align_corners=False)`` bit for bit.
    """
    out = torch.empty((frames.shape[0], frames.shape[1], *size_hw), dtype=torch.float32)
    for t in range(frames.shape[0]):
        out[t : t + 1] = F.interpolate(
            to_float01(frames[t : t + 1]).type(torch.float32), size=size_hw, mode="bilinear", align_corners=False
        )
    return out
