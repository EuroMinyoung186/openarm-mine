# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""video_decode (throughput patch L2): the per-frame uint8 path gives the float path's values bit for bit."""

import torch
import torch.nn.functional as F

from cosmos_framework.data.generator.action.datasets import video_decode


def test_resized_frames_match_batched_float_resize():
    """Frame by frame must equal lerobot's whole-clip ``/ 255.0`` + one batched interpolate, bit for bit."""
    g = torch.Generator().manual_seed(0)
    frames = torch.randint(0, 256, (17, 3, 48, 64), dtype=torch.uint8, generator=g)
    floats = (frames / 255.0).type(torch.float32)
    for size in ((32, 40), (24, 32), (96, 128), (48, 64)):
        want = F.interpolate(floats, size=size, mode="bilinear", align_corners=False)
        for source in (frames, floats):
            got = video_decode.resize_frames(source, size)
            assert got.dtype == torch.float32 and torch.equal(got, want), (size, source.dtype)


def test_uint8_float_round_trip_is_identity():
    k = torch.arange(256, dtype=torch.uint8)
    assert torch.equal((video_decode.to_float01(k) * 255.0).round().to(torch.uint8), k)
    assert torch.equal((video_decode.to_float01(k) * 255.0).clamp(0.0, 255.0).to(torch.uint8), k)
