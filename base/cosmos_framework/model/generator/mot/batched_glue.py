# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""Batched forms of the per-sample glue around the MoT blocks (throughput patch SV, UPSTREAM.md).

The network's eager glue -- adding timestep embeddings to the noisy tokens, unpacking the vision and action
predictions back to per-sample tensors -- and the model's video normalization looped over the samples of a pack,
issuing a handful of tiny kernels per sample. When every sample has the same shape and the same noisy frames, the
same index arithmetic and the same copies are done once for the whole pack: integer indexes built on the host from
the host copy of ``noisy_frame_indexes`` (no device->host read), and element copies through one batched view.
Values are those of the loop, bit for bit.

``COSMOS_BATCHED_GLUE=0`` restores the loops.
"""

import os


def enabled() -> bool:
    """Whether the batched forms are used (read per call, so it can be switched at run time)."""
    return os.environ.get("COSMOS_BATCHED_GLUE", "1") != "0"
