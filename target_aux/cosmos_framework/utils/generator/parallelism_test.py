# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""fsdp_mesh (throughput patch U1): 1-D for pure FSDP, the 2-D dp mesh for HSDP or with the switch off."""

import types

import pytest

from cosmos_framework.utils.generator.parallelism import fsdp_mesh


def _dims(dp_replicate: int, dp_shard: int):
    dp, shard = object(), (object() if dp_shard > 1 else None)
    return types.SimpleNamespace(dp_replicate_enabled=dp_replicate > 1, dp_mesh=dp, dp_shard_mesh=shard)


@pytest.mark.parametrize(
    ("dp_replicate", "dp_shard", "switch", "want"),
    [(1, 4, None, "shard"), (2, 4, None, "dp"), (2, 1, None, "dp"), (1, 4, "0", "dp"), (1, 4, "1", "shard")],
)
def test_fsdp_mesh(monkeypatch, dp_replicate, dp_shard, switch, want):
    if switch is None:
        monkeypatch.delenv("COSMOS_FSDP_1D_MESH", raising=False)
    else:
        monkeypatch.setenv("COSMOS_FSDP_1D_MESH", switch)
    dims = _dims(dp_replicate, dp_shard)
    assert fsdp_mesh(dims) is (dims.dp_shard_mesh if want == "shard" else dims.dp_mesh)
