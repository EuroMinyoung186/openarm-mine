# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""Throughput patch AP: the numpy host planning of the action-expert pack gives the torch planning's integers."""

import numpy as np
import torch

from cosmos_framework.model.generator.action_expert import packing


def test_tokens_per_range_matches_bucketize_bincount():
    g = torch.Generator().manual_seed(0)
    for _ in range(20):
        lens = torch.randint(1, 40, (int(torch.randint(1, 30, (1,), generator=g)),), generator=g).tolist()
        total = sum(lens)
        idx = torch.randperm(total, generator=g)[: int(torch.randint(0, total, (1,), generator=g))].sort().values
        want = torch.bincount(torch.bucketize(idx, torch.tensor(lens).cumsum(0), right=True), minlength=len(lens))
        got = packing._tokens_per_range(idx, lens)
        assert got.dtype == np.int64 and got.tolist() == want.tolist()


def test_keep_map_matches_torch():
    idx = torch.tensor([0, 3, 4, 9, 15])
    keep_t = torch.ones(16, dtype=torch.bool)
    keep_t[idx] = False
    keep = np.ones(16, dtype=np.bool_)
    keep[idx.numpy()] = False
    assert (np.cumsum(keep, dtype=np.int64) - 1).tolist() == (torch.cumsum(keep_t.to(torch.long), 0) - 1).tolist()
    assert np.flatnonzero(keep).tolist() == keep_t.nonzero().squeeze(1).tolist()
