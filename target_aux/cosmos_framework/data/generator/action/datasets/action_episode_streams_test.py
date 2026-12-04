# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""CPU tests for ``episode_streams`` of ``ActionIterableShuffleDataset``: the sample stream of S loader workers."""

import itertools
from types import SimpleNamespace

import pytest

from cosmos_framework.data.generator.action.datasets import action_sft_dataset
from cosmos_framework.data.generator.action.datasets.action_sft_dataset import ActionIterableShuffleDataset


class _Blocks:
    """40 episodes of 5 windows each; a window is its flat index."""

    def get_shuffle_blocks(self):
        return [(5 * b, 5) for b in range(40)]

    def __getitem__(self, idx):
        return idx


def _rank_stream(monkeypatch, num_workers, n, episode_streams=None, world_size=2, rank=1):
    """The rank's first n samples as the loader yields them: round-robin over its workers' streams."""
    monkeypatch.delenv("VWAM_RESUME_ITER", raising=False)
    workers = []
    for wid in range(num_workers):
        monkeypatch.setattr(
            action_sft_dataset, "get_worker_info", lambda wid=wid: SimpleNamespace(id=wid, num_workers=num_workers)
        )
        ds = ActionIterableShuffleDataset(_Blocks(), seed=42, episode_streams=episode_streams)
        ds.shard_world_size, ds.shard_rank = world_size, rank
        it = iter(ds)
        # The generator reads get_worker_info on its first step, so take that step while this worker's is patched in.
        workers.append(itertools.chain([next(it)], it))
    return [next(workers[k % num_workers]) for k in range(n)]


@pytest.mark.parametrize("num_workers", [1, 3, 8])
def test_fewer_workers_give_the_sample_stream_of_the_streams(monkeypatch, num_workers):
    want = _rank_stream(monkeypatch, 20, 300)
    assert _rank_stream(monkeypatch, num_workers, 300, episode_streams=20) == want


def test_unset_keeps_one_stream_per_worker(monkeypatch):
    unset = _rank_stream(monkeypatch, 8, 200, episode_streams=None)
    assert unset == _rank_stream(monkeypatch, 8, 200, episode_streams=8)
    assert _rank_stream(monkeypatch, 8, 200) != _rank_stream(monkeypatch, 20, 200)


def test_ranks_stay_disjoint(monkeypatch):
    a = _rank_stream(monkeypatch, 8, 80, episode_streams=20, rank=0)
    b = _rank_stream(monkeypatch, 8, 80, episode_streams=20, rank=1)
    assert not set(a) & set(b)
