# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""CPU tests for the resume salt of ``ActionIterableShuffleDataset`` (VWAM_RESUME_ITER)."""

import itertools

import torch

from cosmos_framework.data.generator.action.datasets.action_sft_dataset import ActionIterableShuffleDataset


class _Blocks:
    """40 episodes of 5 windows each; a window is its flat index plus one augmentation draw."""

    def get_shuffle_blocks(self):
        return [(5 * b, 5) for b in range(40)]

    def __getitem__(self, idx):
        return idx, float(torch.rand(1))


def _first(n, monkeypatch, salt=None):
    if salt is None:
        monkeypatch.delenv("VWAM_RESUME_ITER", raising=False)
    else:
        monkeypatch.setenv("VWAM_RESUME_ITER", str(salt))
    torch.manual_seed(0)
    return list(itertools.islice(iter(ActionIterableShuffleDataset(_Blocks(), seed=42)), n))


def test_fresh_start_streams_the_seed_permutation(monkeypatch):
    g = torch.Generator()
    g.manual_seed(42)
    first_block = torch.randperm(40, generator=g).tolist()[0]
    got = _first(5, monkeypatch)
    assert [i for i, _ in got] == list(range(5 * first_block, 5 * first_block + 5))
    assert [i for i, _ in _first(5, monkeypatch, salt=0)] == [i for i, _ in got]


def test_resume_streams_another_order(monkeypatch):
    fresh = [i for i, _ in _first(50, monkeypatch)]
    resumed = [i for i, _ in _first(50, monkeypatch, salt=10000)]
    assert fresh != resumed
    assert [i for i, _ in _first(50, monkeypatch, salt=10000)] == resumed  # deterministic per checkpoint


def test_the_training_process_rng_is_not_reseeded(monkeypatch):
    # without a loader worker the stream runs in the training process: its RNG must not be touched
    a = [r for _, r in _first(5, monkeypatch)]
    b = [r for _, r in _first(5, monkeypatch, salt=10000)]
    assert len(a) == len(b) == 5
    torch.manual_seed(0)
    expected = [float(torch.rand(1)) for _ in range(5)]
    assert b == expected


def _worker_draws(monkeypatch, salt):
    if salt is None:
        monkeypatch.delenv("VWAM_RESUME_ITER", raising=False)
    else:
        monkeypatch.setenv("VWAM_RESUME_ITER", str(salt))
    g = torch.Generator()
    g.manual_seed(123)  # the loader's base_seed comes from this generator: identical across both calls
    loader = torch.utils.data.DataLoader(
        ActionIterableShuffleDataset(_Blocks(), seed=42), batch_size=None, num_workers=1, generator=g
    )
    return [r for _, r in itertools.islice(iter(loader), 5)]


def test_worker_augmentation_draws_change_on_resume(monkeypatch):
    fresh = _worker_draws(monkeypatch, None)
    assert _worker_draws(monkeypatch, None) == fresh  # the same launch twice: the same draws
    assert _worker_draws(monkeypatch, 10000) != fresh
