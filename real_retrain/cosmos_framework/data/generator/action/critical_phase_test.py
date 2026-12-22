# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""Critical-phase window weighting (gripper traces), task balance and the weighted block stream (``critical_phase.py``).

CPU only, synthetic arrays, no data. Needs numpy + torch; the last tests also wire the real classes
(``RoboDojoLeRobotDataset`` glue, ``ActionSFTDataset`` delegation, ``ActionIterableShuffleDataset``, its episode
streams and its resume salt) and skip when the loader stack does not import.
"""

import itertools

import numpy as np
import pytest

from cosmos_framework.data.generator.action.critical_phase import (
    critical_phase_scores,
    epoch_block_indices,
    gripper_events,
    parse_task_balance,
    task_block_weights,
    window_density,
)


def _trace(*segments) -> np.ndarray:
    return np.concatenate([np.asarray(s, dtype=np.float64) for s in segments])


def test_gripper_events():
    # Clean close -> open: diff indices 19..23 move, core frames 19..24.
    clean = _trace(np.zeros(20), np.linspace(0.2, 1.0, 5), np.ones(20))
    assert gripper_events(clean) == [(19, 23)]
    # Below amplitude (0.05 < 0.10), though every step clears the derivative threshold.
    assert gripper_events(_trace(np.zeros(20), np.linspace(0.01, 0.05, 5), np.zeros(20) + 0.05)) == []
    # A one-frame spike does not survive the 3-tap median.
    spike = np.zeros(40)
    spike[20] = 1.0
    assert gripper_events(spike) == []
    # Two runs 2 still diff indices apart: one event under merge_gap 3, two under merge_gap 1 (with a 2-frame
    # plateau, since a 3-frame one before the second run reaches back into the first ramp).
    merged = _trace(np.zeros(20), [0.1, 0.2, 0.3, 0.3, 0.3], np.linspace(0.475, 1.0, 4), np.ones(20))
    assert gripper_events(merged) == [(19, 27)]
    assert gripper_events(merged, merge_gap=1, plateau_frames=2) == [(19, 21), (24, 27)]
    # Jittery plateau: a sub-amplitude step (its own rejected run) 6 frames before the transition. The 3-frame
    # default plateau is still; an 8-frame plateau sees ptp 0.04 > 0.025 and rejects the transition.
    jitter = _trace(np.zeros(12), [0.02], np.zeros(7) + 0.04, np.linspace(0.232, 1.0, 5), np.ones(20))
    assert gripper_events(jitter) == [(19, 23)]
    assert gripper_events(jitter, plateau_frames=8) == []


def test_critical_phase_scores_alignment():
    chunk = 8
    counts = [45, 6, 30]  # the 6-frame episode has no window (and no block)
    starts = np.cumsum([0, *counts[:-1]])
    actions = np.zeros((sum(counts), 3))
    actions[:45, 2] = _trace(np.zeros(20), np.linspace(0.2, 1.0, 5), np.ones(20))  # core frames 19..24
    actions[51:, 1] = 0.5  # flat gripper -> no event
    score, first_k, n_events = critical_phase_scores(actions[:, [1, 2]], starts, counts, chunk, protect_exec_steps=2)
    assert n_events == 1
    assert score.shape == first_k.shape == (sum(max(0, n - chunk) for n in counts),)  # 37 + 22
    assert score.max() == pytest.approx(6 / 8)  # whole event inside one window
    assert score[19] == pytest.approx(6 / 8) and first_k[19] and first_k[18] and not first_k[17]
    assert not first_k[25] and score[25] == 0.0
    assert (score[37:] == 0).all() and not first_k[37:].any()


def test_window_density():
    rng = np.random.default_rng(0)
    scores = np.where(rng.random(5000) < 0.3, 0.0, rng.random(5000))
    first_k = scores > 0.5  # transitions near the start of high-score windows -> weighting helps
    for mixture, max_density in [(0.5, 3.0), (0.9, 1.5), (0.2, 10.0)]:
        d, st = window_density(scores, first_k, mixture=mixture, max_density=max_density, block_lengths=[2000, 3000])
        assert d.dtype == np.float32 and d.shape == scores.shape
        assert d.mean() == pytest.approx(1.0, abs=1e-6)
        assert d.min() >= 1 - mixture - 1e-6 and d.max() <= max_density + 1e-6
        rel = scores / scores.mean() - 1
        assert st["rho"] == pytest.approx(min(mixture, (max_density - 1) / rel.max()))
        assert not st["fallback"] and st["f_w"] > st["f_uni"]
        assert st["f_sampled"] == pytest.approx(st["f_w"])  # the stream realizes the global density
    # Block weights enter the streamed exposure: a window's expected draws are its block weight x its density.
    d, st = window_density(scores, first_k, block_lengths=[2000, 3000], block_weights=np.array([0.5, 2.0]))
    w = np.repeat([0.5, 2.0], [2000, 3000]) * d.astype(np.float64)
    assert st["f_sampled"] == pytest.approx(w[first_k].sum() / w.sum())
    # No events / a constant score: nothing to weight.
    for flat in (np.zeros(100), np.full(100, 0.25)):
        d, st = window_density(flat, np.zeros(100, bool))
        np.testing.assert_array_equal(d, np.ones(100, np.float32))
        assert not st["fallback"]
    # Protection: the scored windows never touch a transition in their first K steps, the unscored ones
    # sometimes do -> weighting would cut first-K exposure -> uniform fallback.
    scores = np.r_[np.zeros(50), np.ones(50)]
    first_k = np.r_[np.ones(30, bool), np.zeros(70, bool)]
    d, st = window_density(scores, first_k, block_lengths=[60, 40])
    assert st["fallback"] and st["f_w"] < st["f_uni"] == pytest.approx(0.3)
    np.testing.assert_array_equal(d, np.ones(100, np.float32))
    assert st["f_sampled"] == pytest.approx(0.3)  # uniform density streams the uniform exposure


def test_task_block_weights():
    tasks = np.array([3, 3, 7, 7, 7, 9])
    windows = np.array([100, 300, 50, 50, 100, 30], dtype=np.float64)  # per task 400, 200, 30
    w = task_block_weights(tasks, windows)
    assert w.dtype == np.float64 and w.shape == (6,)
    per_task = np.array([np.sum((w * windows)[tasks == t]) for t in (3, 7, 9)])
    np.testing.assert_allclose(per_task, np.full(3, 630 / 3))


def test_parse_task_balance():
    modes = (None, "", "off", "uniform", "UNIFORM")
    assert [parse_task_balance(m) for m in modes] == [None, None, None, "uniform", "uniform"]
    for bad in ("sqrt", "balanced"):
        with pytest.raises(ValueError):
            parse_task_balance(bad)


def _old_epoch(blocks, seed, epoch, shard, num_shards):
    """The index sequence the unweighted stream produces, written out."""
    import torch

    g = torch.Generator()
    g.manual_seed(seed + epoch)
    order = torch.randperm(len(blocks), generator=g).tolist()
    out = []
    for b in order[shard::num_shards]:
        start, length = blocks[b]
        out.extend(range(start, start + length))
    return out


BLOCKS = [(0, 5), (5, 3), (8, 7), (15, 1), (16, 4), (20, 6), (26, 2)]


def test_unweighted_stream_is_unchanged():
    pytest.importorskip("torch")
    for epoch, shard, num_shards in itertools.product(range(4), range(3), (1, 3)):
        if shard < num_shards:
            new = list(epoch_block_indices(BLOCKS, 42, epoch, shard, num_shards))
            assert new == _old_epoch(BLOCKS, 42, epoch, shard, num_shards)


def test_weighted_stream_visit_counts():
    pytest.importorskip("torch")
    blocks = [(0, 4), (4, 4), (8, 2)]
    weights = np.array([0.5, 2.0, 1.3])
    density = np.array([0.5, 1.0, 1.5, 2.5, 1.0, 1.0, 0.5, 3.0, 2.0, 1.0], dtype=np.float32)
    epochs = 8000
    counts = np.zeros(10)
    for e in range(epochs):
        np.add.at(counts, list(epoch_block_indices(blocks, 7, e, 0, 1, weights, density)), 1)
    # Expected draws per window = block weight x density (passes scale with the block's mean density).
    expected = np.repeat(weights, [n for _, n in blocks]) * density
    np.testing.assert_allclose(counts / epochs, expected, rtol=0.12)
    # Weights alone: whole blocks in order, repeated floor(w) + Bernoulli(frac(w)) times.
    seq = list(epoch_block_indices(blocks, 7, 0, 0, 1, np.array([2.0, 0.0, 1.0])))
    assert sorted(seq) == [0, 0, 1, 1, 2, 2, 3, 3, 8, 9]


def test_density_is_global_not_per_block():
    pytest.importorskip("torch")
    # No task weights; block 0 is transition-rich (density 2), block 1 poor (mean 0.5). A per-block reshuffle would
    # visit every window of both about once per epoch; the global density visits block 0 four times as often.
    blocks = [(0, 4), (4, 4)]
    density = np.array([2.0, 2.0, 2.0, 2.0, 0.4, 0.6, 0.5, 0.5], dtype=np.float32)
    epochs = 8000
    counts = np.zeros(8)
    for e in range(epochs):
        np.add.at(counts, list(epoch_block_indices(blocks, 3, e, 0, 1, None, density)), 1)
    np.testing.assert_allclose(counts / epochs, density, rtol=0.1)


def test_weighted_stream_shards_disjoint():
    pytest.importorskip("torch")
    weights = np.linspace(0.3, 2.7, len(BLOCKS))
    density = np.random.default_rng(1).uniform(0.5, 3.0, 28)
    for epoch in range(5):
        for w, d in ((None, None), (weights, None), (None, density), (weights, density)):
            shards = [set(epoch_block_indices(BLOCKS, 42, epoch, s, 3, w, d)) for s in range(3)]
            assert all(not (a & b) for a, b in itertools.combinations(shards, 2))
            if w is None:
                assert set().union(*shards) <= set(range(28))
                if d is None:
                    assert set().union(*shards) == set(range(28))


class _FakeDataset:
    def __init__(self, blocks, weights=None, density=None):
        self.blocks, self.weights, self.density = blocks, weights, density

    def __len__(self):
        return sum(n for _, n in self.blocks)

    def __getitem__(self, idx):
        return idx

    def get_shuffle_blocks(self):
        return self.blocks

    def get_block_weights(self):
        return self.weights

    def get_window_density(self):
        return self.density


def _loader_stack():
    try:
        from cosmos_framework.data.generator.action.datasets.action_sft_dataset import (
            ActionIterableShuffleDataset,
            ActionSFTDataset,
        )
        from cosmos_framework.data.generator.action.datasets.robodojo_lerobot_dataset import RoboDojoLeRobotDataset
    except ImportError as e:  # the full loader stack (lerobot, torchvision, scipy, ...) is not installed here
        pytest.skip(f"loader stack not importable: {e}")
    return ActionIterableShuffleDataset, ActionSFTDataset, RoboDojoLeRobotDataset


def test_wiring_with_the_loader_stack():
    ActionIterableShuffleDataset, ActionSFTDataset, RoboDojoLeRobotDataset = _loader_stack()

    # Dataset glue on synthetic state: three tasks, one episode too short for a window.
    chunk, counts = 8, np.array([45, 6, 30, 40])
    ds = object.__new__(RoboDojoLeRobotDataset)
    ds._chunk_length, ds._action_space = chunk, "joint14"
    ds._critical_phase, ds._task_balance = True, parse_task_balance("uniform")
    ds._ep_starts = np.cumsum([0, *counts[:-1]])
    ds._valid_cum = np.cumsum(np.maximum(0, counts - chunk))
    ds._row_task = np.repeat([0, 0, 1, 2], counts)
    ds._row_action = np.zeros((counts.sum(), 14), np.float32)
    ds._row_action[:45, 6] = _trace(np.zeros(20), np.linspace(0.2, 1.0, 5), np.ones(20))
    ds._init_sampling_weights(counts)
    assert ds.get_window_density().shape == (len(ds),)
    assert ds.get_block_weights().shape == (len(ds.get_shuffle_blocks()),)
    ds._row_action[:] = 0.5  # no event -> uniform density -> None, so the stream stays sequential
    ds._init_sampling_weights(counts)
    assert ds.get_window_density() is None and ds.get_block_weights() is not None

    sft = ActionSFTDataset(ds, transform=None, resolution=None)
    assert sft.get_window_density() is ds.get_window_density() and sft.get_block_weights() is ds.get_block_weights()

    stream = ActionIterableShuffleDataset(_FakeDataset(BLOCKS), seed=42)
    first = list(itertools.islice(iter(stream), 28 * 2))
    assert first == _old_epoch(BLOCKS, 42, 0, 0, 1) + _old_epoch(BLOCKS, 42, 1, 0, 1)


def test_weighted_stream_takes_the_resume_salt(monkeypatch):
    """A resumed launch (VWAM_RESUME_ITER) also re-draws the weighted stream, deterministically per checkpoint."""
    ActionIterableShuffleDataset = _loader_stack()[0]
    weights = np.linspace(0.3, 2.7, len(BLOCKS))
    density = np.random.default_rng(1).uniform(0.5, 3.0, 28)

    def first(salt):
        monkeypatch.setenv("VWAM_RESUME_ITER", str(salt))
        stream = ActionIterableShuffleDataset(_FakeDataset(BLOCKS, weights, density), seed=42)
        return list(itertools.islice(iter(stream), 60))

    fresh = first(0)
    epochs = (epoch_block_indices(BLOCKS, 42, e, 0, 1, weights, density) for e in range(9))
    assert fresh == list(itertools.chain(*epochs))[:60]
    resumed = first(10000)
    assert resumed != fresh and first(10000) == resumed


def test_weighted_stream_over_episode_streams(monkeypatch):
    """With ``episode_streams`` S the weighted draws are sharded over S streams as the unweighted blocks are: position
    i of the rank's sequence is the ``i // S``-th index of stream ``i % S``."""
    ActionIterableShuffleDataset = _loader_stack()[0]
    monkeypatch.delenv("VWAM_RESUME_ITER", raising=False)
    weights = np.linspace(0.3, 2.7, len(BLOCKS))
    density = np.random.default_rng(1).uniform(0.5, 3.0, 28)
    stream = ActionIterableShuffleDataset(_FakeDataset(BLOCKS, weights, density), seed=42, episode_streams=2)
    got = list(itertools.islice(iter(stream), 40))

    def shard(s):
        return itertools.chain.from_iterable(epoch_block_indices(BLOCKS, 42, e, s, 2, weights, density) for e in range(50))

    streams = [list(itertools.islice(shard(s), 20)) for s in range(2)]
    assert got == [streams[i % 2][i // 2] for i in range(40)]
