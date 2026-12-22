# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""Critical-phase (gripper-transition) window weighting and task balance for the action SFT stream.

Training-stream options of ``RoboDojoLeRobotDataset`` (``critical_phase=True`` / ``task_balance="uniform"``), streamed
by ``ActionIterableShuffleDataset``. They change which windows a rank sees and how often, never a sample's content, the
model, the loss or serving. Both default to off, and with both off the stream is the unweighted one index for index.

1. :func:`gripper_events` finds open/close transitions in one RAW gripper aperture trace.
2. :func:`critical_phase_scores` turns them into a per-window score -- the fraction of the window's ``chunk_length``
   frames that are transition core frames, over every gripper -- in the dataset's flat window order.
3. :func:`window_density` maps the scores to a mean-1 density over all windows (floor ``1 - MIXTURE``, cap
   ``MAX_DENSITY``), and falls back to uniform when weighting would lower the share of windows whose first
   ``PROTECT_EXEC_STEPS`` frames (the part of the chunk the RoboDojo evaluation executes before it replans) touch a
   transition.
4. :func:`task_block_weights` gives every episode block a repeat weight that equalizes the expected windows per task.
5. :func:`epoch_block_indices` is one epoch of the index stream: block order and shards as in the unweighted one,
   ``floor(w) + Bernoulli(frac(w))`` passes over each block with ``w`` = task weight x the block's mean density, and
   each pass draws the block's ``length`` windows with replacement from its density slice, so a window's expected draws
   are task weight x density over the whole dataset (a global index density: transition-rich episodes get more passes,
   rather than a reshuffle inside each episode).

Numpy only at import (the stream function imports torch), so it is testable without the training stack.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np

MIXTURE = 0.5  # weight of the score term; density floor = 1 - MIXTURE
MAX_DENSITY = 3.0  # density cap
PROTECT_EXEC_STEPS = 10  # executed steps per replan (the RoboDojo evaluation replans every 10 steps)


def parse_task_balance(mode: str | None) -> str | None:
    """``None`` / ``""`` / ``"off"`` -> off; ``"uniform"`` -> on. rj 12-05 (user "v3를 10퍼로 해"): ``"uniform,v3=0.1"``
    = the tasks of source group ``v3`` (task names ``<group>_<object>``) get 10 % of the windows in total, shared equally,
    and the other groups' tasks share the rest equally."""
    if mode is None or str(mode).strip().lower() in ("", "off"):
        return None
    mode = str(mode).strip().lower().replace(" ", "")
    head, *shares = mode.split(",")
    if head != "uniform":
        raise ValueError(f"task_balance must be 'off', 'uniform' or 'uniform,<group>=<share>,...'; got {mode!r}")
    tot = 0.0
    for kv in shares:
        g, v = kv.split("=")
        tot += float(v)
        assert g and 0.0 < float(v) < 1.0, mode
    assert tot < 1.0, mode
    return mode


def task_shares(tasks, mode: str = "uniform") -> dict:
    """rj 12-05: target window share of every task under a parse_task_balance mode."""
    tasks = sorted(set(tasks))
    fixed = {g: float(v) for g, v in (kv.split("=") for kv in mode.split(",")[1:])}
    grp = {t: t.rsplit("_", 1)[0] for t in tasks}
    free = [t for t in tasks if grp[t] not in fixed]
    out = {}
    for g, v in fixed.items():
        ts = [t for t in tasks if grp[t] == g]
        assert ts, f"task_balance group {g!r} has no tasks ({tasks})"
        out.update({t: v / len(ts) for t in ts})
    rest = 1.0 - sum(fixed.values())
    out.update({t: rest / len(free) for t in free})
    return out


def gripper_events(
    sig: np.ndarray,
    *,
    derivative: float = 0.002,
    merge_gap: int = 3,
    amplitude: float = 0.10,
    plateau: float = 0.025,
    plateau_frames: int = 3,
) -> list[tuple[int, int]]:
    """Gripper transitions in one RAW 1-D aperture trace, as ``(s, e)`` frame-diff index runs.

    The trace is 3-tap median filtered (edge padded) into ``m``. Diff indices ``i`` with
    ``|m[i+1] - m[i]| >= derivative`` form runs; runs separated by ``<= merge_gap`` still diff indices merge.
    A run ``[s, e]`` is kept iff ``|m[e+1] - m[s]| >= amplitude`` and each side's plateau is flat:
    ``ptp(m[s-plateau_frames:s])`` and ``ptp(m[e+1:e+1+plateau_frames])`` are ``<= plateau`` whenever that side
    has at least 2 frames. The event's core frames are ``s .. e+1``.
    """
    x = np.asarray(sig, dtype=np.float64)
    if x.size < 2:
        return []
    p = np.pad(x, 1, mode="edge")
    m = np.median(np.stack([p[:-2], p[1:-1], p[2:]]), axis=0)
    active = (np.abs(np.diff(m)) >= derivative).astype(np.int8)
    edges = np.flatnonzero(np.diff(np.concatenate([[0], active, [0]])))
    runs: list[list[int]] = []
    for s, stop in edges.reshape(-1, 2).tolist():  # stop is exclusive
        if runs and s - runs[-1][1] - 1 <= merge_gap:
            runs[-1][1] = stop - 1
        else:
            runs.append([s, stop - 1])
    events = []
    for s, e in runs:
        if abs(m[e + 1] - m[s]) < amplitude:
            continue
        sides = (m[max(0, s - plateau_frames) : s], m[e + 1 : e + 1 + plateau_frames])
        if any(side.size >= 2 and np.ptp(side) > plateau for side in sides):
            continue
        events.append((s, e))
    return events


def critical_phase_scores(
    signals: np.ndarray,
    ep_starts: Sequence[int],
    ep_counts: Sequence[int],
    chunk_length: int,
    protect_exec_steps: int = PROTECT_EXEC_STEPS,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Per-window score and first-``protect_exec_steps`` indicator, in the dataset's flat window order.

    ``signals`` is ``[rows, S]``, one RAW gripper trace per column, aligned with the dataset's action rows (the RoboDojo
    loader passes ``actions[:, gripper_dims]``). Episode ``j`` spans rows ``ep_starts[j] : ep_starts[j] + ep_counts[j]``
    and owns ``max(0, count - chunk_length)`` windows ``[k, k + chunk_length)`` (the dataset's ``_valid_cum``). Its
    core frames are the union of :func:`gripper_events` over the columns.

    Returns ``(score, first_k, n_events)``: ``score`` = core frames in the window / ``chunk_length``; ``first_k`` = any
    core frame in the window's first ``protect_exec_steps`` frames.
    """
    k = min(int(protect_exec_steps), chunk_length)
    scores, firsts, n_events = [], [], 0
    for s0, n in zip(np.asarray(ep_starts).tolist(), np.asarray(ep_counts).tolist()):
        n_win = n - chunk_length
        if n_win <= 0:
            continue
        core = np.zeros(n, dtype=bool)
        for d in range(signals.shape[1]):
            for s, e in gripper_events(signals[s0 : s0 + n, d]):
                core[s : e + 2] = True
                n_events += 1
        cs = np.concatenate([[0], np.cumsum(core)])
        scores.append((cs[chunk_length : chunk_length + n_win] - cs[:n_win]) / chunk_length)
        firsts.append(cs[k : k + n_win] - cs[:n_win] > 0)
    if not scores:
        return np.zeros(0), np.zeros(0, dtype=bool), n_events
    return np.concatenate(scores), np.concatenate(firsts), n_events


def window_density(
    scores: np.ndarray,
    first_k: np.ndarray,
    *,
    mixture: float = MIXTURE,
    max_density: float = MAX_DENSITY,
    block_lengths: Sequence[int] | None = None,
    block_weights: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Mean-1 float32 sampling density over ALL windows, plus summary stats.

    ``rel = score / mean - 1``; ``rho = min(mixture, (max_density - 1) / max(rel))``; ``density = 1 + rho * rel``,
    so the floor is ``>= 1 - mixture`` and the cap ``<= max_density``. All ones when no window scores.

    Protection: ``f_uni`` = share of windows with a core frame in the first K steps, ``f_w`` = the same under the
    density. ``f_w < f_uni`` falls back to all ones (``stats["fallback"]``). With ``block_lengths`` (consecutive
    blocks covering the windows) ``stats["f_sampled"]`` is the exposure :func:`epoch_block_indices` streams in
    expectation, where a window's draws are its block weight (``block_weights``, default 1) x its density; without
    block weights it equals ``f_w``.
    """
    s = np.asarray(scores, dtype=np.float64)
    fk = np.asarray(first_k, dtype=bool)
    ones = np.ones(s.size, dtype=np.float32)
    mean = float(s.mean()) if s.size else 0.0
    stats: dict[str, Any] = {
        "mean_score": mean,
        "frac_scored": float((s > 0).mean()) if s.size else 0.0,
        "rho": 0.0,
        "f_uni": float(fk.mean()) if s.size else 0.0,
        "f_w": float(fk.mean()) if s.size else 0.0,
        "fallback": False,
    }
    density = ones
    if mean > 0.0:
        rel = s / mean - 1.0
        top = float(rel.max())
        rho = min(mixture, (max_density - 1.0) / top) if top > 0.0 else 0.0
        d = 1.0 + rho * rel
        f_w = float((d * fk).sum() / d.sum())
        stats.update(rho=rho, f_w=f_w)
        if f_w < stats["f_uni"]:
            stats["fallback"] = True
        else:
            density = d.astype(np.float32)
    if block_lengths is not None and s.size:
        lengths = np.asarray(block_lengths, dtype=np.int64)
        bw = np.ones(lengths.size) if block_weights is None else np.asarray(block_weights, dtype=np.float64)
        draws = np.repeat(bw, lengths) * density  # expected draws per window
        stats["f_sampled"] = float(draws[fk].sum() / draws.sum())
    return density, stats


def task_block_weights(block_tasks: np.ndarray, block_windows: np.ndarray, mode: str = "uniform") -> np.ndarray:
    """Per-block repeat weight ``w_t = share_t * sum(W) / W_t``, where ``W_t`` is task ``t``'s total windows, so task ``t``
    gets ``share_t`` of the expected windows (``uniform``: ``share_t = 1 / n_tasks`` = the old ``mean_t(W_t) / W_t``)."""
    tasks, inv = np.unique(np.asarray(block_tasks), return_inverse=True)
    per_task = np.bincount(inv, weights=np.asarray(block_windows, dtype=np.float64), minlength=tasks.size)
    sh = task_shares(tasks.tolist(), mode or "uniform")
    share = np.array([sh[t] for t in tasks.tolist()], dtype=np.float64)
    return (share * per_task.sum() / per_task)[inv].astype(np.float64)


def epoch_block_indices(
    blocks: Sequence[tuple[int, int]],
    seed: int,
    epoch: int,
    shard: int,
    num_shards: int,
    weights: np.ndarray | None = None,
    density: np.ndarray | None = None,
) -> Iterator[int]:
    """Flat indices of one epoch for shard ``shard`` of ``num_shards`` (one shard per ``(rank, stream)``).

    Every shard draws the same block permutation from ``seed + epoch`` and takes ``order[shard::num_shards]``, so
    shards are disjoint. With ``weights`` and ``density`` both ``None`` this is exactly the unweighted stream (each
    block's range in order, no other draws). Otherwise each block gets ``floor(w) + Bernoulli(frac(w))`` passes,
    ``w`` = its weight (1 without weights) x its mean density (1 without a density); a pass is the sequential range
    without a density, else ``length`` draws with replacement from ``density[start:start+length]``. Scaling the
    passes by the block's mean density makes a window's expected draws weight x density over the whole dataset (a
    global index density) rather than a per-episode reshuffle.
    """
    import torch

    g = torch.Generator()
    g.manual_seed(seed + epoch)
    order = torch.randperm(len(blocks), generator=g).tolist()
    # rj17 12-17: spread the passes. A block's floor(w)+Bernoulli passes used to be streamed back to back by the one
    # shard that owns the block, so a weight-150 rollout locked its (rank, stream) for the whole run (10k eo: rollout
    # share 0.18 for a 0.5 target, 26/42 rollouts seen, each ~3,500 times in a row; IDM smoke: 0.004 for 0.9). Now every
    # pass is one entry of a second permutation that is sharded, so passes land on all shards, interleaved with the
    # rest. Same expected draws per window. RJ_BLOCK_PASSES=seq restores the old stream.
    import os as _os

    if (weights is not None or density is not None) and _os.environ.get("RJ_BLOCK_PASSES", "spread") != "seq":
        passes = []
        for b in order:
            start, length = blocks[b]
            w = 1.0 if weights is None else float(weights[b])
            if density is not None:
                w *= float(np.mean(density[start : start + length]))
            passes.extend([b] * (int(w) + int(torch.rand(1, generator=g).item() < w - int(w))))
        perm = torch.randperm(len(passes), generator=g).tolist()
        for i in perm[shard::num_shards]:
            start, length = blocks[passes[i]]
            if density is None:
                yield from range(start, start + length)
            else:
                p = torch.as_tensor(density[start : start + length], dtype=torch.float64)
                yield from (start + torch.multinomial(p, length, replacement=True, generator=g)).tolist()
        return
    for b in order[shard::num_shards]:
        start, length = blocks[b]
        reps, p = 1, None
        if weights is not None or density is not None:
            w = 1.0 if weights is None else float(weights[b])
            if density is not None:
                p = torch.as_tensor(density[start : start + length], dtype=torch.float64)
                w *= p.mean().item()
            reps = int(w) + int(torch.rand(1, generator=g).item() < w - int(w))
        for _ in range(reps):
            if p is None:
                yield from range(start, start + length)
            else:
                yield from (start + torch.multinomial(p, length, replacement=True, generator=g)).tolist()
