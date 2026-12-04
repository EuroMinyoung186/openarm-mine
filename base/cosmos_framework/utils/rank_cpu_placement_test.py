# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""The opt-in H1-style rank CPU placement (throughput patch H1) on a simulated 2-socket, 4-GPU allocation."""

import types

import pytest

from cosmos_framework.utils import distributed

# 192 CPUs, core i = (i, i + 96); GPUs 0-3 on NUMA 0 (CPUs 0-47, 96-143), 4-7 on NUMA 1.
_NUMA = {0: set(range(0, 48)) | set(range(96, 144)), 1: set(range(48, 96)) | set(range(144, 192))}
# The SKT 48xl-3 shape: GPUs 1-4 (three on NUMA 0, one on NUMA 1), CPUs 36-83 and 132-179.
_ALLOWED = set(range(36, 84)) | set(range(132, 180))
_GPUS = [1, 2, 3, 4]


def _place(monkeypatch, local_rank: int, cores: str, workers: str | None):
    monkeypatch.setenv("COSMOS_RANK_CPU_CORES", cores)
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    if workers is None:
        monkeypatch.delenv("COSMOS_WORKER_CPUS", raising=False)
    else:
        monkeypatch.setenv("COSMOS_WORKER_CPUS", workers)
    set_to, forks = [], []
    monkeypatch.setattr(distributed.os, "sched_getaffinity", lambda pid: set(_ALLOWED), raising=False)
    monkeypatch.setattr(distributed.os, "sched_setaffinity", lambda pid, cpus: set_to.append(set(cpus)), raising=False)
    monkeypatch.setattr(distributed.os, "register_at_fork", lambda after_in_child: forks.append(after_in_child))
    monkeypatch.setattr(distributed, "_thread_siblings", lambda cpu: [cpu % 96, cpu % 96 + 96])
    monkeypatch.setattr(distributed, "_nvml_index", lambda j: _GPUS[j])
    monkeypatch.setattr(
        distributed, "Device", lambda idx: types.SimpleNamespace(get_cpu_affinity=lambda: sorted(_NUMA[idx // 4]))
    )
    monkeypatch.setattr(distributed, "_gpu_numa_node", lambda j: _GPUS[j] // 4)
    done = distributed._isolate_rank_cpus_h1(local_rank)
    children = forks[0].args[1] if forks else None
    return done, (set_to[0] if set_to else None), children


def test_unset_keeps_p9(monkeypatch):
    assert _place(monkeypatch, 0, "0", None)[0] is False


@pytest.mark.parametrize("workers", [None, "per_rank"])
def test_ranks_get_disjoint_cores_and_workers_keep_off_them(monkeypatch, workers):
    own, kids = [], []
    for r in range(4):
        done, mine, children = _place(monkeypatch, r, "2", workers)
        assert done and len(mine) == 4  # two physical cores with their SMT siblings
        own.append(mine)
        kids.append(set(children))
    every = set().union(*own)
    assert len(every) == 16, "no core goes to two ranks"
    assert own[3] <= _NUMA[1] and all(o <= _NUMA[0] for o in own[:3]), "GPU-local cores first"
    assert all(not (k & every) for k in kids), "workers keep off every rank's cores"
    if workers is None:
        assert all(k == _ALLOWED - every for k in kids)
    else:
        assert len({len(k) for k in kids}) == 1 and not set.intersection(*kids), "equal disjoint shares"
        assert kids[3] <= _NUMA[1], "rank 3's workers on its own socket"
