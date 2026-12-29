# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""Local patch P9: DataLoader workers take back the CPUs their rank had before ``distributed.init`` pinned it to its
GPU's NUMA-local CPUs, and keep off the cores set aside for the training threads (UPSTREAM.md)."""

import multiprocessing
import os
import pickle

import pytest
import torch

from cosmos_framework.data.generator import joint_dataloader
from cosmos_framework.utils import distributed


@pytest.fixture(autouse=True)
def _isolated(monkeypatch):
    """Every test starts without records, and without the variables init() reads or writes (restored at teardown)."""
    monkeypatch.setattr(distributed, "_CPU_AFFINITY_BEFORE_INIT", None)
    monkeypatch.setattr(distributed, "_TRAINING_THREAD_CPUS", None)
    for key in ("TORCH_NCCL_BLOCKING_WAIT", "TORCH_NCCL_ASYNC_ERROR_HANDLING", "LOCAL_WORLD_SIZE"):
        monkeypatch.setenv(key, "")  # makes monkeypatch record the original value (or its absence)
        monkeypatch.delenv(key)


class _FakeDevice:
    def __init__(self, local_rank: int):
        self.local_rank = local_rank

    def get_cpu_affinity(self) -> list[int]:
        return [0, 2, 4, 6]  # the GPU's NUMA-local CPUs


@pytest.fixture
def fake_affinity(monkeypatch):
    """os.sched_{get,set}affinity on a fake 8-CPU machine (they do not exist on every platform)."""
    state = {"allowed": set(range(8)), "calls": []}

    def setaffinity(pid, cpus):
        state["calls"].append(set(cpus))
        state["allowed"] = set(cpus)

    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(state["allowed"]), raising=False)
    monkeypatch.setattr(os, "sched_setaffinity", setaffinity, raising=False)
    return state


def _init_affinity_only(monkeypatch, device=_FakeDevice):
    """Run distributed.init() up to and including the affinity step: no NVML, no process group, no CUDA."""
    monkeypatch.setattr(distributed.dist, "is_initialized", lambda: False)
    monkeypatch.setattr(distributed.dist, "is_available", lambda: False)
    monkeypatch.setattr(distributed.pynvml, "nvmlInit", lambda: None)
    monkeypatch.setattr(distributed, "Device", device)
    monkeypatch.setattr(distributed, "_nvml_index", lambda cuda_index: cuda_index)
    monkeypatch.setattr(distributed, "INTERNAL", False)
    distributed.init()


@pytest.mark.L0
def test_init_records_the_cpus_before_pinning(monkeypatch, fake_affinity):
    _init_affinity_only(monkeypatch)
    assert fake_affinity["calls"] == [{0, 2, 4, 6}]  # the rank is pinned as before
    assert distributed.cpu_affinity_before_init() == set(range(8))  # and its workers can take the whole set back
    _init_affinity_only(monkeypatch)  # again, now from the pinned set: the first record stays
    assert fake_affinity["calls"] == [{0, 2, 4, 6}] * 2
    assert distributed.cpu_affinity_before_init() == set(range(8))


@pytest.mark.L0
def test_no_record_without_pinning_or_in_another_process(monkeypatch, fake_affinity):
    fake_affinity["allowed"] = {1, 3}  # disjoint from the NUMA-local CPUs: init() skips the pinning
    _init_affinity_only(monkeypatch)
    assert fake_affinity["calls"] == [] and distributed.cpu_affinity_before_init() is None

    class _NoNvml(_FakeDevice):
        def get_cpu_affinity(self):
            raise distributed.pynvml.NVMLError(distributed.pynvml.NVML_ERROR_UNKNOWN)

    _init_affinity_only(monkeypatch, device=_NoNvml)  # an NVML error skips the pinning too
    assert fake_affinity["calls"] == [] and distributed.cpu_affinity_before_init() is None
    fake_affinity["allowed"] = set(range(8))

    def refuse(pid, cpus):
        raise OSError(22, "Invalid argument")

    with monkeypatch.context() as m:
        m.setattr(os, "sched_setaffinity", refuse)
        _init_affinity_only(monkeypatch)  # the pinning itself fails: nothing to take back
    assert distributed.cpu_affinity_before_init() is None
    # A process forked from a rank inherits the rank's record but is not that rank.
    monkeypatch.setattr(distributed, "_CPU_AFFINITY_BEFORE_INIT", (os.getpid() + 1, frozenset(range(64))))
    assert distributed.cpu_affinity_before_init() is None
    fake_affinity["allowed"] = set(range(8))
    _init_affinity_only(monkeypatch)  # and records its own set when its init() pins it
    assert distributed.cpu_affinity_before_init() == set(range(8))


@pytest.mark.L0
def test_worker_restore_sets_the_given_cpus_and_never_raises(monkeypatch, fake_affinity):
    distributed.restore_dataloader_worker_cpu_affinity(0, cpus=(0, 1, 2))
    assert fake_affinity["calls"] == [{0, 1, 2}]

    def refuse(pid, cpus):
        raise OSError(22, "Invalid argument")

    monkeypatch.setattr(os, "sched_setaffinity", refuse)
    distributed.restore_dataloader_worker_cpu_affinity(0, cpus=(0, 1))  # logs a warning, the worker starts anyway
    monkeypatch.delattr(os, "sched_setaffinity")
    distributed.restore_dataloader_worker_cpu_affinity(0, cpus=(0, 1))  # a platform without CPU affinity: no-op


# ---------------------------------------------------------------------------
# Cores set aside for the training threads
# ---------------------------------------------------------------------------


def _two_socket_node(monkeypatch, gpus_on_even_cpus: list[int]):
    """A 128-CPU node: CPU c and c + 64 are one physical core, even CPUs on one socket and odd on the other; local
    rank j's GPU sits on the even socket when j is in ``gpus_on_even_cpus``."""
    monkeypatch.setattr(distributed, "_thread_siblings", lambda cpu: sorted({cpu % 64, cpu % 64 + 64}))
    monkeypatch.setattr(distributed, "_nvml_index", lambda cuda_index: cuda_index)

    class _Gpu:
        def __init__(self, j):
            self.j = j

        def get_cpu_affinity(self):
            parity = 0 if self.j in gpus_on_even_cpus else 1
            return [c for c in range(128) if c % 2 == parity]

    monkeypatch.setattr(distributed, "Device", _Gpu)


def _reserve(monkeypatch, local_rank: int, allowed: frozenset[int]):
    """The reservation for ``local_rank`` when the launcher's CPUs are ``allowed`` (every rank starts from them)."""
    monkeypatch.setattr(distributed, "_parent_cpus", lambda: allowed)
    return distributed._reserve_training_thread_cpus(local_rank, allowed, allowed)


@pytest.mark.L0
def test_two_cores_per_rank_on_its_gpu_socket(monkeypatch):
    _two_socket_node(monkeypatch, gpus_on_even_cpus=[0, 1, 2, 3])
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    allowed = frozenset(range(128))
    held = {j: _reserve(monkeypatch, j, allowed)[1] for j in range(4)}
    assert held == {  # the core of CPU 0 is left out
        0: {2, 4, 66, 68},
        1: {6, 8, 70, 72},
        2: {10, 12, 74, 76},
        3: {14, 16, 78, 80},
    }
    assert _reserve(monkeypatch, 2, allowed)[2] == frozenset().union(*held.values())


@pytest.mark.L0
def test_eight_ranks_on_two_sockets_and_short_sockets(monkeypatch):
    _two_socket_node(monkeypatch, gpus_on_even_cpus=[0, 1, 2, 3])
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    allowed = frozenset(range(128))
    # Local rank 5 is the second rank whose GPU sits on the odd socket.
    assert _reserve(monkeypatch, 5, allowed)[1] == {5, 7, 69, 71}
    assert len(_reserve(monkeypatch, 5, allowed)[2]) == 8 * 4
    # A cgroup that leaves 8 cores per socket: one core per rank. 6 cores: none set aside.
    eight = frozenset(c for c in range(128) if c % 64 < 18 and c % 64 >= 2)
    assert _reserve(monkeypatch, 0, eight)[1] == {2, 66}
    six = frozenset(c for c in range(128) if 2 <= c % 64 < 14)
    assert _reserve(monkeypatch, 0, six) is None
    monkeypatch.delenv("LOCAL_WORLD_SIZE")
    assert _reserve(monkeypatch, 0, allowed) is None  # local ranks unknown


@pytest.mark.L0
def test_a_rank_without_cores_still_keeps_its_workers_off_the_others(monkeypatch, fake_affinity):
    """Rank 1's NUMA-local CPUs leave it no core; its workers must still keep off rank 0's."""
    _two_socket_node(monkeypatch, gpus_on_even_cpus=[0])
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")
    allowed = frozenset(c for c in range(128) if c % 2 == 0 or c in (1, 65))  # one odd core only
    record = _reserve(monkeypatch, 1, allowed)
    assert record[1] == frozenset() and record[2] == {2, 4, 66, 68}
    monkeypatch.setattr(distributed, "_CPU_AFFINITY_BEFORE_INIT", (os.getpid(), allowed))
    monkeypatch.setattr(distributed, "_TRAINING_THREAD_CPUS", record)
    loader = _loader(monkeypatch, num_workers=2)
    _seen.clear()
    monkeypatch.setattr(os, "sched_setaffinity", lambda pid, cpus: _seen.append(sorted(cpus)))
    loader.dataloader.worker_init_fn(0)
    assert _seen == [sorted(allowed - {2, 4, 66, 68})]
    loader.dataloader = []
    iter(loader)
    distributed.hold_training_threads()
    assert len(_seen) == 1  # nothing to hold this rank's threads on


@pytest.mark.L0
def test_a_rank_bound_by_its_launcher_sets_nothing_aside(monkeypatch):
    """Ranks the launcher bound to CPUs of their own may start from different sets and would not agree."""
    _two_socket_node(monkeypatch, gpus_on_even_cpus=[0, 1, 2, 3])
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    allowed = frozenset(range(128))
    monkeypatch.setattr(distributed, "_parent_cpus", lambda: frozenset(range(256)))
    assert distributed._reserve_training_thread_cpus(0, allowed, allowed) is None
    monkeypatch.setattr(distributed, "_parent_cpus", lambda: None)  # unreadable
    assert distributed._reserve_training_thread_cpus(0, allowed, allowed) is None


@pytest.mark.L0
def test_overlapping_numa_sets_never_share_a_core(monkeypatch):
    """GPUs whose NVML CPU masks overlap without being equal: each core goes to one rank only."""
    monkeypatch.setattr(distributed, "_thread_siblings", lambda cpu: sorted({cpu % 64, cpu % 64 + 64}))
    monkeypatch.setattr(distributed, "_nvml_index", lambda cuda_index: cuda_index)
    masks = {0: range(0, 32), 1: range(0, 48), 2: range(16, 64)}  # cores c % 64, both siblings allowed

    class _Gpu:
        def __init__(self, j):
            self.j = j

        def get_cpu_affinity(self):
            return [c for c in range(128) if c % 64 in masks[self.j]]

    monkeypatch.setattr(distributed, "Device", _Gpu)
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "3")
    held = [_reserve(monkeypatch, j, frozenset(range(128)))[1] for j in range(3)]
    assert all(held) and not (held[0] & held[1] or held[0] & held[2] or held[1] & held[2])
    assert _reserve(monkeypatch, 1, frozenset(range(128)))[2] == held[0] | held[1] | held[2]


@pytest.mark.L0
def test_nvml_index_follows_the_pci_address(monkeypatch):
    """CUDA_VISIBLE_DEVICES=4,5: CUDA's GPU 1 is NVML's GPU 5."""

    class _Props:
        pci_domain_id, pci_bus_id, pci_device_id = 0, 0x5D, 0

    looked_up = []
    monkeypatch.setattr(distributed.torch.cuda, "get_device_properties", lambda index: _Props())
    monkeypatch.setattr(distributed.pynvml, "nvmlDeviceGetHandleByPciBusId", lambda bus: looked_up.append(bus) or "h")
    monkeypatch.setattr(distributed.pynvml, "nvmlDeviceGetIndex", lambda handle: 5)
    assert distributed._nvml_index(1) == 5 and looked_up == ["00000000:5d:00.0"]

    def no_cuda(index):
        raise RuntimeError("no CUDA device")

    monkeypatch.setattr(distributed.torch.cuda, "get_device_properties", no_cuda)
    assert distributed._nvml_index(1) == 1  # unreadable: the CUDA index, as before


@pytest.mark.L0
def test_init_sets_cores_aside_and_hold_moves_the_calling_thread(monkeypatch, fake_affinity):
    fake_affinity["allowed"] = set(range(16))  # 16 CPUs, c and c + 8 one core; NUMA-local: the even ones
    monkeypatch.setattr(distributed, "_thread_siblings", lambda cpu: sorted({cpu % 8, cpu % 8 + 8}))
    monkeypatch.setattr(_FakeDevice, "get_cpu_affinity", lambda self: list(range(0, 16, 2)))
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "1")
    monkeypatch.setattr(distributed, "_parent_cpus", lambda: frozenset(range(16)))  # the launcher's CPUs
    _init_affinity_only(monkeypatch)
    # 3 whole cores on the NUMA-local CPUs once CPU 0's is left out: fewer than 4, so one core for the one rank.
    assert distributed.training_thread_cpus() == ({2, 10}, {2, 10})
    distributed.hold_training_threads()
    assert fake_affinity["calls"][-1] == {2, 10}
    # A process forked from the rank is not the rank.
    record = distributed._TRAINING_THREAD_CPUS
    monkeypatch.setattr(distributed, "_TRAINING_THREAD_CPUS", (record[0] + 1, *record[1:]))
    assert distributed.training_thread_cpus() is None
    calls = len(fake_affinity["calls"])
    distributed.hold_training_threads()
    assert len(fake_affinity["calls"]) == calls


class _Probe(torch.utils.data.Dataset):
    """Each item is the CPU set of the worker that loads it."""

    def __len__(self) -> int:
        return 4

    def __getitem__(self, index: int) -> tuple[int, ...]:
        return tuple(sorted(os.sched_getaffinity(0)))


def _identity(sample):
    return sample


_seen: list[str] = []


def _user_worker_init(worker_id: int) -> None:
    _seen.append(f"user {worker_id}")


def _loader(monkeypatch, **kwargs) -> joint_dataloader.RankPartitionedDataLoader:
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 1)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    return joint_dataloader.RankPartitionedDataLoader(
        datasets={"probe": {"dataset": _Probe(), "ratio": 1}}, batch_size=None, collate_fn=_identity, **kwargs
    )


@pytest.mark.L0
def test_loader_hands_the_set_to_its_workers_before_the_given_worker_init(monkeypatch, fake_affinity):
    monkeypatch.setattr(distributed, "_CPU_AFFINITY_BEFORE_INIT", (os.getpid(), frozenset(range(8))))
    init_fn = _loader(monkeypatch, num_workers=2, worker_init_fn=_user_worker_init).dataloader.worker_init_fn
    init_fn = pickle.loads(pickle.dumps(init_fn))  # as a spawn or forkserver worker receives it: the set travels
    monkeypatch.setattr(distributed, "_CPU_AFFINITY_BEFORE_INIT", None)  # a worker needs no record of its own
    _seen.clear()
    monkeypatch.setattr(os, "sched_setaffinity", lambda pid, cpus: _seen.append(f"restore {sorted(cpus)}"))
    init_fn(3)
    assert _seen == ["restore [0, 1, 2, 3, 4, 5, 6, 7]", "user 3"]


@pytest.mark.L0
def test_loader_keeps_workers_off_the_set_aside_cores_and_holds_its_thread(monkeypatch, fake_affinity):
    monkeypatch.setattr(distributed, "_CPU_AFFINITY_BEFORE_INIT", (os.getpid(), frozenset(range(8))))
    held = (os.getpid(), frozenset({2, 6}), frozenset({2, 3, 6, 7}), frozenset({0, 2, 4, 6}))
    monkeypatch.setattr(distributed, "_TRAINING_THREAD_CPUS", held)
    loader = _loader(monkeypatch, num_workers=2)
    _seen.clear()
    monkeypatch.setattr(os, "sched_setaffinity", lambda pid, cpus: _seen.append(sorted(cpus)))
    loader.dataloader.worker_init_fn(0)
    assert _seen == [[0, 1, 4, 5]]  # every local rank's set-aside cores are off limits to the workers
    loader.dataloader = []  # iterate without starting worker processes
    iter(loader)
    assert _seen[-2:] == [[0, 2, 4, 6], [2, 6]]  # the rank's NUMA-local CPUs while it starts, then this rank's cores
    iter(loader)  # again (a new epoch without persistent workers): the new workers and pin thread start unheld too
    assert _seen[-2:] == [[0, 2, 4, 6], [2, 6]]
    off = _loader(monkeypatch, num_workers=2, reserve_training_thread_cpus=False)
    _seen.clear()
    off.dataloader.worker_init_fn(0)
    off.dataloader = []
    iter(off)
    assert _seen == [list(range(8))]  # only the restore


@pytest.mark.L0
def test_loader_leaves_worker_init_alone_without_a_record_when_off_or_without_workers(monkeypatch, fake_affinity):
    assert _loader(monkeypatch, num_workers=2, worker_init_fn=_user_worker_init).dataloader.worker_init_fn is (
        _user_worker_init
    )  # init() did not pin this process
    monkeypatch.setattr(distributed, "_CPU_AFFINITY_BEFORE_INIT", (os.getpid(), frozenset(range(8))))
    off = _loader(monkeypatch, num_workers=2, worker_init_fn=_user_worker_init, restore_worker_cpu_affinity=False)
    assert off.dataloader.worker_init_fn is _user_worker_init
    assert _loader(monkeypatch, num_workers=0).dataloader.worker_init_fn is None


@pytest.mark.skipif(not hasattr(os, "sched_setaffinity"), reason="needs CPU affinity (Linux)")
@pytest.mark.skipif(len(getattr(os, "sched_getaffinity", lambda pid: ())(0)) < 2, reason="needs 2+ CPUs")
@pytest.mark.parametrize("start_method", ["fork", "forkserver"])
@pytest.mark.L0
def test_workers_really_get_the_cpus_back(monkeypatch, start_method):
    """Real processes: pin this process as init() pins a rank, then see what each worker runs on."""
    if start_method not in multiprocessing.get_all_start_methods():
        pytest.skip(f"no {start_method} here")
    allowed = os.sched_getaffinity(0)
    pinned = {min(allowed)}
    held = {max(allowed)}
    monkeypatch.setattr(distributed, "_CPU_AFFINITY_BEFORE_INIT", (os.getpid(), frozenset(allowed)))
    context = multiprocessing.get_context(start_method)
    try:
        os.sched_setaffinity(0, pinned)
        restored = {cpus for cpus in _loader(monkeypatch, num_workers=2, multiprocessing_context=context)}
        inherited = {
            cpus
            for cpus in _loader(
                monkeypatch, num_workers=2, multiprocessing_context=context, restore_worker_cpu_affinity=False
            )
        }
        record = (os.getpid(), frozenset(held), frozenset(held), frozenset(pinned))
        monkeypatch.setattr(distributed, "_TRAINING_THREAD_CPUS", record)
        kept_off = {cpus for cpus in _loader(monkeypatch, num_workers=2, multiprocessing_context=context)}
        main_thread = os.sched_getaffinity(0)
    finally:
        os.sched_setaffinity(0, allowed)
    assert restored == {tuple(sorted(allowed))}
    assert inherited == {tuple(sorted(pinned))}
    assert kept_off == {tuple(sorted(allowed - held))}
    assert main_thread == held
