# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from __future__ import annotations

import collections
import collections.abc
import ctypes
import functools
import os
from contextlib import contextmanager
from datetime import timedelta
from typing import TYPE_CHECKING, Any, Callable, Collection, Container, Optional

import pynvml
import torch
import torch.distributed as dist
from torch.distributed import get_process_group_ranks

from cosmos_framework.utils.flags import INTERNAL
from cosmos_framework.utils.device import Device

if dist.is_available():
    from torch.distributed.distributed_c10d import _get_default_group
    from torch.distributed.utils import _sync_module_states, _verify_param_shape_across_processes

from cosmos_framework.utils import log

if TYPE_CHECKING:
    from cosmos_framework.utils.config import DDPConfig

# (pid, CPUs): the CPUs process pid could use before init() pinned it to its GPU's NUMA-local CPUs (local patch P9).
# A process forked from it inherits the tuple, not the record: see cpu_affinity_before_init.
_CPU_AFFINITY_BEFORE_INIT: tuple[int, frozenset[int]] | None = None
# (pid, CPUs held for this rank's training threads, CPUs held for every local rank's, the NUMA-local CPUs init() pinned
# the rank to): see training_thread_cpus.
_TRAINING_THREAD_CPUS: tuple[int, frozenset[int], frozenset[int], frozenset[int]] | None = None


def init() -> int | None:
    """Initialize distributed training."""
    if dist.is_initialized():
        return torch.cuda.current_device()

    # Set GPU affinity.
    pynvml.nvmlInit()
    local_rank = int(os.getenv("LOCAL_RANK", 0))
    try:
        # Throughput patch H1 (UPSTREAM.md), opt-in: COSMOS_RANK_CPU_CORES=N pins the whole rank to N cores of its own
        # and its forked workers to the rest, instead of local patch P9's placement.
        if not _isolate_rank_cpus_h1(local_rank):
            _pin_p9(local_rank)
            _log_p9_placement(local_rank)
    except (pynvml.NVMLError, OSError, ValueError) as e:
        log.warning(f"Failed to set device affinity: {e}")
    # Set up NCCL communication.
    os.environ["TORCH_NCCL_BLOCKING_WAIT"] = "0"
    os.environ["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = "1"
    if dist.is_available():
        torch.cuda.set_device(local_rank)
        # Get the timeout value from environment variable
        timeout_seconds = os.getenv("TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC", 1800)
        # Convert the timeout to an integer (if it isn't already) and then to a timedelta
        timeout_timedelta = timedelta(seconds=int(timeout_seconds))
        dist.init_process_group(backend="nccl", init_method="env://", timeout=timeout_timedelta)
        log.critical(
            f"Initialized distributed training with local rank {local_rank} with timeout {timeout_seconds}",
            rank0_only=False,
        )
    # Increase the L2 fetch granularity for faster speed.
    # For oss, we need to search for the library in site-packages.
    if INTERNAL:
        _libcudart = ctypes.CDLL("libcudart.so")
        # Set device limit on the current device.
        p_value = ctypes.cast((ctypes.c_int * 1)(), ctypes.POINTER(ctypes.c_int))
        _libcudart.cudaDeviceSetLimit(ctypes.c_int(0x05), ctypes.c_int(128))
        _libcudart.cudaDeviceGetLimit(p_value, ctypes.c_int(0x05))
    log.info(f"Training with {get_world_size()} GPUs.")


def _pin_p9(local_rank: int) -> None:
    """Local patch P9: pin the rank to its GPU's NUMA-local CPUs and set aside cores for its training threads."""
    global _CPU_AFFINITY_BEFORE_INIT, _TRAINING_THREAD_CPUS
    device = Device(_nvml_index(local_rank))  # local patch P9: the GPU CUDA calls local_rank, as NVML numbers it
    # NVML recommends the GPU's NUMA-local CPUs, which under a SLURM/cgroup CPU
    # restriction can be disjoint from the set this process is allowed to run on —
    # sched_setaffinity then fails with EINVAL. Affinity is a NUMA optimization
    # only, so intersect and skip when empty rather than crash.
    allowed = os.sched_getaffinity(0)
    affinity = set(device.get_cpu_affinity()) & allowed
    if affinity:
        os.sched_setaffinity(0, affinity)
        # DataLoader workers start from this process and would inherit the pinning (local patch P9). A second
        # init() in the same process keeps the first record.
        if cpu_affinity_before_init() is None:
            _CPU_AFFINITY_BEFORE_INIT = (os.getpid(), frozenset(allowed))
            _TRAINING_THREAD_CPUS = _reserve_training_thread_cpus(local_rank, frozenset(allowed), frozenset(affinity))
    else:
        log.warning(
            f"Skipping CPU affinity: NVML-recommended CPUs for local rank {local_rank} "
            f"are disjoint from the {len(allowed)} CPUs allowed by the cgroup."
        )


def cpu_affinity_before_init() -> frozenset[int] | None:
    """The CPUs this process could use before :func:`init` pinned it to its GPU's NUMA-local CPUs (local patch P9), or
    None when init() did not pin it. A process forked from a rank does not count as that rank."""
    record = _CPU_AFFINITY_BEFORE_INIT
    return record[1] if record is not None and record[0] == os.getpid() else None


def training_thread_cpus() -> tuple[frozenset[int], frozenset[int]] | None:
    """The CPUs :func:`init` set aside on this node for training threads (local patch P9): this rank's and every
    local rank's, or None when it set none aside in this process. See :func:`hold_training_threads`."""
    record = _TRAINING_THREAD_CPUS
    return (record[1], record[2]) if record is not None and record[0] == os.getpid() else None


def hold_training_threads() -> None:
    """Keep the calling thread, and the threads it starts from now on (the autograd engine's), on the CPUs set aside
    for this rank (local patch P9). The rank's DataLoader workers keep off them, so the training threads never share a
    core, or its SMT sibling, with a worker. Call it from the main thread once the workers and the pin-memory thread
    exist; threads and processes started before keep their CPUs. No-op when this rank has no cores set aside."""
    cpus = training_thread_cpus()
    if cpus is None or not cpus[0]:
        return
    try:
        os.sched_setaffinity(0, cpus[0])
    except OSError as e:
        log.warning(f"Could not hold the training threads on CPUs {sorted(cpus[0])}: {e}", rank0_only=False)


def release_training_threads() -> None:
    """Undo :func:`hold_training_threads` for the calling thread: back to the NUMA-local CPUs :func:`init` pinned the
    rank to, so that the threads and processes it starts next (another loader's workers and pin-memory thread) do not
    inherit this rank's set-aside cores. No-op without a reservation."""
    record = _TRAINING_THREAD_CPUS
    if record is None or record[0] != os.getpid():
        return
    try:
        os.sched_setaffinity(0, record[3])
    except OSError as e:
        log.warning(f"Could not release the training threads: {e}", rank0_only=False)


def _parent_cpus() -> frozenset[int] | None:
    """The CPUs this process's parent (the launcher) may run on, or None when they cannot be read."""
    try:
        return frozenset(os.sched_getaffinity(os.getppid()))
    except (AttributeError, OSError):
        return None


def _nvml_index(cuda_index: int) -> int:
    """NVML's index of the GPU CUDA calls ``cuda_index``, matched by PCI address (the two differ when
    CUDA_VISIBLE_DEVICES selects or reorders GPUs); ``cuda_index`` itself when the address cannot be read."""
    try:
        props = torch.cuda.get_device_properties(cuda_index)
        bus_id = f"{props.pci_domain_id:08x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}.0"
        return pynvml.nvmlDeviceGetIndex(pynvml.nvmlDeviceGetHandleByPciBusId(bus_id))
    except (RuntimeError, AssertionError, AttributeError, pynvml.NVMLError):
        return cuda_index


def _thread_siblings(cpu: int) -> list[int]:
    """The CPUs sharing ``cpu``'s physical core (``cpu`` included), from sysfs."""
    with open(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list") as f:
        spec = f.read().strip()
    siblings = []
    for part in spec.split(","):
        first, _, last = part.partition("-")
        siblings.extend(range(int(first), int(last or first) + 1))
    return siblings


def _reserve_training_thread_cpus(
    local_rank: int, allowed: frozenset[int], pinned: frozenset[int]
) -> tuple[int, frozenset[int], frozenset[int], frozenset[int]] | None:
    """Physical cores for each local rank's training threads on its GPU's NUMA-local CPUs: two per rank, one when there
    are fewer than four per rank sharing those CPUs, none below two, the core of CPU 0 left out, handed out in rank
    order so that no core goes to two ranks. Every rank of the node makes the same choice, so each knows what its
    workers must keep off, even a rank that gets none. That needs every rank to start from the same CPUs, the
    launcher's: a rank the launcher bound to CPUs of its own sets none aside. None then, when the local ranks or the
    topology are unknown, or when no rank gets a core."""
    local_world_size = int(os.getenv("LOCAL_WORLD_SIZE", 0))
    if not 0 <= local_rank < local_world_size or _parent_cpus() != allowed:
        return None
    try:
        numa = [frozenset(Device(_nvml_index(j)).get_cpu_affinity()) & allowed for j in range(local_world_size)]
        cores = []  # per rank: the physical cores wholly on its NUMA-local CPUs, in CPU order
        for node in numa:
            node_cores = []
            for cpu in sorted(node):
                core = tuple(sorted(_thread_siblings(cpu)))
                if set(core) <= node and 0 not in core and core not in node_cores:
                    node_cores.append(core)
            cores.append(node_cores)
        held, taken = {}, set()
        for j in range(local_world_size):  # in rank order, never a core twice, even across overlapping NUMA sets
            sharing = sum(1 for k in range(local_world_size) if numa[k] & numa[j])
            per_rank = 2 if len(cores[j]) >= 4 * sharing else 1 if len(cores[j]) >= 2 * sharing else 0
            mine = [core for core in cores[j] if core not in taken][:per_rank] if numa[j] else []
            taken.update(mine)
            held[j] = frozenset(cpu for core in mine for cpu in core)
    except (pynvml.NVMLError, OSError, ValueError) as e:
        log.warning(f"No CPUs set aside for the training threads: {e}", rank0_only=False)
        return None
    every = frozenset().union(*held.values())
    if not every:
        return None
    return os.getpid(), held.get(local_rank, frozenset()), every, pinned  # its own may be empty: its workers keep off


def _cpu_cores(cpus: Collection[int]) -> list[tuple[int, ...]]:
    """``cpus`` grouped into physical cores (SMT siblings within ``cpus``), ordered by their lowest CPU."""
    cores: dict[tuple[int, ...], list[int]] = {}
    for cpu in sorted(cpus):
        try:
            key = tuple(_thread_siblings(cpu))
        except OSError:
            key = (cpu,)
        cores.setdefault(key, []).append(cpu)
    return sorted(tuple(c) for c in cores.values())


def _gpu_numa_node(cuda_index: int) -> int:
    """The NUMA node of the GPU CUDA calls ``cuda_index`` (sysfs, by PCI address), -1 when unknown."""
    try:
        props = torch.cuda.get_device_properties(cuda_index)
        bus_id = f"{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}.0"
        with open(f"/sys/bus/pci/devices/{bus_id}/numa_node") as f:
            return int(f.read().strip())
    except (RuntimeError, AssertionError, AttributeError, OSError, ValueError):
        return -1


def _cpu_list(cpus: Collection[int]) -> str:
    """``cpus`` as ranges, e.g. ``12-13,108-109``."""
    out, run = [], []
    for cpu in sorted(cpus):
        if run and cpu != run[-1] + 1:
            out.append(f"{run[0]}-{run[-1]}" if len(run) > 1 else str(run[0]))
            run = []
        run.append(cpu)
    if run:
        out.append(f"{run[0]}-{run[-1]}" if len(run) > 1 else str(run[0]))
    return ",".join(out) or "-"


def _log_placement(mode: str, local_rank: int, reserved: Collection[int], workers: Collection[int] | None) -> None:
    log.info(
        f"CPU placement ({mode}): local rank {local_rank}, GPU NUMA node {_gpu_numa_node(local_rank)}, "
        f"rank threads on {_cpu_list(reserved) if reserved else '(not reserved)'} "
        f"({len(reserved)} CPUs), loader workers on "
        f"{_cpu_list(workers) + f' ({len(workers)} CPUs)' if workers is not None else '(inherited)'}",
        rank0_only=False,
    )


def _log_p9_placement(local_rank: int) -> None:
    """The startup placement line for local patch P9: this rank's set-aside cores and its workers' CPUs."""
    before = cpu_affinity_before_init()
    held = training_thread_cpus()
    workers = None if before is None else (before - held[1] if held is not None and before - held[1] else before)
    _log_placement("P9", local_rank, held[0] if held is not None else frozenset(), workers)


def _gpu_local_cpus(cuda_index: int) -> set[int]:
    """The CPUs NVML recommends for the GPU CUDA calls ``cuda_index``; where NVML cannot tell (some sandboxes answer
    "Unknown Error"), its NUMA node's CPUs from sysfs; empty when neither is known (the H1 placement then picks any
    cores)."""
    try:
        return set(Device(_nvml_index(cuda_index)).get_cpu_affinity())
    except pynvml.NVMLError:
        pass
    node = _gpu_numa_node(cuda_index)
    try:
        with open(f"/sys/devices/system/node/node{node}/cpulist") as f:
            spec = f.read().strip()
    except OSError:
        return set()
    cpus: set[int] = set()
    for part in filter(None, spec.split(",")):
        first, _, last = part.partition("-")
        cpus.update(range(int(first), int(last or first) + 1))
    return cpus


def _isolate_rank_cpus_h1(local_rank: int) -> bool:
    """Throughput patch H1 (the source's ``_isolate_rank_cpus``), when ``COSMOS_RANK_CPU_CORES=N`` (N > 0) is set.

    Each local rank takes N physical cores of the process's allocation (GPU-local first, in local-rank order, the
    same choice on every rank so they never overlap) for ALL its threads: the whole process is pinned there at init,
    before the pin-memory, NCCL and autograd threads exist. Its forked children (the DataLoader workers) go to the
    cores no rank took (``os.register_at_fork``). With ``COSMOS_WORKER_CPUS=per_rank`` those cores are split into
    equal disjoint shares, one per local rank, each filled from its GPU's NUMA node first, so every rank's workers get
    the same number of CPUs and as many as possible on its own socket instead of all ranks' workers crowding one
    socket. Returns False (P9 runs) when unset, or when the allocation has fewer than two shares per rank.
    """
    cores_per_rank = int(os.getenv("COSMOS_RANK_CPU_CORES", "0") or 0)
    local_world_size = int(os.getenv("LOCAL_WORLD_SIZE", "1"))
    if cores_per_rank <= 0 or not 0 <= local_rank < local_world_size:
        return False
    cores = _cpu_cores(os.sched_getaffinity(0))
    per_rank = min(cores_per_rank, len(cores) // (2 * local_world_size))
    if per_rank == 0:
        log.warning(
            f"COSMOS_RANK_CPU_CORES: {len(cores)} cores for {local_world_size} ranks; keeping P9", rank0_only=False
        )
        return False
    gpu_local = [_gpu_local_cpus(j) for j in range(local_world_size)]
    free, reserved = list(cores), []
    for j in range(local_world_size):
        pick = [core for core in free if core[0] in gpu_local[j]][:per_rank]
        pick += [core for core in free if core not in pick][: per_rank - len(pick)]
        free = [core for core in free if core not in pick]
        reserved.append(pick)
    children = [cpu for core in free for cpu in core]
    if os.getenv("COSMOS_WORKER_CPUS", "") == "per_rank":
        share = len(free) // local_world_size
        if share > 0:
            left, shares = list(free), []
            for j in range(local_world_size):
                pick = [core for core in left if core[0] in gpu_local[j]][:share]
                pick += [core for core in left if core not in pick][: share - len(pick)]
                left = [core for core in left if core not in pick]
                shares.append(pick)
            children = [cpu for core in shares[local_rank] for cpu in core]
    own = {cpu for core in reserved[local_rank] for cpu in core}
    os.sched_setaffinity(0, own)
    os.register_at_fork(after_in_child=functools.partial(os.sched_setaffinity, 0, frozenset(children)))
    mode = "H1, per-rank workers" if os.getenv("COSMOS_WORKER_CPUS", "") == "per_rank" else "H1"
    _log_placement(mode, local_rank, own, children)
    return True


def restore_dataloader_worker_cpu_affinity(worker_id: int, cpus: Collection[int]) -> None:
    """DataLoader ``worker_init_fn``, bound to ``cpus`` by the loader a rank builds: give the worker back the CPUs the
    rank could use before :func:`init` pinned it to its GPU's NUMA-local CPUs (local patch P9).

    A worker starts from the rank and inherits that pinning. When all of a job's GPUs sit on one NUMA node, every
    worker of every rank then shares that socket's cores, and their SMT siblings, with the training threads, and a
    CPU-heavy data pipeline slows the training step itself. No-op where the platform has no CPU affinity.
    """
    if not hasattr(os, "sched_setaffinity"):
        return
    try:
        os.sched_setaffinity(0, cpus)
    except OSError as e:
        log.warning(f"DataLoader worker {worker_id}: could not restore the CPU affinity: {e}", rank0_only=False)


def get_rank(group: Optional[dist.ProcessGroup] = None) -> int:
    """Get the rank (GPU device) of the worker.

    Returns:
        rank (int): The rank of the worker.
    """
    rank = 0
    if dist.is_available() and dist.is_initialized():
        rank = dist.get_rank(group)
    return rank


def get_world_size(group: Optional[dist.ProcessGroup] = None) -> int:
    """Get world size. How many GPUs are available in this job.

    Returns:
        world_size (int): The total number of GPUs available in this job.
    """
    world_size = 1
    if dist.is_available() and dist.is_initialized():
        world_size = dist.get_world_size(group)
    return world_size


def is_rank0() -> bool:
    """Check if current process is the master GPU.

    Returns:
        (bool): True if this function is called from the master GPU, else False.
    """
    return get_rank() == 0


def is_local_rank0() -> bool:
    """Check if current process is the local master GPU in the current node.

    Returns:
        (bool): True if this function is called from the local master GPU, else False.
    """
    return torch.cuda.current_device() == 0


def rank0_only(func: Callable) -> Callable:
    """Apply this function only to the master GPU.

    Example usage:
        @rank0_only
        def func(x):
            return x + 3

    Args:
        func (Callable): a function.

    Returns:
        (Callable): A function wrapper executing the function only on the master GPU.
    """

    @functools.wraps(func)
    def wrapper(*args, **kwargs):  # noqa: ANN202
        if is_rank0():
            return func(*args, **kwargs)
        else:
            return None

    return wrapper


def barrier() -> None:
    """Barrier for all GPUs."""
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def rank0_first(func: Callable) -> Callable:
    """run the function on rank 0 first, then on other ranks."""

    @functools.wraps(func)
    def wrapper(*args, **kwargs):  # noqa: ANN202
        if is_rank0():
            result = func(*args, **kwargs)
        barrier()
        if not is_rank0():
            result = func(*args, **kwargs)
        return result

    return wrapper


def parallel_model_wrapper(config_ddp: DDPConfig, model: torch.nn.Module) -> torch.nn.Module | DistributedDataParallel:
    """Wraps the model to enable data parallalism for training across multiple GPU devices.

    Args:
        config_ddp (DDPConfig): The data parallel config.
        model (torch.nn.Module): The PyTorch module.

    Returns:
        model (torch.nn.Module | DistributedDataParallel): The data parallel model wrapper
            if distributed environment is available, otherwise return the original model.
    """
    if dist.is_available() and dist.is_initialized():
        local_rank = int(os.getenv("LOCAL_RANK", 0))
        try:
            from megatron.core import parallel_state

            ddp_group = parallel_state.get_data_parallel_group(with_context_parallel=True)
        except Exception as e:
            log.info(e)
            log.info("parallel_state not initialized, treating all GPUs equally for DDP")
            ddp_group = None

        model = DistributedDataParallel(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=config_ddp.find_unused_parameters,
            static_graph=config_ddp.static_graph,
            broadcast_buffers=config_ddp.broadcast_buffers,
            process_group=ddp_group,
        )
    return model


class DistributedDataParallel(torch.nn.parallel.DistributedDataParallel):
    """This extends torch.nn.parallel.DistributedDataParallel with .training_step().

    This borrows the concept of `forward-redirection` from Pytorch lightning. It wraps an ImaginaireModel such that
    model.training_step() would be executed when calling self.training_step(), while preserving the behavior of calling
    model() for Pytorch modules. Internally, this is a double rerouting mechanism (training_step -> forward ->
    training_step), allowing us to preserve the function names and signatures.
    """

    def __init__(self, model: torch.nn.Module, *args, **kwargs):
        super().__init__(model, *args, **kwargs)
        self.show_sync_grad_static_graph_warning = True

    def training_step(self, *args, **kwargs) -> Any:
        # Cache the original model.forward() method.
        original_forward = self.module.forward

        def wrapped_training_step(*_args, **_kwargs):  # noqa: ANN202
            # Unpatch immediately before calling training_step() because itself may want to call the real forward.
            self.module.forward = original_forward
            # The actual .training_step().
            return self.module.training_step(*_args, **_kwargs)

        # Patch the original_module's forward so we can redirect the arguments back to the real method.
        self.module.forward = wrapped_training_step
        # Call self, which implicitly calls self.forward() --> model.forward(), which is now model.training_step().
        # Without calling self.forward() or model.forward() explciitly, implicit hooks are also executed.
        return self(*args, **kwargs)


@contextmanager
def ddp_sync_grad(model, enabled):
    r"""
    Context manager to enable/disable gradient synchronizations across DDP processes for DDP model.
    Modified from:
    https://pytorch.org/docs/stable/_modules/torch/nn/parallel/distributed.html#DistributedDataParallel.no_sync
    Note that this is incompatible with static_graph=True and will be an no-op if static_graph=True.

    Within this context, gradients will be accumulated on module
    variables, which will later be synchronized in the first
    forward-backward pass exiting the context.

    .. warning::
        The forward pass should be included inside the context manager, or
        else gradients will still be synchronized.
    """
    assert isinstance(model, torch.nn.Module)
    if isinstance(model, DistributedDataParallel):
        old_require_backward_grad_sync = model.require_backward_grad_sync
        if model.static_graph and model.require_backward_grad_sync != enabled:
            if model.show_sync_grad_static_graph_warning:
                log.warning("DDP static_graph=True is incompatible with sync_grad(). Performance will be reduced.")
                model.show_sync_grad_static_graph_warning = False
        else:
            model.require_backward_grad_sync = enabled
    try:
        yield
    finally:
        if isinstance(model, DistributedDataParallel):
            model.require_backward_grad_sync = old_require_backward_grad_sync


def collate_batches(data_batches: list[dict[str, torch.Tensor]]) -> torch.Tensor | dict[str, torch.Tensor]:
    """Aggregate the list of data batches from all devices and process the results.

    This is used for gathering validation data batches with cosmos_framework.utils.dataloader.DistributedEvalSampler.
    It will return the data/output of the entire validation set in its original index order. The sizes of data_batches
    in different ranks may differ by 1 (if dataset size is not evenly divisible), in which case a dummy sample will be
    created before calling dis.all_gather().

    Args:
        data_batches (list[dict[str, torch.Tensor]]): List of tensors or (hierarchical) dictionary where
            leaf entries are tensors.

    Returns:
        data_gather (torch.Tensor | dict[str, torch.Tensor]): tensors or (hierarchical) dictionary where
            leaf entries are concatenated tensors.
    """
    if isinstance(data_batches[0], torch.Tensor):
        # Concatenate the local data batches.
        data_concat = torch.cat(data_batches, dim=0)  # type: ignore
        # Get the largest number of local samples from all ranks to determine whether to dummy-pad on this rank.
        max_num_local_samples = torch.tensor(len(data_concat), device="cuda")
        dist.all_reduce(max_num_local_samples, op=dist.ReduceOp.MAX)
        if len(data_concat) < max_num_local_samples:
            assert len(data_concat) + 1 == max_num_local_samples
            dummy = torch.empty_like(data_concat[:1])
            data_concat = torch.cat([data_concat, dummy], dim=0)
            dummy_count = torch.tensor(1, device="cuda")
        else:
            dummy_count = torch.tensor(0, device="cuda")
        # Get all concatenated batches from all ranks and concatenate again.
        dist.all_reduce(dummy_count, op=dist.ReduceOp.SUM)
        data_concat = all_gather_tensor(data_concat.contiguous())
        data_collate = torch.stack(data_concat, dim=1).flatten(start_dim=0, end_dim=1)
        # Remove the dummy samples.
        if dummy_count > 0:
            data_collate = data_collate[:-dummy_count]
    elif isinstance(data_batches[0], collections.abc.Mapping):
        data_collate = dict()
        for key in data_batches[0].keys():
            data_collate[key] = collate_batches([data[key] for data in data_batches])  # type: ignore
    else:
        raise TypeError
    return data_collate


@torch.no_grad()
def all_gather_tensor(tensor: torch.Tensor) -> list[torch.Tensor]:
    """Gather the corresponding tensor from all GPU devices to a list.

    Args:
        tensor (torch.Tensor): Pytorch tensor.

    Returns:
        tensor_list (list[torch.Tensor]): A list of Pytorch tensors gathered from all GPU devices.
    """
    tensor_list = [torch.zeros_like(tensor) for _ in range(get_world_size())]
    dist.all_gather(tensor_list, tensor)
    return tensor_list


def gather_object(payload: Any) -> list[Any] | None:
    """Gather the corresponding object from all GPU devices to a rank 0 hosted list.

    Args:
        payload: Any pickle-able object.

    Returns:
        payload_list (list[Any]) | None:
            Rank 0: A list of Pytorch tensors gathered from all RANK process.
            Rest : None
    """
    rank, world_size = get_rank(), get_world_size()
    payload_gathered = [None] * world_size if rank == 0 else None
    dist.gather_object(payload, object_gather_list=payload_gathered, dst=0)
    return payload_gathered


def broadcast(tensor, src, group=None, async_op=False):
    world_size = get_world_size()
    if world_size < 2:
        return tensor
    dist.broadcast(tensor, src=src, group=group, async_op=async_op)


def dist_reduce_tensor(tensor, rank=0, reduce="mean"):
    r"""Reduce to rank 0"""
    world_size = get_world_size()
    if world_size < 2:
        return tensor
    with torch.no_grad():
        dist.reduce(tensor, dst=rank)
        if get_rank() == rank:
            if reduce == "mean":
                tensor /= world_size
            elif reduce == "sum":
                pass
            else:
                raise NotImplementedError
    return tensor


def sync_model_states(
    model: torch.nn.Module,
    process_group: Optional[dist.ProcessGroup] = None,
    src: int = 0,
    params_and_buffers_to_ignore: Optional[Container[str]] = None,
    broadcast_buffers: bool = True,
):
    """
    Modify based on DDP source code
    Synchronizes the parameters and buffers of a model across different processes in a distributed setting.

    This function ensures that all processes in the specified process group have the same initial parameters and
    buffers from the source rank, typically rank 0. It is useful when different processes start with different model
    states and a synchronization is required to ensure consistency across all ranks.

    Args:
        model (nn.Module): The model whose parameters and buffers are to be synchronized.
        process_group (dist.ProcessGroup, optional): The process group for communication. If None,
            the default group is used. Defaults to None.
        src (int, optional): The source rank from which parameters and buffers will be broadcasted.
            Defaults to 0.
        params_and_buffers_to_ignore (Optional[Container[str]], optional): A container of parameter and buffer
            names to exclude from synchronization. Defaults to None, which means all parameters and buffers are
            included.
        broadcast_buffers (bool, optional): Whether to broadcast buffers or not. Defaults to True.

    Side Effects:
        This function modifies the state of the model in-place to synchronize it with the source rank's model state.

    Raises:
        RuntimeError: If the shapes of parameters across processes do not match, a runtime error will be raised.

    Examples:
        >>> # downloading duplicated model weights from s3 in each rank and save network bandwidth
        >>> # useful and save our time when model weights are huge
        >>> if dist.get_rank == 0:
        >>>     model.load_state_dict(network_bound_weights_download_fn(s3_weights_path))
        >>> dist.barrir()
        >>> sync_model_states(model) # sync rank0 weights to other ranks
    """
    if not dist.is_available() or not dist.is_initialized():
        return
    if process_group is None:
        process_group = _get_default_group()
    if not params_and_buffers_to_ignore:
        params_and_buffers_to_ignore = set()

    log.info(
        f"Synchronizing model states from rank {src} to all ranks in process group {get_process_group_ranks(process_group)}."
    )

    # Build tuple of (module, parameter) for all parameters that require grads.
    modules_and_parameters = [
        (module, parameter)
        for module_name, module in model.named_modules()
        for parameter in [
            param
            # Note that we access module.named_parameters instead of
            # parameters(module). parameters(module) is only needed in the
            # single-process multi device case, where it accesses replicated
            # parameters through _former_parameters.
            for param_name, param in module.named_parameters(recurse=False)
            if f"{module_name}.{param_name}" not in params_and_buffers_to_ignore
            # if param.requires_grad
            # and f"{module_name}.{param_name}" not in params_and_buffers_to_ignore
        ]
    ]

    # Deduplicate any parameters that might be shared across child modules.
    memo = set()
    modules_and_parameters = [
        # "p not in memo" is the deduplication check.
        # "not memo.add(p)" is always True, and it's only there to cause "add(p)" if needed.
        (m, p)
        for m, p in modules_and_parameters
        if p not in memo and not memo.add(p)  # type: ignore[func-returns-value]
    ]

    # Build list of parameters.
    parameters = [parameter for _, parameter in modules_and_parameters]
    if len(parameters) == 0:
        return

    _verify_param_shape_across_processes(process_group, parameters)

    _sync_module_states(
        module=model,
        process_group=process_group,
        broadcast_bucket_size=int(250 * 1024 * 1024),
        src=src,
        params_and_buffers_to_ignore=params_and_buffers_to_ignore,
        broadcast_buffers=broadcast_buffers,
    )


def all_gather_object(payload: Any) -> list[Any]:
    """Gather the corresponding object from all GPU devices to all ranks."""
    world_size = get_world_size()
    payload_gathered = [None] * world_size
    dist.all_gather_object(payload_gathered, payload)
    return payload_gathered  # type: ignore[return-value]


def broadcast_object(object, *args, **kwargs):
    """Broadcast a object to all GPU."""
    if not dist.is_available() or not dist.is_initialized():
        return object
    object_list = [object]
    dist.broadcast_object_list(object_list, *args, **kwargs)
    return object_list[0]


def broadcast_object_list(object_list, *args, **kwargs):
    """Broadcast a object list to all GPU. (the list is inplace edited)"""
    if not dist.is_available() or not dist.is_initialized():
        return None
    else:
        dist.broadcast_object_list(object_list, *args, **kwargs)


def destroy_process_group():
    if not dist.is_available() or not dist.is_initialized():
        return
    dist.destroy_process_group()
