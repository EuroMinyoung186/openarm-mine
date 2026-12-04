# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""CUDA graphs over the action expert's blocks (throughput patch AE7, UPSTREAM.md; on by default,
``COSMOS_AE_CUDA_GRAPHS=0`` turns them off, read per step).

They run only in the interleaved training forward (``network._forward_interleaved``, throughput patch AE2), with
grad enabled and no dropout (dropout's RNG would be frozen into the graph); every other path runs the blocks as
before.

The expert's blocks are small (~33 action rows per sample), so a step spends more host time launching their ~3,000
kernels than the GPU spends running them. With the switch on, each block runs through a second compile of the same
module with ``mode="reduce-overhead"``: Inductor records the block's forward and backward as CUDA graphs and replays
them. A graph needs fixed shapes, but the captured backbone K/V change length every step (prompt and caption
lengths), so ``StaticKV`` pads every layer's gen/und K/V to a row capacity and raises ``max_seqlen`` to a length
capacity. The cumulative offsets are unchanged, so the varlen attention reads exactly the rows it read before and
the padded rows are never touched (forward outputs are bit-identical; the backward differs only by the order noise
FA3's atomic dK/dV sums already have). The padding is zeros: FA3 loads whole tiles past a sequence's end and masks
their scores, so the padded values must stay finite. A change that reads past ``cu_seqlens`` would mix the padding
into the result, so the first step checks the first block's graph output against the plain per-block compile on the
unpadded K/V (``check_first_block``) and turns the graphs off for the run, with a warning, if they differ. Capacities only grow (rounded up), so a block is recorded again only the few
times a step needs more room than any step before it.

With it on, ``ActionExpertBlock`` must stay graph-safe (``COSMOS_AE_CUDA_GRAPHS=0`` runs the plain per-block
compile, e.g. while trying a block change that is not yet):

- no shape that depends on the data and no host read of a device value (``.item()``, ``.tolist()``, boolean
  indexing) inside the block: either breaks the fullgraph compile or records the block again every step;
- attention may read the captured K/V only inside ``cu_seqlens``: the rows past them are padding (checked once at
  the first step, see above);
- a new block input or buffer reaches the graph only as an argument of ``ActionExpertBlock.forward`` (parameters go
  through ``functional_call`` here).

``action_expert_test.test_cuda_graph_blocks_match_compiled_blocks`` checks the graphs against the per-block compile
(forward bit for bit, backward runs); run it after changing the block.
"""

from __future__ import annotations

import os
from collections.abc import Callable

import torch

from cosmos_framework.utils import log
from cosmos_framework.utils.generator import param_slots

# Rounding of the row and length capacities, and the room a capacity leaves above the step that grew it: each growth
# costs a recompile and a recording of every block (~5-10 s) and a block's recompile budget is small, so a capacity
# grows with headroom; the padded rows are never read, they only lengthen the K/V copies (~0.1 % of a step).
ROW_QUANTUM = 1024
LEN_QUANTUM = 128
HEADROOM = 1.25

_GRAPHED: dict[int, Callable] = {}  # id(block) -> its CUDA-graph runner (not a submodule: no state-dict keys)
_STATE = {"checked": False, "off": False}  # first-step check done; graphs turned off by a failed check


def enabled() -> bool:
    """Whether the expert blocks run as CUDA graphs this step (default; ``COSMOS_AE_CUDA_GRAPHS=0`` turns them off)."""
    return os.environ.get("COSMOS_AE_CUDA_GRAPHS", "1") != "0" and not _STATE["off"]


def graphed(block: torch.nn.Module) -> Callable:
    """The block compiled with ``mode="reduce-overhead"`` and static shapes, sharing its parameters.

    CUDA-graph trees take ``nn.Parameter`` inputs as static and record again whenever one's address changes. The
    expert's parameters live in the FSDP root unit, whose unsharded storage is allocated anew at every step's
    all-gather, so passed as parameters every step would record every block again. The runner passes them through
    ``functional_call`` as views instead: plain inputs, which the graphs copy into their own buffers on replay
    (~1.7 GB per step for the whole expert), while autograd still reaches the parameters through the views.
    """
    runner = _GRAPHED.get(id(block))
    if runner is None:
        module = getattr(block, "_orig_mod", block)  # the per-block compile wraps the module

        def forward(params: dict[str, torch.Tensor], *args):
            return torch.func.functional_call(module, params, args)

        compiled = torch.compile(forward, fullgraph=True, dynamic=False, mode="reduce-overhead")

        def runner(*args):
            # FSDP2 swaps the registered parameter objects at every unshard/reshard: read them per call.
            # Cached slots, in named_parameters() order: no module-tree walk per call (throughput patch PS).
            views = {}
            for name, owner, attr in param_slots.parameter_slots(module):
                p = owner._parameters[attr]
                views[name] = p.view_as(p)
            return compiled(views, *args)

        _GRAPHED[id(block)] = runner
    return runner


def _round_up(n: int, quantum: int) -> int:
    return -(-n // quantum) * quantum


def _pad_rows(t: torch.Tensor | None, rows: int) -> torch.Tensor | None:
    """``[1,N,H,D]`` -> ``[1,rows,H,D]`` with zero rows after the real ones."""
    if t is None or t.shape[1] == rows:
        return t
    return torch.cat([t, t.new_zeros(1, rows - t.shape[1], *t.shape[2:])], dim=1)


class StaticKV:
    """Row and length capacities for the captured K/V, grown as steps need them and kept across steps."""

    def __init__(self) -> None:
        self.rows = {"gen": 0, "und": 0}
        self.lens = {"gen": 0, "und": 0}

    def seq_meta(self, seq_meta: dict, layer_kv: tuple) -> dict:
        """``seq_meta`` with ``max_seqlen_gen``/``_und`` raised to the length capacities (grown for this step)."""
        gen_k, _, und_k, _ = layer_kv
        out = dict(seq_meta)
        for name, t in (("gen", gen_k), ("und", und_k)):
            if t is None:
                continue
            rows, length = t.shape[1], seq_meta[f"max_seqlen_{name}"]
            if rows > self.rows[name] or length > self.lens[name]:
                self.rows[name] = max(self.rows[name], _round_up(int(rows * HEADROOM), ROW_QUANTUM))
                self.lens[name] = max(self.lens[name], _round_up(int(length * HEADROOM), LEN_QUANTUM))
                log.info(
                    f"AE CUDA graphs: {name} K/V capacity {self.rows[name]} rows, max_seqlen {self.lens[name]} "
                    f"(step needed {rows} rows, {length}); the blocks record again",
                    rank0_only=False,
                )
            out[f"max_seqlen_{name}"] = self.lens[name]
        return out

    def layer_kv(self, layer_kv: tuple) -> tuple:
        """One layer's (gen K, gen V, und K, und V) padded to the row capacities."""
        gen_k, gen_v, und_k, und_v = layer_kv
        rows_gen, rows_und = self.rows["gen"], self.rows["und"]
        return (
            _pad_rows(gen_k, rows_gen),
            _pad_rows(gen_v, rows_gen),
            _pad_rows(und_k, rows_und),
            _pad_rows(und_v, rows_und),
        )


def check_first_block(graph_out: torch.Tensor, plain_out: torch.Tensor) -> bool:
    """Compare the first block's graph output (padded K/V) with the plain compile's (unpadded K/V), once per run.

    They are bit-identical when the block reads the K/V only inside ``cu_seqlens``. If not, the graphs are turned off
    for the rest of the run with a warning, and the caller keeps the plain output. Returns whether to keep the graph
    output. One host read, at the first step only.
    """
    _STATE["checked"] = True
    if torch.equal(graph_out, plain_out):
        return True
    _STATE["off"] = True
    log.warning(
        "AE CUDA graphs: the first block's graph output differs from the plain compile's "
        f"(max |diff| {float((graph_out.float() - plain_out.float()).abs().max()):.3g}); does the block read the "
        "captured K/V past cu_seqlens? Running without CUDA graphs (cuda_graphs.py).",
        rank0_only=False,
    )
    return False


def first_block_checked() -> bool:
    return _STATE["checked"]
