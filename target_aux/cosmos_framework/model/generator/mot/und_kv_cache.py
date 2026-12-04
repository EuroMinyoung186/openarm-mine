# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""Und K/V cache for training with a frozen und tower (throughput patch Y1, UPSTREAM.md).

With the und tower frozen, the und stream is a pure function of each sample's prompt: positions restart at 0 in
every sample, und tokens never attend gen tokens, and the gen stream reads the und tower only through the K/V
the full (gen -> und+gen) attention takes from it -- per layer, the RoPE'd ``k_und_`` and ``v_und``. So a prompt's
und K/V are the same every step, and a step whose prompts have all been seen can take them from a table instead
of running the und tower: no causal pass, no und projections, norms, RoPE or MLP.

That keeps training results unchanged only if the kernels that produce them return the same bits for a prompt
whatever batch it sits in -- the GEMMs see a different row count every step, and the causal attention a different
total length. Every capture step checks it: rows of prompts already in the table are compared against the table.

The tables hold, per decoder layer, the K/V rows of every prompt seen so far plus one zero row
(``k_tab[l], v_tab[l]: [T+1,num_kv_heads,head_dim]``); a step's und stream is ``tab.index_select(0, gather_idx)``,
its trailing pad rows pointing at the zero row (the baseline's pad rows are exactly zero in every layer). A step
runs in one of two modes:

- ``capture``: the full und forward, with the compiled blocks handing back each layer's und K/V. Prompts not in
  the tables are appended; the others are compared, mismatching rows counted on the device.
- ``cached``: every prompt is in the tables (and caching is on); the decoder layers take the und K/V from them.

Mismatch counts are read back to the host every ``report_every`` steps, so neither mode adds a per-step
device->host sync. With caching on, a mismatch raises at that read.

The tables stay resident and are not sharded, so they are capped at ``max_bytes`` per rank. A prompt that would
take them past the cap is not added, and a step that carries one runs the full und forward: a capture step if it
also brings a prompt that still fits, otherwise the plain und forward (no capture outputs, no comparison), so a
recipe whose prompts rarely repeat costs at most the cap and runs as fast as without the cache.
"""

import torch

from cosmos_framework.utils import host_values, log


class UndKVCache:
    def __init__(self, num_layers: int, row_bytes: int, max_bytes: int, use_cache: bool, report_every: int = 100):
        """``row_bytes``: one token's K/V across all layers; ``max_bytes``: the cap on the tables."""
        self.num_layers = num_layers
        self.row_bytes = row_bytes
        self.max_rows = max(0, max_bytes // row_bytes - 1)  # one row is the zero row
        self.use_cache = use_cache
        self.report_every = max(1, report_every)
        self.skipped_prompts: set[tuple[int, ...]] = set()  # seen but not stored: the tables were full
        self.offsets: dict[tuple[int, ...], int] = {}  # prompt -> first table row
        self.num_rows = 0  # real rows in the tables; row ``num_rows`` is the zero row
        self.k_tab: list[torch.Tensor | None] = [None] * num_layers
        self.v_tab: list[torch.Tensor | None] = [None] * num_layers
        self.steps = {"capture": 0, "cached": 0}
        self.compared_samples = 0  # samples whose rows were already in the tables when they arrived
        self.compared_rows = 0
        # [num_layers,2,2] on the device: (K, V) x (real rows, pad rows) that differ from the tables
        self.mismatch_rows: torch.Tensor | None = None
        self.pad_rows = 0
        self.mode: str | None = None  # this step's mode, None outside a step
        self.gather_idx: torch.Tensor | None = None  # [N_und_pad] for this step
        self._appends: list[tuple[int, int]] = []  # (source row in this step's und stream, length)
        self._compare_mask: torch.Tensor | None = None  # [N_und_pad], False on rows of prompts not stored
        self._pending: dict[tuple[int, ...], int] = {}
        self._new_rows = 0
        self._num_real = 0
        self._n_pad = 0
        # Forwards with grad since the training step began (new_training_step): only the first may leave the und
        # weights sharded (und_all_gather.py).
        self.grad_forwards = 0

    def new_training_step(self) -> None:
        """Called at the start of each training step (micro-batch), before its forwards."""
        self.grad_forwards = 0

    def begin_step(
        self,
        und_token_ids: list[tuple[int, ...]],
        causal_lens: list[int],
        num_und_rows: int,
        device: torch.device,
        allow_cached: bool = True,
    ) -> str | None:
        """Lay this step's und stream (``num_und_rows`` rows, padding included) out against the tables.

        Returns the step's mode -- ``"cached"``, ``"capture"`` -- or None when the pack cannot be keyed (a sample
        packed its text another way), which leaves the step on the plain und forward.
        """
        self.mode = None
        if len(und_token_ids) != len(causal_lens) or not causal_lens:
            return None
        for key, length in zip(und_token_ids, causal_lens):
            assert len(key) == length, f"und key of {len(key)} tokens for a causal split of {length}"
        self._num_real = sum(causal_lens)
        self._n_pad = num_und_rows - self._num_real
        assert self._n_pad >= 0, f"{num_und_rows} und rows for {self._num_real} real tokens"
        known = all(key in self.offsets for key in und_token_ids)
        mode = "cached" if (self.use_cache and allow_cached and known) else "capture"
        # New prompts are given rows before the gather index is built, so it addresses the grown tables (whose
        # zero row moves to the end). A prompt seen twice in one step is appended once and compared the second time.
        idx: list[int] = []
        self._appends = []
        self._pending = {}
        new_rows = 0
        src = 0
        skipped: list[tuple[int, int]] = []  # (row in this step's und stream, length) of prompts not stored
        compared_samples = compared_rows = 0
        for key, length in zip(und_token_ids, causal_lens):
            start = self.offsets.get(key, self._pending.get(key))
            if start is None and self.num_rows + new_rows + length > self.max_rows:
                if not self.skipped_prompts:
                    log.warning(
                        f"und K/V cache: tables full ({self.num_rows + new_rows} rows, "
                        f"{(self.num_rows + new_rows + 1) * self.row_bytes / 1e9:.2f} GB, "
                        f"{len(self.offsets) + len(self._pending)} prompts); steps with prompts not stored run the "
                        "full und forward",
                        rank0_only=False,
                    )
                self.skipped_prompts.add(key)
                skipped.append((src, length))
                idx.extend([0] * length)  # gathered for the comparison, then masked out of it
                src += length
                continue
            if start is None:
                start = self.num_rows + new_rows
                self._pending[key] = start
                self._appends.append((src, length))
                new_rows += length
            elif mode == "capture":
                compared_samples += 1
                compared_rows += length
            idx.extend(range(start, start + length))
            src += length
        self._new_rows = new_rows
        if skipped and not self._appends:
            # Nothing to store and a prompt the tables cannot serve: the plain und forward, as without the cache.
            return None
        self.compared_samples += compared_samples
        self.compared_rows += compared_rows
        # Pinned + non_blocking (host_values.to_device): a copy from pageable memory would wait for the queued work.
        self.gather_idx = host_values.to_device(
            torch.tensor(idx + [self.num_rows + new_rows] * self._n_pad, dtype=torch.long), device
        )  # [N_und_pad]
        self._compare_mask = None
        if skipped:
            mask = torch.ones(num_und_rows, dtype=torch.bool)
            for s, n in skipped:
                mask[s : s + n] = False
            self._compare_mask = host_values.to_device(mask, device)  # [N_und_pad]
        self.mode = mode
        return mode

    def tables(self, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Layer ``layer``'s ``(k_tab, v_tab)``, for a cached step."""
        k_tab, v_tab = self.k_tab[layer], self.v_tab[layer]
        assert k_tab is not None and v_tab is not None
        return k_tab, v_tab

    def observe(self, layer: int, k_und: torch.Tensor, v_und: torch.Tensor) -> None:
        """Capture step: extend layer ``layer``'s tables with this step's new prompts and compare the rest.

        ``k_und``, ``v_und``: ``[N_und_pad,num_kv_heads,head_dim]``, the layer's und K (RoPE'd) and V.
        """
        assert self.mode == "capture" and self.gather_idx is not None
        k_und = k_und.detach()
        v_und = v_und.detach()
        assert k_und.shape[0] == self._num_real + self._n_pad
        for tabs, x in ((self.k_tab, k_und), (self.v_tab, v_und)):
            old = tabs[layer]
            if old is None or self._appends:
                parts = [] if old is None else [old[: self.num_rows]]
                parts += [x[s : s + n] for s, n in self._appends]
                parts.append(x.new_zeros((1, *x.shape[1:])))
                tabs[layer] = torch.cat(parts)  # [T+1,num_kv_heads,head_dim]
        if self.mismatch_rows is None:
            self.mismatch_rows = torch.zeros((self.num_layers, 2, 2), dtype=torch.long, device=k_und.device)
        for j, (tab, x) in enumerate(((self.k_tab[layer], k_und), (self.v_tab[layer], v_und))):
            ref = tab.index_select(0, self.gather_idx)  # [N_und_pad,num_kv_heads,head_dim]
            bad = (ref != x).flatten(1).any(dim=1)  # [N_und_pad]
            if self._compare_mask is not None:
                bad &= self._compare_mask
            self.mismatch_rows[layer, j, 0] += bad[: self._num_real].sum()
            self.mismatch_rows[layer, j, 1] += bad[self._num_real :].sum()
        if layer == self.num_layers - 1:
            self.offsets.update(self._pending)
            self.num_rows += self._new_rows
            self.pad_rows += self._n_pad

    def end_step(self) -> None:
        if self.mode is None:
            return
        self.steps[self.mode] += 1
        self.mode = None
        self.gather_idx = None
        self._compare_mask = None
        if sum(self.steps.values()) % self.report_every == 0:
            self.report()

    def _table_gb(self) -> float:
        return (self.num_rows + 1) * self.row_bytes / 1e9

    def report(self) -> dict:
        mism = self.mismatch_rows.tolist() if self.mismatch_rows is not None else []
        bad = [[sum(row[j][p] for row in mism) for p in (0, 1)] for j in (0, 1)]  # [K/V][real/pad]
        result = dict(
            steps_capture=self.steps["capture"],
            steps_cached=self.steps["cached"],
            prompts=len(self.offsets),
            prompts_not_stored=len(self.skipped_prompts),
            table_rows=self.num_rows,
            table_gb=round(self._table_gb(), 3),
            compared_samples=self.compared_samples,
            compared_rows=self.compared_rows,
            pad_rows=self.pad_rows,
            mismatch_rows_k=bad[0][0],
            mismatch_rows_v=bad[1][0],
            mismatch_pad_rows_k=bad[0][1],
            mismatch_pad_rows_v=bad[1][1],
            first_bad_layers=[i for i, row in enumerate(mism) if any(map(any, row))][:8],
        )
        log.info(f"und_kv_cache {result}", rank0_only=False)
        if self.use_cache and any(map(any, bad)):
            raise RuntimeError(
                "und K/V cache: a prompt's und K/V differed between batches, so cached steps would not reproduce "
                f"the full und forward: {result}"
            )
        return result
