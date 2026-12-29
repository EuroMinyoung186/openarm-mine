"""Eval-minimal copy of a Video-WAM (Cosmos3 action-expert) training checkpoint: the EMA weights only.

Why the copy exists: the action server is given the run's ``config.yaml``, and a YAML config makes inference.py load
through ``Cosmos3OmniModel.from_pretrained_dcp``, which builds the model with EMA disabled and loads its ``net.*``
state dict strictly from ``<iter>/model``. Served directly, a training checkpoint is therefore evaluated with its raw
training weights (``use_ema_weights`` only acts on the MODULE-config path). This copy writes each ``net_ema.X`` tensor
under the name ``net.X``, so the same loader serves the EMA. Nothing else is copied: no raw weights, no
optim/scheduler/trainer state.

dtype: the inference net is built in the run's ``model.config.precision``, which is the dtype of the checkpoint's own
``net.*`` tensors, and loading copies values into it with ``copy_``. Each EMA tensor is stored already cast to the
dtype of its ``net.X`` twin, which are the values serving holds. For the MoT smoke checkpoint that is fp32 59.60 GiB
-> bf16 29.80 GiB.

Layout written (the one eval_robocasa_task.sh and serve_fred_policy.py expect):

    <dst>/config.yaml                                the run's (two levels above the iter dir)
    <dst>/checkpoints/iter_XXXXXXXXX/model/          DCP, the EMA as net.*, --files data files
    <dst>/checkpoints/latest_checkpoint.txt
    <dst>/EVAL_MINIMAL.json                          manifest, written last; serve_fred_policy.py refuses a
                                                     checkpoint without it

One destination holds one exported checkpoint: a dst that already has a manifest, or that is the training run itself,
is refused. The model dir is written to a temporary sibling, verified (key set == the serving model's net.* key set,
shapes, dtypes, sampled values) and renamed into place. Run on a compute node with the cosmos3 venv; peak memory is the
output bytes plus one --batch-gib read. From the repository root:

    LD_LIBRARY_PATH= .venv/bin/python vwam/eval/export_eval_minimal.py \\
        <run>/checkpoints/iter_000060000 <dst run dir> [--files 16] [--dry-run]
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

import torch
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint import FileSystemReader, FileSystemWriter
from torch.distributed.checkpoint.metadata import TensorStorageMetadata

SRC_PREFIX = "net_ema."
OUT_PREFIX = "net."  # the keys the YAML serving path loads


def _nbytes(size, dtype: torch.dtype) -> int:
    return int(torch.Size(size).numel()) * torch.empty((), dtype=dtype).element_size()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("src", type=Path, help="<run>/checkpoints/iter_XXXXXXXXX")
    ap.add_argument("dst", type=Path, help="destination run dir")
    ap.add_argument("--files", type=int, default=16, help="DCP data files to split the weights into")
    ap.add_argument("--batch-gib", type=float, default=4.0, help="source bytes read per load call (bounds peak RAM)")
    ap.add_argument("--dry-run", action="store_true", help="print what would be copied and exit")
    ap.add_argument(
        "--replace-unpublished",
        action="store_true",
        help="move aside an existing <dst> model dir that has no manifest (a crashed earlier export) instead of refusing",
    )
    a = ap.parse_args()

    src_model = a.src / "model"
    config = a.src.parent.parent / "config.yaml"
    if not (src_model / ".metadata").is_file():
        raise SystemExit(f"no DCP at {src_model} (missing .metadata: save incomplete?)")
    if not config.is_file():
        raise SystemExit(f"no run config at {config}")
    # The destination is a separate run dir holding exactly one exported checkpoint. Writing into the training run
    # itself would replace its training weights with the EMA; a dst that already has a manifest is published.
    if a.dst.resolve() == a.src.parent.parent.resolve():
        raise SystemExit(f"dst {a.dst} is the training run itself; export into a separate run dir")
    # Also through a symlink below the run dir: dst/checkpoints or dst/checkpoints/<iter> resolving into the source.
    if (a.dst / "checkpoints").resolve() == a.src.parent.resolve() or (a.dst / "checkpoints" / a.src.name).resolve() == a.src.resolve():
        raise SystemExit(f"dst {a.dst} resolves into the source checkpoints ({a.src.parent}); export into a separate run dir")
    if (a.dst / "EVAL_MINIMAL.json").exists():
        raise SystemExit(f"{a.dst} already holds a published export ({a.dst / 'EVAL_MINIMAL.json'}); use a fresh dst per checkpoint")
    if (a.dst / "checkpoints" / a.src.name / "model").exists() and not a.replace_unpublished:
        raise SystemExit(f"{a.dst / 'checkpoints' / a.src.name / 'model'} exists without a manifest; pass --replace-unpublished to move it aside")

    meta = FileSystemReader(str(src_model)).read_metadata().state_dict_metadata
    serving_keys = {k for k in meta if k.startswith(OUT_PREFIX)}
    keys = [k for k in meta if k.startswith(SRC_PREFIX)]
    assert keys, f"no {SRC_PREFIX}* keys in {src_model}"
    out_name = {k: OUT_PREFIX + k.removeprefix(SRC_PREFIX) for k in keys}
    assert set(out_name.values()) == serving_keys, "the EMA key set differs from the net.* key set serving loads"
    target_dtype, total, out_total, by_part, casts = {}, 0, 0, defaultdict(int), defaultdict(int)
    for k in keys:
        m, twin = meta[k], meta[out_name[k]]
        assert isinstance(m, TensorStorageMetadata) and isinstance(twin, TensorStorageMetadata), k
        assert tuple(m.size) == tuple(twin.size), f"{k}: shape {tuple(m.size)} != net twin {tuple(twin.size)}"
        target_dtype[k] = twin.properties.dtype
        total += _nbytes(m.size, m.properties.dtype)
        out_total += _nbytes(m.size, target_dtype[k])
        by_part[".".join(k.split(".")[1:3])] += _nbytes(m.size, target_dtype[k])
        casts[f"{m.properties.dtype}->{target_dtype[k]}"] += 1
    print(
        f"[eval-minimal] {src_model}: {len(keys)} {SRC_PREFIX}* tensors -> {OUT_PREFIX}*, "
        f"{total / 2**30:.2f} GiB -> {out_total / 2**30:.2f} GiB ({dict(casts)})"
    )
    for part, n in sorted(by_part.items(), key=lambda kv: -kv[1])[:12]:
        print(f"  {part:60s} {n / 2**30:8.2f} GiB")
    if a.dry_run:
        return

    t0 = time.time()
    state: dict[str, torch.Tensor] = {}
    batch, acc = [], 0

    def flush() -> None:
        part = {k: torch.empty(meta[k].size, dtype=meta[k].properties.dtype) for k in batch}
        dcp.load(part, storage_reader=FileSystemReader(str(src_model)))
        for k in batch:
            state[out_name[k]] = part[k].to(target_dtype[k])
        batch.clear()

    for k in keys:
        batch.append(k)
        acc += _nbytes(meta[k].size, meta[k].properties.dtype)
        if acc >= a.batch_gib * 2**30:
            flush()
            acc = 0
    if batch:
        flush()
    t1 = time.time()
    print(f"[eval-minimal] read {total / 2**30:.2f} GiB in {t1 - t0:.0f} s")

    iter_name = a.src.name
    ckpt_dir = a.dst / "checkpoints"
    final = ckpt_dir / iter_name / "model"
    tmp = ckpt_dir / f".{iter_name}.model.tmp"
    manifest_path = a.dst / "EVAL_MINIMAL.json"
    if final.exists():
        # The manifest is written last, so a model dir without one is most likely a crashed earlier export; it is
        # set aside only when asked, since the same layout is also what a training run looks like.
        if not a.replace_unpublished:
            raise SystemExit(f"{final} exists without a manifest; pass --replace-unpublished to move it aside")
        stale = final.with_name(f"model.stale-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}")
        os.replace(final, stale)
        print(f"[eval-minimal] moved an unpublished {final} aside to {stale}")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.parent.mkdir(parents=True, exist_ok=True)
    dcp.save(state, storage_writer=FileSystemWriter(str(tmp), thread_count=a.files))
    t2 = time.time()

    out_md = FileSystemReader(str(tmp)).read_metadata().state_dict_metadata
    assert set(out_md) == serving_keys, "written keys differ from the net.* key set serving loads"
    for k in keys:
        o = out_md[out_name[k]]
        assert tuple(o.size) == tuple(meta[k].size) and o.properties.dtype == target_dtype[k], k
    probe_keys = [out_name[k] for k in keys[:: max(1, len(keys) // 8)]]
    probe = {k: torch.empty_like(state[k]) for k in probe_keys}
    dcp.load(probe, storage_reader=FileSystemReader(str(tmp)))
    for k in probe_keys:
        assert torch.equal(probe[k], state[k]), f"{k}: written values differ"
    data_files = sorted(p.name for p in tmp.iterdir() if p.suffix == ".distcp")

    final.parent.mkdir(parents=True, exist_ok=True)
    os.replace(tmp, final)
    shutil.copy2(config, a.dst / "config.yaml")
    (ckpt_dir / "latest_checkpoint.txt").write_text(iter_name)
    manifest = dict(
        source=str(a.src.resolve()),
        iter=iter_name,
        weights="ema",
        written_as=OUT_PREFIX + "*",
        tensors=len(keys),
        source_bytes=total,
        bytes=out_total,
        casts=dict(casts),
        data_files=data_files,
        config_sha256=hashlib.sha256(config.read_bytes()).hexdigest(),
        written_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    tmp_manifest = a.dst / ".EVAL_MINIMAL.json.tmp"
    tmp_manifest.write_text(json.dumps(manifest, indent=1))
    os.replace(tmp_manifest, manifest_path)
    print(f"[eval-minimal] wrote {final} ({len(data_files)} files) in {t2 - t1:.0f} s, verified {len(probe_keys)} tensors")


if __name__ == "__main__":
    main()
