# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.
"""
DCP training checkpoint -> one ``model.pt`` for openarm_server.py.

    python -m cosmos_predict2._src.predict2.cosmos_policy.scripts.openarm_export <run>/checkpoints/iter_XXXXXXXXX/model <out>/model.pt

The runs compile every DiT block inside its checkpoint wrapper, so the saved names carry ``._orig_mod``. The stock loader is
non-strict: with those names it skips all 28 blocks and still reports success. The names are cleaned here.
"""

import json
import os
import sys

import torch
from torch.distributed.checkpoint.format_utils import dcp_to_torch_save


def clean(sd: dict) -> dict:
    out = {k.replace("._orig_mod", "").replace("._checkpoint_wrapped_module", ""): v for k, v in sd.items()}
    assert len(out) == len(sd), "two saved names became the same"
    return out


if __name__ == "__main__":
    src, dst = sys.argv[1:3]
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    dcp_to_torch_save(src, dst + ".tmp")
    sd = clean(torch.load(dst + ".tmp", map_location="cpu", weights_only=False))
    torch.save(sd, dst + ".tmp")
    os.replace(dst + ".tmp", dst)
    meta = os.path.join(src, "../../../openarm_run.json")  # written by train_openarm_bs.sbatch since 12-27
    if os.path.isfile(meta):  # joint stats + whether the run was trained with the rgb block: the server needs both
        run = json.load(open(meta))
        st = {"stats": json.load(open(run["index"]))["stats"], "block_action_rgb": run["block_action_rgb"]}
        json.dump(st, open(os.path.join(os.path.dirname(os.path.abspath(dst)), "stats.json"), "w"))
    print(f"{dst}: {len(sd)} entries, {os.path.getsize(dst) / 1e9:.2f} GB")
