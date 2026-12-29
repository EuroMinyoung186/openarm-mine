# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""The eval server's video clip length comes from the saved config (``video_chunk_length``), CPU only.

The server module pulls in tyro / cattrs / the model stack, so the pure helpers are compiled straight out of
its source here; the code under test is the server's own, not a copy.
"""

import ast
from pathlib import Path
from typing import Any

import pytest
from omegaconf import DictConfig, ListConfig, OmegaConf

_HELPERS = ("_extract_dataloader_int_from_config", "_resolve_video_chunk_length", "_clip_num_frames")


def _server_helpers() -> dict:
    tree = ast.parse(Path(__file__).with_name("action_policy_server_libero.py").read_text())
    module = ast.Module(
        body=[n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in _HELPERS], type_ignores=[]
    )
    ns = {"Any": Any, "DictConfig": DictConfig, "ListConfig": ListConfig}
    exec(compile(module, "action_policy_server_libero.py", "exec"), ns)
    assert all(name in ns for name in _HELPERS)
    return ns


S = _server_helpers()


def config(**dataset):
    """What a run's config.yaml holds for the dataset node (action_expert_robodojo_nano), as OmegaConf loads it."""
    node = {"chunk_length": 32, "action_video_freq_ratio": 4, **dataset}
    return OmegaConf.create(
        {"dataloader_train": {"dataloader": {"datasets": {"robodojo": {"ratio": 1, "dataset": node}}}}}
    )


def test_video_chunk_comes_from_the_saved_config():
    resolve, frames = S["_resolve_video_chunk_length"], S["_clip_num_frames"]
    assert S["_extract_dataloader_int_from_config"](config(video_chunk_length=64), "video_chunk_length") == 64
    longer = resolve(config(video_chunk_length=64), 32, 4, None)
    assert longer == 64 and frames(longer, 4) == 17
    for cfg in (config(), config(video_chunk_length=None), {"dataloader_train": {}}):  # older checkpoints
        assert resolve(cfg, 32, 4, None) == 32 and frames(32, 4) == 9
    assert resolve(config(video_chunk_length=64), 32, 4, 64) == 64  # the guard agrees


def test_guard_and_bounds():
    resolve = S["_resolve_video_chunk_length"]
    with pytest.raises(ValueError, match="guard, not an override"):
        resolve(config(video_chunk_length=64), 32, 4, 32)
    with pytest.raises(ValueError, match="guard, not an override"):
        resolve(config(), 32, 4, 64)  # a 9-frame checkpoint cannot be served with 17 frames
    with pytest.raises(ValueError, match="must be >= action_chunk_size"):
        resolve(config(video_chunk_length=64), 96, 4, None)
    with pytest.raises(ValueError, match="divisible"):
        resolve(config(video_chunk_length=50), 32, 4, None)
