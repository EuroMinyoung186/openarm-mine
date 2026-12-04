# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""The training options of ``RoboDojoLeRobotDataset`` on a synthetic LeRobot v3.0 export (decoding stubbed out, the
helpers of ``robodojo_lerobot_dataset_test.py``): the future-video clip (``video_chunk_length``), the critical-phase
window density and the task-balance block weights."""

import numpy as np
import pytest
import torch

from cosmos_framework.data.generator.action.datasets.robodojo_lerobot_dataset import (
    RoboDojoLeRobotDataset,
    clip_frame_indices,
)
from cosmos_framework.data.generator.action.datasets.robodojo_lerobot_dataset_test import (  # noqa: F401 (fixture)
    _LENGTH,
    _dataset,
    _make_root,
    stub_decoder,
)
from cosmos_framework.data.generator.action.json_formatter import ActionPromptJsonFormatter
from cosmos_framework.data.generator.action.transforms import build_sequence_plan_from_mode


def _same_sample(a: dict, b: dict) -> bool:
    return a.keys() == b.keys() and all(
        torch.equal(a[k], b[k]) if isinstance(a[k], torch.Tensor) else a[k] == b[k] for k in a
    )


def test_sampling_options_weight_the_stream_not_the_samples(tmp_path, stub_decoder) -> None:
    root = _make_root(tmp_path, episodes=3)
    plain = _dataset(root)
    assert plain.get_window_density() is None and plain.get_block_weights() is None
    weighted = _dataset(root, critical_phase=True, task_balance="uniform")
    blocks = weighted.get_shuffle_blocks()
    assert blocks == plain.get_shuffle_blocks() and len(weighted) == len(plain)
    weights = weighted.get_block_weights()
    assert weights.shape == (len(blocks),) and np.allclose(weights, 1.0)  # one task: nothing to balance
    density = weighted.get_window_density()
    assert density is None or density.shape == (len(weighted),)
    for idx in (0, len(plain) // 2, len(plain) - 1):
        torch.manual_seed(idx)
        a = plain[idx]
        torch.manual_seed(idx)
        assert _same_sample(a, weighted[idx])


def test_bad_sampling_options_are_refused(tmp_path) -> None:
    root = _make_root(tmp_path)
    with pytest.raises(ValueError, match="task_balance"):
        _dataset(root, task_balance="sqrt")
    with pytest.raises(ValueError, match="critical_phase"):
        _dataset(root, critical_phase={"mixture": 0.3})


def test_clip_frame_indices() -> None:
    # Interior window: 17 frames, nothing clamped.
    assert clip_frame_indices(100, 0, 400, 64, 4) == list(range(100, 165, 4))
    # Tail: the episode is [0, 40); rows 40 .. 64 repeat the last row 39.
    assert clip_frame_indices(0, 0, 40, 64, 4) == [*range(0, 40, 4), 39, 39, 39, 39, 39, 39, 39]
    # History (4 frames before the start) clamped to the episode start, and a clamped tail.
    assert clip_frame_indices(45, 40, 80, 48, 4, hist_frames=4) == [40, 40, 40, 41, *range(45, 78, 4), 79, 79, 79, 79]
    # A video horizon equal to the action chunk is the plain rule for every window (the tail clamp never fires).
    for start in range(40, 80 - 32):
        plain = [max(j, 40) for j in range(start - 8, start + 32 + 1, 4)]
        assert clip_frame_indices(start, 40, 80, 32, 4, hist_frames=2) == plain


@pytest.mark.parametrize("video", [30, 50, 40])  # < the chunk, not divisible by the ratio, an 11-frame clip
def test_bad_video_chunk_is_refused_before_the_data_is_read(video) -> None:
    with pytest.raises(ValueError, match="video_chunk_length"):
        RoboDojoLeRobotDataset("/nonexistent", chunk_length=32, action_video_freq_ratio=4, video_chunk_length=video)


def test_future_video_lengthens_the_clip_only(tmp_path, stub_decoder) -> None:
    root = _make_root(tmp_path, episodes=2)
    plain, longer = _dataset(root), _dataset(root, video_chunk_length=64)
    per_episode = _LENGTH - 32
    assert len(plain) == len(longer) == 2 * per_episode  # the same windows
    for idx in (0, per_episode - 1, per_episode, 2 * per_episode - 1):  # each episode's first and last window
        stub_decoder.clear()
        torch.manual_seed(idx)
        a = plain[idx]
        torch.manual_seed(idx)
        b = longer[idx]
        short_ts, long_ts = stub_decoder
        start = idx % per_episode
        assert long_ts[:9] == short_ts == pytest.approx([(start + 4 * j) / 25 for j in range(9)])
        assert long_ts == pytest.approx([min(start + 4 * j, _LENGTH - 1) / 25 for j in range(17)])  # tail clamp
        assert a["video"].shape[1] == 9 and b["video"].shape[1] == 17
        assert torch.equal(a["action"], b["action"])


def test_sequence_plan_is_the_plain_one() -> None:
    # 32 actions + 1 state-prefix row; a 9-frame (plain) vs a 17-frame (64-step) clip at ratio 4.
    plans = [
        build_sequence_plan_from_mode(
            mode="policy", video_length=t, action_length=33, num_history_actions=1, video_freq_ratio=4
        )
        for t in (9, 17)
    ]
    assert plans[0] == plans[1]
    assert plans[1].condition_frame_indexes_action == [0] and plans[1].action_start_frame_offset == 0


def test_prompt_duration_follows_the_clip() -> None:
    fmt = ActionPromptJsonFormatter()

    def prompt(frames):
        return fmt(
            {
                "ai_caption": "Stack the bowls.",
                "viewpoint": "concat_view",
                "video": torch.zeros(3, frames, 320, 256, dtype=torch.uint8),
                "image_size": torch.tensor([320, 256, 320, 256]),
                "conditioning_fps": torch.tensor(25.0 / 4),
                "action": torch.zeros(32, 64),
                "idle_frames": torch.tensor(0),
            }
        )["ai_caption"]

    plain, longer = prompt(9), prompt(17)  # 1.44 s and 2.72 s at 6.25 fps
    assert (plain["duration"], plain["actions"][0]["time"]) == ("1s", "0:00-0:01")
    assert (longer["duration"], longer["actions"][0]["time"]) == ("2s", "0:00-0:03")  # the formatter's rounding
    assert plain["actions"][0]["idle_frame"] == longer["actions"][0]["idle_frame"]  # "... out of 32": the chunk
