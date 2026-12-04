# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""an24 (GR1 sim, 24 tasks, ActionNet-camera replay) with the robot render clip -- the flux3a/rj an24 data in the
Video-WAM sample format (2026-11-20, render-joint port).

Source = flux3a an24 (``~/flux3a_an/rj/data.py``), unchanged:
  * index ``sim_replay_ancam320/index/an24.json``: 24 ``gr1_unified.*`` tasks, episodes with split train/test (the 480
    test episodes are held out), 29 joint columns ``dims`` of the 44-d vector, quantile stats (q01/q99) of state and of
    the continuous-hand action (``stats.action.hand_label == "continuous"``).
  * rgb  ``data/<task>/videos/chunk-XXX/observation.images.ego_view/episode_XXXXXX.mp4``, 512x320, 20 fps. Each
    episode's camera was moved by ``cam_perturb`` (x +-8 cm, up -4..+12, back -4..+8, pitch +-10, yaw +-12, roll +-4 deg).
  * render ``render/<task>/episode_XXXXXX.mp4``: arms + hands only, drawn from the UNMOVED ActionNet camera -- not
    aligned with the moved rgb camera (user 2026-11-20: "render는 align 시키지마"; ``render_aligned/`` is not used).
  * hand action: the sim's two-level hand commands made continuous (clip to the actuator range + 0.15 rad/frame rate
    limit from the first hand angle), flux3a ``rj/hand_label.py``.

Sample: ``video`` = rgb clip, ``render_video`` = render clip (both uint8 [C,T,H,W], the same frame indexes), 32 actions
at 20 Hz against every 4th frame (9 frames = 1 conditioning + 2 future latents, the RoboDojo Video-WAM layout), the
conditioning frame's state as a clean prefix row. ``use_render=False`` drops ``render_video`` (the no-render baseline,
F3A finetuning's counterpart).
"""

from __future__ import annotations

import functools
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset

from cosmos_framework.data.generator.action.domain_utils import get_domain_id

_VIEW_DESCRIPTION = (
    "This is an egocentric first-person view from the humanoid robot's head camera, "
    "looking down at a tabletop with both of the robot's arms and dexterous hands visible."
)
_RGB_KEY = "observation.images.ego_view"

# flux3a rj/hand_label.py: positions in the 29-column vector, each pinky, ring, middle, index, thumb pitch, thumb yaw
_HAND29 = (list(range(7, 13)), list(range(20, 26)))
_CTRL_HI = (1.57, 1.57, 1.57, 1.57, 1.22, 1.74)
_RATE = 0.15


def continuous_hand(state29: np.ndarray, action29: np.ndarray) -> np.ndarray:
    """(T, 29) state and action of one episode -> action with both hands' 6 targets made continuous (flux3a)."""
    out = action29.copy()
    for cols in _HAND29:
        for i, hi in zip(cols, _CTRL_HI):
            tgt = np.clip(action29[:, i], 0.0, hi)
            y = float(np.clip(state29[0, i], 0.0, hi))
            for t in range(len(tgt)):
                y += float(np.clip(tgt[t] - y, -_RATE, _RATE))
                out[t, i] = y
    return out


# flux_action.processing.normalization: span = q99 - q01, or 1 where the bounds coincide; clip at +-6 (config
# normalization_clip), so q01/q99 map to -1/1 and the tails stay (not squashed to the bounds).
_DEGENERATE_SPAN = 1e-6
_NORM_CLIP = 6.0


def _span(q01: torch.Tensor, q99: torch.Tensor) -> torch.Tensor:
    span = q99 - q01
    return torch.where(span > _DEGENERATE_SPAN, span, torch.ones_like(span))


def quantile_normalize(x: torch.Tensor, q01: torch.Tensor, q99: torch.Tensor) -> torch.Tensor:
    """flux3a's normalization of state and action: 2 (x - q01) / span - 1, clipped to +-6."""
    return (2.0 * (x - q01) / _span(q01, q99) - 1.0).clamp(-_NORM_CLIP, _NORM_CLIP)


def quantile_denormalize(y: torch.Tensor, q01: torch.Tensor, q99: torch.Tensor) -> torch.Tensor:
    return (y + 1.0) * _span(q01, q99) / 2.0 + q01


class An24RenderDataset(Dataset):
    def __init__(
        self,
        index_path: str,
        data_root: str,
        render_root: str,
        split: str = "train",
        chunk_length: int = 32,
        action_video_freq_ratio: int = 4,
        fps: float = 20.0,
        mode: str = "policy",
        state_prefix: bool = True,
        use_render: bool = True,
        tasks: list[str] | None = None,
        tolerance_s: float = 2e-2,
    ) -> None:
        super().__init__()
        if chunk_length % action_video_freq_ratio:
            raise ValueError(f"chunk_length {chunk_length} must be divisible by ratio {action_video_freq_ratio}")
        index = json.loads(Path(index_path).read_text())
        self._task_dirs: list[str] = index["tasks"]
        self._dims = np.asarray(index["dims"], dtype=np.int64)
        st, ac = index["stats"]["state"], index["stats"]["action"]
        self._state_q = (torch.tensor(st["q01"]).float(), torch.tensor(st["q99"]).float())
        self._action_q = (torch.tensor(ac["q01"]).float(), torch.tensor(ac["q99"]).float())
        # the index records the labeller, "rj.hand_label.continuous_hand" (flux3a prep_handcont_index.py)
        self._continuous_hand = "continuous" in str(ac.get("hand_label", ""))
        self._data_root, self._render_root = Path(data_root), Path(render_root)
        self._chunk_length, self._ratio, self._fps = int(chunk_length), int(action_video_freq_ratio), float(fps)
        self._mode, self._state_prefix, self._use_render = mode, bool(state_prefix), bool(use_render)
        self._tolerance_s = float(tolerance_s)
        self._domain_id = get_domain_id("gr1")
        self.shard_world_size, self.shard_rank = 1, 0

        eps = [e for e in index["episodes"] if e["split"] == split and e["length"] > self._chunk_length + 1]
        if tasks:
            eps = [e for e in eps if any(t in self._task_dirs[e["task"]] for t in tasks)]
        if not eps:
            raise FileNotFoundError(f"no an24 episodes for split={split!r} tasks={tasks!r} in {index_path}")
        self._episodes = eps
        # windows of episode i: starts 0 .. length - chunk_length - 1 (frames start .. start + chunk_length exist)
        n_win = np.asarray([e["length"] - self._chunk_length for e in eps], dtype=np.int64)
        self._win_offsets = np.concatenate([[0], np.cumsum(n_win)])  # [E+1]

    # ---- paths / IO -------------------------------------------------------------------------------------------
    def _paths(self, ep: dict) -> tuple[Path, Path, Path]:
        task, e = self._task_dirs[ep["task"]], int(ep["episode_index"])
        chunk = f"chunk-{e // 1000:03d}"
        rgb = self._data_root / task / "videos" / chunk / _RGB_KEY / f"episode_{e:06d}.mp4"
        parquet = self._data_root / task / "data" / chunk / f"episode_{e:06d}.parquet"
        render = self._render_root / task / f"episode_{e:06d}.mp4"
        return rgb, render, parquet

    @functools.lru_cache(maxsize=64)
    def _arrays(self, ep_i: int) -> tuple[np.ndarray, np.ndarray]:
        _, _, parquet = self._paths(self._episodes[ep_i])
        t = pq.read_table(parquet, columns=["observation.state", "action"])
        state = np.stack(t.column("observation.state").to_pylist())[:, self._dims].astype(np.float32)
        action = np.stack(t.column("action").to_pylist())[:, self._dims].astype(np.float32)
        if self._continuous_hand:
            action = continuous_hand(state, action)
        return state, action

    def _decode(self, path: Path, frame_indexes: list[int]) -> torch.Tensor:
        from lerobot.datasets.video_utils import decode_video_frames  # heavy optional dep, as in the GR1 loader

        return decode_video_frames(path, [i / self._fps for i in frame_indexes], self._tolerance_s)  # [T,C,H,W] 0..1

    # ---- protocol ---------------------------------------------------------------------------------------------
    @property
    def fps(self) -> float:
        return self._fps

    @property
    def chunk_length(self) -> int:
        return self._chunk_length

    @property
    def mode(self) -> str:
        return self._mode

    @mode.setter
    def mode(self, value: str) -> None:
        self._mode = value

    @property
    def domain_id(self) -> int:
        return self._domain_id

    @property
    def action_dim(self) -> int:
        return int(self._dims.size)

    def __len__(self) -> int:
        return int(self._win_offsets[-1])

    def get_shuffle_blocks(self) -> list[tuple[int, int]]:
        """One block per episode (ActionIterableShuffleDataset shuffles the block order, sequential inside)."""
        return [(int(a), int(b - a)) for a, b in zip(self._win_offsets[:-1], self._win_offsets[1:])]

    def __getitem__(self, idx: int) -> dict[str, Any]:
        ep_i = int(np.searchsorted(self._win_offsets, int(idx), side="right") - 1)
        start = int(idx) - int(self._win_offsets[ep_i])
        ep = self._episodes[ep_i]
        rgb_path, render_path, _ = self._paths(ep)
        frames = list(range(start, start + self._chunk_length + 1, self._ratio))

        def u8(clip: torch.Tensor) -> torch.Tensor:
            return (clip * 255.0).clamp(0.0, 255.0).to(torch.uint8).permute(1, 0, 2, 3).contiguous()  # [C,T,H,W]

        state, action = self._arrays(ep_i)
        raw_action = torch.from_numpy(action[start : start + self._chunk_length].copy())  # [32,29]
        sample = {
            "ai_caption": ep["caption"],
            "video": u8(self._decode(rgb_path, frames)),
            "action": quantile_normalize(raw_action, *self._action_q),
            "conditioning_fps": torch.tensor(self._fps / self._ratio, dtype=torch.float32),
            "conditioning_fps_action": torch.tensor(self._fps, dtype=torch.float32),
            "video_freq_ratio": torch.tensor(self._ratio, dtype=torch.long),
            "num_history_video_latents": torch.tensor(0, dtype=torch.long),
            "strict_history_video_latents": torch.tensor(0, dtype=torch.long),
            "mode": self._mode,
            "domain_id": torch.tensor(self._domain_id, dtype=torch.long),
            "viewpoint": "ego_view",
            "idle_frames": torch.tensor(0, dtype=torch.long),
            "additional_view_description": _VIEW_DESCRIPTION,
        }
        if self._use_render:
            sample["render_video"] = u8(self._decode(render_path, frames))
        if self._state_prefix:
            cur = torch.from_numpy(state[start : start + 1].copy())  # [1,29]
            sample["history_action"] = quantile_normalize(cur, *self._state_q)
        return sample
