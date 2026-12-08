# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""DexJoCo **11-task multi-task** LeRobot v2.1 action dataset (``dexjoco``).

Bimanual Panda + Allegro captures released as ``DexJoCo/DexJoCo-Datasets-Raw``
(rand_obj demo set, 100 demos per task, 1,100 total). This loader targets the
LeRobot conversion at ``dexjoco_multitask_11task_640_work``.

===================  ==============================================
codebase_version     v2.1
scale                1,100 episodes / 523,730 frames / 11 tasks
fps                  30
camera keys          ``observation.images.{base,wrist1,wrist2}``
native view size     640x640
action               44D absolute (see below)
state                46D (present, NOT consumed — state_prefix runs only)
normalization        meanstd
domain id            21 (``dexjoco``)
===================  ==============================================

Action layout (44-D). Per DexJoCo's own eleven-task spec the shipped bimanual
vector is **interleaved and RIGHT arm first**::

    right pos      [0:3]     TCP position           (absolute)
    right rotvec   [3:6]     TCP rotation, axis-angle
    right hand     [6:22]    Allegro joints (16)
    left  pos      [22:25]
    left  rotvec   [25:28]
    left  hand     [28:44]

Confirmed against the data: dims 0-2 carry y<0 and dims 22-24 y>0, and at t=0
they equal the corresponding ``observation.state`` TCP positions exactly. The
actions are **absolute targets**, not per-step deltas (mean |frame diff| ~5e-3).

.. warning:: **Six of the eleven tasks are single-arm captures padded into the
   bimanual layout.** Their LEFT block (dims 22:44) is exactly constant --
   measured peak-to-peak 0.0000 on click_mouse, fold_glasses, hammer_nail,
   pick_bucket, pinch_tongs and water_plant, versus 5.6-6.3 on the five true
   bimanual tasks. Nothing here masks that: every sample is trained on the full
   44D width, so on those tasks the left half is a constant the model learns to
   reproduce. This is a deliberate simplification -- the reference setup instead
   runs two action heads with per-embodiment statistics, which this framework's
   ActionDiT loss path has no mask argument for. The global ``meanstd`` stats
   stay well conditioned regardless (min per-dim std 0.107, no dim below 1e-3),
   because the five bimanual tasks supply the left block's variance.

The three native 640x640 views are downscaled and arranged in the same
DROID-style "T" stack the RoboCasa GR00T loader uses: the third-person ``base``
view on top at 256x256, with ``wrist1``/``wrist2`` half-scaled to 128x128 and
concatenated side by side underneath, yielding a ``[T, C, 384, 256]`` portrait
canvas. RoboCasa keeps its wrist on top, but DexJoCo has *two* wrists and one
third-person view, so the single view takes the top slot and the pair goes
below. 256 is also the resolution the reference setup renders at.

.. warning:: **On the six single-arm tasks ``wrist2`` is a byte-identical copy of
   ``wrist1``.** The reference setup gives single-arm captures only two cameras
   (front + handcam) against bimanual's three, but this conversion carries three
   video keys for every episode and fills the missing one by duplication --
   measured mean |wrist1 - wrist2| = 0.00000 on all six single-arm tasks versus
   0.217-0.319 on the five bimanual ones. The T stack is built anyway, so on
   those tasks the bottom row is the same image twice and roughly a third of the
   canvas (and of its VAE tokens) is redundant. This is the visual counterpart of
   the constant left action block above, and it is left as-is for the same
   reason: a per-task canvas shape would break sequence packing. Consequence to
   be aware of: visual information content differs by task, and "the bottom two
   tiles are identical" is a shortcut the model can use to identify the
   embodiment.

.. note:: **Resolution tier.** The 256w x 384h canvas has aspect h/w = 1.5, which
   snaps to the ``9,16`` bucket (192x320) at ``resolution="256"`` -- the same
   bucket, and the same 0.75x downscale, as the RoboCasa GR00T stack.

The ``__getitem__`` output dictionary matches the contract consumed by
:class:`~cosmos_framework.data.generator.action.transforms.ActionTransformPipeline`.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from cosmos_framework.data.generator.action.action_normalization import load_action_stats, normalize_action
from cosmos_framework.data.generator.action.action_spec import (
    Joint,
    Pos,
    Rot,
    build_action_spec,
)
from cosmos_framework.data.generator.action.domain_utils import get_domain_id

Viewpoint = Literal["concat_view"]

# Concat-view roles -> LeRobot video keys. `base` is the third-person (ego) view.
_VIEW_KEYS = {
    "base": "observation.images.base",
    "wrist1": "observation.images.wrist1",
    "wrist2": "observation.images.wrist2",
}

_ACTION_FEATURE = "action"
_ACTION_DIM = 44

# Canvas geometry. Native views are 640x640; the top view is resampled to
# _TOP_SIZE and the two wrist views to half that, matching the RoboCasa GR00T
# T-stack (384x256) rather than carrying 640 through to the bucket snap.
_TOP_SIZE = 256

_NORMALIZER_PATH = Path(__file__).parent.parent / "normalizer_stats/dexjoco_lerobot_stats.json"

_MODE_CHOICES = ("forward_dynamics", "inverse_dynamics", "policy")

_VIEW_DESCRIPTION = (
    "The top view is a third-person camera showing the bimanual workspace. The "
    "bottom row contains two horizontally concatenated wrist-mounted camera "
    "views, the left one from the right hand and the right one from the left hand."
)


def dexjoco_action_spec():
    """The 44D action spec: right arm then left, each pos + rotvec + 16 hand joints."""
    return build_action_spec(
        Pos(dim=3, prefix="right"),
        Rot(format="axisangle", prefix="right"),
        Joint(n=16, label="hand", prefix="right"),
        Pos(dim=3, prefix="left"),
        Rot(format="axisangle", prefix="left"),
        Joint(n=16, label="hand", prefix="left"),
    )


class DexJoCoLeRobotDataset(Dataset):
    """DexJoCo 11-task LeRobot v2.1 action dataset (concat multi-view, policy mode).

    Args:
        root: Dataset root containing ``meta/``, ``data/``, ``videos/``.
        fps: Control/observation frame rate. ``None`` reads it from
            ``meta/info.json`` (DexJoCo = 30 fps).
        chunk_length: Number of predicted action steps per sample. The sampled
            video clip has ``chunk_length // action_video_freq_ratio + 1`` frames.
            DexJoCo's own evaluator consumes an ``action_horizon`` of 30, so a
            chunk of at least 30 is needed to drive it; 32 is the smallest value
            that also lands the clip on the causal-VAE 4n+1 boundary at ratio 2.
        action_video_freq_ratio: Keep every ratio-th VIDEO frame while all
            ``chunk_length`` actions stay at native rate. Must divide
            ``chunk_length`` and leave ``chunk_length // ratio + 1`` on a 4n+1
            boundary.
        mode: Cosmos action mode. ``"policy"`` for VLA SFT; ``"joint"`` samples
            one of the three modes uniformly per item.
        action_normalization: Stats-based normalization of the raw 44D action
            (``"meanstd"``). ``None`` uses raw actions.
        viewpoint: Only ``"concat_view"`` is supported.
        tolerance_s: Frame-timestamp matching tolerance for the video decode.
        num_history_video_latents: Number of CLEAN past video latents prepended
            before the current frame (0 = current frame only, the default).
        video_temporal_downsample: Causal-VAE temporal compression factor, used
            only to convert a latent count into a frame count for the history
            window.
    """

    def __init__(
        self,
        root: str,
        fps: float | None = None,
        chunk_length: int = 32,
        action_video_freq_ratio: int = 1,
        mode: str = "policy",
        action_normalization: str | None = "meanstd",
        viewpoint: Viewpoint = "concat_view",
        tolerance_s: float = 2e-4,
        num_history_video_latents: int = 0,
        video_temporal_downsample: int = 4,
    ) -> None:
        if viewpoint != "concat_view":
            raise NotImplementedError("DexJoCoLeRobotDataset only supports concat_view.")
        if mode not in (*_MODE_CHOICES, "joint", "image2video"):
            raise ValueError(f"Unknown mode {mode!r}; expected one of {(*_MODE_CHOICES, 'joint', 'image2video')}.")

        self._root = Path(root)
        self._chunk_length = int(chunk_length)
        self._action_video_freq_ratio = int(action_video_freq_ratio)
        if self._action_video_freq_ratio < 1:
            raise ValueError(f"action_video_freq_ratio must be >= 1, got {action_video_freq_ratio}.")
        if self._chunk_length % self._action_video_freq_ratio != 0:
            raise ValueError(
                f"chunk_length ({chunk_length}) must be divisible by action_video_freq_ratio "
                f"({action_video_freq_ratio})."
            )
        # The clip the causal VAE encodes must be 4n+1 frames; a bad pairing here
        # only surfaces deep in the tokenizer, so check it where it is chosen.
        n_frames = self._chunk_length // self._action_video_freq_ratio + 1
        if n_frames % 4 != 1:
            raise ValueError(
                f"chunk_length ({chunk_length}) / action_video_freq_ratio "
                f"({action_video_freq_ratio}) yields a {n_frames}-frame clip, which is not on "
                f"the causal-VAE 4n+1 boundary. Use a chunk_length divisible by "
                f"4 * action_video_freq_ratio (e.g. 32 at ratio 2 -> 17 frames -> 5 latents)."
            )
        self._num_history_video_latents = int(num_history_video_latents)
        if self._num_history_video_latents < 0:
            raise ValueError(f"num_history_video_latents must be >= 0, got {num_history_video_latents}.")
        self._video_temporal_downsample = int(video_temporal_downsample)
        if self._video_temporal_downsample < 1:
            raise ValueError(f"video_temporal_downsample must be >= 1, got {video_temporal_downsample}.")
        self._mode = mode
        self._action_normalization = action_normalization
        self._viewpoint = viewpoint
        self._tolerance_s = float(tolerance_s)
        self._domain_id = get_domain_id("dexjoco")
        self._norm_stats: dict[str, torch.Tensor] | None = None

        self._info = json.loads((self._root / "meta" / "info.json").read_text())
        self._chunks_size = int(self._info.get("chunks_size", 1000))
        self._data_path_tmpl = self._info["data_path"]
        self._video_path_tmpl = self._info["video_path"]
        self._fps = float(fps) if fps is not None else float(self._info["fps"])

        # No meta/modality.json in this conversion: the video keys are the feature
        # names themselves. Fail loudly if the release ever renames them.
        features = self._info.get("features", {})
        missing = [k for k in _VIEW_KEYS.values() if k not in features]
        if missing:
            raise KeyError(
                f"{self._root}/meta/info.json is missing expected video features {missing}. "
                f"Present image features: {sorted(k for k in features if k.startswith('observation.images.'))}"
            )

        # Per-episode metadata + a flat (episode_index, start_frame) window index.
        # Windows never cross episode boundaries.
        self._captions: dict[int, str] = {}
        self._index: list[tuple[int, int]] = []
        with (self._root / "meta" / "episodes.jsonl").open() as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                episode = json.loads(line)
                episode_index = int(episode["episode_index"])
                self._captions[episode_index] = self._caption(episode)
                num_windows = max(0, int(episode["length"]) - self._chunk_length)
                self._index.extend((episode_index, start) for start in range(num_windows))

    # -- metadata ------------------------------------------------------------

    @staticmethod
    def _caption(episode: dict[str, Any]) -> str:
        """DexJoCo ships one natural-language prompt per episode, verbatim from
        the task's official rand_obj instruction."""
        tasks = [str(t).strip() for t in episode.get("tasks", [])]
        return tasks[0] if tasks else ""

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def chunk_length(self) -> int:
        return self._chunk_length

    @property
    def domain_id(self) -> int:
        return self._domain_id

    @property
    def action_dim(self) -> int:
        return _ACTION_DIM

    @property
    def action_spec(self):
        return dexjoco_action_spec()

    def __len__(self) -> int:
        return len(self._index)

    def get_shuffle_blocks(self) -> list[tuple[int, int]]:
        """Per-episode ``(start, length)`` flat-index blocks for
        ``ActionIterableShuffleDataset``. ``self._index`` is built one episode at
        a time, so each episode's windows are a contiguous run."""
        blocks: list[tuple[int, int]] = []
        prev_ep: int | None = None
        start = 0
        for i, (ep, _f) in enumerate(self._index):
            if prev_ep is None:
                prev_ep = ep
            elif ep != prev_ep:
                blocks.append((start, i - start))
                prev_ep = ep
                start = i
        if prev_ep is not None and len(self._index) > start:
            blocks.append((start, len(self._index) - start))
        return blocks

    # -- paths ---------------------------------------------------------------

    def _episode_chunk(self, episode_index: int) -> int:
        return episode_index // self._chunks_size

    def _data_path(self, episode_index: int) -> Path:
        return self._root / self._data_path_tmpl.format(
            episode_chunk=self._episode_chunk(episode_index),
            episode_index=episode_index,
        )

    def _video_path(self, episode_index: int, video_key: str) -> Path:
        return self._root / self._video_path_tmpl.format(
            episode_chunk=self._episode_chunk(episode_index),
            video_key=video_key,
            episode_index=episode_index,
        )

    # -- loading -------------------------------------------------------------

    def _load_norm_stats(self) -> dict[str, torch.Tensor]:
        if self._norm_stats is None:
            self._norm_stats = {
                key: torch.from_numpy(value) for key, value in load_action_stats(str(_NORMALIZER_PATH)).items()
            }
        return self._norm_stats

    def _load_concat_video(self, episode_index: int, timestamps: list[float]) -> torch.Tensor:
        # lerobot is a heavy, optional ("train" extra) dependency; import lazily.
        from lerobot.datasets.video_utils import decode_video_frames

        # backend="pyav" for the same reason the RoboCasa GR00T loader uses it:
        # torchcodec leaks native memory per VideoDecoder, which over one decoder
        # per (episode, view) is unbounded worker growth.
        frames = {
            role: decode_video_frames(
                self._video_path(episode_index, key), timestamps, self._tolerance_s, backend="pyav"
            )
            for role, key in _VIEW_KEYS.items()
        }
        # Native 640x640 -> 256 top / 128 bottom. Same bilinear settings as the
        # RoboCasa GR00T stack so the two canvases are built identically.
        # NOTE: on the six single-arm tasks frames["wrist2"] == frames["wrist1"]
        # exactly (see the module docstring), so `bottom` is the same tile twice.
        # Deliberate: a per-task canvas shape would break sequence packing.
        top = F.interpolate(frames["base"], size=(_TOP_SIZE, _TOP_SIZE), mode="bilinear", align_corners=False)
        half = (_TOP_SIZE // 2, _TOP_SIZE // 2)  # 128x128
        w1 = F.interpolate(frames["wrist1"], size=half, mode="bilinear", align_corners=False)
        w2 = F.interpolate(frames["wrist2"], size=half, mode="bilinear", align_corners=False)
        bottom = torch.cat([w1, w2], dim=-1)  # [T,C,128,256]
        return torch.cat([top, bottom], dim=-2)  # [T,C,384,256]

    def _choose_mode(self) -> str:
        return random.choice(_MODE_CHOICES) if self._mode == "joint" else self._mode

    def __getitem__(self, idx: int) -> dict[str, Any]:
        episode_index, start = self._index[int(idx)]

        ratio = self._action_video_freq_ratio
        table = pq.read_table(self._data_path(episode_index), columns=["timestamp", _ACTION_FEATURE])
        obs_end = start + self._chunk_length + 1
        # Video: every ratio-th frame over the same window. Actions stay dense.
        # Indices before the episode start clamp to its first frame; explicit
        # indexing rather than a slice, because negative indices would wrap to the
        # END of the episode instead of clamping.
        row_timestamp = table.column("timestamp").to_pylist()
        hist_frames = self._num_history_video_latents * self._video_temporal_downsample
        window_start = start - hist_frames * ratio
        frame_indices = [max(j, 0) for j in range(window_start, obs_end, ratio)]
        timestamps = [float(row_timestamp[j]) for j in frame_indices]
        actions = table.column(_ACTION_FEATURE).to_pylist()[start : start + self._chunk_length]
        raw_action = torch.from_numpy(np.asarray(actions, dtype=np.float32))  # [chunk_length, 44]

        if self._action_normalization is None:
            action = raw_action
        else:
            action = normalize_action(raw_action, self._action_normalization, self._load_norm_stats())

        video = self._load_concat_video(episode_index, timestamps)  # [T,C,H,W] in [0,1]
        formatted_video = (video * 255.0).clamp(0.0, 255.0).to(torch.uint8).permute(1, 0, 2, 3)  # [C,T,H,W]

        sample = {
            "ai_caption": self._captions[episode_index],
            "video": formatted_video,
            "action": action,
            "conditioning_fps": torch.tensor(self._fps, dtype=torch.long),
            "mode": self._choose_mode(),
            "domain_id": torch.tensor(self._domain_id, dtype=torch.long),
            "viewpoint": self._viewpoint,
            "idle_frames": torch.tensor(0, dtype=torch.long),
            "additional_view_description": _VIEW_DESCRIPTION,
        }
        if ratio > 1:
            # Per-modality FPS so the sparser video clip lands at the correct real
            # time relative to the native-rate actions; requires the model config's
            # enable_fps_modulation=True.
            sample["conditioning_fps"] = torch.tensor(self._fps / ratio, dtype=torch.float32)
            sample["conditioning_fps_action"] = torch.tensor(self._fps, dtype=torch.float32)
        if self._num_history_video_latents > 0:
            sample["num_history_video_latents"] = torch.tensor(self._num_history_video_latents, dtype=torch.long)
            sample["video_freq_ratio"] = torch.tensor(ratio, dtype=torch.long)
        return sample
