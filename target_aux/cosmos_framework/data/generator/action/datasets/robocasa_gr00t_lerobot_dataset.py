# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""RoboCasa **GR00T-LeRobot v2.0** action dataset (``robocasa_mg_gr00t_300``).

Sibling of :class:`RoboCasaLeRobotDataset` (RoboCasa-50, LeRobot v2.1, 7D delta
EEF action, 224x224 views). This loader targets the *other* RoboCasa conversion —
the GR00T MimicGen split — which differs in every dimension that matters:

===================  ==============================  ==============================
                     RoboCasa-50 (existing)          GR00T-LeRobot v2.0 (this file)
===================  ==============================  ==============================
codebase_version     v2.1                            v2.0
scale                50 demos/task                   7,200 ep / 2.07M frames
camera keys          ``eye_in_hand``/``agentview_*``  ``{wrist,left,right}_view``
native view size     224x224                         256x256
action               7D delta EEF                    12D (see below)
normalization        quantile                        meanstd
domain id            16                              10  (``robocasa_gr00t``)
===================  ==============================  ==============================

Action layout (12-D, per ``meta/modality.json``; every channel is a per-step
delta — ``absolute: false`` — so no absolute->relative reconstruction is needed)::

    base_motion[0:4]             mobile-base delta        (constant 0 in this split)
    control_mode[4:5]            discrete flag            (constant 0 in this split)
    end_effector_position[5:8]   EE position delta
    end_effector_rotation[8:11]  EE rotation delta (axis-angle)
    gripper_close[11:12]         discrete gripper

The first five channels are constant zero (static Omron base, fixed control
mode); ``meanstd`` normalization clamps their zero std to 1e-8, so they map to 0
and contribute nothing to the loss. The effective signal lives in channels 5-11.
The 12D width is kept (rather than slicing to 7D) so the run reproduces the
reference recipe channel-for-channel.

The three native 256x256 views are arranged in the same DROID-style "T" stack as
the RoboCasa-50 loader: ``wrist_view`` on top at full 256x256, with ``left_view``
and ``right_view`` half-scaled to 128x128 and concatenated side by side
underneath, yielding a ``[T, C, 384, 256]`` portrait canvas.

.. note:: **Resolution tier.** The 256w x 384h canvas has aspect h/w = 1.5, which
   snaps to the ``9,16`` bucket (192x320) — a 0.75x downscale, and what the
   reference run trained at. So ``resolution="256"`` reproduces the reference
   exactly; see :data:`cosmos_framework.data.generator.utils.VIDEO_RES_SIZE_INFO`.

   (Historical note: the pre-rebase fork added a custom ``7,11`` (224x352) bucket
   to its ``"256"`` tier for the RoboCasa-50 224 stack. Its aspect, 1.571, is
   closer to 1.5 than ``9,16``'s 1.667, so it won and silently trained this stack
   at 224x336 — hence the separate ``"256_stock"`` tier that recipe had to select.
   Upstream carries no such bucket, so stock ``"256"`` is the reference set and
   neither the extra tier nor the override is needed here.)

The ``__getitem__`` output dictionary matches the contract consumed by
:class:`~cosmos_framework.data.generator.action.transforms.ActionTransformPipeline`
(identical keys to ``LiberoLeRobotDataset`` / ``RoboCasaLeRobotDataset``).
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
from cosmos_framework.data.generator.action.domain_utils import get_domain_id
from cosmos_framework.data.generator.action.image_aug import (
    apply_cosmos_image_aug_train,
    sample_cosmos_aug_params,
)

Viewpoint = Literal["concat_view"]

# Concat-view roles -> keys in meta/modality.json ("video" block).
_VIEW_ROLES = ("wrist", "left", "right")

_ACTION_FEATURE = "action"  # 12D per-step delta, see module docstring
_ACTION_DIM = 12

_NORMALIZER_PATH = Path(__file__).parent.parent / "normalizer_stats/robocasa_gr00t_lerobot_stats.json"

_MODE_CHOICES = ("forward_dynamics", "inverse_dynamics", "policy")

# FRED's training image augmentation (image_aug.py). "moderate_allview": the weak photometry plus the +-5 deg
# rotation, with the crop and the rotation on every view, the wrist included.
_IMAGE_AUG_CHOICES = ("moderate_allview",)

# episodes.jsonl "tasks" entries that are not natural-language captions: a task
# short-name ("TurnOnStove") and a validity flag ("Valid"/"Invalid").
_NON_CAPTION_TASKS = frozenset({"Valid", "Invalid"})

_VIEW_DESCRIPTION = (
    "The top view is the wrist-mounted camera. The bottom row contains two "
    "horizontally concatenated third-person perspective views of the scene from "
    "opposite sides (left and right), with the robot visible."
)


def _decode_all_frames(video_path: Path) -> tuple[torch.Tensor, torch.Tensor]:
    """Every frame of a video, from the first, with the decoder of LeRobot's ``backend="pyav"`` path
    (``torchvision.io.VideoReader``): uint8 ``[N, C, H, W]`` frames and their ``[N]`` timestamps in seconds."""
    import torchvision

    torchvision.set_video_backend("pyav")
    reader = torchvision.io.VideoReader(str(video_path), "video")
    frames, timestamps = [], []
    try:
        for frame in reader:
            frames.append(frame["data"])
            timestamps.append(frame["pts"])
    finally:
        reader.container.close()
    return torch.stack(frames), torch.tensor(timestamps)


def _match_timestamps(
    frames: torch.Tensor,
    frame_timestamps: torch.Tensor,
    timestamps: list[float],
    tolerance_s: float,
    uint8: bool = False,
) -> torch.Tensor:
    """LeRobot's frame selection (``decode_video_frames_torchvision``): for each queried timestamp the nearest
    decoded frame, which must lie within ``tolerance_s``; float32 ``[T, C, H, W]`` in [0, 1], or the uint8 frames
    themselves with ``uint8=True``."""
    query = torch.tensor(timestamps)
    distance, nearest = torch.cdist(query[:, None], frame_timestamps[:, None], p=1).min(1)
    if not (distance < tolerance_s).all():
        raise ValueError(
            f"Queried timestamps {query.tolist()} have no decoded frame within {tolerance_s=} "
            f"(off by {distance[distance >= tolerance_s].tolist()})."
        )
    return frames[nearest] if uint8 else frames[nearest].float() / 255


class RoboCasaGr00tLeRobotDataset(Dataset):
    """RoboCasa GR00T-LeRobot v2.0 action dataset (concat multi-view, policy mode).

    Args:
        root: Dataset root containing ``meta/``, ``data/``, ``videos/``.
        fps: Control/observation frame rate. ``None`` reads it from
            ``meta/info.json`` (RoboCasa = 20 fps).
        chunk_length: Number of predicted action steps per sample. The sampled
            video clip has ``chunk_length + 1`` frames (one conditioning frame).
        mode: Cosmos action mode. ``"policy"`` (frame-0 conditioning; video +
            action are both diffusion targets) for VLA SFT; ``"joint"`` samples
            one of the three modes uniformly per item.
        action_normalization: Stats-based normalization of the raw 12D action
            (``"meanstd"`` per the reference recipe). ``None`` uses raw actions.
        viewpoint: Only ``"concat_view"`` is supported.
        tolerance_s: Frame-timestamp matching tolerance for the video decode.
        num_history_video_latents: Number of CLEAN past video latents prepended
            before the current frame (0 = current frame only, the default). The
            sampled window extends back by ``H * video_temporal_downsample *
            action_video_freq_ratio`` frames; indices before the episode start
            clamp to its first frame (replication == the eval-time ring-buffer
            warm-up), so episode-start windows stay in distribution. Mirrors
            ``LIBEROLeRobotDataset``; ``ActionTransformPipeline`` consumes the
            emitted ``num_history_video_latents`` / ``video_freq_ratio`` keys.
        video_temporal_downsample: Causal-VAE temporal compression factor, used
            only to convert a latent count into a frame count for the history
            window.
        image_aug: Training image augmentation (FRED). ``None`` (default) leaves
            the decoded frames untouched. ``"moderate_allview"`` draws ONE
            parameter set per clip (``image_aug.sample_cosmos_aug_params``,
            moderate regime) and applies it to every frame of all three views,
            the wrist included, before the "T" stack is composed.
        image_aug_hue_on_gpu: Leave the hue step, the last and most costly
            one on the CPU, to the model: the views take every other step here,
            and the sample carries the clip's factor as ``image_aug_hue`` (0.0
            without ``image_aug``, which the model skips). The model applies it
            to the composed, resized frames on the GPU before encoding; one
            factor serves the whole frame because every view takes the same
            one. Only the two resizes then run before hue instead of after it
            (mean 0.03 of a uint8 level on a real episode).
        decode_episode_once: Decode each episode's three videos once, every
            frame, and cut the windows from memory, instead of a keyframe seek
            per window. These mp4s carry one keyframe per episode, so a seek
            decodes from the first frame every time (351 frames for the 27 a
            window uses, measured). It pays only when one episode's windows are
            read back to back, as the streaming path (``iterable_shuffle``)
            does; random access would decode a whole episode per sample. Same
            decoder and the same frame selection as the seek path, so the
            frames are bit-identical. Memory: each worker holds one episode,
            three views of uint8 frames, 162 MiB on average and 488 MiB for the
            longest episode (868 frames); 20 workers per rank make about
            3 GiB per rank on average and 10 GiB at most.
    """

    def __init__(
        self,
        root: str,
        fps: float | None = None,
        chunk_length: int = 16,
        action_video_freq_ratio: int = 1,
        mode: str = "policy",
        action_normalization: str | None = "meanstd",
        viewpoint: Viewpoint = "concat_view",
        tolerance_s: float = 2e-4,
        num_history_video_latents: int = 0,
        video_temporal_downsample: int = 4,
        image_aug: str | None = None,
        image_aug_hue_on_gpu: bool = False,
        decode_episode_once: bool = False,
    ) -> None:
        if viewpoint != "concat_view":
            raise NotImplementedError("RoboCasaGr00tLeRobotDataset only supports concat_view.")
        if image_aug is not None and image_aug not in _IMAGE_AUG_CHOICES:
            raise ValueError(f"Unknown image_aug {image_aug!r}; expected None or one of {_IMAGE_AUG_CHOICES}.")
        # "image2video" is accepted but deliberately NOT in _MODE_CHOICES: it is the
        # video-only mode (build_sequence_plan_from_mode -> has_action=False, so the
        # transform nullifies every action field), used to adapt the gen tower to
        # RoboCasa video before a frozen-backbone action run. Keeping it out of
        # _MODE_CHOICES means mode="joint" never samples it.
        if mode not in (*_MODE_CHOICES, "joint", "image2video"):
            raise ValueError(
                f"Unknown mode {mode!r}; expected one of {(*_MODE_CHOICES, 'joint', 'image2video')}."
            )

        self._root = Path(root)
        self._chunk_length = int(chunk_length)
        # action_video_freq_ratio > 1 subsamples the VIDEO only (every ratio-th frame over the
        # same chunk_length window); all chunk_length actions stay at native rate. The clip
        # becomes chunk_length // ratio + 1 frames, so ratio must divide chunk_length and the
        # result must land on a clean causal-VAE boundary (4n+1). Realignment is by FPS, not by
        # this key: __getitem__ emits conditioning_fps = fps/ratio for vision and
        # conditioning_fps_action = fps, which is what the model actually sources
        # (omni_mot_model: conditioning_fps / conditioning_fps_action). Mirrors LIBERO.
        self._action_video_freq_ratio = int(action_video_freq_ratio)
        if self._action_video_freq_ratio < 1:
            raise ValueError(f"action_video_freq_ratio must be >= 1, got {action_video_freq_ratio}.")
        if self._chunk_length % self._action_video_freq_ratio != 0:
            raise ValueError(
                f"chunk_length ({chunk_length}) must be divisible by action_video_freq_ratio "
                f"({action_video_freq_ratio})."
            )
        # Clean VIDEO history (opt-in, default 0 = unchanged single-frame conditioning).
        self._num_history_video_latents = int(num_history_video_latents)
        if self._num_history_video_latents < 0:
            raise ValueError(
                f"num_history_video_latents must be >= 0, got {num_history_video_latents}."
            )
        self._video_temporal_downsample = int(video_temporal_downsample)
        if self._video_temporal_downsample < 1:
            raise ValueError(
                f"video_temporal_downsample must be >= 1, got {video_temporal_downsample}."
            )
        self._mode = mode
        self._action_normalization = action_normalization
        self._viewpoint = viewpoint
        self._tolerance_s = float(tolerance_s)
        self._image_aug = image_aug
        self._image_aug_hue_on_gpu = bool(image_aug_hue_on_gpu)
        self._decode_episode_once = bool(decode_episode_once)
        # (episode_index, {role: (uint8 [N, C, H, W] frames, [N] timestamps)}), see _episode_views.
        self._episode_frames: tuple[int, dict[str, tuple[torch.Tensor, torch.Tensor]]] | None = None
        self._domain_id = get_domain_id("robocasa_gr00t")
        self._norm_stats: dict[str, torch.Tensor] | None = None

        self._info = json.loads((self._root / "meta" / "info.json").read_text())
        self._chunks_size = int(self._info.get("chunks_size", 1000))
        self._data_path_tmpl = self._info["data_path"]
        self._video_path_tmpl = self._info["video_path"]
        self._fps = float(fps) if fps is not None else float(self._info["fps"])

        modality_video = json.loads((self._root / "meta" / "modality.json").read_text())["video"]
        self._video_keys = {role: modality_video[f"{role}_view"]["original_key"] for role in _VIEW_ROLES}

        # Per-episode metadata + a flat (episode_index, start_frame) window index.
        # Windows never cross episode boundaries (one parquet + three mp4s per episode).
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
                # chunk_length actions + 1 conditioning frame => need chunk_length + 1 frames.
                num_windows = max(0, int(episode["length"]) - self._chunk_length)
                self._index.extend((episode_index, start) for start in range(num_windows))

    # -- metadata ------------------------------------------------------------

    @staticmethod
    def _caption(episode: dict[str, Any]) -> str:
        """First natural-language task string (a short-name like "TurnOnStove"
        has no space; "Valid"/"Invalid" are validity flags)."""
        tasks = [str(t).strip() for t in episode.get("tasks", [])]
        for task in tasks:
            if task and task not in _NON_CAPTION_TASKS and " " in task:
                return task
        for task in tasks:
            if task and task not in _NON_CAPTION_TASKS:
                return task
        return ""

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

    def __len__(self) -> int:
        return len(self._index)

    def get_shuffle_blocks(self) -> list[tuple[int, int]]:
        """Per-episode ``(start, length)`` flat-index blocks for
        ``ActionIterableShuffleDataset`` (shuffle block ORDER + shard across
        ranks, sequential within a block). ``self._index`` is built one episode
        at a time, so each episode's windows are a contiguous run."""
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

    def _decode_views(
        self, episode_index: int, timestamps: list[float], uint8: bool = False
    ) -> dict[str, torch.Tensor]:
        """role -> ``[T, C, H, W]`` frames: float32 in [0, 1], or uint8 with ``uint8=True`` (the same values: the frames
        are decoded as uint8, and ``round(x / 255 * 255)`` is ``x`` again for every uint8 value)."""
        if self._decode_episode_once:
            return {
                role: _match_timestamps(frames, pts, timestamps, self._tolerance_s, uint8=uint8)
                for role, (frames, pts) in self._episode_views(episode_index).items()
            }

        # lerobot is a heavy, optional ("train" extra) dependency; import lazily.
        from lerobot.datasets.video_utils import decode_video_frames

        # backend="pyav" instead of LeRobot's torchcodec default: torchcodec
        # leaks ~65 KB of native memory per VideoDecoder it constructs (measured
        # with current RSS across separate processes; ~80 KB when the decoder is
        # built from an fsspec handle). One decoder per (episode, view) over this
        # dataset's 21,600 video files makes that unbounded worker growth -- the
        # container OOM that killed the b512 runs at ~13.6k steps. pyav creates
        # no cached decoder and measured zero growth over 25,600 samples, and on
        # this access pattern (9-frame seeks into 1 MB files) it is also 1.6x
        # faster end to end. Frames are bit-identical to torchcodec (27 clips
        # checked across 3 episodes x 3 views x 3 window starts).
        views = {
            role: decode_video_frames(
                self._video_path(episode_index, key), timestamps, self._tolerance_s, backend="pyav"
            )
            for role, key in self._video_keys.items()
        }
        return {role: (view * 255.0).round().to(torch.uint8) for role, view in views.items()} if uint8 else views

    def _episode_views(self, episode_index: int) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        """Every frame of the episode's three videos, decoded once and kept until another episode is asked for."""
        if self._episode_frames is None or self._episode_frames[0] != episode_index:
            self._episode_frames = None  # release the previous episode before decoding the next
            self._episode_frames = (
                episode_index,
                {
                    role: _decode_all_frames(self._video_path(episode_index, key))
                    for role, key in self._video_keys.items()
                },
            )
        return self._episode_frames[1]

    @staticmethod
    def _concat_views(frames: dict[str, torch.Tensor]) -> torch.Tensor:
        """The "T" stack of the three views: float32 views in [0, 1] give a float32 canvas, uint8 views the uint8 canvas
        the float one truncates to (the wrist view is that canvas region as it is, since ``trunc(x / 255 * 255)`` is
        ``x`` for every uint8 value; the half-scaled views take the float path)."""
        wrist = frames["wrist"]  # [T,C,256,256]
        _, _, height, width = wrist.shape
        half = (height // 2, width // 2)  # 128x128

        def half_scaled(view: torch.Tensor) -> torch.Tensor:
            if view.dtype != torch.uint8:
                return F.interpolate(view, size=half, mode="bilinear", align_corners=False)
            scaled = F.interpolate(view.float() / 255, size=half, mode="bilinear", align_corners=False)
            return (scaled * 255.0).clamp(0.0, 255.0).to(torch.uint8)

        bottom = torch.cat([half_scaled(frames["left"]), half_scaled(frames["right"])], dim=-1)  # [T,C,128,256]
        return torch.cat([wrist, bottom], dim=-2)  # [T,C,384,256]

    def _load_concat_video(self, episode_index: int, timestamps: list[float]) -> torch.Tensor:
        return self._concat_views(self._decode_views(episode_index, timestamps))

    def _augment_views(self, frames: dict[str, torch.Tensor]) -> tuple[dict[str, torch.Tensor], float]:
        """One draw of the training augmentation for this clip, applied to every frame of every view. Returns the
        views, in the dtype they came in, and the hue factor still to apply (0.0 when the hue step ran here).

        The augmentation runs on uint8 frames, as in FRED. Float views are decoded frames / 255, so their round trip
        through uint8 is exact and they return on the same [0, 1] grid; uint8 views skip it."""
        sizes = {tuple(view.shape[-2:]) for view in frames.values()}
        if len(sizes) != 1:
            raise ValueError(f"image_aug shares one crop window across the views, so they need one size; got {sizes}")
        ((height, width),) = sizes
        params = sample_cosmos_aug_params(height, width, stronger=False, moderate=True)
        do_hue = not self._image_aug_hue_on_gpu
        views = {}
        for role, view in frames.items():
            if view.dtype == torch.uint8:
                views[role] = apply_cosmos_image_aug_train(view, params, do_hue=do_hue)
            else:
                u8 = (view * 255.0).round().to(torch.uint8)
                views[role] = apply_cosmos_image_aug_train(u8, params, do_hue=do_hue).float() / 255.0
        return views, 0.0 if do_hue else float(params["hue"])

    def _choose_mode(self) -> str:
        return random.choice(_MODE_CHOICES) if self._mode == "joint" else self._mode

    def __getitem__(self, idx: int) -> dict[str, Any]:
        episode_index, start = self._index[int(idx)]

        ratio = self._action_video_freq_ratio
        table = pq.read_table(self._data_path(episode_index), columns=["timestamp", _ACTION_FEATURE])
        obs_end = start + self._chunk_length + 1
        # Video: every ratio-th frame over the same window (ratio=1 => dense, unchanged).
        # Actions: always dense, so the chunk length is independent of the video stride.
        # With num_history_video_latents>0 the window ALSO extends back by H*tcf*ratio
        # strided frames (H clean past latents before the current frame). Frame indices
        # before the episode start clamp to its first frame (replication == the eval-time
        # ring-buffer warm-up), so episode-start windows and train/eval stay in
        # distribution. Indexing is explicit rather than a Python slice: negative indices
        # would wrap to the END of the episode instead of clamping.
        row_timestamp = table.column("timestamp").to_pylist()
        hist_frames = self._num_history_video_latents * self._video_temporal_downsample
        window_start = start - hist_frames * ratio
        frame_indices = [max(j, 0) for j in range(window_start, obs_end, ratio)]
        timestamps = [float(row_timestamp[j]) for j in frame_indices]
        actions = table.column(_ACTION_FEATURE).to_pylist()[start : start + self._chunk_length]
        raw_action = torch.from_numpy(np.asarray(actions, dtype=np.float32))  # [chunk_length, 12]

        if self._action_normalization is None:
            action = raw_action
        else:
            action = normalize_action(raw_action, self._action_normalization, self._load_norm_stats())

        hue_left = 0.0  # hue factor the model still applies (image_aug_hue_on_gpu)
        views = self._decode_views(episode_index, timestamps, uint8=True)  # role -> [T,C,256,256] uint8
        if self._image_aug is not None:
            views, hue_left = self._augment_views(views)
        formatted_video = self._concat_views(views).permute(1, 0, 2, 3)  # [C,T,H,W] uint8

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
            # Per-modality FPS so the sparser video clip lands at the correct real time
            # relative to the native-rate actions: the packer scales mRoPE temporal IDs by
            # 1/fps (needs enable_fps_modulation=True), so a 2x-subsampled video must report
            # half the FPS. conditioning_fps here overrides the native value set above.
            sample["conditioning_fps"] = torch.tensor(self._fps / ratio, dtype=torch.float32)
            sample["conditioning_fps_action"] = torch.tensor(self._fps, dtype=torch.float32)
        if self._num_history_video_latents > 0:
            # Consumed by ActionTransformPipeline to mark latents 0..H clean and shift the
            # action mRoPE offset by H*tcf*ratio; both keys are popped there so they never
            # reach collate/model. video_freq_ratio carries the per-latent frame span.
            sample["num_history_video_latents"] = torch.tensor(
                self._num_history_video_latents, dtype=torch.long
            )
            sample["video_freq_ratio"] = torch.tensor(ratio, dtype=torch.long)
        if self._image_aug_hue_on_gpu:
            # Read by ActionExpertMoTModel, which applies it to this clip's frames on the GPU (0.0 = nothing to do).
            sample["image_aug_hue"] = torch.tensor(hue_left, dtype=torch.float32)
        return sample
