# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""RoboDojo **35-task bimanual** LeRobot v3.0 action dataset (``robodojo``).

ARX X5 dual-arm captures from the RoboDojo benchmark (Isaac Sim 5.1 + IsaacLab),
converted to LeRobot v3.0 at ``RoboDojo_lerobot_v30_video``.

===================  ==============================================
codebase_version     v3.0  (aggregated ``file-*.parquet`` / ``file-*.mp4``)
scale                3,500 episodes / 1,856,102 frames / 35 tasks
fps                  25
camera keys          ``observation.images.{cam_high,cam_left_wrist,cam_right_wrist}``
native view size     640x480 (W x H), AV1
action               14D absolute joint position (see below)
state                14D (optional proprioceptive prefix -- see below)
normalization        meanstd
domain id            22 (``robodojo``)
===================  ==============================================

Action layout (14-D), LEFT arm first, confirmed against ``meta/stats.json``::

    left  arm      [0:6]     joint angles, radians  (range +-3.1)
    left  gripper  [6]       normalized aperture    (range [0, 1])
    right arm      [7:13]    joint angles, radians
    right gripper  [13]      normalized aperture    (range [0, 1])

This is the same shape as the ``aloha_agilex`` entry already in
``domain_utils`` -- ``[left_arm(6), left_gripper(1), right_arm(6),
right_gripper(1)]`` -- but a different robot (ARX X5, not AgileX), so it takes
its own embodiment slot rather than reusing 18.

Dims 6 and 13 are the grippers: they are the only two dims bounded in ``[0, 1]``
(every other dim spans roughly +-3.1 rad). They are labelled ``GRIPPER`` in the
action spec so idle detection uses the gripper threshold rather than the joint
one. Nothing else depends on the labelling -- the loss is over the raw 14 dims.

``state_prefix=True`` prepends the conditioning frame's absolute joint state as
one clean action row (``history_action``), which
:class:`~cosmos_framework.data.generator.action.transforms.ActionTransformPipeline`
concatenates in front of the predicted chunk and marks as conditioning -- no noise,
excluded from the loss (paper 4.2.5 state-prefixing, same mechanism the GR1 recipes
use). The state is normalized against its OWN stats file
(``robodojo_lerobot_state_stats.json``, built from ``meta/stats.json``'s
``observation.state``) so the prefix lands in the same normalized space as the
actions it is concatenated with. Here the two stat sets are near-identical -- state
is the achieved joint position, action the commanded one, max |mean diff| 3.3e-4 --
but they are kept separate because that equality is a property of this corpus, not
a guarantee.

Actions are **absolute joint targets**, not per-step deltas, so no rotation
re-encoding and no pose-delta machinery run here. Global ``meanstd`` is well
conditioned: the smallest per-dim std is 0.284 and no dim is near zero.

``video_chunk_length`` (default None: the action chunk) lengthens the video clip past the action chunk: the clip takes
every ratio-th row from the window's first row up to ``video_chunk_length`` rows after it, so 64 at ratio 4 is a
17-frame clip (1 conditioning + 4 future latents) against the same 32 actions. The actions, the state prefix row, the
windows per episode and the sequence plan do not change; clip rows past the episode end repeat its last frame
(:func:`clip_frame_indices`).

``critical_phase`` and ``task_balance`` (default off) weight the ``iterable_shuffle`` stream, never a sample: windows
around a gripper's open / close transitions are drawn more often, and every task's episodes are repeated so that each
task gets the same expected number of windows (:mod:`~cosmos_framework.data.generator.action.critical_phase`).

The three native 640x480 views go into a DROID-style "T" stack: ``cam_high`` on
top, ``cam_left_wrist`` / ``cam_right_wrist`` side by side underneath. Two layouts
are available via ``canvas_layout``:

======== ================= ============ ============== ====== =========
layout   canvas (h x w)    head tile    wrist tile     bucket tokens/lat
======== ================= ============ ============== ====== =========
``t320`` 320 x 256         256w x 192h  128 x 128      3,4    80
``t384`` 384 x 256         256 x 256    128 x 128      9,16   60
======== ================= ============ ============== ====== =========

``t320`` (the default) is sized so the canvas lands on the tier-256 ``3,4``
bucket (256x320) **exactly**: ``find_closest_target_size`` picks it at scale
1.000, so there is no downscale and no reflection padding, and the head tile
keeps the source's native 4:3 aspect (640x480 -> 256x192 is an exact ratio
match, so it is not squashed at all). Only the wrist tiles are fitted to
squares, and those match InternW0-Delta's wrist tiles exactly.

``t384`` is the canvas the RoboCasa GR00T and DexJoCo loaders build, and the one
InternW0's ``concat_multi_camera="robotwin"`` builds. It is kept for comparison
against those runs, but note what cosmos3's mandatory bucket stage then does to
it: aspect 1.5 is closest to ``9,16`` (1.667), so the canvas is downscaled 0.75x
to 288x192 and reflection-padded to 320x192 -- the head tile ends up at 192x192
and each wrist at 96x96, i.e. 56% of the pixels ``t320`` carries. The references
have no such stage and feed their 384x256 canvas directly.

.. note:: ``canvas`` controls how a view is fitted to a tile whose aspect differs
   from the source: ``"stretch"`` (default) resamples to the tile, ``"letterbox"``
   preserves the aspect and pads. Under ``t320`` the head tile is already 4:3 so
   the two are identical there, and only the square wrist tiles are affected.

Two training augmentations are available, one at a time (the loader refuses both together), each applied to
every view before the tile resize and canvas assembly, train split only:

* ``image_aug="moderate_allview"`` is FRED's clip-level augmentation, the one the RoboCasa GR00T loader takes
  (:mod:`~cosmos_framework.data.generator.action.image_aug`): ONE parameter set per clip
  (``sample_cosmos_aug_params(h, w, stronger=False, moderate=True)``), a 0.9-area crop resized back, a rotation
  U(-5, 5) deg, brightness / contrast / saturation U(0.8, 1.2) and hue U(-0.05, 0.05), on every frame of all three
  views (the wrists included). The crop window is shared, so the three views must have one size (they do: 640x480
  here, 320x240 on RoboTwin). With ``image_aug_hue_on_gpu`` the views stop before the hue step and the sample
  carries the clip's factor as ``image_aug_hue``, which the model applies to the composed, resized frames on the
  GPU (``image_aug.apply_deferred_hue``).
* ``image_color_jitter`` is InternW0-Delta's colour jitter, described below.

``image_color_jitter`` replicates InternW0-Delta's ``image_color_jitter`` exactly
(``robot_video_dataset.py`` ``_sample_color_jitter_params`` / ``_apply_color_jitter_to_video``),
because this is the reference augmentation for this dataset:

* One set of factors is sampled **per sample** and shared by every frame AND every
  view, so the clip stays temporally and cross-view consistent. Each factor is
  ``U(max(0, 1 - amount), 1 + amount)``; ``amount = 0`` pins it to 1.0.
* Applied **train split only**, on float ``[0, 1]`` frames, in this fixed order:
  brightness (multiply) -> contrast (per-image mean over C,H,W; ``(x-m)*c+m``) ->
  saturation (BT.601 gray ``0.2989/0.5870/0.1140``; ``(x-g)*s+g``) -> gamma
  (``clamp(0,1).pow(g)``) -> final ``clamp(0,1)``.
* Applied **per view, before the tile resize and canvas assembly**. That is the
  placement InternW0 takes when ``apply_to_vlm: true`` (its
  ``sync_vlm_color_jitter`` branch jitters the ``[N,T,C,H,W]`` stack up front and
  then skips the post-canvas call). It matters for contrast, whose mean is
  per-image: jittering after assembly would use the canvas mean instead.
* ``image_color_jitter_on_gpu=True`` draws the same factors but leaves the jitter to
  the model, which applies it per canvas tile on the GPU in the training step (the
  sample carries ``image_color_jitter`` and ``image_tile_boxes``; see
  :mod:`~cosmos_framework.data.generator.action.color_jitter`).

This is deliberately NOT ``torchvision``'s ``ColorJitter``, which randomizes the op
order, clamps between ops, takes the contrast mean on the grayscale image, and has
no gamma term. ``apply_to_vlm`` has no analogue here: the cosmos3 action-policy path
feeds the model one canvas video and a text prompt, with no separate VLM image
stream to keep in sync.

.. note:: **AV1 video.** This conversion encodes with AV1, unlike the h264
   LeRobot sets the other loaders read. Both backends handle it here; the
   default is ``torchcodec``, measured on this corpus at a median 137 ms per
   3-view 9-frame sample against PyAV's 165 ms (warm; a single cold call
   reverses the ordering, which is decoder start-up, not throughput).

   The RoboCasa GR00T loader pins ``pyav`` because torchcodec used to leak
   native memory per ``VideoDecoder``, which with one decoder per (episode,
   view) and persistent workers grows without bound. That does not reproduce on
   torchcodec 0.10.0: RSS over 150 consecutive samples rose 55 MB and then held
   flat. Pass ``video_backend="pyav"`` to revert -- PyAV 19.0.1 bundles libdav1d
   and decodes these files directly (640x480 yuv420p, 25 fps).

.. note:: **Short episode videos.** In the public v3.0 exports of RoboDojo and RoboTwin some
   episodes' videos hold one or two frames fewer than their parquet rows (RoboTwin ``cam_high``:
   625 of 2,500 episodes). Inside a concatenated mp4 such a row maps to the next episode's first
   frame, as LeRobot decodes it; at the end of the file it has no frame at all, and the decode
   fails (torchcodec: an invalid frame index; PyAV: the tolerance check). :meth:`_decode_views`
   therefore clamps every query to the timestamp of the file's last frame, ``(frames - 1) / fps``
   with the file's frame count and rate read once per file, so those rows repeat the file's last
   frame. Every row that has a frame decodes exactly as before (8 of about 750k RoboTwin rows
   change).

The ``__getitem__`` output dictionary matches the contract consumed by
:class:`~cosmos_framework.data.generator.action.transforms.ActionTransformPipeline`.
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

from cosmos_framework.data.generator.action.action_normalization import (
    load_action_stats,
    normalize_action,
)
from cosmos_framework.data.generator.action.action_spec import (
    ActionSpec,
    DimType,
    Gripper,
    Pos,
    Rot,
    Joint,
    build_action_spec,
)
from cosmos_framework.data.generator.action.color_jitter import (
    BOXES_KEY,
    FACTORS_KEY,
    apply_color_jitter,
    color_jitter_factors,
    t_stack_tile_boxes,
)
from cosmos_framework.data.generator.action.critical_phase import (
    PROTECT_EXEC_STEPS,
    critical_phase_scores,
    parse_task_balance,
    task_block_weights,
    window_density,
)
from cosmos_framework.data.generator.action.datasets.base_dataset import ActionBaseDataset
from cosmos_framework.data.generator.action.datasets.video_decode import (
    decode_video_frames_uint8,
    resize_frames,
    to_float01,
)
from cosmos_framework.data.generator.action.image_aug import (
    apply_cosmos_image_aug_train,
    sample_cosmos_aug_params,
)
from cosmos_framework.utils import log

Viewpoint = Literal["concat_view"]
Canvas = Literal["stretch", "letterbox"]
CanvasLayout = Literal["t320", "t384"]

# Concat-view roles -> LeRobot video keys. ``high`` is the third-person view.
_VIEW_KEYS = {
    "high": "observation.images.cam_high",
    "left_wrist": "observation.images.cam_left_wrist",
    "right_wrist": "observation.images.cam_right_wrist",
}

_ACTION_FEATURE = "action"
_ARM_JOINTS = 6  # per arm, excluding the gripper

# The two action spaces the RoboDojo release ships, selected per dataset root:
#
#   joint14  lerobot_v3.0 / v2.1   14D absolute joint position, LEFT arm first
#   ee16     ee_lerobot_v3.0       16D end-effector: per arm pos(3) + quat wxyz(4)
#                                  + gripper(1); the "RoboDojo_ee_lerobot_v30_video"
#                                  subdir of the same HF repo. Same videos, same
#                                  3,500 episodes -- only the action/state columns differ.
#
# Each entry is (dim, action-stats file, state-stats file). Both stats files were built
# from that dataset's own meta/stats.json.
_ACTION_SPACES: dict[str, tuple[int, str, str]] = {
    "joint14": (14, "robodojo_lerobot_stats.json", "robodojo_lerobot_state_stats.json"),
    "ee16": (16, "robodojo_ee_lerobot_stats.json", "robodojo_ee_lerobot_state_stats.json"),
}
_DEFAULT_ACTION_SPACE = "joint14"
_ACTION_DIM = _ACTION_SPACES[_DEFAULT_ACTION_SPACE][0]  # kept for the classmethod default

# Canvas geometry: (top_w, top_h, wrist_w, wrist_h). The canvas is
# (top_h + wrist_h) x top_w, with the two wrists side by side under the head view.
# See the module docstring for why t320 is the default.
_CANVAS_LAYOUTS: dict[str, tuple[int, int, int, int]] = {
    "t320": (256, 192, 128, 128),  # -> 320h x 256w, tier-256 "3,4" bucket, scale 1.0, no pad
    "t384": (256, 256, 128, 128),  # -> 384h x 256w, "9,16" bucket after a 0.75x downscale
}

_NORMALIZERS_DIR = Path(__file__).parent.parent / "normalizer_stats"
_STATS_FILENAME = "robodojo_lerobot_stats.json"
_STATE_FEATURE = "observation.state"
_STATE_STATS_FILENAME = "robodojo_lerobot_state_stats.json"

# InternW0-Delta configs/data/robodojo.yaml image_color_jitter. Passed explicitly by
# the experiment config; kept here so the reference values live next to the code that
# implements them.
REFERENCE_COLOR_JITTER: dict[str, float] = {
    "brightness": 0.3,
    "contrast": 0.3,
    "saturation": 0.3,
    "gamma": 0.15,
}
_VAL_SPLITS = {"val", "valid", "validation", "eval", "test"}
# FRED's training image augmentation (image_aug.py), as in the RoboCasa GR00T loader: the weak photometry plus the
# +-5 deg rotation, with the crop and the rotation on every view, the wrists included.
_IMAGE_AUG_CHOICES = ("moderate_allview",)

# The 35 training tasks. task_index is the position in the case-sensitive sorted order
# (dlc=5, play_Xylophone=19, play_stacking_toy=20) and episode_index // 100 == task_index.
# meta/tasks.parquet only holds the instructions, so the names live here.
ROBODOJO_TASK_NAMES: tuple[str, ...] = tuple(
    sorted(
        "arrange_largest_number build_tower classify_objects cover_blocks deposit_coin dlc fasten_screws "
        "fill_egg_holder fill_pen_holder fold_clothes hang_mugs imitate_sorting_sequence insert_key "
        "insert_tubes make_kong make_toast match_and_pick_from_conveyor organize_table pack_objects_into_box "
        "play_Xylophone play_stacking_toy play_tic_tac_toe plug_in_charger pour_balls_into_vase "
        "pour_liquid_into_cup press_by_number push_T put_bottles_into_dustbin sort_nesting_dolls_by_size "
        "stack_blocks stack_bowls store_laptop_and_headphones swap_T swap_blocks sweep_blocks".split()
    )
)

_VIEW_DESCRIPTION = (
    "The top view is a third-person camera showing the bimanual workspace. The "
    "bottom row contains two horizontally concatenated wrist-mounted camera "
    "views, the left one from the left arm and the right one from the right arm."
)


def robodojo_task_indices(task_names: list[str]) -> list[int]:
    """Sorted task_index of each name in :data:`ROBODOJO_TASK_NAMES`; ValueError on unknown names."""
    unknown = sorted(set(task_names) - set(ROBODOJO_TASK_NAMES))
    if unknown:
        raise ValueError(
            f"Unknown RoboDojo task name(s) {unknown}. Valid names ({len(ROBODOJO_TASK_NAMES)}): "
            f"{list(ROBODOJO_TASK_NAMES)}"
        )
    return sorted(ROBODOJO_TASK_NAMES.index(name) for name in set(task_names))


def clip_frame_indices(
    start: int, ep_start: int, ep_end: int, video_chunk_length: int, ratio: int, hist_frames: int = 0
) -> list[int]:
    """Row indices of the video clip of the window that starts at row ``start``.

    Every ``ratio``-th row from ``start - hist_frames * ratio`` to ``start + video_chunk_length`` (inclusive), clamped
    into the episode ``[ep_start, ep_end - 1]``: rows before it repeat its first frame (the eval-time ring-buffer
    warm-up), rows past it its last frame (a video horizon longer than the action chunk). With ``video_chunk_length``
    the action chunk the tail clamp never fires, as every window ends at or before the episode's last row.
    """
    return [
        min(max(j, ep_start), ep_end - 1)
        for j in range(start - hist_frames * ratio, start + video_chunk_length + 1, ratio)
    ]


def robodojo_action_spec(action_space: str = _DEFAULT_ACTION_SPACE) -> ActionSpec:
    """Action spec for ``action_space``, LEFT arm first in both.

    ``joint14``: 6 arm joints + gripper per arm.
    ``ee16``: pos(3) + quaternion wxyz(4) + gripper(1) per arm, matching the ee
    release's column order ``l_x l_y l_z l_w l_wx l_wy l_wz l_g`` then ``r_*``.
    """
    if action_space == "ee16":
        return build_action_spec(
            Pos(prefix="left"),
            Rot(format="quat_wxyz", prefix="left"),
            Gripper(prefix="left"),
            Pos(prefix="right"),
            Rot(format="quat_wxyz", prefix="right"),
            Gripper(prefix="right"),
        )
    if action_space != "joint14":
        raise ValueError(f"action_space must be one of {sorted(_ACTION_SPACES)}; got {action_space!r}")
    return build_action_spec(
        Joint(n=_ARM_JOINTS, label="arm", prefix="left"),
        Gripper(prefix="left"),
        Joint(n=_ARM_JOINTS, label="arm", prefix="right"),
        Gripper(prefix="right"),
    )


class RoboDojoLeRobotDataset(ActionBaseDataset):
    """RoboDojo 35-task LeRobot v3.0 action dataset (concat multi-view, policy mode).

    Reads the aggregated v3.0 parquet directly and decodes video at each frame's
    REAL timestamp (offset by the episode's ``from_timestamp`` inside the shared
    per-chunk mp4), so it is FPS-agnostic and never relies on LeRobot's
    ``delta_timestamps`` grid.

    Args:
        root: Dataset root containing ``meta/``, ``data/``, ``videos/``.
        fps: Metadata FPS for ``conditioning_fps`` / prompt duration. The
            dataset's native value from ``meta/info.json`` (25) wins; a differing
            request is logged and ignored. Frame windows always use real frames.
        chunk_length: Number of predicted action steps per sample. The sampled
            video clip has ``video_chunk_length // action_video_freq_ratio + 1`` frames
            (``chunk_length`` unless ``video_chunk_length`` is set), which must land on
            the causal-VAE 4n+1 boundary.
        action_video_freq_ratio: Keep every ratio-th VIDEO frame while all
            ``chunk_length`` actions stay at native rate. Must divide
            ``chunk_length``. ratio > 1 emits per-modality FPS and requires
            ``diffusion_expert_config.enable_fps_modulation=True``.
        video_chunk_length: Native steps the VIDEO clip covers. None (default) =
            ``chunk_length``, the plain clip. Must be >= ``chunk_length`` and divisible by
            the ratio, and ``video_chunk_length // ratio + 1`` must be 4n+1. See the module
            docstring.
        mode: Cosmos action mode. ``"policy"`` for VLA SFT; ``"joint"`` samples
            one of the three modes uniformly per item.
        action_normalization: Stats-based normalization of the raw 14D action
            (``"meanstd"``). ``None`` uses raw joint targets.
        state_prefix: Prepend the conditioning frame's absolute 14D joint state as
            a clean conditioning token (paper 4.2.5 state-prefixing). Normalized
            with the same method as the action, against the state's own stats.
            ``False`` (default) is pure VLA.
        viewpoint: Only ``"concat_view"`` is supported.
        canvas: How a view is fitted to a tile of a different aspect.
            ``"stretch"`` (default) resamples; ``"letterbox"`` preserves the
            aspect and pads.
        canvas_layout: ``"t320"`` (default, 320x256 -> the 3,4 bucket at scale
            1.0) or ``"t384"`` (384x256, the RoboCasa / InternW0 canvas, which
            cosmos3's bucket stage then downscales 0.75x). See the module
            docstring.
        image_color_jitter: ``{"brightness", "contrast", "saturation", "gamma"}``
            amounts, or None to disable. :data:`REFERENCE_COLOR_JITTER` holds the
            InternW0-Delta values. Train split only; see the module docstring for
            the exact semantics being matched.
        image_color_jitter_on_gpu: Same factor draws, but the jitter is left to
            the model (per canvas tile, on the GPU); the sample carries the
            factors and tile boxes. ``canvas="stretch"`` only.
        image_aug: FRED's training augmentation. ``None`` (default) leaves the
            decoded frames untouched. ``"moderate_allview"`` draws ONE parameter
            set per clip and applies it to every frame of all three views before
            the tile resize. Train split only. Not together with
            ``image_color_jitter``.
        image_aug_hue_on_gpu: Leave the augmentation's hue step, the costly one
            on the CPU, to the model: the views take every other step here, and
            the sample carries the clip's factor as ``image_aug_hue`` (0.0 when no
            augmentation ran, which the model skips).
        split / val_ratio / seed: Deterministic per-episode train/val split,
            identical on every rank.
        tolerance_s: Frame-timestamp matching tolerance for the video decode.
        video_backend: Decoder passed to ``decode_video_frames``. See the AV1
            note in the module docstring.
        num_history_video_latents: Number of CLEAN past video latents prepended
            before the current frame (0 = current frame only, the default).
        video_temporal_downsample: Causal-VAE temporal compression factor, used
            only to convert a latent count into a frame count for the history
            window.
        sample_stride: Stride between window start frames (1 = every frame).
        task_names: Keep only episodes of these tasks (names from
            :data:`ROBODOJO_TASK_NAMES`). None or empty = all 35. Applied after the
            train/val split is drawn, so the split itself does not change.
        critical_phase: Weight the ``iterable_shuffle`` stream toward windows around the
            gripper transitions of the RAW gripper dims (:meth:`get_window_density`). False
            (default) = off.
        task_balance: ``None`` / ``"off"`` (default) or ``"uniform"``: equal expected windows
            per task (:meth:`get_block_weights`).
    """

    def __init__(
        self,
        root: str,
        fps: float = 25.0,
        action_space: str = _DEFAULT_ACTION_SPACE,
        chunk_length: int = 16,
        action_video_freq_ratio: int = 1,
        video_chunk_length: int | None = None,
        mode: str = "policy",
        action_normalization: str | None = "meanstd",
        state_prefix: bool = False,
        viewpoint: Viewpoint = "concat_view",
        canvas: Canvas = "stretch",
        canvas_layout: CanvasLayout = "t320",
        image_color_jitter: dict[str, float] | None = None,
        image_color_jitter_on_gpu: bool = False,
        image_aug: str | None = None,
        image_aug_hue_on_gpu: bool = False,
        split: str = "train",
        val_ratio: float = 0.01,
        seed: int = 0,
        tolerance_s: float = 2e-4,
        video_backend: str = "torchcodec",
        num_history_video_latents: int = 0,
        video_temporal_downsample: int = 4,
        sample_stride: int = 1,
        task_names: list[str] | None = None,
        critical_phase: bool = False,
        task_balance: str | None = None,
    ) -> None:
        # Checked first, so a bad value fails before the parquet read.
        if not isinstance(critical_phase, bool):
            raise ValueError(f"critical_phase must be True or False, got {critical_phase!r}.")
        self._critical_phase = critical_phase
        self._task_balance = parse_task_balance(task_balance)
        if viewpoint != "concat_view":
            raise NotImplementedError("RoboDojoLeRobotDataset only supports concat_view.")
        if canvas not in ("stretch", "letterbox"):
            raise ValueError(f"canvas must be 'stretch' or 'letterbox', got {canvas!r}.")
        if image_color_jitter_on_gpu and canvas != "stretch":
            # A letterboxed tile's black bars would enter the per-tile contrast mean and take the jitter.
            raise ValueError("image_color_jitter_on_gpu needs canvas='stretch'.")
        if image_aug is not None and image_aug not in _IMAGE_AUG_CHOICES:
            raise ValueError(f"Unknown image_aug {image_aug!r}; expected None or one of {_IMAGE_AUG_CHOICES}.")
        if image_aug is not None and image_color_jitter is not None:
            raise ValueError(
                f"image_aug={image_aug!r} and image_color_jitter are two alternative augmentations; set one of them."
            )
        if canvas_layout not in _CANVAS_LAYOUTS:
            raise ValueError(
                f"canvas_layout must be one of {sorted(_CANVAS_LAYOUTS)}, got {canvas_layout!r}."
            )
        split = split.lower().strip()
        if split not in {"train", "val", "valid", "validation", "eval", "test", "full"}:
            raise ValueError(f"Unsupported split={split!r}. Use train/val/full.")
        if action_video_freq_ratio < 1:
            raise ValueError(f"action_video_freq_ratio must be >= 1, got {action_video_freq_ratio}.")
        if chunk_length % action_video_freq_ratio != 0:
            raise ValueError(
                f"chunk_length ({chunk_length}) must be divisible by action_video_freq_ratio "
                f"({action_video_freq_ratio})."
            )
        video_chunk_length = chunk_length if video_chunk_length is None else int(video_chunk_length)
        if video_chunk_length < chunk_length or video_chunk_length % action_video_freq_ratio != 0:
            raise ValueError(
                f"video_chunk_length ({video_chunk_length}) must be >= chunk_length ({chunk_length}) "
                f"and divisible by action_video_freq_ratio ({action_video_freq_ratio})."
            )
        # The clip the causal VAE encodes must be 4n+1 frames; a bad pairing here only
        # surfaces deep in the tokenizer, so check it where it is chosen.
        n_frames = video_chunk_length // action_video_freq_ratio + 1
        if n_frames % 4 != 1:
            raise ValueError(
                f"video_chunk_length ({video_chunk_length}; chunk_length unless set) / action_video_freq_ratio "
                f"({action_video_freq_ratio}) yields a {n_frames}-frame clip, which is not on the "
                f"causal-VAE 4n+1 boundary. Use a length divisible by "
                f"4 * action_video_freq_ratio (e.g. 16 at ratio 1 -> 17 frames -> 5 latents)."
            )
        if num_history_video_latents < 0:
            raise ValueError(f"num_history_video_latents must be >= 0, got {num_history_video_latents}.")

        super().__init__(
            root=root,
            domain_name="robodojo",
            fps=fps,
            chunk_length=chunk_length,
            mode=mode,
            # Absolute joint targets: no pose deltas are computed. The base class only
            # asserts this value, it does not use it here.
            pose_convention="backward_framewise",
            tolerance_s=tolerance_s,
            viewpoint=viewpoint,
            action_normalization=action_normalization,
            sample_stride=sample_stride,
        )

        # Trust the dataset's native fps so conditioning_fps / prompt duration are truthful.
        info_fps = self._info.get("fps")
        if info_fps:
            if int(info_fps) != int(fps):
                log.info(f"RoboDojo: using dataset native fps={info_fps} for conditioning (requested {fps}).")
            self._fps = float(info_fps)
            self._dt = 1.0 / self._fps

        self._action_video_freq_ratio = int(action_video_freq_ratio)
        self._video_chunk_length = video_chunk_length
        self._num_history_video_latents = int(num_history_video_latents)
        self._video_temporal_downsample = int(video_temporal_downsample)
        self._canvas = canvas
        self._canvas_layout = canvas_layout
        self._tile_geometry = _CANVAS_LAYOUTS[canvas_layout]
        self._video_backend = video_backend
        self._last_frame_ts_cache: dict[Path, float] = {}  # video file -> timestamp of its last frame
        self._state_prefix = bool(state_prefix)
        # Train-split gate of both augmentations: "full" trains on every episode, so it augments too.
        self._jitter_enabled_split = split not in _VAL_SPLITS
        self._color_jitter = self._parse_color_jitter(image_color_jitter)
        self._image_color_jitter_on_gpu = bool(image_color_jitter_on_gpu)
        self._image_aug = image_aug if self._jitter_enabled_split else None
        self._image_aug_hue_on_gpu = bool(image_aug_hue_on_gpu)
        if action_space not in _ACTION_SPACES:
            raise ValueError(f"action_space must be one of {sorted(_ACTION_SPACES)}; got {action_space!r}")
        self._action_space = action_space
        self._action_dim, self._stats_filename, self._state_stats_filename = _ACTION_SPACES[action_space]
        self._state_norm_stats: dict[str, torch.Tensor] | None = None

        features = self._info.get("features", {})
        missing = [k for k in _VIEW_KEYS.values() if k not in features]
        if missing:
            raise KeyError(
                f"{self._root}/meta/info.json is missing expected video features {missing}. "
                f"Present image features: {sorted(k for k in features if k.startswith('observation.images.'))}"
            )
        if self._state_prefix:
            state_shape = features.get(_STATE_FEATURE, {}).get("shape", [])
            if list(state_shape) != [self._action_dim]:
                raise ValueError(
                    f"state_prefix=True needs a [{self._action_dim}] '{_STATE_FEATURE}' feature; "
                    f"{self._root} has {state_shape}."
                )
        action_shape = features.get(_ACTION_FEATURE, {}).get("shape", [])
        if list(action_shape) != [self._action_dim]:
            raise ValueError(
                f"{self._root} has action shape {action_shape}, expected [{self._action_dim}] for "
                f"action_space={self._action_space!r}. The joint14 root is the lerobot_v3.0/v2.1 "
                f"dir; the ee16 root is RoboDojo_ee_lerobot_v30_video."
            )

        # Compact, lazy frame index (mirrors the LIBERO v3.0 reader): read only the
        # columns the sample builder needs into contiguous arrays ordered by global
        # frame index, so DataLoader worker forks share them copy-on-write.
        index_parts, episode_parts, task_parts, ts_parts, action_parts = [], [], [], [], []
        state_parts: list[np.ndarray] = []
        # The 14D state column is ~104 MB materialized, so only pay for it when the
        # prefix is actually on.
        columns = ["index", "episode_index", "task_index", "timestamp", _ACTION_FEATURE]
        if self._state_prefix:
            columns.append(_STATE_FEATURE)
        for path in sorted((self._root / "data").glob("chunk-*/file-*.parquet")):
            table = pq.read_table(path, columns=columns)
            index_parts.append(table["index"].to_numpy())
            episode_parts.append(table["episode_index"].to_numpy())
            task_parts.append(table["task_index"].to_numpy())
            ts_parts.append(table["timestamp"].to_numpy())
            action_parts.append(np.asarray(table[_ACTION_FEATURE].to_pylist(), dtype=np.float32))
            if self._state_prefix:
                state_parts.append(np.asarray(table[_STATE_FEATURE].to_pylist(), dtype=np.float32))
        if not index_parts:
            raise FileNotFoundError(f"No data parquet found under {self._root / 'data'}.")
        order = np.argsort(np.concatenate(index_parts).astype(np.int64), kind="stable")
        self._row_episode = np.concatenate(episode_parts).astype(np.int64)[order]
        self._row_task = np.concatenate(task_parts).astype(np.int64)[order]
        self._row_timestamp = np.concatenate(ts_parts).astype(np.float64)[order]
        self._row_action = np.concatenate(action_parts, axis=0).astype(np.float32)[order]
        self._row_state = (
            np.concatenate(state_parts, axis=0).astype(np.float32)[order] if self._state_prefix else None
        )

        assert np.all(np.diff(self._row_episode) >= 0), "episode_index not contiguous after sorting by frame index"
        ep_vals, ep_starts, ep_counts = np.unique(self._row_episode, return_index=True, return_counts=True)

        keep = self._split_episode_ids(ep_vals.tolist(), split, val_ratio, seed)
        kept = np.array([int(v) in keep for v in ep_vals], dtype=bool)
        if task_names:
            # After the split, so the val episodes are the same draw as without a filter.
            task_ids = robodojo_task_indices(list(task_names))
            ep_task = self._row_task[ep_starts]
            selected = np.isin(ep_task, task_ids)
            per_task = {t: int((ep_task == t).sum()) for t in task_ids}
            if any(n != 100 for n in per_task.values()):
                log.warning(f"ROBODOJO_TASKS: expected 100 episodes per task, found {per_task}")
            kept &= selected
            log.info(
                f"ROBODOJO_TASKS: {len(task_ids)} tasks {task_ids} -> {int(selected.sum())} episodes "
                f"({split} split {int(kept.sum())})"
            )
        self._ep_vals = ep_vals.astype(np.int64)[kept]
        self._ep_starts = ep_starts.astype(np.int64)[kept]
        kept_counts = ep_counts.astype(np.int64)[kept]
        # Within-episode windows only. One extra frame is observed (the chunk's last
        # action needs its successor observation), so a window costs chunk_length + 1.
        self._valid_cum = np.cumsum(np.maximum(0, kept_counts - self._chunk_length)).astype(np.int64)

        log.info(
            f"Loaded RoboDojo dataset root={self._root} split={split!r} canvas={canvas!r} layout={canvas_layout!r} "
            f"fps={self._fps} ratio={self._action_video_freq_ratio} video_chunk={self._video_chunk_length} "
            f"state_prefix={self._state_prefix} "
            f"jitter={self._color_jitter if (self._color_jitter and self._jitter_enabled_split) else None} "
            f"image_aug={self._image_aug} kept_episodes={len(self._ep_vals)}/{len(ep_vals)} "
            f"valid_indices={int(self._valid_cum[-1]) if self._valid_cum.size else 0}"
        )
        self._init_sampling_weights(kept_counts)

    # ---- spec / dims -------------------------------------------------------

    @property
    def action_dim(self) -> int:
        return self._action_dim

    def _action_spec(self) -> ActionSpec:
        return robodojo_action_spec(self._action_space)

    @classmethod
    def _stats_path(cls) -> Path:
        """The abstract contract has no instance to branch on, so it answers for the
        default space. Instances go through :meth:`load_action_stats` below."""
        return _NORMALIZERS_DIR / _STATS_FILENAME

    def load_action_stats(self) -> dict[str, torch.Tensor]:
        """Instance-aware override: respects ``self._action_space``.

        The inherited classmethod resolves via ``_stats_path()``, which is fixed to the
        joint14 file -- an ee16 instance would otherwise silently normalize its 16D
        actions with 14D joint stats. Same reason as RoboMindFranka's override.
        """
        return {
            key: torch.from_numpy(value).float()
            for key, value in load_action_stats(str(_NORMALIZERS_DIR / self._stats_filename)).items()
        }

    def _state_stats_path(self) -> Path:
        return _NORMALIZERS_DIR / self._state_stats_filename

    def _load_state_norm_stats(self) -> dict[str, torch.Tensor]:
        if self._state_norm_stats is None:
            self._state_norm_stats = {
                key: torch.from_numpy(value).float()
                for key, value in load_action_stats(str(self._state_stats_path())).items()
            }
        return self._state_norm_stats

    # ---- index helpers -----------------------------------------------------

    @staticmethod
    def _split_episode_ids(ep_ids: list[int], split: str, val_ratio: float, seed: int) -> set[int]:
        if split == "full":
            return set(int(v) for v in ep_ids)
        if not (0.0 < val_ratio < 1.0):
            raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio}.")
        n_val = max(1, int(round(len(ep_ids) * val_ratio)))
        rng = random.Random(seed)  # identical selection on every rank
        val = set(int(v) for v in rng.sample(list(ep_ids), n_val))
        if split == "train":
            return set(int(v) for v in ep_ids) - val
        return val

    def __len__(self) -> int:
        return int(self._valid_cum[-1]) if self._valid_cum.size else 0

    def get_shuffle_blocks(self) -> list[tuple[int, int]]:
        """Per-episode ``(start, length)`` flat-index blocks for
        ``ActionIterableShuffleDataset`` (shuffle block ORDER + shard across
        ranks, sequential within a block)."""
        blocks: list[tuple[int, int]] = []
        prev = 0
        for c in np.asarray(self._valid_cum).tolist():
            c = int(c)
            if c > prev:
                blocks.append((prev, c - prev))
            prev = c
        return blocks

    def get_window_density(self) -> np.ndarray | None:
        """Per-window float32 sampling density aligned with the flat index (mean 1), or None when
        ``critical_phase`` is off or the density is uniform."""
        return self._window_density

    def get_block_weights(self) -> np.ndarray | None:
        """Per-block float64 repeat weights aligned with :meth:`get_shuffle_blocks`, or None when
        ``task_balance`` is off."""
        return self._block_weight

    def _init_sampling_weights(self, kept_counts: np.ndarray) -> None:
        """Critical-phase window density and task-balance block weights (both None when off).

        Deterministic numpy over the full action table, so every rank and worker gets the same
        arrays. Blocks are the kept episodes with ``count > chunk_length``, as in
        :meth:`get_shuffle_blocks`.
        """
        self._window_density = self._block_weight = None
        counts = np.asarray(kept_counts, dtype=np.int64)
        has_block = counts > self._chunk_length
        block_windows = (counts - self._chunk_length)[has_block]
        if not (self._critical_phase or self._task_balance) or not block_windows.size:
            return
        msg = [f"{block_windows.size} episode blocks, {int(block_windows.sum())} windows"]
        if self._task_balance:
            tasks = self._row_task[self._ep_starts][has_block]
            self._block_weight = task_block_weights(tasks, block_windows)
            msg.append(
                f"task_balance=uniform tasks={np.unique(tasks).size} "
                f"weight min/max={self._block_weight.min():.3f}/{self._block_weight.max():.3f}"
            )
        if self._critical_phase:
            # The RAW gripper apertures (in [0, 1]) of the action spec.
            gripper_dims = [i for i, t in enumerate(self._action_spec().types) if t == DimType.GRIPPER]
            scores, first_k, n_events = critical_phase_scores(
                self._row_action[:, gripper_dims], self._ep_starts, counts, self._chunk_length
            )
            density, st = window_density(
                scores, first_k, block_lengths=block_windows, block_weights=self._block_weight
            )
            if st["fallback"]:
                log.warning(
                    f"{type(self).__name__} critical_phase: weighting would cut the first-{PROTECT_EXEC_STEPS}-step "
                    f"transition exposure ({st['f_uni']:.3f} uniform -> {st['f_w']:.3f}); falling back to a uniform "
                    f"density"
                )
            # All ones (fallback / nothing to weight) streams as None: the exact sequential unweighted
            # pass, not uniform draws with replacement.
            self._window_density = None if bool((density == 1.0).all()) else density
            msg.append(
                f"critical_phase gripper_dims={gripper_dims} events/episode={n_events / block_windows.size:.2f} "
                f"scored={st['frac_scored']:.3f} mean_score={st['mean_score']:.3f} rho={st['rho']:.3f} "
                f"density min/median/max={density.min():.2f}/{np.median(density):.2f}/{density.max():.2f} "
                f"first-{PROTECT_EXEC_STEPS} exposure uniform={st['f_uni']:.3f} weighted={st['f_w']:.3f} "
                f"(as streamed, with task weights {st['f_sampled']:.3f}) fallback={st['fallback']}"
            )
        log.info(f"{type(self).__name__} sampling: " + " | ".join(msg))

    # ---- color jitter --------------------------------------------------------

    @staticmethod
    def _parse_color_jitter(config: dict[str, float] | None) -> dict[str, float] | None:
        """Normalize the config dict; None when nothing would be applied."""
        if config is None:
            return None
        amounts = {
            key: max(0.0, float(config.get(key, 0.0) or 0.0))
            for key in ("brightness", "contrast", "saturation", "gamma")
        }
        return amounts if any(v > 0.0 for v in amounts.values()) else None

    def _sample_color_jitter(self) -> dict[str, float] | None:
        """Sample one factor set per sample, shared across all frames and views."""
        if self._color_jitter is None or not self._jitter_enabled_split:
            return None

        def factor(amount: float) -> float:
            # Mirrors InternW0's _sample_factor: U(max(0, 1-amount), 1+amount).
            if amount <= 0.0:
                return 1.0
            return random.uniform(max(0.0, 1.0 - amount), 1.0 + amount)

        return {key: factor(amount) for key, amount in self._color_jitter.items()}

    @staticmethod
    def _apply_color_jitter(frames: torch.Tensor, params: dict[str, float] | None) -> torch.Tensor:
        """Apply sampled factors to ``[T,C,H,W]`` float frames in ``[0,1]``
        (:func:`~cosmos_framework.data.generator.action.color_jitter.apply_color_jitter`)."""
        return apply_color_jitter(frames, params)

    def _tile_boxes(self) -> torch.Tensor:
        """``image_tile_boxes`` of this canvas (the T stack)."""
        return t_stack_tile_boxes(*self._tile_geometry)

    # ---- video -------------------------------------------------------------

    def _fit_tile(self, frames: torch.Tensor, out_w: int, out_h: int) -> torch.Tensor:
        """Fit ``[T,C,H,W]`` into an ``out_h x out_w`` tile.

        ``stretch`` resamples straight to the tile. ``letterbox`` scales by the
        tighter of the two ratios and pads the remaining dimension symmetrically.
        When the source and tile aspects already agree (the head tile under
        ``t320``), the two modes produce the same result.
        """
        # One frame at a time, uint8 frames divided by 255 per frame (throughput patch L2): the same values as one
        # batched interpolate of the float clip, without allocating it (video_decode.resize_frames).
        if self._canvas == "stretch":
            return resize_frames(frames, (out_h, out_w))
        _, _, h, w = frames.shape
        scale = min(out_w / w, out_h / h)
        new_h, new_w = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
        resized = resize_frames(frames, (new_h, new_w))
        pad_h, pad_w = out_h - new_h, out_w - new_w
        # F.pad takes (left, right, top, bottom) for the last two dims.
        return F.pad(resized, (pad_w // 2, pad_w - pad_w // 2, pad_h // 2, pad_h - pad_h // 2), value=0.0)

    def _decode_views(self, episode: dict[str, Any], timestamps: list[float]) -> dict[str, torch.Tensor]:
        """role -> ``[T, C, H, W]`` float32 frames in [0, 1] (the decoded uint8 frames / 255)."""
        # lerobot is a heavy, optional ("train" extra) dependency; import lazily.
        from lerobot.datasets.video_utils import decode_video_frames

        return {
            role: decode_video_frames(path, query, self._tolerance_s, backend=self._video_backend)  # [T,C,H,W] in [0,1]
            for role, path, query in self._view_queries(episode, timestamps)
        }

    def _decode_views_uint8(self, episode: dict[str, Any], timestamps: list[float]) -> dict[str, torch.Tensor]:
        """:meth:`_decode_views` as the uint8 frames it divides by 255 (throughput patch L2)."""
        return {
            role: decode_video_frames_uint8(path, query, self._tolerance_s, backend=self._video_backend)
            for role, path, query in self._view_queries(episode, timestamps)
        }

    def _decode_canvas_views(self, episode: dict[str, Any], timestamps: list[float]) -> dict[str, torch.Tensor]:
        """The views :meth:`_load_video` composes: uint8 (throughput patch L2), unless ``COSMOS_UINT8_VIDEO_DECODE=0``
        or :meth:`_decode_views` was replaced (tests stub it with float frames)."""
        if os.environ.get("COSMOS_UINT8_VIDEO_DECODE", "1") != "0" and type(self)._decode_views is _FLOAT_DECODE_VIEWS:
            return self._decode_views_uint8(episode, timestamps)
        return self._decode_views(episode, timestamps)

    def _view_queries(self, episode: dict[str, Any], timestamps: list[float]) -> list[tuple[str, Path, list[float]]]:
        """``(role, video file, file timestamps)`` per view."""
        queries = []
        for role, key in _VIEW_KEYS.items():
            # v3.0 packs many episodes into one mp4; the episode's own clock starts at
            # from_timestamp inside that file.
            from_ts = float(episode.get(f"videos/{key}/from_timestamp", 0.0))
            path = self._video_path(episode, key)
            # A row past the file's last frame (a short last episode, see the module docstring) takes that frame.
            last_ts = self._last_frame_ts(path)
            queries.append((role, path, [min(from_ts + ts, last_ts) for ts in timestamps]))
        return queries

    def _last_frame_ts(self, path: Path) -> float:
        """Timestamp of a video file's last frame, ``(frames - 1) / fps``, from the decoding backend's own frame count
        and rate (the ones LeRobot's frame lookup uses), read once per file."""
        last_ts = self._last_frame_ts_cache.get(path)
        if last_ts is None:
            if self._video_backend == "pyav":
                import av

                with av.open(str(path)) as container:
                    stream = container.streams.video[0]
                    # The container's count when it has one (mp4 does), else the packets counted.
                    frames = stream.frames or sum(1 for packet in container.demux(stream) if packet.size)
                    fps = float(stream.average_rate)
            else:
                from torchcodec.decoders import VideoDecoder

                metadata = VideoDecoder(str(path), seek_mode="approximate").metadata
                frames, fps = metadata.num_frames, metadata.average_fps
            last_ts = (frames - 1) / fps
            self._last_frame_ts_cache[path] = last_ts
        return last_ts

    def _augment_views(self, frames: dict[str, torch.Tensor]) -> tuple[dict[str, torch.Tensor], float]:
        """One draw of FRED's augmentation for this clip, applied to every frame of every view, as in the RoboCasa
        GR00T loader. Returns the float views on the same [0, 1] grid and the hue factor still to apply (0.0 when the
        hue step ran here). The augmentation runs on uint8 frames, as in FRED; the decoded frames are uint8 / 255, so
        their round trip through uint8 is exact."""
        sizes = {tuple(view.shape[-2:]) for view in frames.values()}
        if len(sizes) != 1:
            raise ValueError(f"image_aug shares one crop window across the views, so they need one size; got {sizes}")
        ((height, width),) = sizes
        params = sample_cosmos_aug_params(height, width, stronger=False, moderate=True)
        do_hue = not self._image_aug_hue_on_gpu
        views = {}
        for role, view in frames.items():
            u8 = view if view.dtype == torch.uint8 else (view * 255.0).round().to(torch.uint8)
            views[role] = apply_cosmos_image_aug_train(u8, params, do_hue=do_hue).float() / 255.0
        return views, 0.0 if do_hue else float(params["hue"])

    def _load_video(
        self,
        episode: dict[str, Any],
        timestamps: list[float],
        jitter: dict[str, float] | None = None,
    ) -> tuple[torch.Tensor, float]:
        """The clip's canvas, ``[T, C, H, W]`` float in [0, 1], and the hue factor the model still applies."""
        frames = self._decode_canvas_views(episode, timestamps)  # role -> [T,C,H,W] uint8 (or float in [0,1])
        hue_left = 0.0
        if self._image_aug is not None:
            frames, hue_left = self._augment_views(frames)
        else:
            # Before the tile resize and canvas assembly, with one factor set shared by
            # every view -- InternW0's apply_to_vlm=true placement. Contrast's mean is
            # per-image, so doing this after assembly would use the canvas mean instead.
            # (No jitter, e.g. when the model applies it on the GPU: the views stay as decoded.)
            frames = {
                role: view if jitter is None else self._apply_color_jitter(to_float01(view), jitter)
                for role, view in frames.items()
            }

        top_w, top_h, wrist_w, wrist_h = self._tile_geometry
        top = self._fit_tile(frames["high"], top_w, top_h)  # [T,C,top_h,top_w]
        lw = self._fit_tile(frames["left_wrist"], wrist_w, wrist_h)
        rw = self._fit_tile(frames["right_wrist"], wrist_w, wrist_h)
        bottom = torch.cat([lw, rw], dim=-1)  # [T,C,wrist_h,2*wrist_w]
        return torch.cat([top, bottom], dim=-2), hue_left  # [T,C,top_h+wrist_h,top_w]

    # ---- sample build ------------------------------------------------------

    def __getitem__(self, idx: int) -> dict[str, Any]:
        # Resample a different valid window if a frame fails to decode (bounded retries).
        n = len(self)
        last_err: Exception | None = None
        for _attempt in range(8):
            try:
                return self._build_item(idx)
            except Exception as e:  # noqa: BLE001 — skip past undecodable frames
                last_err = e
                log.warning(f"RoboDojo: sample idx={idx} failed to load ({type(e).__name__}: {e}); resampling")
                if n > 0:
                    idx = random.randint(0, n - 1)
        raise RuntimeError(f"RoboDojo: failed to load a sample after 8 resamples; last error: {last_err}")

    def _build_item(self, idx: int) -> dict[str, Any]:
        mode = self._choose_mode()
        idx = int(idx)
        ep = int(np.searchsorted(self._valid_cum, idx, side="right"))
        prev = int(self._valid_cum[ep - 1]) if ep > 0 else 0
        ep_start = int(self._ep_starts[ep])
        start = ep_start + (idx - prev)
        episode_index = int(self._ep_vals[ep])
        episode = self._episodes[episode_index]

        ratio = self._action_video_freq_ratio
        # Video: every ratio-th frame over the video horizon; actions stay dense. Indices
        # before the episode start clamp to its first frame (replication == the
        # eval-time ring-buffer warm-up), so episode-start windows stay in distribution;
        # a video horizon past the episode end repeats its last frame. The episode end
        # comes from the window count (count - chunk_length).
        hist_frames = self._num_history_video_latents * self._video_temporal_downsample
        ep_end = ep_start + (int(self._valid_cum[ep]) - prev) + self._chunk_length
        frame_indices = clip_frame_indices(start, ep_start, ep_end, self._video_chunk_length, ratio, hist_frames)
        timestamps = [float(self._row_timestamp[j]) for j in frame_indices]
        jitter = self._sample_color_jitter()
        video, hue_left = self._load_video(episode, timestamps, None if self._image_color_jitter_on_gpu else jitter)

        # Absolute joint targets, used as stored -- no delta or rotation conversion.
        raw = self._row_action[start : start + self._chunk_length]  # [chunk, 14]
        action = torch.from_numpy(np.ascontiguousarray(raw)).float()

        task = self._tasks[int(self._row_task[start])]
        ai_caption = random.choice([p.strip() for p in task.split(" | ") if p.strip()] or [task])

        extras: dict[str, Any] = {"additional_view_description": _VIEW_DESCRIPTION}
        if self._state_prefix:
            # Current absolute joint state at the conditioning frame, prepended as one
            # clean token. ActionTransformPipeline pops "history_action", concatenates it
            # in front of the action chunk and marks it conditioning (no noise, no loss).
            # Normalized here -- _build_result only normalizes the "action" key -- with the
            # action's method against the STATE's stats, so the prefix row and the action
            # rows share one normalized space.
            cur_state = torch.from_numpy(
                np.ascontiguousarray(self._row_state[start : start + 1])
            ).float()  # [1, 14]
            extras["history_action"] = (
                cur_state
                if self.action_normalization is None
                else normalize_action(cur_state, self.action_normalization, self._load_state_norm_stats())
            )
        if ratio > 1:
            # Per-modality FPS so the sparser video clip lands at the correct real time
            # relative to the native-rate actions; needs enable_fps_modulation=True.
            extras["conditioning_fps"] = torch.tensor(self._fps / ratio, dtype=torch.float32)
            extras["conditioning_fps_action"] = torch.tensor(self._fps, dtype=torch.float32)
        if self._num_history_video_latents > 0:
            extras["num_history_video_latents"] = torch.tensor(self._num_history_video_latents, dtype=torch.long)
            extras["video_freq_ratio"] = torch.tensor(ratio, dtype=torch.long)
        if self._image_color_jitter_on_gpu:
            # Read by ActionExpertMoTModel, which jitters each tile on the GPU (all 1.0 = nothing to do).
            extras[FACTORS_KEY] = color_jitter_factors(jitter)
            extras[BOXES_KEY] = self._tile_boxes()
        if self._image_aug_hue_on_gpu:
            # Read by ActionExpertMoTModel, which applies it to this clip's frames on the GPU (0.0 = nothing to do).
            extras["image_aug_hue"] = torch.tensor(hue_left, dtype=torch.float32)
        return self._build_result(mode=mode, video=video, action=action, ai_caption=ai_caption, **extras)


# The float decode as defined here: a subclass or test that replaces ``_decode_views`` keeps its frames (L2).
_FLOAT_DECODE_VIEWS = RoboDojoLeRobotDataset._decode_views
