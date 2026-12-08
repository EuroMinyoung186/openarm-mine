# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""GR1 Tabletop (GR00T-X-Embodiment-Sim) LeRobot action dataset for Cosmos Action policy SFT.

GR1 counterpart of :class:`LiberoLeRobotDataset` / :class:`RoboCasaLeRobotDataset`.
Source data is NVIDIA's ``PhysicalAI-Robotics-GR00T-X-Embodiment-Sim`` (the same
``gr1_unified`` corpus FastWAM trains on): 24 task directories, 1000 episodes each
(24k episodes total), LeRobot ``codebase_version`` v2.0, 20 fps.

Two key differences from the LIBERO/RoboCasa recipes:

1. **Action is absolute joint position, not delta EEF.** The ``action`` column is a
   44-dim humanoid joint-position target. Following FastWAM, we drop the static
   legs (12) + neck (3) and keep the **29 active joints** in DiT4DiT order
   ``[left_arm(7), right_arm(7), left_hand(6), right_hand(6), waist(3)]`` via
   :data:`_LEROBOT_INDEX`. domain_id="gr1", raw_action_dim=29. Quantile
   normalization (``gr1_lerobot_normalization.json``) maps to ``[-1, 1]`` —
   absolute joints are fine here, no delta assumption anywhere downstream.
2. **Single camera view.** Only ``observation.images.ego_view`` (256×256) is used,
   so there is no horizontal/vertical concatenation — the decoded clip is used as-is.

On-disk layout (LeRobot v2.0), one *task* directory per "suite" under ``root``
(e.g. ``gr1_unified.PnPBottleToCabinetClose_GR1ArmsAndWaistFourierHands_1000``)::

    <task>/
        meta/info.json          # fps, data_path / video_path templates, chunks_size, features
        meta/episodes.jsonl     # {"episode_index", "tasks": [...], "length"}
        meta/modality.json      # raw 44-dim joint layout (left_arm 0:7, ..., waist 41:44)
        data/chunk-{c:03d}/episode_{episode_index:06d}.parquet
        videos/chunk-{c:03d}/{video_key}/episode_{episode_index:06d}.mp4

The ``__getitem__`` output dictionary matches the contract consumed by
:class:`~cosmos_framework.data.generator.action.transforms.ActionTransformPipeline`
(identical keys to ``LIBEROLeRobotDataset``).
"""

from __future__ import annotations

import functools
import json
import random
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset

from cosmos_framework.data.generator.action.action_normalization import load_action_stats, normalize_action
from cosmos_framework.data.generator.action.domain_utils import get_domain_id

Viewpoint = Literal["ego_view"]

# Single egocentric camera stream (256×256). No concatenation.
_EGO_VIEW_KEY = "observation.images.ego_view"

_ACTION_FEATURE = "action"  # raw 44-dim absolute joint-position target
_STATE_FEATURE = "observation.state"  # raw 44-dim absolute joint-position state
_ACTION_DIM = 29  # after _LEROBOT_INDEX selection

# Raw 44-dim → 29 active joints, DiT4DiT order [left_arm, right_arm, left_hand,
# right_hand, waist]. Drops the static legs (13:19, 35:41) + neck (19:22).
# Raw layout (meta/modality.json): left_arm 0:7, left_hand 7:13, left_leg 13:19,
# neck 19:22, right_arm 22:29, right_hand 29:35, right_leg 35:41, waist 41:44.
# Matches FastWAM configs/data/gr00t_gr1_1cam.yaml lerobot_index exactly.
_LEROBOT_INDEX = [
    0, 1, 2, 3, 4, 5, 6,            # left_arm
    22, 23, 24, 25, 26, 27, 28,    # right_arm
    7, 8, 9, 10, 11, 12,           # left_hand
    29, 30, 31, 32, 33, 34,        # right_hand
    41, 42, 43,                    # waist
]

_NORMALIZER_PATH = Path(__file__).parent.parent / "normalizer_stats/gr1_lerobot_stats.json"
_STATE_NORMALIZER_PATH = Path(__file__).parent.parent / "normalizer_stats/gr1_lerobot_state_stats.json"
# Quantiles of ``action[t] - state[start]`` (the relative targets), which concentrate
# near 0 and so need their own stats -- the absolute-joint quantiles would squash them
# into a narrow band around the normalized origin.
_RELATIVE_NORMALIZER_PATH = (
    Path(__file__).parent.parent / "normalizer_stats/gr1_lerobot_relative_stats.json"
)
_MODE_CHOICES = ("forward_dynamics", "inverse_dynamics", "policy")
_ACTION_REPRESENTATIONS = ("absolute", "relative")

_VIEW_DESCRIPTION = (
    "This is an egocentric first-person view from the humanoid robot's head camera, "
    "showing a tabletop manipulation scene with the robot's two hands."
)


class GR1LeRobotDataset(Dataset):
    """GR1 Tabletop action dataset for Cosmos Action policy SFT.

    The action layout is the native GR1 humanoid 29D absolute joint-position
    target ``[left_arm(7), right_arm(7), left_hand(6), right_hand(6), waist(3)]``,
    quantile normalized to ``[-1, 1]`` using :data:`_NORMALIZER_PATH`.

    Args:
        root: Either the parent directory holding the ``gr1_unified.*`` task
            directories, or a single task directory.
        tasks: Optional list of task directory-name substrings (e.g.
            ``["PnPBottle", "PnPCan"]``) to include. ``None`` uses every task
            directory found under ``root``.
        fps: Sampling rate for video timestamps and prompt metadata. Defaults to
            the value in each task's ``info.json`` (20 for GR1).
        chunk_length: Number of predicted action steps per sample. The sampled
            video clip has ``chunk_length + 1`` frames (one conditioning frame).
        mode: ``"joint"`` picks a random mode per sample among
            ``forward_dynamics`` / ``inverse_dynamics`` / ``policy``; otherwise a
            fixed mode string.
        viewpoint: Viewpoint tag attached to each sample (``"ego_view"``).
        tolerance_s: Video frame timestamp tolerance passed to the decoder.
        state_prefix: Prepend the current absolute joint state as a clean
            conditioning token (paper 4.2.5 state-prefixing).
        action_representation: ``"absolute"`` (default) predicts the native
            absolute joint target. ``"relative"`` predicts
            ``action[t] - state[start]`` -- the joint displacement from the
            conditioning frame's state -- normalized with
            :data:`_RELATIVE_NORMALIZER_PATH`. Eval must add the same reference
            state back after denormalizing. Independent of ``state_prefix``:
            this changes the *target*, state-prefixing changes the *input*.
    """

    def __init__(
        self,
        root: str,
        tasks: list[str] | None = None,
        fps: float | None = None,
        chunk_length: int = 16,
        action_video_freq_ratio: int = 1,
        mode: str = "policy",
        viewpoint: Viewpoint = "ego_view",
        tolerance_s: float = 2e-2,
        state_prefix: bool = False,
        action_representation: str = "absolute",
        num_history_video_latents: int = 0,
        strict_history_video_latents: int = 0,
        video_temporal_downsample: int = 4,
    ) -> None:
        super().__init__()
        if viewpoint != "ego_view":
            raise NotImplementedError("GR1LeRobotDataset only supports the single ego_view.")

        self._chunk_length = int(chunk_length)
        # Clean VIDEO history latents prepended BEFORE the conditioning frame (opt-in,
        # default 0 = paper behavior). Each extra clean latent extends the observed window
        # back by ``video_temporal_downsample`` strided frames so the model conditions on
        # H past latents + the current frame and only denoises the future latent(s). The
        # action stream is UNCHANGED (state-prefix + future actions); alignment is restored
        # downstream by shifting action_start_frame_offset (see build_sequence_plan_from_mode).
        self._num_history_video_latents = int(num_history_video_latents)
        if self._num_history_video_latents < 0:
            raise ValueError(
                f"num_history_video_latents must be >= 0, got {num_history_video_latents}"
            )
        # STRICT-history clean latents (opt-in, default 0). Unlike num_history_video_latents
        # -- which extends ONE causal-VAE clip backward so the conditioning ("now") latent
        # is a blurred tcf-frame group and the 1:1 sharp slot is spent on the OLDEST frame --
        # strict-history encodes TWO separate clips so that "now" gets BOTH a clean sharp
        # 1:1 latent AND a blurred recent-past latent, while the future latents are encoded
        # conditioned on the sharp present (clip B). This holds the sharp-now+future latents
        # IDENTICAL whether or not history is added, making it a clean single-variable
        # ablation of history's effect (see memory libero-sharp-current-latent-design):
        #   clip A = [start - S*tcf*ratio .. start] (stride ratio) -> causal VAE gives
        #            (S+1) latents [enc(oldest) 1:1, S blurred latents]; the leading 1:1
        #            latent is DROPPED downstream (model forward), keeping S blurred-now latents.
        #   clip B = [start .. start + chunk] (stride ratio) -> [sharp-now 1:1, future...].
        # DiT vision sequence = [S blurred-now (clean), sharp-now (clean), future (noised)].
        # Downstream packing/mRoPE/condition-mask are UNCHANGED: this contributes
        # (S + 1) leading clean latents exactly like num_history_video_latents would, so the
        # condition prefix and action mRoPE offset reuse the same math (transforms.py).
        # Mutually exclusive with num_history_video_latents.
        self._strict_history_video_latents = int(strict_history_video_latents)
        if self._strict_history_video_latents < 0:
            raise ValueError(
                f"strict_history_video_latents must be >= 0, got {strict_history_video_latents}"
            )
        if self._strict_history_video_latents > 0 and self._num_history_video_latents > 0:
            raise ValueError(
                "strict_history_video_latents and num_history_video_latents are mutually "
                "exclusive (both prepend clean leading latents in incompatible ways)."
            )
        # Causal-VAE temporal compression factor; used to size the history window (each
        # history latent = ``tcf`` strided frames) and emitted so the transform can shift
        # the action mRoPE offset by num_history_video_latents * tcf * ratio.
        self._video_temporal_downsample = int(video_temporal_downsample)
        # Temporal stride applied to the VIDEO only (FastWAM / DiT4DiT
        # ``action_video_freq_ratio``): over the fixed ``chunk_length``-step window,
        # take every Nth frame; ALL chunk_length actions are kept at native rate. The
        # conditioning frame (idx 0) is always kept. This shrinks the future-latent
        # count while keeping full-rate action supervision; alignment is restored by
        # per-modality FPS -- __getitem__ emits conditioning_fps = fps/N (vision) and
        # conditioning_fps_action = fps, the keys the model sources. ratio=1 = no downsample.
        # Require ``chunk_length % ratio == 0`` so the window's last frame stays aligned
        # and the frame count ``chunk_length // ratio + 1`` lands on a clean causal-VAE
        # latent boundary.
        self._action_video_freq_ratio = int(action_video_freq_ratio)
        if self._action_video_freq_ratio < 1:
            raise ValueError(f"action_video_freq_ratio must be >= 1, got {action_video_freq_ratio}")
        if self._chunk_length % self._action_video_freq_ratio != 0:
            raise ValueError(
                f"chunk_length ({self._chunk_length}) must be divisible by "
                f"action_video_freq_ratio ({self._action_video_freq_ratio})."
            )
        self._mode = mode
        self._viewpoint = viewpoint
        self._tolerance_s = float(tolerance_s)
        self._domain_id = get_domain_id("gr1")
        self._norm_stats: dict[str, torch.Tensor] | None = None
        # State-prefixing: prepend current absolute joint state as a clean conditioning token.
        self._state_prefix = bool(state_prefix)
        self._state_norm_stats: dict[str, torch.Tensor] | None = None
        # Action target space. "relative" subtracts the conditioning frame's state from
        # every action step, so the model predicts joint displacement instead of the
        # absolute target; the reference frame matches state-prefixing's ``states[start]``
        # (and RLDX-1's "last state as reference"). Orthogonal to ``state_prefix``.
        if action_representation not in _ACTION_REPRESENTATIONS:
            raise ValueError(
                f"action_representation must be one of {_ACTION_REPRESENTATIONS}, "
                f"got {action_representation!r}"
            )
        self._action_representation = action_representation
        self._index_sel = np.asarray(_LEROBOT_INDEX, dtype=np.int64)

        # Sharding (set by the dataloader / iterable adapter when present).
        self.shard_world_size: int = 1
        self.shard_rank: int = 0

        self._task_roots = self._discover_tasks(Path(root), tasks)
        if not self._task_roots:
            raise FileNotFoundError(f"No GR1 LeRobot task directories found under {root!r} (filter={tasks!r}).")

        self._infos: list[dict[str, Any]] = []
        self._fps_per_task: list[float] = []
        # Flat window index across all tasks: (task_idx, episode_index, start_frame).
        self._index: list[tuple[int, int, int]] = []
        # Per (task_idx, episode_index): task strings.
        self._tasks: dict[tuple[int, int], list[str]] = {}

        for task_idx, task_root in enumerate(self._task_roots):
            info = json.loads((task_root / "meta" / "info.json").read_text())
            self._infos.append(info)
            self._fps_per_task.append(float(fps) if fps is not None else float(info["fps"]))
            for row in self._read_jsonl(task_root / "meta" / "episodes.jsonl"):
                ep = int(row["episode_index"])
                length = int(row["length"])
                self._tasks[(task_idx, ep)] = list(row.get("tasks", []))
                # Need chunk_length + 1 frames starting at `start`.
                for start in range(0, max(0, length - self._chunk_length)):
                    self._index.append((task_idx, ep, start))

        self._fps = self._fps_per_task[0]

    # ------------------------------------------------------------------
    # Discovery / IO helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _discover_tasks(root: Path, tasks: list[str] | None) -> list[Path]:
        if (root / "meta" / "info.json").exists():
            return [root]  # root is itself a single task directory
        found = sorted(p for p in root.glob("gr1_unified.*") if (p / "meta" / "info.json").exists())
        if tasks is not None:
            found = [p for p in found if any(s in p.name for s in tasks)]
        return found

    @staticmethod
    def _read_jsonl(path: Path) -> list[dict[str, Any]]:
        with path.open("r") as f:
            return [json.loads(line) for line in f if line.strip()]

    def _episode_chunk(self, task_idx: int, episode_index: int) -> int:
        chunks_size = int(self._infos[task_idx].get("chunks_size", 1000))
        return episode_index // max(1, chunks_size)

    def _episode_parquet(self, task_idx: int, episode_index: int) -> Path:
        info = self._infos[task_idx]
        rel = info["data_path"].format(
            episode_chunk=self._episode_chunk(task_idx, episode_index), episode_index=episode_index
        )
        return self._task_roots[task_idx] / rel

    def _video_path(self, task_idx: int, episode_index: int, video_key: str) -> Path:
        info = self._infos[task_idx]
        rel = info["video_path"].format(
            episode_chunk=self._episode_chunk(task_idx, episode_index),
            episode_index=episode_index,
            video_key=video_key,
        )
        return self._task_roots[task_idx] / rel

    @functools.lru_cache(maxsize=256)
    def _load_episode_actions(self, task_idx: int, episode_index: int) -> np.ndarray:
        """Per-frame 29D absolute joint-position target (44D → 29 active joints)."""
        path = self._episode_parquet(task_idx, episode_index)
        table = pq.read_table(path, columns=[_ACTION_FEATURE])
        raw = np.stack(table.to_pandas()[_ACTION_FEATURE].values).astype(np.float32)  # [N,44]
        return raw[:, self._index_sel]  # [N,29]

    @functools.lru_cache(maxsize=256)
    def _load_episode_states(self, task_idx: int, episode_index: int) -> np.ndarray:
        """Per-frame 29D absolute joint-position state (same joints as action)."""
        path = self._episode_parquet(task_idx, episode_index)
        table = pq.read_table(path, columns=[_STATE_FEATURE])
        raw = np.stack(table.to_pandas()[_STATE_FEATURE].values).astype(np.float32)  # [N,44]
        return raw[:, self._index_sel]  # [N,29]

    def _load_state_norm_stats(self) -> dict[str, torch.Tensor]:
        if self._state_norm_stats is None:
            self._state_norm_stats = {
                key: torch.from_numpy(value).float()
                for key, value in load_action_stats(str(_STATE_NORMALIZER_PATH)).items()
            }
        return self._state_norm_stats

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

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
        return _ACTION_DIM

    def _choose_mode(self) -> str:
        if self._mode == "joint":
            return random.choice(_MODE_CHOICES)
        return self._mode

    # ------------------------------------------------------------------
    # Dataset protocol
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._index)

    def get_shuffle_blocks(self) -> list[tuple[int, int]]:
        """Per-episode ``(start, length)`` flat-index blocks for
        ``ActionIterableShuffleDataset`` (shuffle block ORDER + shard across
        ranks, sequential within a block). ``self._index`` is built one episode
        at a time, so each episode's windows are a contiguous run."""
        blocks: list[tuple[int, int]] = []
        prev_key: tuple[int, int] | None = None
        start = 0
        for i, (task_idx, ep, _f) in enumerate(self._index):
            key = (task_idx, ep)
            if prev_key is None:
                prev_key = key
            elif key != prev_key:
                blocks.append((start, i - start))
                prev_key = key
                start = i
        if prev_key is not None and len(self._index) > start:
            blocks.append((start, len(self._index) - start))
        return blocks

    def __getitem__(self, idx: int) -> dict[str, Any]:
        mode = self._choose_mode()
        task_idx, episode_index, start = self._index[int(idx)]
        fps = self._fps_per_task[task_idx]

        # Frame window: chunk_length + 1 observation frames, chunk_length actions.
        # With action_video_freq_ratio > 1 ONLY the VIDEO is subsampled by the stride
        # (FastWAM / DiT4DiT style); ALL chunk_length actions are kept at native rate.
        # E.g. chunk_length=16, ratio=2 -> video frames [start, start+2, .., start+16]
        # (9 frames, 3 latents) while still predicting all 16 actions. The action<->video
        # temporal alignment is then handled by per-modality FPS -- the emitted
        # conditioning_fps (= fps/ratio, vision) and conditioning_fps_action (= fps) --
        # NOT by matching token counts. ratio=1 keeps the dense window.
        ratio = self._action_video_freq_ratio
        tcf = self._video_temporal_downsample
        strict_video_a = None
        if self._strict_history_video_latents > 0:
            # STRICT history: TWO clips. clip B = sharp-now + future (== H=0 baseline
            # window, so it is IDENTICAL whether or not strict history is on). clip A =
            # history window ending at the current frame; S*tcf+1 strided frames so the
            # causal VAE emits (S+1) latents [enc(oldest) 1:1, S blurred-now latents]; the
            # leading 1:1 latent is dropped downstream (model forward). Negative indices
            # clamp to 0 (first-frame replication), matching the non-strict history warm-up.
            S = self._strict_history_video_latents
            frame_indexes = [max(i, 0) for i in range(start, start + self._chunk_length + 1, ratio)]
            a_start = start - S * tcf * ratio
            frame_indexes_a = [max(i, 0) for i in range(a_start, start + 1, ratio)]
            video = self._load_ego_video(task_idx, episode_index, frame_indexes, fps)
            video_a = self._load_ego_video(task_idx, episode_index, frame_indexes_a, fps)
            strict_video_a = (video_a * 255.0).clamp(0.0, 255.0).to(torch.uint8).permute(1, 0, 2, 3)  # [C,T,H,W]
        else:
            # Clean history latents (opt-in) prepend ``H * tcf`` strided frames BEFORE the
            # conditioning frame at ``start``. Negative indices are clamped to 0 = first-frame
            # replication (identical to the eval-time ring-buffer warm-up), so episode-start
            # windows degrade gracefully and train/eval see the same padding distribution.
            # H=0 (default) reduces to the original [start, .., start+chunk] window.
            hist_frames = self._num_history_video_latents * tcf
            window_start = start - hist_frames * ratio
            frame_indexes = [max(i, 0) for i in range(window_start, start + self._chunk_length + 1, ratio)]
            video = self._load_ego_video(task_idx, episode_index, frame_indexes, fps)

        actions = self._load_episode_actions(task_idx, episode_index)
        raw_action = torch.from_numpy(actions[start : start + self._chunk_length]).float()  # [T,29]
        if self._action_representation == "relative":
            # Displacement from the conditioning frame's state -- the same reference the
            # state-prefix token uses, so eval can reconstruct with `pred + state[start]`.
            states = self._load_episode_states(task_idx, episode_index)
            raw_action = raw_action - torch.from_numpy(states[start]).float()  # [T,29] - [29]
        normalized_action = normalize_action(raw_action, "quantile", self._load_norm_stats())

        tasks = self._tasks.get((task_idx, episode_index)) or [""]
        ai_caption = random.choice(tasks)

        formatted_video = (video * 255.0).clamp(0.0, 255.0).to(torch.uint8).permute(1, 0, 2, 3)  # [C,T,H,W]
        sample = {
            "ai_caption": ai_caption,
            "video": formatted_video,
            "action": normalized_action,
            # Native rate; overridden below (with conditioning_fps_action) when ratio > 1.
            "conditioning_fps": torch.tensor(fps, dtype=torch.long),
            # Stride by which the VIDEO (only) was subsampled. Consumed by
            # ActionTransformPipeline for the history mRoPE offset (it pops the key, so the
            # model never sees it) -- real-time alignment is carried by the conditioning_fps
            # / conditioning_fps_action pair instead. ratio=1 => no change (paper behavior).
            "video_freq_ratio": torch.tensor(ratio, dtype=torch.long),
            # Number of clean VIDEO history latents prepended before the conditioning
            # frame (0 = paper behavior). Consumed by ActionTransformPipeline to mark the
            # leading latents clean and shift the action mRoPE offset; popped there so it
            # never reaches collate/model.
            "num_history_video_latents": torch.tensor(
                self._num_history_video_latents, dtype=torch.long
            ),
            # STRICT video history (0 = off). Consumed by ActionTransformPipeline (folds
            # into the clean-latent prefix + action mRoPE offset, same math as history) and
            # by the model forward (which encodes the paired "strict_history_video" clip,
            # drops its leading 1:1 latent, and prepends the S blurred-now latents).
            "strict_history_video_latents": torch.tensor(
                self._strict_history_video_latents, dtype=torch.long
            ),
            "mode": mode,
            "domain_id": torch.tensor(self._domain_id, dtype=torch.long),
            "viewpoint": self._viewpoint,
            "idle_frames": torch.tensor(0, dtype=torch.long),
            "additional_view_description": _VIEW_DESCRIPTION,
        }
        if strict_video_a is not None:
            # Paired history clip [C,T,H,W] (uint8); resized/padded alongside "video" by
            # VideoResize, then encoded in the model forward. Kept as a per-sample list by
            # custom_collate_fn (see joint_dataloader.py list_collate_keys).
            sample["strict_history_video"] = strict_video_a
        if self._state_prefix:
            # Current absolute joint state at the conditioning frame, prepended as a
            # clean token. ActionTransformPipeline pops "history_action", prepends it,
            # and marks it as conditioning (no noise, excluded from loss).
            states = self._load_episode_states(task_idx, episode_index)
            cur_state = torch.from_numpy(states[start : start + 1]).float()  # [1,29]
            sample["history_action"] = normalize_action(
                cur_state, "quantile", self._load_state_norm_stats()
            )
        if ratio > 1:
            # Per-modality FPS so the sparser video clip lands at the correct real time
            # relative to the native-rate actions: the packer scales mRoPE temporal IDs by
            # 1/fps (needs enable_fps_modulation=True), so a subsampled video must report
            # fps/ratio. These two keys are what the model actually sources
            # (omni_mot_model: conditioning_fps / conditioning_fps_action) -- the
            # "video_freq_ratio" key below does NOT reach it (transforms.py pops it for the
            # history mRoPE offset). conditioning_fps here overrides the native value set
            # above. Mirrors LIBERO / RoboCasa.
            sample["conditioning_fps"] = torch.tensor(fps / ratio, dtype=torch.float32)
            sample["conditioning_fps_action"] = torch.tensor(fps, dtype=torch.float32)
        return sample

    def _load_ego_video(
        self,
        task_idx: int,
        episode_index: int,
        frame_indexes: list[int],
        fps: float,
    ) -> torch.Tensor:
        # lerobot is a heavy, optional ("train" extra) dependency; import lazily.
        from lerobot.datasets.video_utils import decode_video_frames

        timestamps = [i / fps for i in frame_indexes]
        return decode_video_frames(
            self._video_path(task_idx, episode_index, _EGO_VIEW_KEY), timestamps, self._tolerance_s
        )  # [T,C,H,W]

    def _load_norm_stats(self) -> dict[str, torch.Tensor]:
        if self._norm_stats is not None:
            return self._norm_stats
        path = (
            _RELATIVE_NORMALIZER_PATH
            if self._action_representation == "relative"
            else _NORMALIZER_PATH
        )
        self._norm_stats = {
            key: torch.from_numpy(value).float() for key, value in load_action_stats(str(path)).items()
        }
        return self._norm_stats
