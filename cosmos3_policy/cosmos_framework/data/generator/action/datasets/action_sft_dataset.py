# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Map-style action SFT dataset: ``DROIDLeRobotDataset`` → ``ActionTransformPipeline``.

The base ``DROIDLeRobotDataset.__getitem__`` returns the raw sample
(``video``/``action``/``ai_caption``/``viewpoint``/``mode``/``domain_id``/
``idle_frames``). The model expects each sample to be passed through
``ActionTransformPipeline`` (spatial resize/pad, text tokenization, action
padding to ``max_action_dim``, and ``sequence_plan`` construction). This thin
wrapper composes the two so the experiment can hand a single map-style dataset
to ``RankPartitionedDataLoader`` (mirroring how the vision recipe uses
``get_sft_dataset``).
"""

from __future__ import annotations

import itertools
import os
from typing import Any

from torch.utils.data import Dataset, IterableDataset, get_worker_info

from cosmos_framework.data.generator.action.critical_phase import epoch_block_indices
from cosmos_framework.data.generator.action.datasets.droid_lerobot_dataset import (
    DROIDLeRobotDataset,
)
import json
from pathlib import Path

from cosmos_framework.data.generator.action.datasets.dexjoco_lerobot_dataset import (
    DexJoCoLeRobotDataset,
)
from cosmos_framework.data.generator.action.datasets.gr1_lerobot_dataset import (
    GR1LeRobotDataset,
)
from cosmos_framework.data.generator.action.datasets.libero_lerobot_dataset import (
    LIBEROLeRobotDataset,
    LiberoLeRobotV21Dataset,
)
from cosmos_framework.data.generator.action.datasets.robocasa_gr00t_lerobot_dataset import (
    RoboCasaGr00tLeRobotDataset,
)
from cosmos_framework.data.generator.action.datasets.robodojo_lerobot_dataset import (
    RoboDojoLeRobotDataset,
)
from cosmos_framework.data.generator.action.datasets.robotwin_lerobot_dataset import (
    RoboTwinLeRobotDataset,
)
from cosmos_framework.data.generator.action.transforms import ActionTransformPipeline
from cosmos_framework.utils import log


class ActionSFTDataset(Dataset):
    """Wraps a map-style action dataset and applies ``ActionTransformPipeline`` per sample."""

    def __init__(self, dataset: Dataset, transform: ActionTransformPipeline, resolution: str | int | None):
        super().__init__()
        self._dataset = dataset
        self._transform = transform
        self._resolution = resolution

    def __len__(self) -> int:
        return len(self._dataset)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self._transform(self._dataset[idx], self._resolution)

    def get_shuffle_blocks(self):
        """Delegate to the inner DROIDLeRobotDataset (per-episode/segment flat-index blocks)."""
        return self._dataset.get_shuffle_blocks()

    def get_block_weights(self):
        """Per-block repeat weights of the inner dataset (task balance), or None."""
        return _optional(self._dataset, "get_block_weights")

    def get_window_density(self):
        """Per-window sampling density of the inner dataset (critical phase), or None."""
        return _optional(self._dataset, "get_window_density")


def _optional(obj: Any, method: str) -> Any:
    """``obj.method()`` when ``obj`` has it, else None (datasets without sampling weights)."""
    fn = getattr(obj, method, None)
    return fn() if fn is not None else None


class ActionIterableShuffleDataset(IterableDataset):
    """Streaming view of a map-style ``ActionSFTDataset``.

    Each ``(rank, worker)`` is assigned a DISJOINT subset of episodes (sharded over
    ``shard_world_size * num_workers``), shuffles its episode ORDER, and streams the
    windows WITHIN each episode sequentially -> within-rank batch diversity (the N
    workers of a rank stream N different episodes) AND cross-rank diversity, while
    keeping reads sequential (I/O locality + COW; no RandomSampler random-access OOM).
    Re-shuffles each epoch and streams indefinitely (the trainer stops at ``max_iter``).

    When the dataset exposes ``get_block_weights()`` / ``get_window_density()`` (the RoboDojo loader's
    ``task_balance`` / ``critical_phase``), each block is streamed ``floor(w) + Bernoulli(frac(w))`` times (``w`` =
    block weight x the block's mean density) and its windows are drawn from the density instead of in order, so a
    window's expected draws are weight x density; with both None the stream is the unweighted one index for index
    (:func:`~cosmos_framework.data.generator.action.critical_phase.epoch_block_indices`). The resume salt below
    applies to either: it shifts the seed of the permutation and of those draws.

    ``shard_world_size`` / ``shard_rank`` are set by ``RankPartitionedDataLoader``.

    ``episode_streams`` decouples the number of episode streams per rank from the number of loader workers. Unset, each
    worker is one stream, as before. Set to S, the rank's episodes are sharded over S streams exactly as S workers would
    shard them, and the loader's round-robin over its workers yields the round-robin over the S streams: position i of
    the rank's sample sequence is the ``i // S``-th window of stream ``i % S``, and worker w yields the positions
    ``i % num_workers == w``. So 8 workers with ``episode_streams=20`` give the samples, and the per-batch episode mix,
    of 20 workers, instead of two adjacent windows of one episode per worker in each 16-sample batch.
    """

    def __init__(self, dataset: "ActionSFTDataset", seed: int = 42, episode_streams: int | None = None):
        super().__init__()
        self._dataset = dataset
        self._seed = int(seed)
        self._episode_streams = int(episode_streams) if episode_streams else None
        self.shard_world_size = 1
        self.shard_rank = 0

    def __len__(self) -> int:  # informational only; iteration is infinite
        return len(self._dataset)

    def __iter__(self):
        import torch

        blocks = self._dataset.get_shuffle_blocks()
        weights = _optional(self._dataset, "get_block_weights")
        density = _optional(self._dataset, "get_window_density")
        wi = get_worker_info()
        wid = wi.id if wi is not None else 0
        nw = wi.num_workers if wi is not None else 1
        n_streams = self._episode_streams or nw
        total_shards = max(1, int(self.shard_world_size) * n_streams)
        # A resumed launch (VWAM_RESUME_ITER = the checkpoint's iteration, set by examples/_vwam_robocasa.sh and
        # examples/_vwam_robodojo.sh) streams a fresh episode order and fresh augmentation draws instead of replaying
        # the start of the stream: the trainer does not restore the data stream, and the workers are forked before the
        # checkpoint is read. Unset or 0 (a fresh start, or any other launcher): exactly the stream as before. The
        # worker RNG is reseeded only inside a loader worker, never in the training process.
        resume_salt = int(os.environ.get("VWAM_RESUME_ITER", "0") or 0)
        seed = self._seed + 1_000_003 * resume_salt
        if resume_salt and wi is not None:
            import random

            import numpy as np

            worker_seed = (torch.initial_seed() + 7_919 * resume_salt) % (2**63)
            torch.manual_seed(worker_seed)
            random.seed(worker_seed)
            np.random.seed(worker_seed % (2**32))
        streams: dict[int, list] = {}  # stream -> [its flat-index iterator, windows of it taken so far]
        pos = wid
        while True:
            s, n = pos % n_streams, pos // n_streams
            st = streams.setdefault(
                s,
                [
                    self._stream_indices(
                        blocks, int(self.shard_rank) * n_streams + s, total_shards, seed, weights, density
                    ),
                    0,
                ],
            )
            # Skip the windows of this stream that the other workers yield (none when each worker is one stream).
            idx = next(itertools.islice(st[0], n - st[1], None))
            st[1] = n + 1
            yield self._dataset[idx]
            pos += nw

    @staticmethod
    def _stream_indices(blocks, global_shard: int, total_shards: int, seed: int, weights=None, density=None):
        """Flat indices of one episode stream: its shard of each epoch's episode permutation, windows in order, or
        drawn from the block weights / window density when the dataset has them
        (``critical_phase.epoch_block_indices``)."""
        epoch = 0
        while True:
            # The permutation (and the weighted draws) come from seed + epoch alone: the same in every (rank, stream),
            # each of which takes its own shard of it, so the shards are disjoint.
            yield from epoch_block_indices(blocks, seed, epoch, global_shard, total_shards, weights, density)
            epoch += 1


def get_action_droid_sft_dataset(
    *,
    root: str,
    fps: float = 15.0,
    chunk_length: int = 32,
    action_space: str = "joint_pos",
    mode: str = "policy",
    use_state: bool = True,
    action_normalization: str | None = None,
    viewpoint: str = "concat_view",
    use_image_augmentation: bool = False,
    use_filter_dict: bool = False,
    filter_dict_path: str | None = None,
    resolution: str | int = "256",
    max_action_dim: int = 64,
    tokenizer_config: dict | None = None,
    cfg_dropout_rate: float = 0.1,
    append_viewpoint_info: bool = True,
    append_duration_fps_timestamps: bool = True,
    append_resolution_info: bool = True,
    append_idle_frames: bool = False,
    format_prompt_as_json: bool = False,
    iterable_shuffle: bool = False,
    episode_shuffle_seed: int = 42,
    use_success_only: bool = True,
) -> Dataset:
    """Build the DROID action SFT dataset: ``action_space='joint_pos'`` (8D) +
    ``use_state`` (raw/un-normalized), concat_view, chunk_length 32.

    Reads ``root`` (a merged/versioned DROID LeRobot root) as a single flat
    dataset; ``use_success_only=True`` filters to the ``success/`` split."""
    shard_kwargs = dict(
        fps=fps,
        chunk_length=chunk_length,
        viewpoint=viewpoint,
        action_space=action_space,
        mode=mode,
        use_state=use_state,
        action_normalization=action_normalization,
        use_image_augmentation=use_image_augmentation,  # i4: bundles random-crop+resize+ColorJitter
        use_filter_dict=use_filter_dict,
        filter_dict_path=filter_dict_path,
        use_success_only=use_success_only,
    )
    dataset: Dataset = DROIDLeRobotDataset(root=root, **shard_kwargs)
    transform = ActionTransformPipeline(
        tokenizer_config=tokenizer_config,
        cfg_dropout_rate=cfg_dropout_rate,
        max_action_dim=max_action_dim,
        append_viewpoint_info=append_viewpoint_info,
        append_duration_fps_timestamps=append_duration_fps_timestamps,
        append_resolution_info=append_resolution_info,
        append_idle_frames=append_idle_frames,
        format_prompt_as_json=format_prompt_as_json,
    )
    sft = ActionSFTDataset(dataset, transform, resolution)
    if iterable_shuffle:
        return ActionIterableShuffleDataset(sft, seed=episode_shuffle_seed)
    return sft


def get_action_libero_sft_dataset(
    *,
    root: str,
    fps: float = 20.0,
    chunk_length: int = 16,
    image_size: int = 256,
    mode: str = "policy",
    camera_mode: str = "concat_view",
    action_space: str = "frame_wise_relative",
    rotation_space: str = "6d",
    pose_coordinate_frame: str = "native",
    action_normalization: str | None = "quantile_rot",
    action_stats_path: str | None = None,
    split: str = "train",
    val_ratio: float = 0.01,
    seed: int = 0,
    action_video_freq_ratio: int = 1,
    num_history_video_latents: int = 0,
    strict_history_video_latents: int = 0,
    resolution: str | int | None = None,
    max_action_dim: int = 64,
    tokenizer_config: dict | None = None,
    cfg_dropout_rate: float = 0.1,
    append_viewpoint_info: bool = True,
    append_duration_fps_timestamps: bool = True,
    append_resolution_info: bool = True,
    append_idle_frames: bool = True,
    format_prompt_as_json: bool = False,
    iterable_shuffle: bool = False,
    episode_shuffle_seed: int = 42,
) -> Dataset:
    """Build the LIBERO action-policy SFT dataset (GA reproduction defaults).

    Feeds ``LIBEROLeRobotDataset`` (frame-wise-relative rot6d actions,
    ``quantile_rot``-normalized, concat_view third-person + wrist at 256x256 each
    → 256x512) through ``ActionTransformPipeline``. ``root`` is a LOCAL LeRobot dir
    (read parquet + video directly); pre-sync the HF dataset once, e.g.
    ``hf download lerobot/libero_10 --repo-type dataset --local-dir <root>``. Point
    ``root`` at libero_10 alone. The
    dataset is FPS-agnostic (decodes at real frame timestamps); ``fps`` is metadata
    for ``conditioning_fps`` / prompt duration.
    """
    # Resolve the suite dir: the recipe builds ${LIBERO_ROOT}/<suite> (v3 naming, e.g.
    # libero_10), but the older v2.x LIBERO conversions suffix the dir (libero_10_no_noops_
    # lerobot / libero_10_lerobot). Fall back to those so existing data works unchanged.
    if not (Path(root) / "meta" / "info.json").exists():
        for _suffix in ("_no_noops_lerobot", "_lerobot"):
            if (Path(str(root) + _suffix) / "meta" / "info.json").exists():
                root = str(root) + _suffix
                break

    # Auto-select the reader by on-disk LeRobot layout: v3.0 = aggregated file-*.parquet
    # (LIBEROLeRobotDataset); v2.x = one parquet+mp4 per episode (LiberoLeRobotV21Dataset).
    # Both take identical kwargs and produce the identical sample contract.
    _info = json.loads((Path(root) / "meta" / "info.json").read_text())
    _major = int(str(_info.get("codebase_version", "v3.0")).lstrip("vV").split(".")[0] or 3)
    _libero_cls = LIBEROLeRobotDataset if _major >= 3 else LiberoLeRobotV21Dataset
    dataset = _libero_cls(
        root=root,
        image_size=image_size,
        chunk_length=chunk_length,
        fps=fps,
        mode=mode,
        split=split,
        val_ratio=val_ratio,
        seed=seed,
        camera_mode=camera_mode,
        action_space=action_space,
        rotation_space=rotation_space,
        pose_coordinate_frame=pose_coordinate_frame,
        action_normalization=action_normalization,
        action_stats_path=action_stats_path,
        action_video_freq_ratio=action_video_freq_ratio,
        num_history_video_latents=num_history_video_latents,
        strict_history_video_latents=strict_history_video_latents,
    )
    transform = ActionTransformPipeline(
        tokenizer_config=tokenizer_config,
        cfg_dropout_rate=cfg_dropout_rate,
        max_action_dim=max_action_dim,
        append_viewpoint_info=append_viewpoint_info,
        append_duration_fps_timestamps=append_duration_fps_timestamps,
        append_resolution_info=append_resolution_info,
        append_idle_frames=append_idle_frames,
        format_prompt_as_json=format_prompt_as_json,
    )
    sft = ActionSFTDataset(dataset, transform, resolution)
    if iterable_shuffle:
        return ActionIterableShuffleDataset(sft, seed=episode_shuffle_seed)
    return sft


def get_action_gr1_sft_dataset(
    *,
    root: str,
    tasks: list[str] | None = None,
    fps: float | None = None,
    chunk_length: int = 16,
    mode: str = "policy",
    viewpoint: str = "ego_view",
    state_prefix: bool = False,
    action_representation: str = "absolute",
    action_video_freq_ratio: int = 1,
    num_history_video_latents: int = 0,
    strict_history_video_latents: int = 0,
    resolution: str | int | None = None,
    max_action_dim: int = 64,
    tokenizer_config: dict | None = None,
    cfg_dropout_rate: float = 0.1,
    append_viewpoint_info: bool = True,
    append_duration_fps_timestamps: bool = True,
    append_resolution_info: bool = True,
    append_idle_frames: bool = True,
    format_prompt_as_json: bool = False,
    iterable_shuffle: bool = False,
    episode_shuffle_seed: int = 42,
) -> Dataset:
    """Build the GR1 humanoid tabletop action-policy SFT dataset.

    Feeds ``GR1LeRobotDataset`` (29D absolute joint-position actions sliced from the
    raw 44D humanoid target, quantile-normalized to [-1, 1], single 256x256 ego_view
    camera) through ``ActionTransformPipeline`` — the same composition as
    ``get_action_libero_sft_dataset``, so the recipe hands one map-style dataset to
    ``RankPartitionedDataLoader``.

    ``root`` is the GR00T-X-Embodiment-Sim parent dir; ``tasks`` selects suite subdirs
    (None = all). The data ships as LeRobot v2.0 (one parquet + mp4 per episode), which
    ``GR1LeRobotDataset`` reads directly, so unlike LIBERO — which spans v2.x and v3 —
    no reader dispatch on ``codebase_version`` is needed.
    """
    dataset = GR1LeRobotDataset(
        root=root,
        tasks=tasks,
        fps=fps,
        chunk_length=chunk_length,
        mode=mode,
        viewpoint=viewpoint,
        state_prefix=state_prefix,
        action_representation=action_representation,
        action_video_freq_ratio=action_video_freq_ratio,
        num_history_video_latents=num_history_video_latents,
        strict_history_video_latents=strict_history_video_latents,
    )
    transform = ActionTransformPipeline(
        tokenizer_config=tokenizer_config,
        cfg_dropout_rate=cfg_dropout_rate,
        max_action_dim=max_action_dim,
        append_viewpoint_info=append_viewpoint_info,
        append_duration_fps_timestamps=append_duration_fps_timestamps,
        append_resolution_info=append_resolution_info,
        append_idle_frames=append_idle_frames,
        format_prompt_as_json=format_prompt_as_json,
    )
    sft = ActionSFTDataset(dataset, transform, resolution)
    if iterable_shuffle:
        return ActionIterableShuffleDataset(sft, seed=episode_shuffle_seed)
    return sft


def get_action_robocasa_gr00t_sft_dataset(
    *,
    root: str,
    fps: float | None = None,
    chunk_length: int = 16,
    action_video_freq_ratio: int = 1,
    mode: str = "policy",
    viewpoint: str = "concat_view",
    action_normalization: str | None = "meanstd",
    resolution: str | int | None = "256",
    max_action_dim: int = 64,
    tokenizer_config: dict | None = None,
    cfg_dropout_rate: float = 0.1,
    append_viewpoint_info: bool = True,
    append_duration_fps_timestamps: bool = True,
    append_resolution_info: bool = True,
    append_idle_frames: bool = True,
    format_prompt_as_json: bool = False,
    iterable_shuffle: bool = False,
    episode_shuffle_seed: int = 42,
    num_history_video_latents: int = 0,
    video_temporal_downsample: int = 4,
    image_aug: str | None = None,
    image_aug_hue_on_gpu: bool = False,
) -> Dataset:
    """Build the RoboCasa GR00T-LeRobot v2.0 (``robocasa_mg_gr00t_300``) SFT dataset.

    Feeds ``RoboCasaGr00tLeRobotDataset`` (12D per-step delta actions, meanstd-normalized,
    three 256x256 views in a DROID-style "T" stack -> 384x256 portrait canvas) through
    ``ActionTransformPipeline`` — the same composition as ``get_action_libero_sft_dataset``.

    ``resolution="256"`` reproduces the reference run: the 1.5-aspect canvas snaps to the
    ``9,16`` bucket (192x320). ``root`` is a single LeRobot v2.0 dir, so — unlike LIBERO —
    there is no reader dispatch on ``codebase_version``.

    ``num_history_video_latents>0`` prepends that many CLEAN past latents before the
    current frame (see ``RoboCasaGr00tLeRobotDataset``); serving must then send
    ``history_images`` so eval matches training.

    ``image_aug`` is FRED's training augmentation (see ``RoboCasaGr00tLeRobotDataset``), off by default.
    ``image_aug_hue_on_gpu`` leaves its hue step to the model, which applies it on the GPU; the experiment config ties
    it to ``model.config.action_expert.image_aug_hue_on_gpu``.

    ``iterable_shuffle`` streams each episode's windows back to back, so it also has the dataset decode every
    episode once (``decode_episode_once``) instead of seeking per window; the frames are the same.
    """
    if image_aug is not None:
        log.info(f"[robocasa_gr00t] FRED training augmentation: image_aug={image_aug}")
    if image_aug_hue_on_gpu:
        log.info("[robocasa_gr00t] image_aug_hue_on_gpu: the hue step is left to the model (GPU)")
    dataset = RoboCasaGr00tLeRobotDataset(
        root=root,
        fps=fps,
        chunk_length=chunk_length,
        action_video_freq_ratio=action_video_freq_ratio,
        mode=mode,
        viewpoint=viewpoint,
        action_normalization=action_normalization,
        num_history_video_latents=num_history_video_latents,
        video_temporal_downsample=video_temporal_downsample,
        image_aug=image_aug,
        image_aug_hue_on_gpu=image_aug_hue_on_gpu,
        decode_episode_once=iterable_shuffle,
    )
    transform = ActionTransformPipeline(
        tokenizer_config=tokenizer_config,
        cfg_dropout_rate=cfg_dropout_rate,
        max_action_dim=max_action_dim,
        append_viewpoint_info=append_viewpoint_info,
        append_duration_fps_timestamps=append_duration_fps_timestamps,
        append_resolution_info=append_resolution_info,
        append_idle_frames=append_idle_frames,
        format_prompt_as_json=format_prompt_as_json,
    )
    sft = ActionSFTDataset(dataset, transform, resolution)
    if iterable_shuffle:
        return ActionIterableShuffleDataset(sft, seed=episode_shuffle_seed)
    return sft


def get_action_dexjoco_sft_dataset(
    *,
    root: str,
    fps: float | None = None,
    chunk_length: int = 32,
    action_video_freq_ratio: int = 1,
    mode: str = "policy",
    viewpoint: str = "concat_view",
    action_normalization: str | None = "meanstd",
    resolution: str | int | None = "256",
    max_action_dim: int = 64,
    tokenizer_config: dict | None = None,
    cfg_dropout_rate: float = 0.1,
    append_viewpoint_info: bool = True,
    append_duration_fps_timestamps: bool = True,
    append_resolution_info: bool = True,
    append_idle_frames: bool = True,
    format_prompt_as_json: bool = False,
    iterable_shuffle: bool = False,
    episode_shuffle_seed: int = 42,
    num_history_video_latents: int = 0,
    video_temporal_downsample: int = 4,
) -> Dataset:
    """Build the DexJoCo 11-task bimanual SFT dataset.

    Feeds ``DexJoCoLeRobotDataset`` (44D absolute actions -- right arm then left,
    each pos + rotvec + 16 Allegro joints -- meanstd-normalized, three 640x640
    views downscaled into the same "T" stack the RoboCasa GR00T loader builds ->
    384x256 portrait canvas) through ``ActionTransformPipeline``.

    ``resolution="256"`` snaps the 1.5-aspect canvas to the ``9,16`` bucket
    (192x320), matching the RoboCasa GR00T path.

    ``chunk_length`` defaults to 32 rather than 16: DexJoCo's own evaluator
    consumes an ``action_horizon`` of 30, and 32 is the smallest value >=30 that
    keeps ``chunk_length // ratio + 1`` on the causal-VAE 4n+1 boundary at
    ratio 2 (-> 17 frames -> 5 latents). Predicting 32 and using the first 30 is
    fine; predicting fewer than 30 would not be.

    NOTE: six of the eleven tasks are single-arm captures padded into the
    bimanual 44D layout, and nothing here masks their constant left half. See
    ``DexJoCoLeRobotDataset`` for the measurement and the rationale.
    """
    dataset = DexJoCoLeRobotDataset(
        root=root,
        fps=fps,
        chunk_length=chunk_length,
        action_video_freq_ratio=action_video_freq_ratio,
        mode=mode,
        viewpoint=viewpoint,
        action_normalization=action_normalization,
        num_history_video_latents=num_history_video_latents,
        video_temporal_downsample=video_temporal_downsample,
    )
    transform = ActionTransformPipeline(
        tokenizer_config=tokenizer_config,
        cfg_dropout_rate=cfg_dropout_rate,
        max_action_dim=max_action_dim,
        append_viewpoint_info=append_viewpoint_info,
        append_duration_fps_timestamps=append_duration_fps_timestamps,
        append_resolution_info=append_resolution_info,
        append_idle_frames=append_idle_frames,
        format_prompt_as_json=format_prompt_as_json,
    )
    sft = ActionSFTDataset(dataset, transform, resolution)
    if iterable_shuffle:
        return ActionIterableShuffleDataset(sft, seed=episode_shuffle_seed)
    return sft


def _wrap_action_sft(
    dataset: Dataset,
    *,
    resolution: str | int | None,
    iterable_shuffle: bool,
    episode_shuffle_seed: int,
    episode_streams: int | None = None,
    **transform_kwargs: Any,
) -> Dataset:
    """``dataset`` -> ``ActionTransformPipeline`` -> optional episode-shuffled stream."""
    sft = ActionSFTDataset(dataset, ActionTransformPipeline(**transform_kwargs), resolution)
    if not iterable_shuffle:
        return sft
    return ActionIterableShuffleDataset(sft, seed=episode_shuffle_seed, episode_streams=episode_streams)


def get_action_robodojo_sft_dataset(
    *,
    root: str,
    fps: float = 25.0,
    action_space: str = "joint14",
    chunk_length: int = 16,
    action_video_freq_ratio: int = 1,
    video_chunk_length: int | None = None,
    mode: str = "policy",
    viewpoint: str = "concat_view",
    canvas: str = "stretch",
    canvas_layout: str = "t320",
    image_color_jitter: dict | None = None,
    image_color_jitter_on_gpu: bool = False,
    image_aug: str | None = None,
    image_aug_hue_on_gpu: bool = False,
    action_normalization: str | None = "meanstd",
    state_prefix: bool = False,
    split: str = "train",
    val_ratio: float = 0.01,
    seed: int = 0,
    video_backend: str = "pyav",
    resolution: str | int | None = "256",
    max_action_dim: int = 64,
    tokenizer_config: dict | None = None,
    cfg_dropout_rate: float = 0.1,
    append_viewpoint_info: bool = True,
    append_duration_fps_timestamps: bool = True,
    append_resolution_info: bool = True,
    append_idle_frames: bool = True,
    format_prompt_as_json: bool = False,
    iterable_shuffle: bool = False,
    episode_shuffle_seed: int = 42,
    episode_streams: int | None = None,
    num_history_video_latents: int = 0,
    video_temporal_downsample: int = 4,
    sample_stride: int = 1,
    task_names: list[str] | None = None,
    critical_phase: bool = False,
    task_balance: str | None = None,
) -> Dataset:
    """Build the RoboDojo 35-task bimanual SFT dataset.

    Feeds ``RoboDojoLeRobotDataset`` (LeRobot v3.0; 14D ABSOLUTE dual-arm joint
    targets -- left arm 6 joints + gripper, then right -- meanstd-normalized,
    three 640x480 views in a "T" stack) through ``ActionTransformPipeline``.

    ``canvas_layout="t320"`` (the default) builds a 320x256 canvas -- head
    256x192 (native 4:3, unsquashed) over two 128x128 wrist tiles -- which lands
    on the tier-256 ``3,4`` bucket at scale 1.0, so ``resolution="256"`` applies
    no downscale and no padding. ``canvas_layout="t384"`` reproduces the
    RoboCasa / InternW0 384x256 canvas, which the bucket stage then shrinks 0.75x.

    ``root`` is a single LeRobot v3.0 dir, so -- unlike LIBERO -- there is no
    reader dispatch on ``codebase_version``: the v3.0 aggregated layout is the
    only one this loader reads.

    ``state_prefix=True`` (the reference contract) prepends the conditioning
    frame's absolute 14D joint state as one clean conditioning row. Both
    OpenWAM and InternW0-Delta feed proprioceptive state on this dataset.

    ``image_aug`` (FRED's augmentation, with ``image_aug_hue_on_gpu``) and ``image_color_jitter`` (InternW0-Delta's,
    with ``image_color_jitter_on_gpu``) are the two alternative training augmentations; see ``RoboDojoLeRobotDataset``.
    The experiment config ties each ``*_on_gpu`` switch to the model key of the same name.

    ``episode_streams``: episode streams per rank, independent of the loader's worker count; see
    ``ActionIterableShuffleDataset``.

    ``video_chunk_length`` (default: the action chunk) lengthens the video clip past the action chunk; see
    ``RoboDojoLeRobotDataset``.

    ``critical_phase`` / ``task_balance`` (default off) weight the ``iterable_shuffle`` stream toward
    gripper-transition windows and toward equal windows per task; see
    :mod:`~cosmos_framework.data.generator.action.critical_phase`.
    """
    dataset = RoboDojoLeRobotDataset(
        action_space=action_space,
        root=root,
        fps=fps,
        chunk_length=chunk_length,
        action_video_freq_ratio=action_video_freq_ratio,
        video_chunk_length=video_chunk_length,
        mode=mode,
        action_normalization=action_normalization,
        state_prefix=state_prefix,
        viewpoint=viewpoint,
        canvas=canvas,
        canvas_layout=canvas_layout,
        image_color_jitter=image_color_jitter,
        image_color_jitter_on_gpu=image_color_jitter_on_gpu,
        image_aug=image_aug,
        image_aug_hue_on_gpu=image_aug_hue_on_gpu,
        split=split,
        val_ratio=val_ratio,
        seed=seed,
        video_backend=video_backend,
        num_history_video_latents=num_history_video_latents,
        video_temporal_downsample=video_temporal_downsample,
        sample_stride=sample_stride,
        task_names=task_names,
        critical_phase=critical_phase,
        task_balance=task_balance,
    )
    return _wrap_action_sft(
        dataset,
        resolution=resolution,
        iterable_shuffle=iterable_shuffle,
        episode_shuffle_seed=episode_shuffle_seed,
        episode_streams=episode_streams,
        tokenizer_config=tokenizer_config,
        cfg_dropout_rate=cfg_dropout_rate,
        max_action_dim=max_action_dim,
        append_viewpoint_info=append_viewpoint_info,
        append_duration_fps_timestamps=append_duration_fps_timestamps,
        append_resolution_info=append_resolution_info,
        append_idle_frames=append_idle_frames,
        format_prompt_as_json=format_prompt_as_json,
    )


def get_action_robotwin_sft_dataset(
    *,
    root: str,
    fps: float = 15.0,
    chunk_length: int = 16,
    action_video_freq_ratio: int = 1,
    mode: str = "policy",
    viewpoint: str = "concat_view",
    canvas: str = "stretch",
    canvas_layout: str = "t320",
    image_color_jitter: dict | None = None,
    image_color_jitter_on_gpu: bool = False,
    image_aug: str | None = None,
    image_aug_hue_on_gpu: bool = False,
    action_normalization: str | None = "meanstd",
    state_prefix: bool = False,
    split: str = "train",
    val_ratio: float = 0.01,
    seed: int = 0,
    video_backend: str = "pyav",
    resolution: str | int | None = "256",
    max_action_dim: int = 64,
    tokenizer_config: dict | None = None,
    cfg_dropout_rate: float = 0.1,
    append_viewpoint_info: bool = True,
    append_duration_fps_timestamps: bool = True,
    append_resolution_info: bool = True,
    append_idle_frames: bool = True,
    format_prompt_as_json: bool = False,
    iterable_shuffle: bool = False,
    episode_shuffle_seed: int = 42,
    episode_streams: int | None = None,
    num_history_video_latents: int = 0,
    video_temporal_downsample: int = 4,
    sample_stride: int = 1,
) -> Dataset:
    """Build the RoboTwin 2.0 50-task bimanual SFT dataset (LeRobot v3.0 export).

    ``RoboTwinLeRobotDataset`` is the RoboDojo loader with RoboTwin's domain
    (``aloha_agilex``, 18) and stats: 14D absolute joint targets, left arm first,
    three 320x240 views in the ``t320`` T stack -> 320x256 -> the ``3,4`` bucket at
    scale 1.0. Defaults mirror ``get_action_robodojo_sft_dataset`` except ``fps``.
    """
    dataset = RoboTwinLeRobotDataset(
        root=root,
        fps=fps,
        chunk_length=chunk_length,
        action_video_freq_ratio=action_video_freq_ratio,
        mode=mode,
        action_normalization=action_normalization,
        state_prefix=state_prefix,
        viewpoint=viewpoint,
        canvas=canvas,
        canvas_layout=canvas_layout,
        image_color_jitter=image_color_jitter,
        image_color_jitter_on_gpu=image_color_jitter_on_gpu,
        image_aug=image_aug,
        image_aug_hue_on_gpu=image_aug_hue_on_gpu,
        split=split,
        val_ratio=val_ratio,
        seed=seed,
        video_backend=video_backend,
        num_history_video_latents=num_history_video_latents,
        video_temporal_downsample=video_temporal_downsample,
        sample_stride=sample_stride,
    )
    return _wrap_action_sft(
        dataset,
        resolution=resolution,
        iterable_shuffle=iterable_shuffle,
        episode_shuffle_seed=episode_shuffle_seed,
        episode_streams=episode_streams,
        tokenizer_config=tokenizer_config,
        cfg_dropout_rate=cfg_dropout_rate,
        max_action_dim=max_action_dim,
        append_viewpoint_info=append_viewpoint_info,
        append_duration_fps_timestamps=append_duration_fps_timestamps,
        append_resolution_info=append_resolution_info,
        append_idle_frames=append_idle_frames,
        format_prompt_as_json=format_prompt_as_json,
    )


# ---- rj (render-joint, 2026-11-20): an24 GR1 sim with the robot render clip --------------------------------
def get_action_an24_render_sft_dataset(
    *,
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
    resolution: str | int | None = "an320",
    max_action_dim: int = 64,
    tokenizer_config: dict | None = None,
    cfg_dropout_rate: float = 0.1,
    format_prompt_as_json: bool = True,
    iterable_shuffle: bool = True,
    episode_shuffle_seed: int = 42,
) -> Dataset:
    """an24 (``An24RenderDataset``) through ``ActionTransformPipeline``, as ``get_action_gr1_sft_dataset`` does.
    ``resolution="an320"`` = the 512x320 tier the rj patch adds (no resize, no padding)."""
    from cosmos_framework.data.generator.action.datasets.an24_render_dataset import An24RenderDataset

    dataset = An24RenderDataset(
        index_path=index_path,
        data_root=data_root,
        render_root=render_root,
        split=split,
        chunk_length=chunk_length,
        action_video_freq_ratio=action_video_freq_ratio,
        fps=fps,
        mode=mode,
        state_prefix=state_prefix,
        use_render=use_render,
        tasks=tasks,
    )
    transform = ActionTransformPipeline(
        tokenizer_config=tokenizer_config,
        cfg_dropout_rate=cfg_dropout_rate,
        max_action_dim=max_action_dim,
        format_prompt_as_json=format_prompt_as_json,
    )
    sft = ActionSFTDataset(dataset, transform, resolution)
    if iterable_shuffle:
        return ActionIterableShuffleDataset(sft, seed=episode_shuffle_seed)
    return sft


# ---- rj (2026-11-22): OpenArm LeRobot v2.1 (teleop v3 / openarm-sim export) with the ActionNet-camera render ----
def get_action_openarm_render_sft_dataset(
    *,
    index_path: str,
    split: str = "train",
    chunk_length: int = 32,
    action_video_freq_ratio: int = 4,
    fps: float = 20.0,
    mode: str = "policy",
    state_prefix: bool = True,
    use_render: bool = True,
    resolution: str | int | None = "256",
    max_action_dim: int = 64,
    tokenizer_config: dict | None = None,
    cfg_dropout_rate: float = 0.1,
    format_prompt_as_json: bool = True,
    iterable_shuffle: bool = True,
    episode_shuffle_seed: int = 42,
    critical_phase: bool = False,
    task_balance: str | None = None,
) -> Dataset:
    """``OpenArmRenderDataset`` through ``ActionTransformPipeline``, as ``get_action_an24_render_sft_dataset``."""
    from cosmos_framework.data.generator.action.datasets.openarm_render_dataset import OpenArmRenderDataset

    dataset = OpenArmRenderDataset(
        index_path=index_path,
        split=split,
        chunk_length=chunk_length,
        action_video_freq_ratio=action_video_freq_ratio,
        fps=fps,
        mode=mode,
        state_prefix=state_prefix,
        use_render=use_render,
        critical_phase=critical_phase,
        task_balance=task_balance,
    )
    transform = ActionTransformPipeline(
        tokenizer_config=tokenizer_config,
        cfg_dropout_rate=cfg_dropout_rate,
        max_action_dim=max_action_dim,
        format_prompt_as_json=format_prompt_as_json,
    )
    sft = ActionSFTDataset(dataset, transform, resolution)
    if iterable_shuffle:
        return ActionIterableShuffleDataset(sft, seed=episode_shuffle_seed)
    return sft
