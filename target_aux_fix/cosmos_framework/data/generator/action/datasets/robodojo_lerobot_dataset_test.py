# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""FRED's image augmentation in ``RoboDojoLeRobotDataset`` and ``RoboTwinLeRobotDataset`` (decoding stubbed out), and
the last-frame clamp of the decode on real mp4s whose last episode is a frame short."""

import json
import random
from fractions import Fraction

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import torch.nn.functional as F

from cosmos_framework.data.generator.action.datasets import robodojo_lerobot_dataset as robodojo
from cosmos_framework.data.generator.action.datasets.robotwin_lerobot_dataset import RoboTwinLeRobotDataset
from cosmos_framework.data.generator.action.image_aug import apply_cosmos_image_aug_train

_H, _W = 24, 32  # per-view frame size of the stub decoder (4:3 like the real views: 480x640, 320x240)
_LENGTH = 60  # frames per episode
_ROLES = ("high", "left_wrist", "right_wrist")
_CLASSES = [robodojo.RoboDojoLeRobotDataset, RoboTwinLeRobotDataset]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_root(tmp_path, episodes: int = 1):
    """A LeRobot v3.0 tree of ``episodes`` episodes: meta files and the data parquet (no videos)."""
    root = tmp_path / "lerobot_v30"
    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    (root / "data" / "chunk-000").mkdir(parents=True)
    features = {key: {"dtype": "video", "shape": [_H, _W, 3]} for key in robodojo._VIEW_KEYS.values()}
    features["action"] = {"dtype": "float32", "shape": [14]}
    features["observation.state"] = {"dtype": "float32", "shape": [14]}
    info = {
        "fps": 25,
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "features": features,
    }
    (root / "meta" / "info.json").write_text(json.dumps(info))
    # Each view's mp4 holds the episodes back to back (one file, as the v3.0 exports pack them).
    columns = {"episode_index": list(range(episodes))}
    for key in robodojo._VIEW_KEYS.values():
        columns[f"videos/{key}/from_timestamp"] = [e * _LENGTH / 25 for e in range(episodes)]
    episodes_table = pa.table(columns)
    pq.write_table(episodes_table, root / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    pd.DataFrame({"task": ["stack the bowls"], "task_index": [0]}).to_parquet(root / "meta" / "tasks.parquet")
    n = _LENGTH * episodes
    table = pa.table(
        {
            "index": list(range(n)),
            "episode_index": [i // _LENGTH for i in range(n)],
            "task_index": [0] * n,
            "timestamp": [(i % _LENGTH) / 25 for i in range(n)],
            "action": [[0.01 * (i % _LENGTH)] * 14 for i in range(n)],
            "observation.state": [[0.02 * (i % _LENGTH)] * 14 for i in range(n)],
        }
    )
    pq.write_table(table, root / "data" / "chunk-000" / "file-000.parquet")
    return root


def _write_videos(root, frames: int, gop: int = 8) -> None:
    """A real 25 fps mp4 of ``frames`` frames for every view at file 0 (h264 when available), a different image each
    frame."""
    av = pytest.importorskip("av")
    h264 = "libx264" in av.codecs_available
    for k, key in enumerate(robodojo._VIEW_KEYS.values()):
        path = root / "videos" / key / "chunk-000" / "file-000.mp4"
        path.parent.mkdir(parents=True, exist_ok=True)
        g = torch.Generator().manual_seed(k)
        with av.open(str(path), "w") as container:
            if h264:
                stream = container.add_stream("libx264", rate=25, options={"x264-params": f"keyint={gop}:scenecut=0"})
            else:
                stream = container.add_stream("mpeg4", rate=25)
                stream.codec_context.gop_size = gop
            stream.width, stream.height = _W, _H
            stream.pix_fmt = "yuv420p"
            stream.codec_context.time_base = Fraction(1, 25)
            for i in range(frames):
                image = torch.randint(0, 256, (_H, _W, 3), generator=g, dtype=torch.uint8)
                frame = av.VideoFrame.from_ndarray(image.numpy(), format="rgb24")
                frame.pts = i
                container.mux(stream.encode(frame))
            container.mux(stream.encode())


def _stub_frames(episode_index: int, timestamps: list[float]) -> dict[str, torch.Tensor]:
    """What the decoder returns: uint8 frames / 255, one [T, C, H, W] tensor per view."""
    frames = {}
    for k, role in enumerate(_ROLES):
        g = torch.Generator().manual_seed(1000 * k + 10 * episode_index + int(1000 * timestamps[0]))
        frames[role] = torch.randint(0, 256, (len(timestamps), 3, _H, _W), generator=g, dtype=torch.uint8) / 255
    return frames


@pytest.fixture
def stub_decoder(monkeypatch):
    seen = []

    def decode(self, episode, timestamps):
        seen.append(list(timestamps))
        return _stub_frames(int(episode["episode_index"]), timestamps)

    monkeypatch.setattr(robodojo.RoboDojoLeRobotDataset, "_decode_views", decode)
    return seen


@pytest.fixture
def recorded_params(monkeypatch):
    """Every parameter set the dataset draws, in order."""
    calls = []
    real = robodojo.sample_cosmos_aug_params

    def record(*args, **kwargs):
        params = real(*args, **kwargs)
        calls.append((args, kwargs, params))
        return params

    monkeypatch.setattr(robodojo, "sample_cosmos_aug_params", record)
    return calls


def _dataset(root, cls=robodojo.RoboDojoLeRobotDataset, **kwargs):
    kwargs = {"chunk_length": 32, "action_video_freq_ratio": 4, "state_prefix": True, "split": "full", **kwargs}
    return cls(root=str(root), **kwargs)


def _compose(frames: dict[str, torch.Tensor]) -> torch.Tensor:
    """The t320 T stack exactly as the loader builds it without augmentation: [C, T, 320, 256] uint8."""

    def fit(view, h, w):
        return F.interpolate(view, size=(h, w), mode="bilinear", align_corners=False)

    bottom = torch.cat([fit(frames["left_wrist"], 128, 128), fit(frames["right_wrist"], 128, 128)], dim=-1)
    video = torch.cat([fit(frames["high"], 192, 256), bottom], dim=-2)
    return (video * 255.0).clamp(0.0, 255.0).to(torch.uint8).permute(1, 0, 2, 3)


def _augmented(
    frames: dict[str, torch.Tensor], params: dict, wrist_geometry: bool = True, hue: bool = True
) -> dict[str, torch.Tensor]:
    out = {}
    for role, view in frames.items():
        geometry = wrist_geometry or role == "high"
        u8 = (view * 255.0).round().to(torch.uint8)
        aug = apply_cosmos_image_aug_train(u8, params, do_crop=geometry, do_rotate=geometry, do_hue=hue)
        out[role] = aug.float() / 255.0
    return out


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.L0
@pytest.mark.parametrize("cls", _CLASSES)
def test_default_path_draws_nothing(tmp_path, stub_decoder, cls) -> None:
    ds = _dataset(_make_root(tmp_path), cls)
    torch.manual_seed(0)
    sample = ds[3]
    after = torch.rand(1)
    torch.manual_seed(0)
    assert torch.equal(after, torch.rand(1)), "no augmentation, no draw from the torch RNG"
    assert torch.equal(sample["video"], _compose(_stub_frames(0, stub_decoder[0])))
    assert "image_aug_hue" not in sample and sample["history_action"].shape == (1, 14)


@pytest.mark.L0
@pytest.mark.parametrize("cls", _CLASSES)
def test_image_aug_one_draw_for_all_views_and_frames(tmp_path, stub_decoder, recorded_params, cls) -> None:
    ds = _dataset(_make_root(tmp_path), cls, image_aug="moderate_allview")
    sample = ds[12]
    assert len(recorded_params) == 1
    args, kwargs, params = recorded_params[0]
    assert args == (_H, _W) and kwargs == {"stronger": False, "moderate": True}
    frames = _stub_frames(0, stub_decoder[0])
    assert sample["video"].shape == (3, 9, 320, 256)  # every frame of the clip takes the same draw
    assert torch.equal(sample["video"], _compose(_augmented(frames, params)))
    # ALLVIEW: the wrists take the crop and the rotation too (photometry-only would give another clip).
    assert not torch.equal(sample["video"], _compose(_augmented(frames, params, wrist_geometry=False)))


@pytest.mark.L0
def test_hue_on_gpu_leaves_only_the_hue_step(tmp_path, stub_decoder, recorded_params) -> None:
    root = _make_root(tmp_path)
    on_cpu = _dataset(root, image_aug="moderate_allview")
    on_gpu = _dataset(root, image_aug="moderate_allview", image_aug_hue_on_gpu=True)
    torch.manual_seed(0)
    cpu_sample = on_cpu[12]
    after_cpu = torch.rand(1)
    torch.manual_seed(0)
    gpu_sample = on_gpu[12]
    assert torch.equal(torch.rand(1), after_cpu), "the same draws in the same order"
    (_, _, params), (_, _, params_gpu) = recorded_params
    assert params_gpu == params
    frames = _stub_frames(0, stub_decoder[0])
    assert "image_aug_hue" not in cpu_sample
    assert torch.equal(cpu_sample["video"], _compose(_augmented(frames, params)))
    # Every step but hue ran on the views; the clip's hue factor travels with the sample.
    assert torch.equal(gpu_sample["video"], _compose(_augmented(frames, params, hue=False)))
    hue = gpu_sample["image_aug_hue"]
    assert hue.dtype == torch.float32 and hue.shape == () and hue.item() == pytest.approx(params["hue"])


@pytest.mark.L0
def test_no_augmentation_outside_the_train_split(tmp_path, stub_decoder, recorded_params) -> None:
    ds = _dataset(_make_root(tmp_path), split="val", image_aug="moderate_allview", image_aug_hue_on_gpu=True)
    sample = ds[5]
    assert not recorded_params
    assert torch.equal(sample["video"], _compose(_stub_frames(0, stub_decoder[0])))
    assert sample["image_aug_hue"].item() == 0.0  # the model leaves a 0.0 clip untouched


@pytest.mark.L0
def test_hue_factor_reaches_the_packed_training_batch(tmp_path, stub_decoder, recorded_params) -> None:
    """The factor survives the transform pipeline (state prefix included), the collate and the packing loader, one
    per clip, in clip order."""
    from cosmos_framework.data.generator.action.datasets.action_sft_dataset import ActionSFTDataset
    from cosmos_framework.data.generator.action.image_aug import apply_deferred_hue
    from cosmos_framework.data.generator.action.transforms import ActionTransformPipeline
    from cosmos_framework.data.generator.joint_dataloader import PackingDataLoader, custom_collate_fn

    ds = _dataset(_make_root(tmp_path), image_aug="moderate_allview", image_aug_hue_on_gpu=True)
    sft = ActionSFTDataset(ds, ActionTransformPipeline(max_action_dim=64), "256")
    loader = torch.utils.data.DataLoader(
        torch.utils.data.Subset(sft, [5, 9]), batch_size=1, collate_fn=custom_collate_fn
    )
    packer = PackingDataLoader(
        loader,
        tokenizer_spatial_compression_factor=16,
        tokenizer_temporal_compression_factor=4,
        patch_spatial=2,
        max_samples_per_batch=2,
    )
    batch = next(iter(packer))
    assert [h.item() for h in batch["image_aug_hue"]] == pytest.approx([p["hue"] for _, _, p in recorded_params])
    # The t320 canvas is a bucket: no resize, no pad.
    assert all(item[0].shape[-2:] == (320, 256) for item in batch["video"])
    before = [item[0].clone() for item in batch["video"]]
    assert apply_deferred_hue(batch, "video", expected=True) == 2
    assert all(not torch.equal(item[0], b) for item, b in zip(batch["video"], before))


@pytest.mark.L0
def test_invalid_options_are_refused(tmp_path) -> None:
    root = _make_root(tmp_path)
    with pytest.raises(ValueError, match="image_aug"):
        _dataset(root, image_aug="stronger")
    with pytest.raises(ValueError, match="alternative augmentations"):
        _dataset(root, image_aug="moderate_allview", image_color_jitter=robodojo.REFERENCE_COLOR_JITTER)
    with pytest.raises(ValueError, match="alternative augmentations"):
        _dataset(root, RoboTwinLeRobotDataset, image_aug="moderate_allview", image_color_jitter={"brightness": 0.3})


@pytest.mark.L0
@pytest.mark.parametrize("backend", ["torchcodec", "pyav"])
def test_short_last_episode_repeats_the_files_last_frame(tmp_path, backend) -> None:
    """The public exports hold episodes whose video is a frame or two short. In the file's last episode the missing
    row has no frame (LeRobot fails at the file end); the loader repeats the file's last frame there, and every row
    that has a frame decodes exactly as LeRobot decodes it."""
    video_utils = pytest.importorskip("lerobot.datasets.video_utils")
    if backend == "torchcodec":
        pytest.importorskip("torchcodec.decoders")
    root = _make_root(tmp_path, episodes=2)
    _write_videos(root, frames=2 * _LENGTH - 1)  # episode 1's last row has no frame of its own
    ds = _dataset(root, video_backend=backend)
    for e in range(2):
        episode = ds._episodes[e]
        for r in range(_LENGTH):
            clamped = ds._decode_views(episode, [r / 25])
            for role, key in robodojo._VIEW_KEYS.items():
                query = [float(episode[f"videos/{key}/from_timestamp"]) + r / 25]
                path = ds._video_path(episode, key)
                if (e, r) == (1, _LENGTH - 1):
                    with pytest.raises(Exception):  # unclamped: torchcodec's frame index, PyAV's tolerance check
                        video_utils.decode_video_frames(path, query, ds._tolerance_s, backend=backend)
                    previous = ds._decode_views(episode, [(r - 1) / 25])[role]  # the file's last frame
                    assert torch.equal(clamped[role], previous)
                else:
                    unclamped = video_utils.decode_video_frames(path, query, ds._tolerance_s, backend=backend)
                    assert torch.equal(clamped[role], unclamped), (e, r, role)
    # The last window ends on the missing row: it builds directly, without the resample fallback of __getitem__.
    assert ds._build_item(len(ds) - 1)["video"].shape == (3, 9, 320, 256)


@pytest.mark.L0
@pytest.mark.parametrize("backend", ["torchcodec", "pyav"])
@pytest.mark.parametrize("image_aug", [False, True])
def test_uint8_decode_builds_the_same_canvas(tmp_path, monkeypatch, backend, image_aug) -> None:
    """Throughput patch L2: the views decoded as uint8 are the float views x 255, and the canvas built from them
    (resized frame by frame) is the float path's bit for bit, with and without the image augmentation."""
    pytest.importorskip("lerobot.datasets.video_utils")
    if backend == "torchcodec":
        pytest.importorskip("torchcodec.decoders")
    root = _make_root(tmp_path)
    _write_videos(root, frames=_LENGTH)
    kwargs = {"video_backend": backend}
    if image_aug:
        kwargs["image_aug"] = "moderate_allview"
    ds = _dataset(root, **kwargs)
    episode = ds._episodes[0]
    timestamps = [r / 25 for r in range(0, _LENGTH, 4)]
    floats, uint8 = ds._decode_views(episode, timestamps), ds._decode_views_uint8(episode, timestamps)
    for role in floats:
        assert uint8[role].dtype == torch.uint8
        assert torch.equal(uint8[role] / 255.0, floats[role]), role
    canvases = {}
    for switch in ("0", "1"):
        monkeypatch.setenv("COSMOS_UINT8_VIDEO_DECODE", switch)
        random.seed(3)
        np.random.seed(3)
        torch.manual_seed(3)
        canvases[switch] = ds._load_video(episode, timestamps)
    assert torch.equal(canvases["0"][0], canvases["1"][0]) and canvases["0"][1] == canvases["1"][1]

