# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""FRED's image augmentation in ``RoboCasaGr00tLeRobotDataset`` (decoding stubbed out), and the decode-once path
against the per-window seek on real mp4s."""

import json
from fractions import Fraction

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import torch.nn.functional as F

from cosmos_framework.data.generator.action.datasets import robocasa_gr00t_lerobot_dataset as robocasa
from cosmos_framework.data.generator.action.image_aug import apply_cosmos_image_aug_train

_SIZE = 64  # per-view frame size of the stub decoder (the real views are 256x256)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_root(tmp_path, length: int = 40, episodes: int = 1):
    """A GR00T-LeRobot v2.0 tree of ``episodes`` episodes: meta files and the parquets (no videos)."""
    root = tmp_path / "robocasa_gr00t"
    (root / "meta").mkdir(parents=True)
    info = {
        "chunks_size": 1000,
        "fps": 20,
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
    }
    (root / "meta" / "info.json").write_text(json.dumps(info))
    views = {f"{role}_view": {"original_key": f"observation.images.{role}_view"} for role in ("wrist", "left", "right")}
    (root / "meta" / "modality.json").write_text(json.dumps({"video": views}))
    lines = [json.dumps({"episode_index": e, "length": length, "tasks": ["open the drawer"]}) for e in range(episodes)]
    (root / "meta" / "episodes.jsonl").write_text("\n".join(lines) + "\n")
    (root / "data" / "chunk-000").mkdir(parents=True)
    for e in range(episodes):
        table = pa.table(
            {"timestamp": [i / 20 for i in range(length)], "action": [[0.01 * i] * 12 for i in range(length)]}
        )
        pq.write_table(table, root / "data" / "chunk-000" / f"episode_{e:06d}.parquet")
    return root


def _write_videos(root, length: int, gop: int, episodes: int = 1) -> None:
    """Real 20 fps mp4s for every view of every episode, a keyframe every ``gop`` frames (h264 when available)."""
    av = pytest.importorskip("av")
    h264 = "libx264" in av.codecs_available
    for e in range(episodes):
        for k, role in enumerate(("wrist", "left", "right")):
            path = root / "videos" / "chunk-000" / f"observation.images.{role}_view" / f"episode_{e:06d}.mp4"
            path.parent.mkdir(parents=True, exist_ok=True)
            g = torch.Generator().manual_seed(100 * e + k)
            base = torch.randint(0, 256, (_SIZE, _SIZE + length, 3), generator=g, dtype=torch.uint8)
            with av.open(str(path), "w") as container:
                if h264:  # keyframes only every gop frames: no scene-cut keyframes
                    options = {"x264-params": f"keyint={gop}:scenecut=0"}
                    stream = container.add_stream("libx264", rate=20, options=options)
                else:
                    stream = container.add_stream("mpeg4", rate=20)
                    stream.codec_context.gop_size = gop
                stream.width = stream.height = _SIZE
                stream.pix_fmt = "yuv420p"
                stream.codec_context.time_base = Fraction(1, 20)
                for i in range(length):  # a panning image, so the inter frames carry motion
                    frame = av.VideoFrame.from_ndarray(base[:, i : i + _SIZE].contiguous().numpy(), format="rgb24")
                    frame.pts = i
                    container.mux(stream.encode(frame))
                container.mux(stream.encode())
            with av.open(str(path)) as container:
                keyframes = sum(p.is_keyframe for p in container.demux(video=0) if p.size)
            assert keyframes == -(-length // gop), f"{path.name}: {keyframes} keyframes"


def _stub_frames(episode_index: int, timestamps: list[float], uint8: bool = False) -> dict[str, torch.Tensor]:
    """What the decoder returns: uint8 frames / 255 (or the uint8 frames), one [T, C, H, W] tensor per view."""
    frames = {}
    for k, role in enumerate(("wrist", "left", "right")):
        g = torch.Generator().manual_seed(1000 * k + 10 * episode_index + len(timestamps))
        u8 = torch.randint(0, 256, (len(timestamps), 3, _SIZE, _SIZE), generator=g, dtype=torch.uint8)
        frames[role] = u8 if uint8 else u8 / 255
    return frames


@pytest.fixture
def stub_decoder(monkeypatch):
    seen = []

    def decode(self, episode_index, timestamps, uint8=False):
        seen.append(list(timestamps))
        return _stub_frames(episode_index, timestamps, uint8)

    monkeypatch.setattr(robocasa.RoboCasaGr00tLeRobotDataset, "_decode_views", decode)
    return seen


@pytest.fixture
def recorded_params(monkeypatch):
    """Every parameter set the dataset draws, in order."""
    calls = []
    real = robocasa.sample_cosmos_aug_params

    def record(*args, **kwargs):
        params = real(*args, **kwargs)
        calls.append((args, kwargs, params))
        return params

    monkeypatch.setattr(robocasa, "sample_cosmos_aug_params", record)
    return calls


def _dataset(root, **kwargs):
    return robocasa.RoboCasaGr00tLeRobotDataset(
        root=str(root), chunk_length=16, action_video_freq_ratio=2, mode="policy", **kwargs
    )


def _compose(frames: dict[str, torch.Tensor]) -> torch.Tensor:
    """The "T" stack exactly as the loader built it before augmentation existed: [C, T, H, W] uint8."""
    wrist = frames["wrist"]
    _, _, height, width = wrist.shape
    half = (height // 2, width // 2)
    left = F.interpolate(frames["left"], size=half, mode="bilinear", align_corners=False)
    right = F.interpolate(frames["right"], size=half, mode="bilinear", align_corners=False)
    video = torch.cat([wrist, torch.cat([left, right], dim=-1)], dim=-2)
    return (video * 255.0).clamp(0.0, 255.0).to(torch.uint8).permute(1, 0, 2, 3)


def _augmented(
    frames: dict[str, torch.Tensor], params: dict, wrist_geometry: bool = True, hue: bool = True
) -> dict[str, torch.Tensor]:
    out = {}
    for role, view in frames.items():
        geometry = wrist_geometry or role != "wrist"
        u8 = (view * 255.0).round().to(torch.uint8)
        aug = apply_cosmos_image_aug_train(u8, params, do_crop=geometry, do_rotate=geometry, do_hue=hue)
        out[role] = aug.float() / 255.0
    return out


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.L0
def test_default_path_is_unchanged(tmp_path, stub_decoder) -> None:
    ds = _dataset(_make_root(tmp_path))
    torch.manual_seed(0)
    sample = ds[3]
    after = torch.rand(1)
    torch.manual_seed(0)
    assert torch.equal(after, torch.rand(1)), "the default path must not draw from the torch RNG"
    assert torch.equal(sample["video"], _compose(_stub_frames(0, [t / 20 for t in range(3, 20, 2)])))


@pytest.mark.L0
@pytest.mark.parametrize("history", [0, 1])
def test_image_aug_one_draw_for_all_views_and_frames(tmp_path, stub_decoder, recorded_params, history) -> None:
    ds = _dataset(_make_root(tmp_path), num_history_video_latents=history, image_aug="moderate_allview")
    sample = ds[12]
    assert len(recorded_params) == 1
    args, kwargs, params = recorded_params[0]
    assert args == (_SIZE, _SIZE) and kwargs == {"stronger": False, "moderate": True}
    frames = _stub_frames(0, stub_decoder[0])
    assert sample["video"].shape[1] == 9 + 4 * history  # history and future frames take the same draw
    assert torch.equal(sample["video"], _compose(_augmented(frames, params)))
    # ALLVIEW: the wrist takes the crop and the rotation too (photometry-only would give another clip).
    assert not torch.equal(sample["video"], _compose(_augmented(frames, params, wrist_geometry=False)))


@pytest.mark.L0
@pytest.mark.parametrize("history", [0, 1])
def test_hue_on_gpu_leaves_only_the_hue_step(tmp_path, stub_decoder, recorded_params, history) -> None:
    root = _make_root(tmp_path)
    on_cpu = _dataset(root, num_history_video_latents=history, image_aug="moderate_allview")
    on_gpu = _dataset(root, num_history_video_latents=history, image_aug="moderate_allview", image_aug_hue_on_gpu=True)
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
def test_hue_on_gpu_without_image_aug_changes_nothing(tmp_path, stub_decoder) -> None:
    ds = _dataset(_make_root(tmp_path), image_aug_hue_on_gpu=True)
    torch.manual_seed(0)
    sample = ds[3]
    after = torch.rand(1)
    torch.manual_seed(0)
    assert torch.equal(after, torch.rand(1)), "no draw without image_aug"
    assert torch.equal(sample["video"], _compose(_stub_frames(0, [t / 20 for t in range(3, 20, 2)])))
    assert sample["image_aug_hue"].item() == 0.0  # the model leaves a 0.0 clip untouched


@pytest.mark.L0
def test_hue_factor_reaches_the_packed_training_batch(tmp_path, stub_decoder, recorded_params) -> None:
    """The factor survives the transform pipeline, the collate and the packing loader, one per clip, in clip order."""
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
    before = [item[0].clone() for item in batch["video"]]
    assert apply_deferred_hue(batch, "video", expected=True) == 2
    assert all(not torch.equal(item[0], b) for item, b in zip(batch["video"], before))


@pytest.mark.L0
def test_invalid_options_are_refused(tmp_path) -> None:
    root = _make_root(tmp_path)
    with pytest.raises(ValueError, match="image_aug"):
        _dataset(root, image_aug="stronger")


@pytest.mark.L0
@pytest.mark.parametrize("gop", [1000, 8])  # one keyframe (as in robocasa_mg_gr00t_300), and several
@pytest.mark.parametrize("history", [0, 1])
@pytest.mark.parametrize("image_aug", [None, "moderate_allview"])
def test_decode_episode_once_matches_the_seek(tmp_path, gop, history, image_aug) -> None:
    pytest.importorskip("lerobot.datasets.video_utils")
    root = _make_root(tmp_path)
    _write_videos(root, length=40, gop=gop)
    seek = _dataset(root, num_history_video_latents=history, image_aug=image_aug)
    once = _dataset(root, num_history_video_latents=history, image_aug=image_aug, decode_episode_once=True)
    for idx in range(len(seek)):
        torch.manual_seed(idx)
        expected = seek[idx]
        torch.manual_seed(idx)
        sample = once[idx]
        assert torch.equal(sample["video"], expected["video"]), f"window {idx}"
        assert torch.equal(sample["action"], expected["action"])


@pytest.mark.L0
def test_decode_episode_once_decodes_each_episode_once(tmp_path, monkeypatch) -> None:
    decoded = []

    def decode_all(video_path):
        decoded.append(video_path)
        return torch.zeros(40, 3, _SIZE, _SIZE, dtype=torch.uint8), torch.tensor([i / 20 for i in range(40)])

    monkeypatch.setattr(robocasa, "_decode_all_frames", decode_all)
    ds = _dataset(_make_root(tmp_path, episodes=2), decode_episode_once=True)
    windows = len(ds) // 2
    for idx in range(len(ds)):  # episode 0's windows, then episode 1's
        ds[idx]
    assert len(decoded) == 2 * 3 and all("episode_000000" in str(p) for p in decoded[:3])
    ds[0]  # back to episode 0: decoded again, only the latest episode is kept
    assert len(decoded) == 3 * 3 and windows == 40 - 16


@pytest.mark.L0
@pytest.mark.parametrize("iterable_shuffle", [True, False])
def test_streaming_factory_decodes_each_episode_once(monkeypatch, iterable_shuffle) -> None:
    from cosmos_framework.data.generator.action.datasets import action_sft_dataset as sft

    seen = {}

    class Recorder:
        def __init__(self, **kwargs):
            seen.update(kwargs)

    monkeypatch.setattr(sft, "RoboCasaGr00tLeRobotDataset", Recorder)
    monkeypatch.setattr(sft, "ActionTransformPipeline", lambda **kwargs: None)
    sft.get_action_robocasa_gr00t_sft_dataset(root="unused", iterable_shuffle=iterable_shuffle)
    assert seen["decode_episode_once"] is iterable_shuffle
