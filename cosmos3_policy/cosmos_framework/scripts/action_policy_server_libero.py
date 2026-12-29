# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""HTTP inference server for Action policy mode using OmniMoTModel.

The server exposes three endpoints:

- POST /predict: run policy inference.
  - Input: {"image": "<base64_png>", "prompt": "<task>", "domain_name": "<name>", "image_size": <int>}
  - Output: {"action": [[a0, a1, ...], ...], "video": ["<base64_png>", ...]}
- POST /predict_batch: several /predict requests in one batched forward, served as one /predict per item would be
  (per-item seeds and noise, the same shifts; see predict_policy_batch). ``/info`` says ``predict_batch``.
  - Input: {"items": [<a /predict request>, ...]}
  - Output: {"actions": [<the action of each item>, ...]}
- GET /info: model / runtime info (run_name, checkpoint, sampling params, ...).

The server can load either a training-time DCP checkpoint or a consolidated
Hugging Face/safetensors checkpoint directory. To match the standard OSS
inference flow, export DCP checkpoints as a separate step first:

  PYTHONPATH=. python -m cosmos_framework.scripts.export_model \
    --checkpoint-path /path/to/job/checkpoints/iter_000020000 \
    --config-file /path/to/train-output/config.yaml \
    -o /path/to/train-output/model

Example:

  PYTHONPATH=. python -m cosmos_framework.scripts.action_policy_server_libero \
    --checkpoint-path /path/to/train-output/model \
    --port 8000

Direct DCP loading also works when given the matching training config:

  PYTHONPATH=. python -m cosmos_framework.scripts.action_policy_server_libero \
    --checkpoint-path /path/to/job/checkpoints/iter_000020000 \
    --config-file /path/to/train-output/config.yaml \
    --port 8000
"""

from cosmos_framework.inference.common.init import (  # noqa: F401  (is_rank0 may be useful for logging)
    init_script,
    is_rank0,
)

init_script()

import base64
import binascii
import datetime
import io
import json
import os
import threading
import time
import traceback
from dataclasses import dataclass, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pydantic
import torch
import tyro
from omegaconf import DictConfig, ListConfig
from PIL import Image

# Action-specific helpers live in the in-tree project tree. Imports stay as
# `projects.cosmos3.vfm.*` and are auto-rewritten to `cosmos3._src.vfm.*` by the
# cosmos-framework release script.
from cosmos_framework.data.generator.action.action_normalization import (
    load_action_stats,
    normalize_action,
)
from cosmos_framework.data.generator.action.action_processing import (
    ActionProcessingRecord,
    make_batched_action_processing_fields,
)
from cosmos_framework.data.generator.action.domain_utils import get_domain_id
from cosmos_framework.data.generator.action.json_formatter import ActionPromptJsonFormatter
from cosmos_framework.data.generator.action.transforms import (
    build_sequence_plan_from_mode,
    find_closest_target_size,
    reflection_pad_to_target,
    remove_reflection_padding,
)
from cosmos_framework.inference.args import OmniSetupArgs, OmniSetupOverrides
from cosmos_framework.inference.common.args import CheckpointOverrides, ConfigFileType, tyro_cli
from cosmos_framework.inference.common.config import deserialize_config_dict
from cosmos_framework.inference.common.init import init_output_dir
from cosmos_framework.inference.inference import OmniInference
from cosmos_framework.scripts.action_policy_server_utils import (
    DEFAULT_FALLBACK_OUTPUT_DIR,
    disable_runtime_ema_for_frozen_config,
    get_local_ip,
    maybe_init_distributed,
)
from cosmos_framework.utils import log
from cosmos_framework.utils.generator.data_utils import get_vision_data_resolution
from cosmos_framework.utils.lazy_config import instantiate

_DEFAULT_ACTION_CHUNK_SIZE = 16
ActionNormalization = Literal["auto", "meanstd", "minmax", "quantile", "quantile_rot"]
ResolvedActionNormalization = Literal["meanstd", "minmax", "quantile", "quantile_rot"]
ResolutionTextSource = Literal["raw", "bucket"]
PromptFormat = Literal["legacy", "json"]

_DURATION_FPS_TEMPLATE = "The video is {duration:.1f} seconds long and is of {fps:.0f} FPS."
_RESOLUTION_TEMPLATE = "This video is of {height}x{width} resolution."

# Viewpoint tag for the concat_view (third-person + wrist) eval the LIBERO client runs;
# matches LIBEROLeRobotDataset's _VIEWPOINT_BY_CAMERA["concat_view"]. Used only when the
# experiment trains with JSON-structured prompts (format_prompt_as_json=True).
_LIBERO_JSON_VIEWPOINT = "concat_view"


# ---------------------------------------------------------------------------
# Pre/post processing helpers (copied verbatim from the previous server, with
# minor adjustments so config-introspection helpers also accept plain dicts).
# ---------------------------------------------------------------------------


def _augment_prompt_with_metadata(
    prompt: str,
    *,
    t_frames: int,
    fps: int,
    height: int,
    width: int,
    append_duration_fps: bool = True,
    append_resolution_info: bool = True,
) -> str:
    """Append duration/FPS and resolution metadata to match training-time augmentation.

    Mirrors ``DurationFPSTextTimeStamps`` and ``ResolutionTextInfo`` augmentors
    from the Action training transform pipeline.  Only appends each piece when the
    corresponding flag is ``True`` (matching the training config).
    """
    if append_duration_fps:
        duration = t_frames / fps
        sep = " " if prompt.rstrip().endswith(".") else ". "
        prompt = prompt + sep + _DURATION_FPS_TEMPLATE.format(duration=duration, fps=fps)
    if append_resolution_info:
        sep = " " if prompt.rstrip().endswith(".") else ". "
        prompt = prompt + sep + _RESOLUTION_TEMPLATE.format(height=height, width=width)
    return prompt


def _extract_bool_from_config(config: Any, key: str, default: bool) -> bool:
    """Recursively search dataloader_train config for a boolean flag."""

    def _search(obj: Any) -> bool | None:
        if isinstance(obj, (DictConfig, dict)):
            if key in obj:
                val = obj[key]
                if isinstance(val, bool):
                    return val
            iterable = obj.values()
            for v in iterable:
                result = _search(v)
                if result is not None:
                    return result
        elif isinstance(obj, (list, tuple, ListConfig)):
            # dataloader configs nest the per-dataset settings inside a list
            # (e.g. ``list_of_datasets``), so recurse into sequence elements too.
            for v in obj:
                result = _search(v)
                if result is not None:
                    return result
        return None

    try:
        if isinstance(config, dict):
            dl_train = config.get("dataloader_train")
        else:
            dl_train = getattr(config, "dataloader_train", None)
        if dl_train is not None:
            result = _search(dl_train)
            if result is not None:
                return result
    except Exception:
        pass
    return default


def _extract_str_from_config(config: Any, key: str) -> str | None:
    """Recursively search dataloader_train config for a string field."""

    def _search(obj: Any) -> str | None:
        if isinstance(obj, (DictConfig, dict)):
            if key in obj:
                val = obj[key]
                if isinstance(val, str):
                    return val
            iterable = obj.values()
            for v in iterable:
                result = _search(v)
                if result is not None:
                    return result
        elif isinstance(obj, (list, tuple, ListConfig)):
            for v in obj:
                result = _search(v)
                if result is not None:
                    return result
        return None

    try:
        if isinstance(config, dict):
            dl_train = config.get("dataloader_train")
        else:
            dl_train = getattr(config, "dataloader_train", None)
        if dl_train is not None:
            return _search(dl_train)
    except Exception:
        pass
    return None


def _extract_chunk_length_from_config(config: Any) -> int | None:
    """Try to extract chunk_length from the experiment's dataloader config.

    Recursively searches ``config.dataloader_train`` for ``chunk_length`` or
    ``num_action_per_chunk`` to determine the action chunk size the model was
    trained with.  Returns ``None`` when neither key is found.
    """

    def _search(obj: Any, keys: tuple[str, ...] = ("chunk_length", "num_action_per_chunk")) -> int | None:
        if isinstance(obj, (DictConfig, dict)):
            for key in keys:
                if key in obj:
                    val = obj[key]
                    if isinstance(val, int):
                        return val
            for v in obj.values():
                result = _search(v, keys)
                if result is not None:
                    return result
        elif isinstance(obj, (list, tuple, ListConfig)):
            # ``chunk_length`` lives inside ``list_of_datasets`` (a list), so the
            # dict-only walk above would miss it and silently fall back to the
            # default chunk size. Recurse into sequence elements too.
            for v in obj:
                result = _search(v, keys)
                if result is not None:
                    return result
        return None

    try:
        if isinstance(config, dict):
            dl_train = config.get("dataloader_train")
        else:
            dl_train = getattr(config, "dataloader_train", None)
        if dl_train is not None:
            return _search(dl_train)
    except Exception:
        pass
    return None


def _extract_action_video_freq_ratio_from_config(config: Any) -> int | None:
    """Try to extract ``action_video_freq_ratio`` from the dataloader config.

    Recursively searches ``config.dataloader_train`` for ``action_video_freq_ratio``
    (the temporal stride by which the VIDEO clip — not the action chunk — was
    subsampled during training; see ``libero_lerobot_dataset.py``). Returns
    ``None`` when the key is absent, in which case the caller falls back to 1
    (paper behavior: no video subsampling).
    """

    def _search(obj: Any, key: str = "action_video_freq_ratio") -> int | None:
        if isinstance(obj, (DictConfig, dict)):
            if key in obj:
                val = obj[key]
                if isinstance(val, int):
                    return val
            for v in obj.values():
                result = _search(v, key)
                if result is not None:
                    return result
        elif isinstance(obj, (list, tuple, ListConfig)):
            # ``action_video_freq_ratio`` lives inside ``list_of_datasets`` (a
            # list); recurse into sequence elements so it is actually found.
            for v in obj:
                result = _search(v, key)
                if result is not None:
                    return result
        return None

    try:
        if isinstance(config, dict):
            dl_train = config.get("dataloader_train")
        else:
            dl_train = getattr(config, "dataloader_train", None)
        if dl_train is not None:
            return _search(dl_train)
    except Exception:
        pass
    return None


def _extract_dataloader_int_from_config(config: Any, key: str) -> int | None:
    """Recursively search ``config.dataloader_train`` for an int-valued ``key``.

    Generalizes the per-dataset scan used for ``action_video_freq_ratio`` to the
    other scalars the eval server must mirror from training so the conditioning
    clip matches: ``num_history_video_latents`` (how many clean past latents were
    prepended) and ``video_temporal_downsample`` (frames per latent). Returns
    ``None`` when the key is absent so the caller falls back to a default.
    """

    def _search(obj: Any) -> int | None:
        if isinstance(obj, (DictConfig, dict)):
            if key in obj and isinstance(obj[key], int):
                return obj[key]
            for v in obj.values():
                result = _search(v)
                if result is not None:
                    return result
        elif isinstance(obj, (list, tuple, ListConfig)):
            for v in obj:
                result = _search(v)
                if result is not None:
                    return result
        return None

    try:
        if isinstance(config, dict):
            dl_train = config.get("dataloader_train")
        else:
            dl_train = getattr(config, "dataloader_train", None)
        if dl_train is not None:
            return _search(dl_train)
    except Exception:
        pass
    return None


def _resolve_video_chunk_length(config: Any, action_chunk_size: int, ratio: int, cli_value: int | None) -> int:
    """Native steps the conditioning VIDEO clip covers, from the saved experiment config.

    The dataset's ``video_chunk_length`` (``robodojo_lerobot_dataset``; None or absent = the action chunk, every
    checkpoint trained without it) decides the clip length, so an eval cannot build another clip than training did.
    ``--video-chunk-length`` is only a guard: it must equal the config value.
    """
    config_value = _extract_dataloader_int_from_config(config, "video_chunk_length")
    resolved = action_chunk_size if config_value is None else config_value
    if cli_value is not None and int(cli_value) != resolved:
        raise ValueError(
            f"--video-chunk-length={cli_value} disagrees with the checkpoint: its config.yaml gives "
            f"video_chunk_length={config_value} (resolved {resolved}). The flag is a guard, not an override."
        )
    if resolved < action_chunk_size or resolved % ratio != 0:
        raise ValueError(
            f"video_chunk_length ({resolved}) must be >= action_chunk_size ({action_chunk_size}) and divisible "
            f"by action_video_freq_ratio ({ratio})."
        )
    return resolved


def _clip_num_frames(video_chunk_length: int, ratio: int) -> int:
    """Frames of the conditioning clip: the training window ``range(start, start + video_chunk + 1, ratio)``."""
    return len(range(0, video_chunk_length + 1, ratio))


def _shift_str(shift: float | None) -> str:
    return "(resolved at the first request)" if shift is None else f"{shift:g}"


def _resolve_serving_shifts(
    rf_cfg: Any, resolution: str | None, shift: float | None, action_shift: float | None
) -> tuple[float, float, str]:
    """(video shift, action shift, provenance) for the sampler grids (2026-10-29).

    A UniPC grid places its nodes by the shift warp s*u/(1+(s-1)*u), and the noise levels a stream saw in training
    follow its own training shift, so by default each grid takes it: the video's is
    ``rectified_flow_training_config.shift`` (an int, or a dict keyed by the resolution bucket the checkpoint trained
    at; 3 at "256"), the action's is the video's under the shared schedule (the action tokens are noised with the
    video's sigma) and ``shift_action`` (else the int ``shift``) under the independent one. ``--shift`` pins the video
    grid, and the action-only grids too unless ``--action-shift`` is given: that is how every cell served before this
    change ran (5.0 everywhere). ``--action-shift`` pins the action-only grids alone.
    """

    def get(key: str, default: Any = None) -> Any:
        if isinstance(rf_cfg, (dict, DictConfig)):
            return rf_cfg.get(key, default)
        return getattr(rf_cfg, key, default)

    if shift is not None:
        video, video_src = float(shift), "--shift"
    else:
        s = get("shift")
        if get("use_dynamic_shift", False):
            raise ValueError("the checkpoint trained with use_dynamic_shift (shift from the token count); pass --shift")
        if isinstance(s, (int, float)) and not isinstance(s, bool):
            video, video_src = float(s), "the training shift"
        else:
            table = dict(s)
            if any(str(k).startswith("dynamic_shift_base_num_tokens") for k in table):
                raise ValueError(f"the training shift {table} is a dynamic shift (shift from the token count); pass --shift")
            if resolution is None or resolution not in table:
                raise ValueError(
                    f"the training shift is per resolution bucket {sorted(table)} and this checkpoint's bucket is "
                    f"{resolution!r}; pass --shift"
                )
            video, video_src = float(table[resolution]), f"the training shift of bucket {resolution!r}"
    if action_shift is not None:
        action, action_src = float(action_shift), "--action-shift"
    elif shift is not None:
        action, action_src = video, "--shift"
    elif get("independent_action_schedule", False):
        sa = get("shift_action")
        if sa is None:
            sa = get("shift")
            if not isinstance(sa, (int, float)) or isinstance(sa, bool):
                raise ValueError("independent action schedule with shift_action unset and a per-bucket shift; pass --action-shift")
        action, action_src = float(sa), "the training shift_action (independent action schedule)"
    else:
        action, action_src = video, "the video's (shared schedule: the action rides the video sigma)"
    return video, action, f"video grid shift {video:g} from {video_src}; action-only grid shift {action:g} from {action_src}"


def _seed_rows_noise(x: torch.Tensor, noisy: torch.Tensor, bounds: list[tuple[int, int]], seeds: list[int]) -> None:
    """In place: fresh N(0, 1) on the ``noisy`` rows of the packed action stream ``x`` [N, D]. Item j owns rows
    ``bounds[j]`` and draws them from its own generator seeded ``seeds[j]``, so its noise does not depend on the rest of
    the batch. One item spanning every row is exactly the single seeded draw the action-only paths always made."""
    assert len(bounds) == len(seeds), f"{len(bounds)} row ranges for {len(seeds)} seeds"
    for (a, b), s in zip(bounds, seeds):
        g = torch.Generator(device=x.device)
        g.manual_seed(int(s))
        seg, m = x[a:b], noisy[a:b]
        seg[m] = torch.randn(seg[m].shape, generator=g, device=x.device, dtype=torch.float32)


def _resize_chw_to(img_chw_uint8: torch.Tensor, target_h: int, target_w: int) -> torch.Tensor:
    """Resize a ``[3,H,W]`` uint8 RGB tensor to ``(target_h, target_w)`` (bilinear).

    Used to snap clean video-history frames onto the same spatial grid as the
    (already-resized) current observation so the whole clip stacks cleanly.
    """
    _, h, w = img_chw_uint8.shape
    if h == target_h and w == target_w:
        return img_chw_uint8
    hwc = img_chw_uint8.permute(1, 2, 0).cpu().numpy()  # [H,W,3]
    resized = Image.fromarray(hwc).resize((target_w, target_h), resample=Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.uint8).copy()
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()  # [3,target_h,target_w]


def _strip_data_url_prefix(b64: str) -> str:
    # Accept "data:image/png;base64,...." as well as raw base64.
    if "," in b64 and b64[:64].lower().startswith("data:"):
        return b64.split(",", 1)[1].strip()
    return b64.strip()


def _b64decode_loose(b64: str) -> bytes:
    """
    Decode base64 permissively.

    The simulator/client may include whitespace/newlines, omit padding, or use urlsafe base64.
    """
    s = _strip_data_url_prefix(b64)
    s = "".join(s.split())  # remove whitespace/newlines
    pad = (-len(s)) % 4
    if pad:
        s = s + ("=" * pad)
    try:
        return base64.b64decode(s, validate=False)
    except binascii.Error:
        return base64.urlsafe_b64decode(s)


def _decode_base64_png_to_rgb_uint8(image_b64: str) -> torch.Tensor:
    """
    Returns a tensor with shape (3, H, W), dtype uint8, RGB.
    """
    try:
        raw = _b64decode_loose(image_b64)
    except (binascii.Error, ValueError) as e:
        raise ValueError(f"Invalid base64 image: {e}") from e

    with Image.open(io.BytesIO(raw)) as img:
        img = img.convert("RGB")
        # Pillow can expose a read-only view; make it writable to avoid PyTorch warnings/UB.
        arr = np.asarray(img, dtype=np.uint8).copy()
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected RGB image, got shape {arr.shape}")
    chw = torch.from_numpy(arr).permute(2, 0, 1).contiguous()  # [3,H,W]
    return chw


def _video_tensor_to_pil_images(video_c_t_h_w: torch.Tensor) -> list[Image.Image]:
    """
    Convert (C, T, H, W) float tensor in [-1,1] or [0,1] to a list of PIL RGB frames.
    """
    if video_c_t_h_w.dim() != 4:
        raise ValueError(f"Expected (C,T,H,W), got {tuple(video_c_t_h_w.shape)}")
    if int(video_c_t_h_w.shape[0]) != 3:
        raise ValueError(f"Expected C=3 RGB, got C={int(video_c_t_h_w.shape[0])}")

    images: list[Image.Image] = []
    t = int(video_c_t_h_w.shape[1])
    for ti in range(t):
        frame = video_c_t_h_w[:, ti].detach().cpu().float()
        if frame.min().item() < 0.0:
            frame = (frame + 1.0) / 2.0
        frame = frame.clamp(0.0, 1.0)
        frame_uint8 = (frame * 255.0).round().to(torch.uint8)  # [3,H,W]
        hwc = frame_uint8.permute(1, 2, 0).numpy()  # [H,W,3]
        images.append(Image.fromarray(hwc))
    return images


def _save_gif(frames: list[Image.Image], path: Path, fps: int) -> None:
    if not frames:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    duration_ms = max(1, int(round(1000.0 / float(fps))))
    frames[0].save(
        path,
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=False,
    )

    print(f"Saved gif to {path}")


def _save_policy_request_dump(
    *,
    dump_root: Path,
    request_id: int,
    request_json: dict[str, Any],
    obs_chw_uint8: torch.Tensor,
    pred_action: list[list[float]],
    pred_video_c_t_h_w: torch.Tensor | None,
    fps: int,
) -> None:
    """
    Dump input observation, predicted actions, and rollout video for offline debugging.
    Creates:
      - request.json
      - observation.png
      - history_frames/hist_XXX.png (if the client sent history_images, oldest first)
      - action_output.json
      - rollout.gif (if pred_video provided)
      - rollout_frames/frame_XXX.png (if pred_video provided)
    """
    ts = datetime.datetime.now(tz=datetime.timezone.utc).strftime("%Y%m%d_%H%M%S_%fZ")
    out_dir = dump_root / f"{ts}_req{request_id:06d}"
    out_dir.mkdir(parents=True, exist_ok=False)

    # Save request JSON. The base64 payloads are written out as PNGs instead of
    # inlined: history_images alone is num_history_video_latents*tcf full frames,
    # which would dwarf the rest of the file. The replacement string keeps the
    # frame COUNT visible, which is what tells you whether a history checkpoint
    # actually received its history or silently fell back to replication.
    request_json_copy = {k: v for k, v in request_json.items() if k not in ("image", "history_images")}
    request_json_copy["image"] = "<saved as observation.png>"
    history_images = request_json.get("history_images")
    if isinstance(history_images, (list, tuple)):
        hist_dir = out_dir / "history_frames"
        hist_dir.mkdir(parents=True, exist_ok=True)
        for i, item in enumerate(history_images):
            try:
                Image.open(io.BytesIO(base64.b64decode(item))).convert("RGB").save(hist_dir / f"hist_{i:03d}.png")
            except Exception as e:  # noqa: BLE001 — a dump must never break serving
                log.warning(f"[action-server] could not decode history_images[{i}] for dump: {e}")
        request_json_copy["history_images"] = f"<{len(history_images)} frames saved as history_frames/hist_*.png>"
    (out_dir / "request.json").write_text(json.dumps(request_json_copy, indent=2), encoding="utf-8")

    # Save observation image
    obs_hwc = obs_chw_uint8.permute(1, 2, 0).cpu().numpy()  # [H,W,3]
    obs_img = Image.fromarray(obs_hwc)
    obs_img.save(out_dir / "observation.png")

    # Save predicted actions
    action_output = {"action": pred_action}
    (out_dir / "action_output.json").write_text(json.dumps(action_output, indent=2), encoding="utf-8")

    if pred_video_c_t_h_w is None:
        return

    # Save rollout video
    frames = _video_tensor_to_pil_images(pred_video_c_t_h_w)
    _save_gif(frames, out_dir / "rollout.gif", fps=fps)

    # Save individual frames
    frames_dir = out_dir / "rollout_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    for i, frame in enumerate(frames):
        frame.save(frames_dir / f"frame_{i:03d}.png")


def _save_failed_request_dump(
    *,
    dump_root: Path,
    request_id: int,
    request_json: dict[str, Any],
    error: str,
) -> None:
    """
    Dump request + error even if inference fails.
    Best-effort: will try to decode and save observation image if present.
    """
    ts = datetime.datetime.now(tz=datetime.timezone.utc).strftime("%Y%m%d_%H%M%S_%fZ")
    out_dir = dump_root / f"{ts}_req{request_id:06d}_ERROR"
    out_dir.mkdir(parents=True, exist_ok=False)

    # Save request JSON (without base64 image)
    request_json_copy = {k: v for k, v in request_json.items() if k != "image"}
    if "image" in request_json:
        request_json_copy["image"] = "<attempted to save as observation.png>"
    (out_dir / "request.json").write_text(json.dumps(request_json_copy, indent=2), encoding="utf-8")
    (out_dir / "error.txt").write_text(error, encoding="utf-8")

    try:
        image_b64 = request_json.get("image")
        if isinstance(image_b64, str):
            img_chw_uint8 = _decode_base64_png_to_rgb_uint8(image_b64)
            obs_hwc = img_chw_uint8.permute(1, 2, 0).cpu().numpy()  # [H,W,3]
            Image.fromarray(obs_hwc).save(out_dir / "observation.png")
    except Exception:
        # Ignore any dump failures.
        return


def _ts() -> str:
    return datetime.datetime.now(tz=datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _load_introspection_config_dict(setup_args: OmniSetupArgs) -> dict:
    """Load the full experiment config as a plain dict for prompt-augmentation
    introspection.

    For ``MODULE`` (``.py``) configs, ``OmniInference.create`` saves the
    structured config to ``setup_args.output_dir / 'config.yaml'`` via
    ``cosmos_framework.inference.common.config.save_config`` immediately after model load. For
    ``YAML`` / ``JSON`` configs we just deserialize the source file directly.
    """
    if setup_args.config_file_type == ConfigFileType.MODULE:
        saved = Path(setup_args.output_dir) / "config.yaml"
        if saved.exists():
            return deserialize_config_dict(saved)
        # Fallback: re-parse the .py module without instantiating anything.
        import importlib

        from cosmos_framework.inference.common.config import unstructure_config
        from cosmos_framework.utils import config_helper

        config_module = importlib.import_module(config_helper.get_config_module(setup_args.config_file))
        config = config_module.make_config()
        config = config_helper.override(
            config, ["--", f"experiment={setup_args.experiment}", *setup_args.experiment_overrides]
        )
        return unstructure_config(config, invalid="ignore")

    return deserialize_config_dict(Path(setup_args.config_file))


# ---------------------------------------------------------------------------
# CLI args
# ---------------------------------------------------------------------------


class ActionServerArgs(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(extra="forbid", use_attribute_docstrings=True)

    # We deliberately do NOT expose the full ``OmniSetupOverrides`` (i.e. no
    # ``setup: SetupOverrides`` field). That would surface every
    # ``setup.sample_overrides.*`` knob (``--guidance``, ``--seed``,
    # ``--num-steps``, ...) which collides with our own server-level defaults.
    # Instead we reuse the shared checkpoint/config args and build
    # ``OmniSetupOverrides`` programmatically in ``build_setup_overrides``.

    checkpoint: tyro.conf.OmitArgPrefixes[CheckpointOverrides] = CheckpointOverrides.model_construct()
    """Checkpoint and config loading configuration. ``use_ema_weights`` lives here and
    defaults True at inference (suppressed from CLI) -> evals load net_ema by default."""

    output_dir: Path | None = None
    """Output directory for ``OmniInference`` (saved config.yaml, benchmarks).
    Defaults to ``--dump-dir`` if set, else ``/tmp/cosmos3_action_server``."""

    # ----- single-rank parallelism / sampler ----------------------------------
    sampler: Literal["unipc", "edm"] = "unipc"
    """Diffusion sampler used by ``OmniInference``."""

    # ----- torch.compile / CUDA graphs ----------------------------------------
    # ``from_pretrained_dcp`` overwrites ``model.config.compile`` wholesale with
    # the ``CompileConfig`` built from ``OmniSetupArgs``, so a ``compile:`` block
    # in the checkpoint's eval YAML is silently ignored. These flags are the only
    # way to reach it from this server.
    use_cuda_graphs: bool = False
    """Capture the denoise loop into CUDA graphs. Big latency win (the per-step
    launch overhead dominates at 4 steps), but pins shapes -- keep off unless the
    request shape is fixed, as in a fixed-resolution single-view eval."""
    compiled_region: Literal["all", "language"] = "all"
    """Which region ``torch.compile`` covers. The cudagraph eval configs use
    ``language``."""
    compile_dynamic: bool = True
    """Compile for dynamic shapes. Must be False for CUDA graph capture to help."""

    compile_vae_encode: bool = False
    """AOT-compile the VAE tokenizer's chunk encode at startup.

    The VAE encode runs EAGER on the serving path -- ``CompileTokenizer`` is a
    *training* callback (``trainer.callbacks``) and never reaches inference.
    Measured at 59.7ms of a 154.6ms generate call for RoboCasa 256x256 single
    view, i.e. the largest non-denoise cost. Adds AOT compile time to startup."""
    vae_compile_resolutions: tuple[str, ...] = ("256",)
    """Resolution keys to AOT-compile (see ``VIDEO_RES_SIZE_INFO``). Must cover
    every resolution the server will be asked for; an uncompiled shape silently
    falls back to eager."""
    vae_compile_aspect_ratio: str | None = None
    """Restrict compilation to one aspect ratio (e.g. ``"1,1"`` for square
    256x256). ``None`` compiles every ratio for each resolution -- safer for a
    mixed-shape eval, slower to start."""

    # ----- sampling defaults (per-request, used when client doesn't override) --
    seed: int = 0
    """Base seed for ``model.generate_samples_from_batch``. Unless
    ``--deterministic-seed`` is set, it only seeds the per-request RNG."""
    deterministic_seed: bool = False
    """Reuse ``--seed`` for every request instead of advancing a per-request RNG.

    Off by default: a fixed seed makes every replan denoise from the SAME noise
    vector, so the policy's sampling error is perfectly correlated across the
    rollout and a bad chunk repeats instead of being resampled. The robolab
    released-policy servers advance the seed per request; this mirrors them."""
    guidance: float = 3.0
    """Guidance scale for denoising (robolab released-policy default)."""
    num_steps: int = 4
    """Number of denoising steps (robolab released-policy default)."""
    action_prefill_steps: int = 0
    """one_way only: >0 splits the video and action step counts.

    0 (default) = the released behaviour: ONE joint sampler advances the video latents
    and the action rows together for ``num_steps`` steps, so the backbone runs
    ``num_steps`` times and both modalities share a step count.

    >0 = the prefill path: the backbone runs ONCE (the video generator takes a single
    step), its per-layer K/V are captured, and the ActionDiT is then integrated for this
    many Euler steps against that FIXED cache. Legal because the one-way invariant makes
    the backbone output independent of the action tokens, so the K/V are a function of
    video and text alone (network.prefill_backbone_kv). This is the same serving shape
    the dit4dit head has always had — capture once, integrate the action several times —
    which is what makes the two arms comparable at all."""
    action_after_video_steps: int = 0
    """one_way only: >0 = "video first, then the action on its own" (2026-10-26).

    The video generator runs the released JOINT sampler for ``--num-steps`` V steps (UniPC,
    ``--shift``, ``--guidance``). The expert (ActionDiT) is not computed during those video
    steps (2026-10-27): for the sampler call its forward is a recorder that keeps each call's
    arguments (the per-layer K/V capture) and returns zeros for the action tokens in place of
    the expert's output. The one_way backbone never reads the action tokens (its pack has
    them stripped), and UniPC updates every latent element on its own (no thresholding), so
    the video and the K/V capture are exactly what the joint sampler makes. The per-layer
    backbone K/V of the sampler's LAST backbone forward are kept — for V=4 on the shift-5
    grid that is the video at the sigma node 0.625, i.e. the state the 4th denoising step
    reads (with ``--guidance`` != 1, the cond and the uncond capture of that last step).
    Cost per request with c = 2 under CFG, else 1: c*V backbone forwards + c*A expert
    forwards (the joint V-step path pays c*V + c*V, and the first version of this mode paid
    c*V + c*V + c*A). The ActionDiT is then
    Euler-integrated from fresh noise for this many steps on the same UniPC shift grid
    against that fixed capture (the prefill path's numerics: x <- x - (sigma_i -
    sigma_{i+1}) * v, timesteps stamped at sigma / timestep_scale, noise seeded like
    ``--action-prefill-steps``). With ``--guidance`` != 1 the last cond and uncond captures
    are both kept and the velocities are combined v_u + g * (v_c - v_u).

    Legal for the same reason as the prefill path: under one_way the backbone pack has its
    action rows stripped, so the captured K/V are a function of the video state and text
    alone. Refused for other couplings, together with ``--action-prefill-steps``, and for
    checkpoints trained with ``capture_sigma_future`` (their forward takes the capture from
    a sigma stamp, not from the video state). 0 (default) = off."""
    action_solver: Literal["euler", "unipc"] = "euler"
    """Integrator of the action-only loop of ``--action-prefill-steps`` / ``--action-after-video-steps`` (2026-10-27).

    "euler" (default, the numerics both paths have always had): x <- x - (sigma_i - sigma_{i+1}) * v on the
    ``--shift`` grid, each step stamped at sigma / timestep_scale. "unipc": the released joint sampler's
    integrator — FlowUniPCMultistepScheduler (solver_order 2, bh2, x0 prediction, lower_order_final, corrector on),
    built the way the model's own inference sampler builds it (rectified_flow_inference_config num_train_timesteps,
    shift, use_dynamic_shifting; then set_timesteps(steps, shift=--shift)), each step stamped with the scheduler's
    own timestep, the value the joint sampler hands the expert. Its nodes are the Euler grid's to < 0.1 %; only the
    update rule changes. The capture the steps read and the starting noise are unchanged. Refused when neither
    action-only path is on (the joint sampler integrates with UniPC already)."""
    action_pad_zero: bool = True
    """Padded action dims (>= raw_action_dim) are held at exactly 0 in the action-only loop of
    ``--action-prefill-steps`` / ``--action-after-video-steps``, as training (x_t zeroed there) and the joint sampler
    (noise and velocity zeroed there) do (2026-10-27, user: never noise in a non-action dim, in any train or serve
    path). Always on: --no-action-pad-zero is refused. The loop shipped before 2026-10-27 13:xx KST drew noise in those
    dims and moved it with the expert's raw velocity; cells served that way (tags ap1 / ap4 / v4a1 / v4a4 / ap4u) are
    pre-fix and are not reused -- the fixed cells carry the az* tags."""
    shift: float | None = None
    """UniPC sampler shift. Unset (default): each grid takes its stream's training shift (_resolve_serving_shifts):
    the video's waver shift of the checkpoint's resolution bucket (3 at "256"), and for the action-only loops of
    --action-prefill-steps / --action-after-video-steps the action's own (shift_action under the independent
    schedule). Set: that value on every grid, the serving of cells run before 2026-10-29 (5.0). A single joint
    step barely depends on it: UniPC starts at sigma 0.999 warped by the shift (0.99967 at 3, 0.99980 at 5). The
    dit4dit head keeps its own inference_time_shift (5.0) unless this is set."""
    action_shift: float | None = None
    """Shift of the action-only grids alone (--action-prefill-steps / --action-after-video-steps). Unset: the
    action's training shift, or --shift when that is set."""
    fps: int = 20
    """Frames per second used for both prompt augmentation and rollout encoding."""
    dit4dit_time_schedule: Literal["uniform", "beta", "shift"] = "uniform"
    """Time grid for the WAM head's Euler integration (coupling='dit4dit' only).

    "uniform" is the source behavior (t = 1, .75, .5, .25). "beta" moves the nodes to
    quantiles of the head's TRAINING time density Beta(1.5, 1) -> 1, .825, .630, .397,
    so the steps land where the head was supervised. "shift" puts the head on the SAME
    grid the ActionDiT arms serve on: the UniPC warp s*u/(1+(s-1)*u) at ``--shift``
    (default 5.0) -> 1, .938, .833, .625 — the right choice for a head trained on the
    video tower's waver density. ``--shift`` is otherwise inert for this coupling and
    only takes effect here. Ignored (with a warning) on non-dit4dit checkpoints."""
    dit4dit_guidance: float = 1.0
    """Classifier-free guidance for the WAM head (coupling='dit4dit' only).

    1.0 = OFF and bit-identical to the pre-CFG serving path: one extraction forward, no
    uncond branch. Above 1.0 the backbone runs the extraction forward TWICE — captioned
    and caption-dropped, with the same future-latent noise — and every Euler step
    extrapolates v = v_uncond + g*(v_cond - v_uncond). That is the same text-only-drop
    contract ``--guidance`` gives the ActionDiT arms (which serve at 3.0), and the head
    needs no retraining for it: the dataset's cfg_dropout_rate=0.1 already emptied the
    caption for 1 sample in 10, so the features it conditions on include the
    unconditional ones.

    Note the ceiling: the capture is ONE-SHOT (the features do not depend on the head's
    t), so unlike the ActionDiT path — where CFG also improves the co-denoised video
    latents the expert re-reads every step — this buys a single sharper conditioning set,
    not a per-step one. Cost: 2 backbone captures + 2x the head's 4 forwards per call.
    Ignored (with a warning) on non-dit4dit checkpoints."""

    # ----- action policy parameters -------------------------------------------
    action_chunk_size: int | None = None
    """Number of action steps to predict. Defaults to ``chunk_length`` /
    ``num_action_per_chunk`` from the experiment config (or 16)."""
    video_chunk_length: int | None = None
    """Guard only: the video horizon (native steps) the checkpoint was trained with. The clip length
    always comes from ``video_chunk_length`` in the experiment config (the action chunk when absent);
    passing this flag makes the server refuse to start unless it equals that value."""
    action_video_freq_ratio: int | None = None
    """Temporal stride by which the VIDEO clip (only) was subsampled during
    training (DiT4DiT / FastWAM style; see ``libero_lerobot_dataset``). The
    conditioning video at eval is built with ``video_chunk//ratio + 1`` frames and the
    model scales ``fps_vision`` down by this ratio so the sparser video latents
    land at the right real time relative to the native-rate actions. Defaults to
    ``action_video_freq_ratio`` from the experiment config (or 1 = no
    subsampling, paper behavior), so ratio-1 checkpoints are unaffected."""
    num_history_video_latents: int | None = None
    """Number of clean VIDEO history latents the checkpoint was trained to
    condition on, prepended BEFORE the current frame (DiT4DiT / FastWAM style
    observation history; see ``libero_lerobot_dataset``). When > 0 the
    conditioning clip is built as ``H*tcf`` strided past frames (supplied by the
    client as ``history_images``) followed by the current frame, the leading
    ``H+1`` vision latents are marked clean, and the action mRoPE offset is
    shifted to match training. Defaults to ``num_history_video_latents`` from the
    experiment config (or 0 = paper single-frame conditioning), so history-free
    checkpoints are unaffected."""
    video_temporal_downsample: int | None = None
    """Causal-VAE temporal compression factor (``tcf``, frames per latent) used to
    size the video-history window and the action mRoPE offset. Defaults to
    ``video_temporal_downsample`` from the experiment config (or 4). Only matters
    when ``num_history_video_latents`` > 0."""
    max_action_dim: int | None = None
    """Maximum action dimension. Defaults to ``model.config.max_action_dim``
    from the experiment config (or 64)."""
    raw_action_dim: int | None = None
    """Unpadded action dimension used for action-channel masking. Inferred
    from action stats when omitted."""

    # ----- action denormalization ---------------------------------------------
    action_stats_path: Path | None = None
    """Path to action stats JSON for denormalizing predicted actions."""
    action_normalization: ActionNormalization = "auto"
    """Action normalization to invert. ``auto`` reads ``action_normalization``
    from the experiment config (default ``minmax`` if unspecified)."""

    # ----- prompt format ------------------------------------------------------
    format_prompt_as_json: bool | None = None
    """Serve prompts as structured JSON (matching training ``format_prompt_as_json``).
    ``None`` reads the flag from the experiment config; set explicitly to override when
    the eval experiment differs from the checkpoint's training prompt format."""
    prompt_format: PromptFormat | None = None
    """Explicit ``legacy``/``json`` override for the caption format. ``None`` (default)
    defers to ``format_prompt_as_json`` / the experiment config, so LIBERO's auto-detect
    behaviour is unchanged. ``json`` forces the training ``ActionPromptJsonFormatter``
    (what RoboCasa-GR00T's ``format_prompt_as_json=True`` recipe saw); ``legacy`` forces
    the metadata-sentence appenders. Takes precedence over ``format_prompt_as_json``."""
    viewpoint: str | None = None
    """Viewpoint key (e.g. ``concat_view``) whose DEFAULT_VIEWPOINT_TEMPLATES entry becomes
    the JSON prompt's ``cinematography.framing``. Only used with json prompts; ``None`` falls
    back to the experiment config's ``viewpoint`` and finally ``_LIBERO_JSON_VIEWPOINT``."""
    view_description: str | None = None
    """The dataset's ``additional_view_description`` sentence, appended after the viewpoint
    template inside ``cinematography.framing`` (only used with json prompts). It lives in the
    dataset module, not the config, so RoboCasa-GR00T eval must pass it explicitly."""

    resolution_text: ResolutionTextSource = "raw"
    """Which spatial size the ``"This video is of HxW resolution."`` caption
    sentence reports. Training's ``ResolutionTextInfo`` reads ``image_size``,
    i.e. the *padded bucket* the video was resized into (e.g. 320x192), so
    ``bucket`` reproduces the training caption exactly. ``raw`` (the historical
    default) reports the pre-bucket size of the image the client sent (e.g.
    384x256) -- wrong, but it is what every checkpoint evaluated so far was
    served with, so it stays the default to keep those numbers comparable."""

    # ----- state-prefix conditioning ------------------------------------------
    state_stats_path: Path | None = None
    """Path to the STATE normalizer stats JSON (e.g.
    ``normalizer_stats/gr1_lerobot_state_stats.json``) for checkpoints trained
    with ``state_prefix: true``. When set, every policy request must carry a raw
    ``state`` vector (same joint selection/order as the training dataset's state
    feature); it is normalized with ``--state-normalization``, zero-padded to
    ``max_action_dim``, and prepended to the action stream as ONE clean
    (noise-free, non-predicted) conditioning token — exactly the dataset's
    ``history_action`` path (gr1_lerobot_dataset + ActionTransformPipeline).
    Startup fails if the checkpoint config declares ``state_prefix: true`` and
    this is unset, preventing a silent train/eval mismatch."""
    state_normalization: Literal["quantile", "meanstd", "minmax"] = "quantile"
    """Normalization applied to the state-prefix token before injection. The
    state-prefixing datasets (gr1) hardcode quantile, hence the default."""

    # ----- rollout video ------------------------------------------------------
    decode_video: bool = False
    """VAE-decode the generated video latents and return them as base64 PNG
    frames. Off by default for action-policy eval: closed-loop control only
    needs the action chunk (extracted before decode), and policy-mode sampling
    co-generates the video latents regardless, so the decode + PNG encode is
    pure overhead per request. Mirrors the RoboLab server's ``--decode-video``.
    Required for ``--dump-dir`` rollout gifs; turn it on for offline debugging."""

    # ----- debug dumps --------------------------------------------------------
    dump_dir: Path | None = None
    """If set, dump observations, predicted actions, and rollout videos under
    this directory for offline debugging. Requires ``--decode-video``."""
    dump_every: int = 1
    """Dump every N-th request (only used when ``--dump-dir`` is set)."""

    # ----- HTTP server --------------------------------------------------------
    host: str = "0.0.0.0"
    """HTTP host to bind."""
    port: int = 8000
    """HTTP port to bind."""
    http_400_on_error: bool = False
    """If set, return HTTP 400 on inference errors. Default is HTTP 200 with an
    empty action list, matching the legacy simulator client expectations."""

    # ----- guardrails ---------------------------------------------------------
    guardrails: bool = False
    """Enable text/video safety guardrails. Off by default for action-policy
    eval: guardrails are irrelevant to closed-loop control and pull the gated
    ``nvidia/Cosmos-Guardrail1`` checkpoint, which fails to download without HF
    repo approval. Pass ``--guardrails`` to re-enable."""

    # ----- developer utilities ------------------------------------------------
    run_validation: bool = False
    """If set, run a one-shot validation/training batch through the model on
    startup (developer debugging only)."""

    def build_setup_overrides(self) -> OmniSetupOverrides:
        """Build an ``OmniSetupOverrides`` from checkpoint and server fields.

        Required fields (``checkpoint_path``) must be present; optional fields
        keep their ``OmniSetupOverrides`` defaults when not specified by the
        user.
        """
        if not getattr(self.checkpoint, "checkpoint_path", ""):
            raise ValueError("--checkpoint-path is required")

        output_dir = self.output_dir or self.dump_dir or DEFAULT_FALLBACK_OUTPUT_DIR

        base = OmniSetupOverrides.model_validate(self.checkpoint.model_dump())
        base.output_dir = output_dir
        base.sampler = self.sampler
        base.guardrails = self.guardrails
        base.use_cuda_graphs = self.use_cuda_graphs
        base.compiled_region = self.compiled_region
        base.compile_dynamic = self.compile_dynamic
        return base


# ---------------------------------------------------------------------------
# Service implementation (predict path is a verbatim port from the previous
# evaluation/action/http_inference_server.py).
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ActionServerConfig:
    """Internal snapshot of the resolved CLI args, threaded through the service.

    Kept as a plain dataclass (vs. carrying ``ActionServerArgs`` directly) so
    request-time code can ``replace(...)`` individual fields after model load.
    """

    seed: int
    deterministic_seed: bool
    guidance: float
    dit4dit_guidance: float
    num_steps: int
    action_prefill_steps: int
    action_after_video_steps: int
    action_solver: str
    action_pad_zero: bool
    shift_video: float | None
    shift_action: float | None
    fps: int
    action_chunk_size: int
    video_chunk_length: int
    action_video_freq_ratio: int
    num_history_video_latents: int
    video_temporal_downsample: int
    max_action_dim: int
    raw_action_dim: int | None
    decode_video: bool
    dump_dir: Path | None
    dump_every: int
    http_400_on_error: bool
    action_stats_path: Path | None
    action_normalization: ActionNormalization
    resolution_text: ResolutionTextSource
    viewpoint: str | None
    view_description: str | None
    state_stats_path: Path | None
    state_normalization: str
    experiment_name: str
    checkpoint_dir: str


class ActionModelService:
    def __init__(self, args: ActionServerArgs) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for OmniMoTModel inference in this repo.")

        # OmniInference internally calls into FSDP / DTensor parallelize utilities
        # that expect a process group; create a single-rank PG when not under
        # torchrun (init_script() only inits the PG when WORLD_SIZE>1).
        maybe_init_distributed()

        setup_overrides = args.build_setup_overrides()
        setup_args = setup_overrides.build_setup()
        init_output_dir(setup_args.output_dir)
        setup_args = disable_runtime_ema_for_frozen_config(setup_args)

        # Surface the resolved max_action_dim into the experiment config when
        # the user explicitly overrode it on the CLI; matches the previous
        # ``experiment_opts=[f"model.config.max_action_dim={...}"]`` plumbing.
        if args.max_action_dim is not None:
            setup_args.experiment_overrides = [
                *setup_args.experiment_overrides,
                f"model.config.max_action_dim={int(args.max_action_dim)}",
            ]

        log.info(
            f"[action-server] loading model: config_file='{setup_args.config_file}' "
            f"({setup_args.config_file_type}) experiment='{setup_args.experiment}' "
            f"checkpoint_path='{setup_args.checkpoint_path}'"
        )

        # OmniInference dispatches between MODULE (.py) and YAML/JSON loaders.
        pipe = OmniInference.create(setup_args)
        self.pipe: OmniInference = pipe
        self.model = pipe.model
        self.model.eval()
        # OmniInference always uses OmniSetupArgs at runtime, but the base class
        # types the attribute as the more general SetupArgs.
        assert isinstance(pipe.setup_args, OmniSetupArgs)
        self.setup_args: OmniSetupArgs = pipe.setup_args
        self.experiment_config: dict = _load_introspection_config_dict(self.setup_args)

        # coupling='dit4dit' (WAM head) checkpoints have no ActionDiT and no action
        # tokens in the backbone pack, so the sampler path below does not apply: the
        # head runs its own 4-step Euler over one captured mid-layer feature. Detect it
        # from the loaded network and route the two predict paths accordingly.
        _ae_cfg = getattr(getattr(self.model, "net", None), "action_expert_config", None)
        self._dit4dit: bool = getattr(_ae_cfg, "coupling", None) == "dit4dit"
        # Sampler shifts (_resolve_serving_shifts). A per-bucket training shift with no bucket in the config (LIBERO:
        # resolution=None, the bucket comes from the image size) is resolved from the first request's bucket, the
        # rule training applies; until then the shifts read None.
        self._shift_args = (args.shift, args.action_shift)
        self._shift_video: float | None = None
        self._shift_action: float | None = None
        _rf = self.model.config.rectified_flow_training_config
        _rf_shift = _rf.get("shift") if isinstance(_rf, (dict, DictConfig)) else getattr(_rf, "shift", None)
        _bucket = _extract_str_from_config(self.experiment_config, "resolution")
        if _bucket is not None or args.shift is not None or not isinstance(_rf_shift, (dict, DictConfig)):
            self._resolve_shifts(_bucket)
        else:
            log.info("[SERVE-SHIFT] per-bucket training shift and no bucket in the config: resolved at the first request")
        # --action-prefill-steps splits the video and action step counts, which only the
        # one_way coupling can do (its backbone output is independent of the action, so
        # the captured K/V survive across action steps). Refuse rather than silently fall
        # back: the flag is the whole point of the run that passes it.
        if int(args.action_prefill_steps) > 0:
            _coupling = getattr(_ae_cfg, "coupling", None)
            assert _coupling == "one_way", (
                f"--action-prefill-steps={args.action_prefill_steps} needs coupling='one_way' "
                f"(got {_coupling!r}). The dit4dit head already serves this way — its step "
                f"count is the head's own num_inference_timesteps — and joint recomputes the "
                f"K/V every step by construction."
            )
            log.info(
                f"[action-server] action-prefill: video generator on ONE step (sigma 1, "
                f"future latents pure noise), ActionDiT integrated for "
                f"{int(args.action_prefill_steps)} Euler steps on the UniPC shift="
                f"{_shift_str(self._shift_action)} grid against the fixed capture. --num-steps"
                f"={int(args.num_steps)} does NOT apply on this path."
            )
        if int(args.action_after_video_steps) > 0:
            _coupling = getattr(_ae_cfg, "coupling", None)
            assert _coupling == "one_way", (
                f"--action-after-video-steps={args.action_after_video_steps} needs coupling='one_way' "
                f"(got {_coupling!r}): only there is the backbone K/V independent of the action rows."
            )
            assert int(args.action_prefill_steps) == 0, (
                "--action-after-video-steps and --action-prefill-steps are two different serving shapes; pass one."
            )
            assert getattr(_ae_cfg, "capture_sigma_future", None) is None, (
                f"--action-after-video-steps keeps the K/V of the video STATE at the last sampler step, but this "
                f"checkpoint's forward takes its capture from a sigma={_ae_cfg.capture_sigma_future} stamp "
                f"(capture_sigma_future); use --action-prefill-steps for it."
            )
            assert int(args.num_steps) >= 1, "--action-after-video-steps needs --num-steps >= 1 video steps"
            log.info(
                f"[action-server] action-after-video: video on the JOINT sampler for --num-steps="
                f"{int(args.num_steps)} (UniPC shift={_shift_str(self._shift_video)}, guidance={float(args.guidance)}) with the "
                f"ActionDiT not computed during those steps (zeros for the action tokens, which the one_way backbone never "
                f"reads); the K/V of its LAST step are kept (cond and "
                f"uncond under CFG); "
                f"the ActionDiT "
                f"is then integrated for {int(args.action_after_video_steps)} Euler steps from fresh noise "
                f"on the shift={_shift_str(self._shift_action)} grid against that capture."
            )
        if str(args.action_solver) != "euler":
            assert int(args.action_prefill_steps) > 0 or int(args.action_after_video_steps) > 0, (
                f"--action-solver={args.action_solver} sets the integrator of the action-only loop of "
                f"--action-prefill-steps / --action-after-video-steps; with neither, the joint sampler serves and it "
                f"integrates with UniPC already."
            )
            log.info(
                f"[action-server] action-only loop integrator: {args.action_solver} (the joint sampler's "
                f"FlowUniPCMultistepScheduler on the shift={_shift_str(self._shift_action)} grid) in place of the Euler steps above."
            )
        if not bool(args.action_pad_zero):
            raise ValueError(
                "--no-action-pad-zero is refused: padded action dims are never noised (user 2026-10-27); the action-only "
                "loop holds them at 0 like training and the joint sampler."
            )
        if int(args.action_prefill_steps) > 0 or int(args.action_after_video_steps) > 0:
            log.info("[action-server] action-only loop: padded action dims held at 0, as in training and the joint sampler.")
        if self._dit4dit:
            head = self.model.net.action_dit
            head.config.inference_time_schedule = str(args.dit4dit_time_schedule)
            # 'shift' is the only mode where --shift reaches the head (the same UniPC warp the ActionDiT arms serve
            # with). The head trains on its own time density, not the framework's shift, so without --shift it keeps
            # its own inference_time_shift (5.0).
            if args.shift is not None:
                head.config.inference_time_shift = float(args.shift)
            grid = head._inference_time_grid(head.num_inference_timesteps)
            log.info(
                f"[action-server] coupling=dit4dit — WAM head inference path "
                f"(feature_layer{'s' if getattr(_ae_cfg, 'dit4dit_feature_layers', None) else ''}="
                f"{getattr(_ae_cfg, 'dit4dit_feature_layers', None) or 'L%d' % _ae_cfg.dit4dit_feature_layer}"
                f", sigma_future="
                f"{_ae_cfg.dit4dit_sigma_future}, head steps="
                f"{head.num_inference_timesteps}); --num-steps/--guidance do not apply to "
                f"the action head (--dit4dit-guidance is the head's own CFG knob)"
                + (
                    f", and its grid shift is {float(head.config.inference_time_shift):g}."
                    if str(args.dit4dit_time_schedule) == "shift"
                    else ", nor does --shift on this time schedule."
                )
            )
            log.info(
                f"[action-server] dit4dit time grid ({args.dit4dit_time_schedule}): "
                + ", ".join(f"{t:.3f}" for t in grid)
            )
            # Read off the checkpoint, never a flag: a head trained on a two-stream K/V
            # served with vision only (or the reverse) is silently wrong, not an error.
            _kv_src = getattr(_ae_cfg, "dit4dit_cross_kv_source", "gen_only")
            log.info(
                f"[action-server] dit4dit cross-attention K/V: {_kv_src} — "
                + (
                    f"future vision tokens ++ L{_ae_cfg.dit4dit_feature_layer} text tokens "
                    "(padded, masked)"
                    if _kv_src == "gen_und"
                    else "future vision tokens only"
                )
            )
            # Same "read it off the checkpoint" rule for the K/V STAGE: an attn_kv head
            # served hidden states (or the reverse) is a shape error at best and a
            # different conditioning at worst.
            _kv_stage = getattr(_ae_cfg, "dit4dit_cross_kv_stage", "hidden")
            log.info(
                f"[action-server] dit4dit cross-attention K/V stage: {_kv_stage} — "
                + (
                    "the backbone's own k/v (k_proj+k_norm+mrope already applied), head queries "
                    f"rotated in the same frame (query_rope={head.query_rope})"
                    if _kv_stage == "attn_kv"
                    else "block-output hidden states, re-projected by the head's to_k/to_v"
                )
            )
            _d4d_g = float(args.dit4dit_guidance)
            log.info(
                "[action-server] dit4dit head CFG: OFF (one extraction forward, "
                "unconditional-free — the pre-CFG path)"
                if _d4d_g == 1.0
                else f"[action-server] dit4dit head CFG: g={_d4d_g} — TWO extraction forwards "
                "(captioned / caption dropped, same future noise), velocity extrapolated every "
                "Euler step. Capture is one-shot, so this sharpens the conditioning once, not "
                "per step."
            )
        else:
            if str(args.dit4dit_time_schedule) != "uniform":
                log.warning(
                    f"[action-server] --dit4dit-time-schedule={args.dit4dit_time_schedule} ignored: "
                    f"this checkpoint is coupling={getattr(_ae_cfg, 'coupling', None)!r}, not dit4dit."
                )
            if float(args.dit4dit_guidance) != 1.0:
                log.warning(
                    f"[action-server] --dit4dit-guidance={args.dit4dit_guidance} ignored: this "
                    f"checkpoint is coupling={getattr(_ae_cfg, 'coupling', None)!r}, not dit4dit. "
                    f"The ActionDiT arms take --guidance instead."
                )

        if args.compile_vae_encode:
            self._compile_vae_encode(args)

        # Resolve action_chunk_size: CLI arg > experiment config > default.
        if args.action_chunk_size is not None:
            resolved_chunk_size = int(args.action_chunk_size)
        else:
            config_chunk = _extract_chunk_length_from_config(self.experiment_config)
            if config_chunk is not None:
                resolved_chunk_size = config_chunk
                log.info(
                    f"[action-server] --action-chunk-size not specified, "
                    f"using chunk_length={resolved_chunk_size} from experiment config"
                )
            else:
                resolved_chunk_size = _DEFAULT_ACTION_CHUNK_SIZE
                log.info(
                    f"[action-server] --action-chunk-size not specified and not found in experiment config, "
                    f"using default={resolved_chunk_size}"
                )

        # Resolve action_video_freq_ratio: CLI > experiment config > default 1.
        # ratio>1 means the VIDEO clip (only) was temporally strided during
        # training (DiT4DiT / FastWAM style); the conditioning video here is then
        # built with chunk//ratio+1 frames and the model scales fps_vision down by
        # the ratio (see omni_mot_model get_data_and_condition). ratio=1 keeps the
        # dense paper behavior, so 1:1 checkpoints are unaffected.
        if args.action_video_freq_ratio is not None:
            resolved_video_freq_ratio = int(args.action_video_freq_ratio)
        else:
            config_ratio = _extract_action_video_freq_ratio_from_config(self.experiment_config)
            if config_ratio is not None:
                resolved_video_freq_ratio = config_ratio
                log.info(
                    f"[action-server] --action-video-freq-ratio not specified, "
                    f"using action_video_freq_ratio={resolved_video_freq_ratio} from experiment config"
                )
            else:
                resolved_video_freq_ratio = 1
                log.info(
                    "[action-server] --action-video-freq-ratio not specified and not found in experiment "
                    "config, using default=1 (no video subsampling, paper behavior)"
                )
        if resolved_video_freq_ratio < 1:
            raise ValueError(f"action_video_freq_ratio must be >= 1, got {resolved_video_freq_ratio}")
        if resolved_chunk_size % resolved_video_freq_ratio != 0:
            # Mirror the training-time constraint (libero_lerobot_dataset): the
            # chunk window must divide evenly by the stride so the video frame
            # indexes line up with the native-rate action chunk.
            raise ValueError(
                f"action_chunk_size ({resolved_chunk_size}) must be divisible by "
                f"action_video_freq_ratio ({resolved_video_freq_ratio})."
            )
        resolved_video_chunk = _resolve_video_chunk_length(
            self.experiment_config, resolved_chunk_size, resolved_video_freq_ratio, args.video_chunk_length
        )
        log.info(
            f"[action-server] video_chunk_length={resolved_video_chunk} (experiment config; the action chunk when "
            f"absent) -> {_clip_num_frames(resolved_video_chunk, resolved_video_freq_ratio)}-frame clip"
        )

        # Resolve num_history_video_latents: CLI > experiment config > default 0.
        # H>0 means the checkpoint conditions on H clean past latents prepended
        # before the current frame; the conditioning clip below then carries
        # H*tcf strided history frames (from the client) ahead of the current
        # frame. Default 0 = paper single-frame conditioning, so history-free
        # checkpoints are unaffected.
        if args.num_history_video_latents is not None:
            resolved_num_history = int(args.num_history_video_latents)
        else:
            config_hist = _extract_dataloader_int_from_config(self.experiment_config, "num_history_video_latents")
            if config_hist is not None:
                resolved_num_history = config_hist
                log.info(
                    f"[action-server] --num-history-video-latents not specified, "
                    f"using num_history_video_latents={resolved_num_history} from experiment config"
                )
            else:
                resolved_num_history = 0
                log.info(
                    "[action-server] --num-history-video-latents not specified and not found in "
                    "experiment config, using default=0 (single-frame conditioning, paper behavior)"
                )
        if resolved_num_history < 0:
            raise ValueError(f"num_history_video_latents must be >= 0, got {resolved_num_history}")

        # Resolve video_temporal_downsample (tcf): CLI > experiment config > 4.
        # Only used when history latents are enabled (sizes the history window and
        # the action mRoPE offset; mirrors the dataset/transform default of 4).
        if args.video_temporal_downsample is not None:
            resolved_tcf = int(args.video_temporal_downsample)
        else:
            config_tcf = _extract_dataloader_int_from_config(self.experiment_config, "video_temporal_downsample")
            resolved_tcf = config_tcf if config_tcf is not None else 4
        if resolved_tcf < 1:
            raise ValueError(f"video_temporal_downsample must be >= 1, got {resolved_tcf}")

        # Resolve max_action_dim: CLI > model config > default (64).
        if args.max_action_dim is not None:
            resolved_max_action_dim = int(args.max_action_dim)
        else:
            model_max_action_dim = getattr(self.model.config, "max_action_dim", None)
            if isinstance(model_max_action_dim, int):
                resolved_max_action_dim = model_max_action_dim
                log.info(
                    f"[action-server] --max-action-dim not specified, "
                    f"using max_action_dim={resolved_max_action_dim} from model config"
                )
            else:
                resolved_max_action_dim = 64
                log.info(
                    f"[action-server] --max-action-dim not specified and not found in model config, "
                    f"using default={resolved_max_action_dim}"
                )

        # Rollout dumps need decoded video; auto-enable decode when dumping so a
        # debugging --dump-dir always yields a rollout gif without a second flag.
        resolved_decode_video = bool(args.decode_video) or args.dump_dir is not None
        if resolved_decode_video and self._dit4dit:
            # The head never runs the video sampler, so there is nothing to decode.
            # An explicit --decode-video is a mistake worth failing on; the one that
            # --dump-dir turned on is not — the dump is still worth having without a
            # gif (observation.png + action_output.json are the parity check).
            if args.decode_video:
                raise ValueError(
                    "--decode-video is not available with coupling='dit4dit': the head path "
                    "never runs the video sampler, so there are no vision samples to decode."
                )
            log.warning(
                "[action-server] --dump-dir with coupling='dit4dit': leaving video decode OFF "
                "(no vision samples exist). Dumps hold the observation and action only."
            )
            resolved_decode_video = False
        elif resolved_decode_video and not args.decode_video:
            log.info("[action-server] --dump-dir set, enabling video decode so rollout gifs are produced")

        self.cfg = ActionServerConfig(
            seed=int(args.seed),
            deterministic_seed=bool(args.deterministic_seed),
            guidance=float(args.guidance),
            dit4dit_guidance=float(args.dit4dit_guidance),
            num_steps=int(args.num_steps),
            action_prefill_steps=int(args.action_prefill_steps),
            action_after_video_steps=int(args.action_after_video_steps),
            action_solver=str(args.action_solver),
            action_pad_zero=bool(args.action_pad_zero),
            shift_video=self._shift_video,
            shift_action=self._shift_action,
            fps=int(args.fps),
            action_chunk_size=resolved_chunk_size,
            video_chunk_length=resolved_video_chunk,
            action_video_freq_ratio=resolved_video_freq_ratio,
            num_history_video_latents=resolved_num_history,
            video_temporal_downsample=resolved_tcf,
            max_action_dim=resolved_max_action_dim,
            raw_action_dim=int(args.raw_action_dim) if args.raw_action_dim is not None else None,
            decode_video=resolved_decode_video,
            dump_dir=args.dump_dir,
            dump_every=int(args.dump_every),
            http_400_on_error=bool(args.http_400_on_error),
            action_stats_path=args.action_stats_path,
            action_normalization=args.action_normalization,
            resolution_text=args.resolution_text,
            viewpoint=(
                args.viewpoint
                or _extract_str_from_config(self.experiment_config, "viewpoint")
                or _LIBERO_JSON_VIEWPOINT
            ),
            view_description=args.view_description,
            state_stats_path=args.state_stats_path,
            state_normalization=str(args.state_normalization),
            experiment_name=setup_args.experiment or "",
            checkpoint_dir=setup_args.checkpoint_path,
        )

        self._lock = threading.Lock()
        self._req_id_lock = threading.Lock()
        self._req_id = 0
        # Per-request sampling RNG (see ActionServerArgs.deterministic_seed).
        self._seed_rng = np.random.default_rng(self.cfg.seed)

        self.append_duration_fps = _extract_bool_from_config(
            self.experiment_config, "append_duration_fps", default=True
        )
        self.append_resolution_info = _extract_bool_from_config(
            self.experiment_config, "append_resolution_info", default=True
        )
        # When the experiment trains with format_prompt_as_json=True, the caption is a
        # structured JSON dict (ActionPromptJsonFormatter) and the legacy string appenders
        # are skipped. Mirror that at serve time so the prompt format matches training.
        # Precedence: explicit --prompt-format wins, then the (older) --format-prompt-as-json
        # bool, then the checkpoint's experiment config (LIBERO's auto-detect default).
        trained_with_json = _extract_bool_from_config(
            self.experiment_config, "format_prompt_as_json", default=False
        )
        if args.prompt_format is not None:
            self.format_prompt_as_json = args.prompt_format == "json"
        elif args.format_prompt_as_json is not None:
            self.format_prompt_as_json = bool(args.format_prompt_as_json)
        else:
            self.format_prompt_as_json = trained_with_json
        self._prompt_json_formatter = (
            ActionPromptJsonFormatter(caption_key="ai_caption") if self.format_prompt_as_json else None
        )
        if trained_with_json != self.format_prompt_as_json:
            log.warning(
                f"[action-server] PROMPT FORMAT MISMATCH: checkpoint trained with "
                f"format_prompt_as_json={trained_with_json} but serving with "
                f"format_prompt_as_json={self.format_prompt_as_json}. The model will be "
                f"conditioned on a caption it never saw during training."
            )
        log.info(
            f"[action-server] prompt augmentation: "
            f"append_duration_fps={self.append_duration_fps}, append_resolution_info={self.append_resolution_info}, "
            f"format_prompt_as_json={self.format_prompt_as_json} "
            f"viewpoint={self.cfg.viewpoint!r} view_description={'set' if self.cfg.view_description else 'none'}"
        )

        # Resolution tier the checkpoint was trained with (e.g. "256" or
        # "libero_native"). When set, the input video is snapped to this tier's
        # buckets instead of being auto-detected from pixels. This matters for
        # the native LIBERO tier: a 256x512 concat canvas auto-detects to the
        # "256" tier (min_dim<=256) and would be downscaled to 192x320 — a hard
        # resolution mismatch against a checkpoint trained at native 512x256,
        # which yields garbage actions (0% success). Reading the tier from the
        # training config keeps eval-time preprocessing identical to training.
        self.resolution_tier = _extract_str_from_config(self.experiment_config, "resolution")
        log.info(
            f"[action-server] resolution tier from config: {self.resolution_tier!r} (None => auto-detect from pixels)"
        )

        # Rotation representation the checkpoint was trained with (dataset
        # ``rotation_space``: "3d" euler/axis-angle or "6d" rot6d). Auto-detected
        # from the training config, exactly like the resolution tier. Only the
        # STATE token is affected server-side: for rot6d the dataset re-encodes the
        # 7D euler state to 10D rot6d and expands the state norm stats to 10D
        # (LiberoLeRobotDataset._encode_action_rotation / _expand_state_stats_to_rot6d,
        # commit 36b9b6c). The predicted ACTION's rot6d->axisangle decode stays on the
        # client (--rotation-space). Non-state checkpoints are unaffected.
        self.rotation_space = _extract_str_from_config(self.experiment_config, "rotation_space") or "3d"
        log.info(f"[action-server] rotation_space from config: {self.rotation_space!r} (state-prefix encoding only)")

        # State-prefix conditioning (dataset ``state_prefix: true`` -> the current
        # raw joint state, normalized with the dataset's STATE stats, prepended to
        # the action stream as ONE clean token via the ``history_action`` path).
        config_state_prefix = _extract_bool_from_config(self.experiment_config, "state_prefix", default=False)
        if config_state_prefix and args.state_stats_path is None:
            raise ValueError(
                "This checkpoint trained with state_prefix=true: the current joint state is a required "
                "conditioning input. Pass --state-stats-path (e.g. "
                "normalizer_stats/gr1_lerobot_state_stats.json) and send a raw 'state' vector per request, "
                "or predictions will not match training."
            )
        if args.state_stats_path is not None and not config_state_prefix:
            log.warning(
                "[action-server] --state-stats-path is set but the experiment config does not declare "
                "state_prefix=true; serving WITH a state-prefix token anyway."
            )
        self.state_stats: dict[str, torch.Tensor] | None = None
        self.state_dim: int | None = None
        if args.state_stats_path is not None:
            raw_state_stats = load_action_stats(str(args.state_stats_path))
            required = {"quantile": ("q01", "q99"), "meanstd": ("mean", "std"), "minmax": ("min", "max")}[
                str(args.state_normalization)
            ]
            missing = [k for k in required if k not in raw_state_stats]
            if missing:
                raise ValueError(
                    f"State stats file {args.state_stats_path} lacks keys {missing} required for "
                    f"--state-normalization {args.state_normalization}"
                )
            self.state_stats = {k: torch.from_numpy(v).float() for k, v in raw_state_stats.items()}
            self.state_dim = int(self.state_stats[required[0]].shape[0])
            if self.state_dim > self.cfg.max_action_dim:
                raise ValueError(
                    f"state dim {self.state_dim} exceeds max_action_dim {self.cfg.max_action_dim}; "
                    "the state-prefix token must fit the padded action channel"
                )
            log.info(
                f"[action-server] state-prefix ENABLED: dim={self.state_dim} "
                f"normalization={args.state_normalization} stats={args.state_stats_path}"
            )

        # Action denormalization stats.
        self.action_min: torch.Tensor | None = None
        self.action_range: torch.Tensor | None = None
        self.action_mean: torch.Tensor | None = None
        self.action_std: torch.Tensor | None = None
        self.action_normalization: ResolvedActionNormalization = "minmax"
        self.raw_action_dim: int | None = self.cfg.raw_action_dim
        self._load_action_normalization_stats()
        if self.raw_action_dim is None:
            self.raw_action_dim = 7

        if args.run_validation:
            self._run_developer_validation()

    # ------------------------------------------------------------------
    # Action denormalization
    # ------------------------------------------------------------------

    def _load_action_normalization_stats(self) -> None:
        """Load action denormalization tensors from ``cfg.action_stats_path``.

        Populates ``self.action_normalization``, the relevant tensor attributes
        (``action_mean`` / ``action_std`` for meanstd; ``action_min`` /
        ``action_range`` for minmax / quantile / quantile_rot), and infers
        ``self.raw_action_dim`` when not explicitly set.
        """
        if self.cfg.action_stats_path is None:
            return

        self.action_normalization = self._resolve_action_normalization(self.cfg.action_normalization)
        stats_path = Path(self.cfg.action_stats_path)
        if not stats_path.is_absolute():
            stats_path = Path.cwd() / stats_path
        with open(stats_path) as f:
            raw_stats = json.load(f)
        if not isinstance(raw_stats, dict):
            raise ValueError(f"Action stats file must contain a dict: {stats_path}")
        stats_key = "global_raw" if self.action_normalization == "quantile_rot" else "global"
        stats = raw_stats.get(stats_key, raw_stats)
        if not isinstance(stats, dict):
            raise ValueError(f"Action stats file must contain a dict or {stats_key} stats dict: {stats_path}")
        if self.action_normalization == "meanstd":
            if "mean" not in stats or "std" not in stats:
                raise ValueError(f"Mean/std action normalization requires 'mean' and 'std' in {stats_path}")
            self.action_mean = torch.tensor(stats["mean"], dtype=torch.float32)  # [D]
            action_std = torch.tensor(stats["std"], dtype=torch.float32)  # [D]
            self.action_std = torch.clamp(action_std, min=1e-8)  # [D]
            stats_dim = int(self.action_mean.shape[0])
            stats_summary = f"mean={self.action_mean.tolist()}, std={self.action_std.tolist()}"
        elif self.action_normalization in ("quantile", "quantile_rot"):
            if "q01" not in stats or "q99" not in stats:
                raise ValueError(f"Quantile action normalization requires 'q01' and 'q99' in {stats_path}")
            self.action_min = torch.tensor(stats["q01"], dtype=torch.float32)  # [D]
            action_max = torch.tensor(stats["q99"], dtype=torch.float32)  # [D]
            action_range = action_max - self.action_min  # [D]
            self.action_range = torch.clamp(action_range, min=1e-6)  # [D]
            stats_dim = int(self.action_min.shape[0])
            stats_summary = f"q01={self.action_min.tolist()}, q99={action_max.tolist()}"
        else:
            if "min" not in stats or "max" not in stats:
                raise ValueError(f"Min/max action normalization requires 'min' and 'max' in {stats_path}")
            self.action_min = torch.tensor(stats["min"], dtype=torch.float32)  # [D]
            action_max = torch.tensor(stats["max"], dtype=torch.float32)  # [D]
            action_range = action_max - self.action_min  # [D]
            self.action_range = torch.clamp(action_range, min=1e-6)  # [D]
            stats_dim = int(self.action_min.shape[0])
            stats_summary = f"min={self.action_min.tolist()}, max={action_max.tolist()}"
        if self.raw_action_dim is None:
            self.raw_action_dim = stats_dim
        if stats_dim != self.raw_action_dim:
            raise ValueError(f"Action stats dimension {stats_dim} does not match raw_action_dim={self.raw_action_dim}")
        log.info(
            f"[action-server] Loaded action stats for denormalization from {stats_path}: "
            f"normalization={self.action_normalization}, {stats_summary}"
        )

    def _resolve_action_normalization(
        self, requested_normalization: ActionNormalization
    ) -> ResolvedActionNormalization:
        """Resolve auto action normalization from the loaded experiment config."""
        if requested_normalization != "auto":
            return requested_normalization

        configured_normalization = _extract_str_from_config(self.experiment_config, "action_normalization")
        if configured_normalization is None:
            return "minmax"
        if configured_normalization in ("meanstd", "minmax", "quantile", "quantile_rot"):
            return configured_normalization  # type: ignore[return-value]
        raise ValueError(
            "action_policy_server_libero.py can denormalize action_normalization='minmax', 'meanstd', "
            "'quantile', or 'quantile_rot'; "
            f"loaded experiment config requested {configured_normalization!r}. "
            "Pass --action-normalization explicitly if this checkpoint should use a supported method."
        )

    def _denormalize_action(self, action: torch.Tensor) -> torch.Tensor:
        """Invert the configured action normalization."""
        if self.action_normalization == "meanstd":
            if self.action_mean is None or self.action_std is None:
                return action
            action_dim = self.action_mean.shape[0]
            normalized = action[..., :action_dim]  # [...,D]
            action_mean = self.action_mean.to(action.device)  # [D]
            action_std = self.action_std.to(action.device)  # [D]
            return normalized * action_std + action_mean  # [...,D]

        if self.action_min is None or self.action_range is None:
            return action
        action_dim = self.action_min.shape[0]
        normalized = action[..., :action_dim]  # [...,D]
        action_min = self.action_min.to(action.device)  # [D]
        action_range = self.action_range.to(action.device)  # [D]
        return (normalized + 1.0) / 2.0 * action_range + action_min  # [...,D]

    def _should_dump(self, request_id: int) -> bool:
        """Decide whether to dump this request.

        We always dump the first request (request_id == 1) as a quick sanity
        check that dumping is wired up, then dump every N-th request controlled
        by ``dump_every``.
        """
        if self.cfg.dump_dir is None:
            return False
        n = int(self.cfg.dump_every)
        if n <= 0:
            return False
        return request_id == 1 or (request_id % n == 0)

    def _compile_vae_encode(self, args: ActionServerArgs) -> None:
        """AOT-compile the VAE tokenizer encode, mirroring the training callback.

        The compile logic lives in ``Wan2pt2VAEInterface.compile_encode``; the
        training path reaches it via the ``CompileTokenizer`` callback, which
        the inference path never runs. This is the serving-side equivalent.

        Never fatal: a tokenizer that cannot be compiled (JIT ScriptModule, or
        an interface without ``compile_encode``) leaves the server running on
        the eager path rather than failing to start.
        """
        tokenizer = getattr(self.model, "tokenizer_vision_gen", None)
        if tokenizer is None or not hasattr(tokenizer, "compile_encode"):
            log.warning(
                f"[action-server] --compile-vae-encode requested but tokenizer "
                f"{type(tokenizer).__name__} has no compile_encode(); staying eager"
            )
            return
        if isinstance(tokenizer, torch.jit.ScriptModule):
            log.warning("[action-server] tokenizer is a JIT ScriptModule, not compilable; staying eager")
            return

        resolutions = list(args.vae_compile_resolutions)
        out_dir = str(self.setup_args.output_dir)
        log.info(
            f"[action-server] AOT-compiling VAE encode: resolutions={resolutions} "
            f"aspect_ratio={args.vae_compile_aspect_ratio or 'ALL'} output_dir={out_dir}"
        )
        t0 = time.monotonic()
        try:
            tokenizer.compile_encode(
                resolutions,
                output_dir=out_dir,
                aspect_ratio=args.vae_compile_aspect_ratio,
            )
        except Exception as exc:  # noqa: BLE001
            log.warning(f"[action-server] VAE encode compile FAILED ({type(exc).__name__}: {exc}); staying eager")
            return
        log.info(f"[action-server] VAE encode compiled in {time.monotonic() - t0:.1f}s")

    def get_info(self) -> dict[str, Any]:
        """Return model / server info for the /info endpoint.

        Includes all runtime-relevant config so clients can record reproducible
        params.json without needing to know CLI flags. The history / freq-ratio
        fields are also a contract: the LIBERO client reads them to mirror the
        training-time stride and history window when building its requests.
        """
        return {
            "run_name": self.cfg.experiment_name,
            "checkpoint": self.cfg.checkpoint_dir,
            "config_file": str(self.setup_args.config_file),
            "config_file_type": str(self.setup_args.config_file_type),
            "guidance": self.cfg.guidance,
            "num_steps": self.cfg.num_steps,
            # one_way serving shapes (0 = off): video 1 step / action N, or video --num-steps / action N
            "action_prefill_steps": self.cfg.action_prefill_steps,
            "action_after_video_steps": self.cfg.action_after_video_steps,
            "shift_video": self.cfg.shift_video,
            "shift_action": self.cfg.shift_action,
            # dit4dit only: the head's own CFG scale (1.0 = off). The head ignores
            # --guidance/--num-steps; this and the time schedule are its sampler knobs.
            "dit4dit_guidance": (self.cfg.dit4dit_guidance if self._dit4dit else None),
            # dit4dit only: which time grid the WAM head integrates on.
            "dit4dit_time_schedule": (
                self.model.net.action_dit.config.inference_time_schedule if self._dit4dit else None
            ),
            # dit4dit only: which backbone streams feed the head's cross-attention K/V
            # ("gen_only" = future vision tokens, "gen_und" = those ++ same-layer text).
            # dit4dit only: whether the head reads block-output hiddens or the backbone's
            # own (already-rotated) k/v, and whether its queries are rotated to match.
            "dit4dit_cross_kv_stage": (
                getattr(self.model.net.action_expert_config, "dit4dit_cross_kv_stage", "hidden")
                if self._dit4dit
                else None
            ),
            "dit4dit_query_rope": (
                self.model.net.action_dit.query_rope if self._dit4dit else None
            ),
            "dit4dit_cross_kv_source": (
                getattr(self.model.net.action_expert_config, "dit4dit_cross_kv_source", "gen_only")
                if self._dit4dit
                else None
            ),
            "fps": self.cfg.fps,
            "seed": self.cfg.seed,
            "deterministic_seed": self.cfg.deterministic_seed,
            "action_chunk_size": self.cfg.action_chunk_size,
            "video_chunk_length": self.cfg.video_chunk_length,
            "action_video_freq_ratio": self.cfg.action_video_freq_ratio,
            "num_history_video_latents": self.cfg.num_history_video_latents,
            "video_temporal_downsample": self.cfg.video_temporal_downsample,
            "max_action_dim": self.cfg.max_action_dim,
            "raw_action_dim": self.cfg.raw_action_dim,
            "action_stats_path": str(self.cfg.action_stats_path) if self.cfg.action_stats_path else None,
            "decode_video": self.cfg.decode_video,
            "format_prompt_as_json": self.format_prompt_as_json,
            "viewpoint": self.cfg.viewpoint if self.format_prompt_as_json else None,
            "view_description": self.cfg.view_description if self.format_prompt_as_json else None,
            "rotation_space": self.rotation_space,
            # Contract: when state_prefix is true the client MUST send a raw
            # 'state' vector of state_dim floats with every policy request.
            "state_prefix": self.state_stats is not None,
            "state_dim": self.state_dim,
            "state_stats_path": str(self.cfg.state_stats_path) if self.cfg.state_stats_path else None,
            "state_normalization": self.cfg.state_normalization if self.state_stats is not None else None,
            # POST /predict_batch serves n requests as n /predict calls would (per-item seeds and noise, the same shifts).
            "predict_batch": True,
        }

    # ------------------------------------------------------------------
    # Predict
    # ------------------------------------------------------------------

    def _decode_history_frames(
        self,
        history_images: Any,
        num_hist_frames: int,
        final_h: int,
        final_w: int,
        fallback: torch.Tensor,
    ) -> torch.Tensor:
        """Decode the client's strided past frames into ``[3, num_hist_frames, final_h, final_w]``.

        ``history_images`` is an oldest-first list of base64 PNGs of length
        ``num_hist_frames`` (the ``H*tcf`` strided frames the dataset placed before
        the conditioning frame). Each is resized onto the current frame's grid.
        A missing/short list is left-padded (older side) with the oldest available
        frame — or ``fallback`` (the current frame) when none were sent —
        reproducing the dataset's episode-start first-frame replication.
        """
        frames: list[torch.Tensor] = []
        if isinstance(history_images, (list, tuple)):
            for item in history_images:
                if not isinstance(item, str):
                    raise ValueError("'history_images' entries must be base64 strings")
                chw = _decode_base64_png_to_rgb_uint8(item)
                frames.append(_resize_chw_to(chw, final_h, final_w))
        # Keep at most the most-recent num_hist_frames (oldest first ordering).
        if len(frames) > num_hist_frames:
            frames = frames[-num_hist_frames:]
        # Left-pad with the oldest frame (or current frame when empty) = first-frame
        # replication, matching the dataset's ``max(i, 0)`` index clamp.
        if len(frames) < num_hist_frames:
            pad_src = frames[0] if frames else _resize_chw_to(fallback, final_h, final_w)
            frames = [pad_src] * (num_hist_frames - len(frames)) + frames
        return torch.stack(frames, dim=1)  # [3, num_hist_frames, final_h, final_w]

    def _input_video_key(self) -> str:
        input_video_key = getattr(self.model, "input_video_key", None)
        if input_video_key is None:
            input_video_key = getattr(self.model, "config", None).input_video_key  # type: ignore[union-attr]
        return input_video_key

    def _build_json_prompt(
        self, prompt: str, *, video: torch.Tensor, image_size: torch.Tensor, video_fps: int | float
    ) -> str:
        """Reproduce the training-time JSON prompt for format_prompt_as_json=True runs.

        Runs the same ``ActionPromptJsonFormatter`` the training pipeline uses (after
        spatial resize/pad), then ``json.dumps`` the dict exactly as
        ``TextTokenizerTransform`` does before tokenization. ``idle_frames=0`` matches the
        modal active-manipulation chunk (the policy should keep moving); ``viewpoint`` and
        the zero ``action`` (total-frame count) mirror the LIBERO concat_view dataset."""
        data_dict: dict[str, Any] = {
            "ai_caption": prompt,
            "viewpoint": self.cfg.viewpoint or _LIBERO_JSON_VIEWPOINT,
            "additional_view_description": self.cfg.view_description,
            "video": video,  # post-pad [C,T,H,W]; formatter reads T for duration
            "image_size": image_size,  # post-pad [H,W]; formatter reads resolution
            # fps/ratio for ratio>1 (mirrors the training dataset override) so the prompt's
            # fps/duration match training; native for ratio=1. torch.tensor infers long
            # (native int) vs float32 (scaled float), matching the dataset dtypes.
            "conditioning_fps": torch.tensor(video_fps),
            "mode": "policy",
            # Zero action chunk: only its frame count (chunk length) is read, for "<idle> out of <N>".
            "action": torch.zeros((self.cfg.action_chunk_size, self.cfg.max_action_dim), dtype=torch.float32),
            "idle_frames": torch.tensor(0, dtype=torch.long),
        }
        formatted = self._prompt_json_formatter(data_dict)["ai_caption"]
        return json.dumps(formatted) if isinstance(formatted, dict) else str(formatted)

    def _resolve_shifts(self, bucket: str | None) -> None:
        self._shift_video, self._shift_action, note = _resolve_serving_shifts(
            self.model.config.rectified_flow_training_config, bucket, *self._shift_args
        )
        if hasattr(self, "cfg"):
            self.cfg = replace(self.cfg, shift_video=self._shift_video, shift_action=self._shift_action)
        log.info(f"[SERVE-SHIFT] {note}")

    def _prep_policy_item(self, req: dict[str, Any]) -> dict[str, Any]:
        """Validate one request and build the per-sample model inputs (video pad,
        prompt augmentation, sequence_plan). Shared by predict_policy (batch=1) and
        predict_policy_batch (batch=N) so the two paths stay byte-identical per item."""
        image_b64 = req.get("image")
        if not isinstance(image_b64, str):
            raise ValueError("'image' must be a base64 string")
        prompt = req.get("prompt")
        if not isinstance(prompt, str):
            raise ValueError("'prompt' must be a string")
        domain_name = req.get("domain_name")
        if not isinstance(domain_name, str):
            raise ValueError("'domain_name' must be a string")
        image_size = req.get("image_size")
        if not isinstance(image_size, int) or image_size <= 0:
            raise ValueError("'image_size' must be a positive integer")

        # State-prefix token (state_prefix checkpoints): normalize the raw joint
        # state exactly like the training dataset (gr1_lerobot_dataset: quantile
        # with the dedicated STATE stats), zero-pad to max_action_dim so it can sit
        # in the padded action channel as one clean conditioning row.
        state_row: torch.Tensor | None = None
        if self.state_stats is not None:
            state_raw = req.get("state")
            if not isinstance(state_raw, (list, tuple)) or len(state_raw) != self.state_dim:
                got = len(state_raw) if isinstance(state_raw, (list, tuple)) else type(state_raw).__name__
                raise ValueError(
                    f"'state' must be a list of {self.state_dim} floats for this state-prefix "
                    f"checkpoint (got {got})"
                )
            state_t = torch.tensor(state_raw, dtype=torch.float32).unsqueeze(0)  # [1,D_state]
            state_norm = normalize_action(state_t, self.cfg.state_normalization, self.state_stats)  # [1,D_state]
            state_row = torch.zeros((1, self.cfg.max_action_dim), dtype=torch.float32)
            state_row[:, : self.state_dim] = state_norm
        elif req.get("state") is not None:
            raise ValueError(
                "'state' was sent but the server was started without --state-stats-path "
                "(this checkpoint does not condition on a state prefix)"
            )

        img_chw_uint8 = _decode_base64_png_to_rgb_uint8(image_b64)
        img_h, img_w = img_chw_uint8.shape[-2:]
        # Multi-view (non-square) images: scale proportionally, matching height to image_size.
        if img_h != image_size:
            scale = image_size / img_h
            new_w = int(round(img_w * scale))
            hwc = img_chw_uint8.permute(1, 2, 0).cpu().numpy()
            resized = Image.fromarray(hwc).resize((new_w, image_size), resample=Image.Resampling.BILINEAR)
            arr = np.asarray(resized, dtype=np.uint8).copy()
            img_chw_uint8 = torch.from_numpy(arr).permute(2, 0, 1).contiguous()

        # Number of conditioning VIDEO frames. With action_video_freq_ratio > 1 the
        # video clip was temporally strided during training, so it carries fewer
        # frames than the action chunk: the training window is
        # ``range(start, start + video_chunk + 1, ratio)`` (libero / robodojo _lerobot_dataset;
        # video_chunk = the action chunk unless the config sets video_chunk_length), i.e.
        # ``len(range(0, video_chunk + 1, ratio))`` frames. ratio=1 recovers chunk+1
        # (dense paper behavior). Actions stay at the native rate; the action<->video
        # real-time alignment is handled by fps_vision scaling (video_freq_ratio in
        # the batch), NOT by matching frame counts.
        ratio = self.cfg.action_video_freq_ratio
        t_frames = _clip_num_frames(self.cfg.video_chunk_length, ratio)
        # Per-modality FPS, mirroring the training datasets (libero/gr1/robocasa
        # _lerobot_dataset: ``if ratio > 1: conditioning_fps = fps/ratio (vision),
        # conditioning_fps_action = fps``). The current model sources fps_vision =
        # conditioning_fps directly (get_data_and_condition) -- it does NOT divide by
        # video_freq_ratio -- so the sparser video clip must report fps/ratio here, or
        # the video latents land at the native rate and desync from the actions. The
        # SAME fps/ratio also feeds the JSON prompt's fps/duration (ActionPromptJsonFormatter
        # reads conditioning_fps), so both the RoPE positions AND the prompt text match
        # training. ratio=1 keeps the native rate (dense/paper byte-identical).
        video_fps: int | float = self.cfg.fps / ratio if ratio > 1 else self.cfg.fps
        _, final_h, final_w = img_chw_uint8.shape
        # Current frame replicated for the conditioning + future slots. In policy
        # mode only the current frame (latent 0, or latent H with history) is read
        # as clean conditioning; the future latents are a noise-init placeholder
        # overwritten during denoising, so replication is harmless.
        cur_block = img_chw_uint8.unsqueeze(1).repeat(1, t_frames, 1, 1)  # [3,t_frames,H,W]

        # Clean VIDEO history (opt-in; DiT4DiT / FastWAM observation history). When
        # H>0 the checkpoint was trained to condition on H clean past latents BEFORE
        # the current frame, so we prepend ``H*tcf`` strided past frames (oldest
        # first) supplied by the client as ``history_images``. The training window
        # was ``range(start - H*tcf*ratio, start, ratio)`` with negative indices
        # clamped to the episode's first frame; the client mirrors that stride/clamp
        # and a missing/short list degrades here to first-frame replication. The
        # prepended frames + current frame encode to H+1 clean latents (see
        # build_sequence_plan_from_mode below); only latents H+1.. are denoised.
        num_history_video_latents = self.cfg.num_history_video_latents
        tcf = self.cfg.video_temporal_downsample
        num_hist_frames = num_history_video_latents * tcf
        if num_hist_frames > 0:
            hist_chw = self._decode_history_frames(
                req.get("history_images"), num_hist_frames, final_h, final_w, img_chw_uint8
            )  # [3,num_hist_frames,H,W]
            video_c_t_h_w_uint8 = torch.cat([hist_chw, cur_block], dim=1)  # [3,num_hist_frames+t_frames,H,W]
        else:
            video_c_t_h_w_uint8 = cur_block  # [3,t_frames,H,W]

        # Apply reflection padding to match closest predefined resolution.
        # Prefer the tier the checkpoint was trained with (e.g. "libero_native")
        # so eval preprocessing matches training; fall back to pixel auto-detect.
        resolution = (
            self.resolution_tier if self.resolution_tier is not None else get_vision_data_resolution((final_h, final_w))
        )
        if self._shift_video is None:
            self._resolve_shifts(resolution)
        target_w, target_h = find_closest_target_size(final_h, final_w, resolution)
        pad_dict: dict[str, Any] = {"video": video_c_t_h_w_uint8}
        reflection_pad_to_target(pad_dict, ["video"], True, target_w, target_h)
        sequence_plan = build_sequence_plan_from_mode(
            mode="policy",
            # Full conditioning clip length = H*tcf history frames + the subsampled
            # current/future block (t_frames). With H=0 and ratio=1 this is the
            # paper's chunk+1; build_sequence_plan_from_mode handles
            # base_action_length != video_length-1 via per-modality FPS, and the
            # history args mark the leading H+1 latents clean + advance the action
            # mRoPE offset by H*tcf*ratio (mirrors transforms.py at training time).
            video_length=num_hist_frames + t_frames,
            # The state-prefix row (when enabled) is part of the action stream at
            # training time (transforms.py concatenates history_action before the
            # chunk), so it counts into action_length and is marked conditioning
            # via num_history_actions — reproducing the training sequence plan.
            action_length=self.cfg.action_chunk_size + (1 if state_row is not None else 0),
            has_text=True,
            video_temporal_downsample=tcf,
            num_history_actions=1 if state_row is not None else 0,
            num_history_video_latents=num_history_video_latents,
            video_freq_ratio=ratio,
        )
        if self._prompt_json_formatter is not None:
            augmented_prompt = self._build_json_prompt(
                prompt, video=pad_dict["video"], image_size=pad_dict["image_size"], video_fps=video_fps
            )
        else:
            # Training's ResolutionTextInfo reports data_dict["image_size"], i.e. the
            # padded bucket the video was resized into -- not the pre-bucket size of
            # the frame the client sent. See ActionServerArgs.resolution_text.
            if self.cfg.resolution_text == "bucket":
                text_h, text_w = int(pad_dict["image_size"][0]), int(pad_dict["image_size"][1])
            else:
                text_h, text_w = final_h, final_w
            augmented_prompt = _augment_prompt_with_metadata(
                prompt,
                t_frames=t_frames,
                fps=video_fps,
                height=text_h,
                width=text_w,
                append_duration_fps=self.append_duration_fps,
                append_resolution_info=self.append_resolution_info,
            )
        return {
            "img_chw_uint8": img_chw_uint8,
            "video_padded": pad_dict["video"],
            "padded_image_size": pad_dict["image_size"],
            "augmented_prompt": augmented_prompt,
            "sequence_plan": sequence_plan,
            "domain_name": domain_name,
            "image_size": image_size,
            "video_freq_ratio": ratio,
            "video_fps": video_fps,
            "num_video_frames": int(video_c_t_h_w_uint8.shape[1]),
            "state_row": state_row,
        }

    def _build_action_input(self, prep: dict[str, Any]) -> torch.Tensor:
        """Noise-placeholder action stream for one request: [chunk, max_action_dim]
        zeros, with the clean normalized state-prefix row prepended when the server
        runs a state-prefix checkpoint (mirrors transforms.py's history_action
        concat; the prefix row is conditioning, the rest is denoised)."""
        action_t_d = torch.zeros(
            (self.cfg.action_chunk_size, self.cfg.max_action_dim), dtype=torch.float32
        )  # [T,action_dim]
        state_row = prep.get("state_row")
        if state_row is not None:
            action_t_d = torch.cat([state_row, action_t_d], dim=0)  # [1+T,action_dim]
        return action_t_d

    @property
    def _num_state_prefix_rows(self) -> int:
        return 1 if self.state_stats is not None else 0

    def _integrate_action(self, velocity, x: torch.Tensor, noisy: torch.Tensor, steps: int) -> torch.Tensor:
        """Integrate the noisy rows of ``x`` ([N_act, action_dim] fp32) from sigma 1 to 0 in ``steps`` steps.

        ``velocity(x_cur, stamp)`` returns the expert's fp32 velocity at ``x_cur`` with every noisy row stamped at
        ``stamp`` (the pack's timestep scale, sigma / timestep_scale); clean rows (a state prefix) are never moved.
        ``--action-solver`` picks the integrator (see ActionServerArgs.action_solver): "euler" is the loop both
        action-only paths have always run; "unipc" is the joint sampler's FlowUniPCMultistepScheduler, built as the
        model's inference sampler builds it and stepped on the noisy rows only.

        The padded action dims (>= raw_action_dim) are held at exactly 0, as training and the joint sampler hold them
        (2026-10-27): training zeroes them in the noisy input x_t (omni_mot_model._add_noise_to_input), and the joint
        sampler starts them at 0 and zeroes their velocity every step. The loop shipped before that drew noise there and
        moved it with the expert's raw velocity, so every expert call saw the padded dims (52 of 64 on RoboCasa) off the
        training distribution.
        """
        raw = self.raw_action_dim
        if raw is not None and raw < x.shape[-1]:  # unconditional: never noise a padded dim (cfg.action_pad_zero is always True)
            x = x.clone()
            x[noisy, raw:] = 0
            _velocity_raw = velocity

            def velocity(x_cur: torch.Tensor, stamp: float) -> torch.Tensor:  # noqa: F811 -- the zeroed wrapper
                v = _velocity_raw(x_cur, stamp).clone()
                v[:, raw:] = 0
                return v

        if self.cfg.action_solver == "unipc":
            from cosmos_framework.model.generator.diffusion.samplers.fm_solvers_unipc import (
                FlowUniPCMultistepScheduler,
            )

            inf = self.model.config.rectified_flow_inference_config
            sc = FlowUniPCMultistepScheduler(
                num_train_timesteps=inf.num_train_timesteps,
                shift=inf.shift,
                use_dynamic_shifting=inf.use_dynamic_shifting,
            )
            sc.set_timesteps(steps, device=x.device, shift=float(self.cfg.shift_action))
            for t in sc.timesteps:
                # The joint sampler hands the expert this same scheduler timestep (sigma x num_train_timesteps).
                v = velocity(x, float(t))
                x_noisy = sc.step(
                    model_output=v[noisy].unsqueeze(0), timestep=t, sample=x[noisy].unsqueeze(0), return_dict=False
                )[0].squeeze(0)
                x = x.clone()
                x[noisy] = x_noisy.to(x.dtype)
            return x
        assert self.cfg.action_solver == "euler", f"unknown --action-solver {self.cfg.action_solver!r}"
        scale = float(self.model.net.action_expert_config.timestep_scale)
        # UniPC shift grid, steps+1 nodes from sigma 1 down to 0.
        s = float(self.cfg.shift_action)
        us = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float64)
        sigmas = (s * us / (1.0 + (s - 1.0) * us)).tolist()
        for i in range(steps):
            sig, sig_next = sigmas[i], sigmas[i + 1]
            v = velocity(x, float(sig) / scale)
            x = torch.where(noisy.unsqueeze(-1), x - (sig - sig_next) * v, x)
        return x

    def _predict_actions_prefill(self, batch: dict[str, Any], seeds: list[int]) -> torch.Tensor:
        """coupling='one_way' inference with the VIDEO on one step and the ACTION on K.

        The released path runs ONE joint sampler over the packed sequence, so the backbone
        is re-evaluated at every denoising step and video and action necessarily share a
        step count. Here the two are split:

          * the video generator takes a SINGLE step — the backbone runs once, evaluated at
            sigma 1 with its future latents replaced by pure noise
            (``prefill_backbone_kv(stamp_future_sigma=1.0)``, the same stamp the WAM head's
            extraction forward uses), and its per-layer gen/und K/V are captured;
          * the ActionDiT is then Euler-integrated for ``cfg.action_prefill_steps`` steps
            against that FIXED cache.

        Legal because of the one-way invariant: the backbone's pack has its action tokens
        stripped, so its output — and therefore the captured K/V — is a function of the
        video and text alone and does not change as the action denoises. This is exactly
        the serving shape the dit4dit head has always had (capture once, integrate the
        action several times), which is what makes the two arms comparable.

        Grid: the UniPC shift warp the ActionDiT arms serve on, sigma = s*u/(1+(s-1)*u)
        over a uniform u from 1 to 0, s = ``cfg.shift_action`` — identical node-for-node to
        FlowUniPCMultistepScheduler.set_timesteps, so only the STEP COUNT differs from the
        released recipe, not where the nodes sit.

        Rectified flow here is x_t = eps*t + x0*(1-t) with the network predicting
        v = eps - x0, so an Euler step from sigma_i to sigma_{i+1} is
        x <- x - (sigma_i - sigma_{i+1}) * v. Timesteps are stamped on the pack's scale
        (sigma / timestep_scale), the same value the packer writes during training.

        Seeds: item j's future-latent noise and action noise come from generators seeded ``seeds[j]`` (one per item, used
        on that item's rows only), so a batch item draws what a /predict with that seed draws.

        Returns normalized actions [n, T, action_dim], n = len(seeds).
        """
        from cosmos_framework.model.generator.action_expert.packing import (
            build_action_expert_batch,
            strip_action_tokens,
        )

        steps = int(self.cfg.action_prefill_steps)
        assert steps > 0, "_predict_actions_prefill called with action_prefill_steps <= 0"
        n = len(seeds)
        net = self.model.net
        (
            sequence_plans,
            gen_data_clean,
            cond_text_tokens,
            uncond_text_tokens,
            _initial_noise,
            _condition_reference,
            _condition_mask,
        ) = self.model._prepare_inference_data(batch, seed=list(seeds))

        guidance = float(self.cfg.guidance)

        def _prefill(text_tokens):
            """Pack -> strip action rows -> ONE backbone forward -> per-layer K/V.

            timesteps=0 into the packer is the mask-fetch convention the dit4dit capture
            uses too; ``stamp_future_sigma`` overwrites the vision stamp afterwards. The
            generator is seeded so a CFG pair draws the SAME future noise and differs only
            in the caption — otherwise the cond-uncond difference would carry a fresh noise
            draw and the guidance would amplify it. One generator per item (its seed).
            """
            packed = self.model._pack_input_sequence(
                sequence_plans,
                text_tokens,
                gen_data_clean,
                torch.zeros(n, dtype=torch.float32),
                include_end_of_generation_token=self.model._derive_include_end_of_generation_token(),
            )
            packed.to_cuda()
            gens = [torch.Generator(device="cuda").manual_seed(int(s)) for s in seeds]
            capture = net.prefill_backbone_kv(
                strip_action_tokens(packed), stamp_future_sigma=1.0, generator=gens
            )
            return packed, capture

        packed, capture = _prefill(cond_text_tokens)
        capture_u = None
        if guidance != 1.0:
            # Text-only drop, vision kept — the contract the joint sampler's CFG uses.
            _, capture_u = _prefill(uncond_text_tokens)

        expert_batch = build_action_expert_batch(packed)
        dit_dtype = net.action_dit.norm_out.weight.dtype
        noisy = expert_batch.noisy_token_mask
        x = expert_batch.tokens.to(torch.float32)
        # Fresh noise on the rows being generated, per item; clean rows (a state prefix,
        # when the checkpoint has one) stay exactly as the packer blended them.
        bounds, off = [], 0
        for shape in expert_batch.token_shapes:
            bounds.append((off, off + shape[0]))
            off += shape[0]
        _seed_rows_noise(x, noisy, bounds, seeds)

        ts0 = expert_batch.timesteps

        def _velocity(x_cur: torch.Tensor, stamp: float) -> torch.Tensor:
            expert_batch.tokens = x_cur.to(dit_dtype)
            expert_batch.timesteps = torch.where(noisy, torch.full_like(ts0, stamp), torch.zeros_like(ts0))
            v = net.action_velocity(expert_batch, capture).to(torch.float32)
            if capture_u is not None:
                v_u = net.action_velocity(expert_batch, capture_u).to(torch.float32)
                v = v_u + guidance * (v - v_u)
            return v

        x = self._integrate_action(_velocity, x, noisy, steps)

        pred = torch.stack([x[a:b] for a, b in bounds], dim=0)  # [n,T,action_dim]
        assert pred.shape[0] == n, f"prefill path returned batch {pred.shape[0]}, expected {n}"
        return pred.float()

    def _predict_actions_after_video(self, batch: dict[str, Any], seeds: list[int]) -> tuple[torch.Tensor, Any]:
        """coupling='one_way': the video on the joint sampler for V steps, then the action on its own.

        See ``ActionServerArgs.action_after_video_steps``. The joint sampler is the released
        ``generate_samples_from_batch`` call; for its duration ``net.action_dit.forward`` is a
        recorder that keeps the keyword arguments of the expert's last call(s) — one per backbone
        forward, carrying that forward's per-layer K/V capture — and returns zeros for the action
        tokens: the expert is not computed during the video steps (the one_way backbone never
        reads the action tokens, so the video does not depend on that output). Single-GPU serving runs CFG as cond then
        uncond inside each step (``_run_classifier_free_guidance`` without cfg-parallel), so with
        guidance != 1 the last two calls are (cond, uncond) of the LAST step; with guidance == 1
        the last call is the last step's single forward. The call count is checked against
        V x (2 if CFG else 1) so a compiled or rerouted expert cannot silently hand back a wrong
        capture. Only the last two captures are kept alive. Seeds: the sampler's per-sample seed
        list, and item j's action rows from a generator seeded ``seeds[j]``.

        Returns (normalized actions [n, T, action_dim], the joint sampler's samples dict — its
        ``vision`` entry is the V-step video, for --decode-video).
        """
        import collections

        n = len(seeds)
        steps = int(self.cfg.action_after_video_steps)
        assert steps > 0, "_predict_actions_after_video called with action_after_video_steps <= 0"
        net = self.model.net
        guidance = float(self.cfg.guidance)
        video_steps = int(self.cfg.num_steps)
        dit = net.action_dit
        calls: collections.deque = collections.deque(maxlen=2)
        n_calls = [0]
        # restore exactly what was there: an instance-level forward (a wrapper someone else set) or none
        had_instance_forward = "forward" in dit.__dict__
        prev_instance_forward = dit.__dict__.get("forward")

        def _recording_forward(*args, **kwargs):
            # The expert is not computed during the video steps: return zeros for the action tokens, in the
            # shape and dtype the expert's head returns ([N_act, action_dim]; the token dtype, or the autocast
            # dtype when one is active), so the sampler's [vision | action] concatenation keeps the dtype the
            # joint path has and the video elements are computed exactly as before.
            assert not args and "capture" in kwargs, "ActionDiT is expected to be called with keyword arguments only"
            calls.append(dict(kwargs))
            n_calls[0] += 1
            tok = kwargs["action_tokens"]
            dt = torch.get_autocast_dtype("cuda") if (tok.is_cuda and torch.is_autocast_enabled("cuda")) else tok.dtype
            return torch.zeros(tok.shape, dtype=dt, device=tok.device)

        dit.forward = _recording_forward
        # The recorder sees the expert only through action_dit.forward, called once per backbone forward on the plain
        # one_way path. Throughput patch AE2 (COSMOS_AE_INTERLEAVE, on by default and read per forward) also takes a
        # serving forward and runs the expert's blocks between the backbone layers without that call, so it is off for
        # the sampler call (the same math; UPSTREAM.md P13). Requests are serialized under self._lock.
        interleave = os.environ.get("COSMOS_AE_INTERLEAVE")
        os.environ["COSMOS_AE_INTERLEAVE"] = "0"
        try:
            samples = self.model.generate_samples_from_batch(
                batch,
                guidance=guidance,
                seed=list(seeds),
                num_steps=video_steps,
                shift=self.cfg.shift_video,
                has_negative_prompt=False,
            )
        finally:
            if interleave is None:
                del os.environ["COSMOS_AE_INTERLEAVE"]
            else:
                os.environ["COSMOS_AE_INTERLEAVE"] = interleave
            if had_instance_forward:
                dit.forward = prev_instance_forward
            else:
                del dit.forward  # back to the class method
        cfg_on = guidance != 1.0
        expected = video_steps * (2 if cfg_on else 1)
        assert n_calls[0] == expected, (
            f"action-after-video: the ActionDiT ran {n_calls[0]} times inside the joint sampler, expected "
            f"{expected} (= --num-steps {video_steps} x {'2 (CFG)' if cfg_on else '1'}); refusing to guess which "
            f"call holds the last video state's K/V"
        )
        kw_c = calls[-2] if cfg_on else calls[-1]
        capture_u = calls[-1]["capture"] if cfg_on else None

        dit_dtype = kw_c["action_tokens"].dtype
        noisy = kw_c["noisy_token_mask"]
        x = kw_c["action_tokens"].to(torch.float32).clone()
        # Fresh noise on the rows being generated, per item, seeded like the prefill path; clean
        # rows (a state prefix, when the checkpoint has one) stay as the packer blended them.
        cu = kw_c["cu_seqlens_act"].tolist()
        bounds = [(cu[j], cu[j + 1]) for j in range(len(cu) - 1) if cu[j + 1] > cu[j]]
        _seed_rows_noise(x, noisy, bounds, seeds)

        def _velocity(x_cur: torch.Tensor, stamp: float) -> torch.Tensor:
            kw = dict(kw_c)
            kw["action_tokens"] = x_cur.to(dit_dtype)
            kw["timesteps"] = torch.where(
                noisy,
                torch.full_like(kw_c["timesteps"], stamp),
                torch.zeros_like(kw_c["timesteps"]),
            )
            v = dit(**kw).to(torch.float32)
            if capture_u is not None:
                kw["capture"] = capture_u
                v_u = dit(**kw).to(torch.float32)
                v = v_u + guidance * (v - v_u)
            return v

        x = self._integrate_action(_velocity, x, noisy, steps)

        pred = torch.stack([x[a:b] for a, b in bounds], dim=0)  # [n,T,action_dim]
        assert pred.shape[0] == n, f"action-after-video path returned batch {pred.shape[0]}, expected {n}"
        return pred.float(), samples

    def _predict_actions_dit4dit(self, batch: dict[str, Any], seeds: list[int]) -> torch.Tensor:
        """coupling='dit4dit' action inference — the training extraction path, verbatim.

        The diffusion sampler is not involved: the backbone runs ONE no_grad forward whose
        future latents are pure noise (``_dit4dit_extract``, default args = sigma 1.0 at the
        configured layer), and the WAM head Euler-integrates its own flow matching over the
        captured future-token features. Returns normalized actions [n, T, action_dim].

        ``mode`` is forced to 'forward_dynamics' to match the training data contract; the
        backbone pack is identical either way (action tokens are stripped before it), but
        the value the model saw in training is the one to serve with.

        Seeds: item j's future-latent noise from a generator seeded ``seeds[j]``. The head's own
        action noise (``predict_action``) is an unseeded draw from the global CUDA RNG, as on
        /predict, so a batch item matches a /predict in distribution, not in its action noise.
        """
        n = len(seeds)
        from cosmos_framework.model.generator.action_expert.network import (
            _dit4dit_cross_to_dtype,
            _dit4dit_dense_cross,
            _dit4dit_dense_text,
        )
        from cosmos_framework.model.generator.action_expert.packing import (
            build_action_expert_batch,
            strip_action_tokens,
        )

        batch = {**batch, "mode": ["forward_dynamics"] * n}
        (
            sequence_plans,
            gen_data_clean,
            cond_text_tokens,
            uncond_text_tokens,
            _initial_noise,
            _condition_reference,
            _condition_mask,
        ) = self.model._prepare_inference_data(batch, seed=list(seeds))

        net = self.model.net
        head = net.action_dit
        head_dtype = next(head.parameters()).dtype
        guidance = float(self.cfg.dit4dit_guidance)

        def _capture(text_tokens):
            """One extraction forward -> the head's cross-attention K/V.

            vision.tokens are the clean x0 here; the future slots are overwritten with
            noise inside the extraction forward, so the input is identical to training.
            timesteps=0 is the mask-fetch convention — the stamp replaces it. The
            generator is seeded so the cond and uncond captures of a CFG pair draw the
            SAME future noise and differ only in the caption.
            """
            packed = self.model._pack_input_sequence(
                sequence_plans,
                text_tokens,
                gen_data_clean,
                torch.zeros(n, dtype=torch.float32),
                include_end_of_generation_token=self.model._derive_include_end_of_generation_token(),
            )
            packed.to_cuda()
            backbone_seq = strip_action_tokens(packed)
            gen = [torch.Generator(device="cuda").manual_seed(int(s)) for s in seeds]
            # Same capture as training: gen (future vision) always, plus the same layer's
            # und/text stream when the checkpoint was trained with cross_kv_source='gen_und'.
            # Under cross_kv_stage='attn_kv' the capture hands back the backbone's own
            # (k, v) instead of hidden states; _dit4dit_dense_cross covers both.
            feats, text_capture = net._dit4dit_capture(backbone_seq, generator=gen)
            vl, _n_future = _dit4dit_dense_cross(feats, backbone_seq)
            text_kv, text_mask = (None, None)
            if text_capture is not None:
                text_kv, text_mask = _dit4dit_dense_text(text_capture, n)
                text_kv = text_kv.to(head_dtype)
            vl = _dit4dit_cross_to_dtype(vl, head_dtype)
            # Query rotation: the action rows are still in THIS pack (they are stripped for
            # the backbone forward, not for the packer), so their mrope ids are the same
            # ones training rotates with. Built per capture because the pack is.
            q_rope = None
            if net.dit4dit_rotary is not None:
                cos, sin = net._dit4dit_action_rope(build_action_expert_batch(packed))
                q_rope = (cos.to(head_dtype), sin.to(head_dtype))
            return vl, text_kv, text_mask, q_rope

        vl, text_kv, text_mask, q_rope = _capture(cond_text_tokens)
        vl_u, text_kv_u, text_mask_u = (None, None, None)
        if guidance != 1.0:
            # Text-only drop, vision kept — the same contract the ActionDiT arms serve
            # under. Identical noise seed: the caption is the only difference.
            vl_u, text_kv_u, text_mask_u, q_rope_u = _capture(uncond_text_tokens)
            if q_rope is not None:
                # Dropping the caption shortens the text split, which moves every mrope id
                # after it — including the action rows'. predict_action integrates ONE
                # trajectory against both K/V sets, so it can only carry one rotation.
                # Refuse rather than serve the cond queries against uncond-frame keys.
                assert torch.equal(q_rope[0], q_rope_u[0]) and torch.equal(q_rope[1], q_rope_u[1]), (
                    "dit4dit head CFG with query_rope: the captioned and caption-dropped packs "
                    "give the action rows DIFFERENT mrope ids, so one rotation cannot serve both "
                    "branches. Serve this arm at --dit4dit-guidance 1.0, or extend "
                    "predict_action with a separate uncond q_rope."
                )
        pred = head.predict_action(
            vl_embeds=vl,
            text_embeds=text_kv,
            text_mask=text_mask,
            vl_embeds_uncond=vl_u,
            text_embeds_uncond=text_kv_u,
            text_mask_uncond=text_mask_u,
            guidance=guidance,
            q_rope=q_rope,
        )  # [n, T, action_dim]
        assert pred.shape[0] == n, f"dit4dit head returned batch {pred.shape[0]}, expected {n}"
        return pred.float()

    def _draw_seed(self) -> int:
        """One request's sampling seed; the caller holds ``self._lock``. ``--seed`` under ``--deterministic-seed``, else
        the next draw of the per-request RNG. /predict draws one per call and /predict_batch one per item in item order,
        so a batch takes the seeds the same requests would have taken one by one."""
        return self.cfg.seed if self.cfg.deterministic_seed else int(self._seed_rng.integers(0, 2**31 - 1))

    def predict_policy_batch(self, reqs: list[dict[str, Any]]) -> dict[str, Any]:
        """Batched policy inference: N requests -> ONE batched forward -> N denormalized action
        chunks. Skips vision decode (the vectorized eval client only needs actions).

        The same policy as N serial /predict calls (UPSTREAM.md, P11): under the lock it draws
        one seed per item in item order exactly as /predict draws one per call (``_draw_seed``),
        hands them to the sampler as its per-sample seed list (the joint sampler's initial noise
        is per sample, at that seed) and to the action-only paths, which seed every item's noise
        on its own rows (``_seed_rows_noise``, per-item generators for the future latents), and
        runs the joint sampler at ``shift_video``. Item i's initial noise is therefore the noise a
        /predict with seed i draws; its OUTPUT is not bit-identical, since the batched forward
        runs its GEMM / varlen-attention kernels at another shape (last-bit float differences),
        and the dit4dit head's action noise is a global-RNG draw on both paths.

        Items may differ in prompt, domain and image size: every path packs per item (varlen),
        and the dit4dit head's dense layout asserts equal future-token / action-row counts rather
        than padding silently."""
        t0 = time.monotonic()
        if not isinstance(reqs, list) or not reqs:
            raise ValueError("'items' must be a non-empty list of policy requests")
        preps = [self._prep_policy_item(r) for r in reqs]
        n = len(preps)
        input_video_key = self._input_video_key()
        batch: dict[str, Any] = {
            input_video_key: [[p["video_padded"]] for p in preps],
            **make_batched_action_processing_fields(
                ActionProcessingRecord(raw_action_dim=self.raw_action_dim, action_normalizer=None),
                batch_size=n,
            ),
            "action": [[self._build_action_input(p)] for p in preps],
            "mode": ["policy"] * n,
            "ai_caption": [p["augmented_prompt"] for p in preps],
            "prompt": [p["augmented_prompt"] for p in preps],
            # Per-modality FPS, mirroring the training dataset (see _prep_policy_item):
            # fps_vision = conditioning_fps = fps/ratio (strided video), fps_action =
            # conditioning_fps_action = fps (native). The current model reads these two
            # keys directly (it does NOT scale by video_freq_ratio), so both must be set
            # for the video/action mRoPE positions to align. ratio=1 -> native, no action key.
            "conditioning_fps": [torch.tensor(p["video_fps"]) for p in preps],
            # video_freq_ratio still feeds the sequence plan / history mRoPE offset.
            "video_freq_ratio": [torch.tensor(p["video_freq_ratio"], dtype=torch.long) for p in preps],
            "image_size": torch.stack([p["padded_image_size"] for p in preps]).to(device="cuda"),
            "domain_id": [torch.tensor(get_domain_id(p["domain_name"]), dtype=torch.long) for p in preps],
            "sequence_plan": [p["sequence_plan"] for p in preps],
        }
        if self.cfg.action_video_freq_ratio > 1:
            batch["conditioning_fps_action"] = [
                torch.tensor(float(self.cfg.fps), dtype=torch.float32) for _ in preps
            ]
        t_inf0 = time.monotonic()
        with self._lock:
            seeds = [self._draw_seed() for _ in range(n)]  # as n /predict calls in item order
            with torch.inference_mode():
                if self._dit4dit:
                    d4d_pred = self._predict_actions_dit4dit(batch, seeds)  # [n,T,D]
                    samples = {"action": [d4d_pred[i] for i in range(n)]}
                elif self.cfg.action_after_video_steps > 0:
                    # Video on the joint sampler for num_steps (expert not computed), then the action alone on its last K/V.
                    av_pred, _ = self._predict_actions_after_video(batch, seeds)  # [n,T,D]
                    samples = {"action": [av_pred[i] for i in range(n)]}
                elif self.cfg.action_prefill_steps > 0:
                    # Video generator on ONE step, action on action_prefill_steps.
                    pf_pred = self._predict_actions_prefill(batch, seeds)  # [n,T,D]
                    samples = {"action": [pf_pred[i] for i in range(n)]}
                else:
                    samples = self.model.generate_samples_from_batch(
                        batch,
                        guidance=self.cfg.guidance,
                        seed=seeds,
                        num_steps=self.cfg.num_steps,
                        shift=self.cfg.shift_video,
                        has_negative_prompt=False,
                    )
        t_inf1 = time.monotonic()
        actions: list[list[list[float]]] = []
        for i in range(n):
            pred = samples["action"][i].float().squeeze(0)  # [T,D]
            # Drop the clean state-prefix row (conditioning, not a prediction).
            pred = pred[self._num_state_prefix_rows :]
            pred = self._denormalize_action(pred)
            actions.append(pred.detach().cpu().numpy().tolist())
        log.info(
            f"[action-server] predict_batch n={n} steps={self.cfg.num_steps} "
            f"ms_total={(time.monotonic() - t0) * 1000.0:.1f} ms_infer={(t_inf1 - t_inf0) * 1000.0:.1f}"
        )
        return {"actions": actions}

    def predict_policy(self, req: dict[str, Any]) -> dict[str, Any]:
        """
        Run policy inference: given an observation image and prompt, predict actions.

        Input request format:
        {
            "image": "<base64_encoded_png>",
            "prompt": "<task_description>",
            "domain_name": "<domain_name>",
            "image_size": <int>
        }

        Output format:
        {
            "action": [[a0_0, a0_1, ...], ..., [aN_0, aN_1, ...]],
            "video": ["<base64_png>", ...]  # List of T base64-encoded PNG frames
        }

        All action dimensions are returned. Video is the decoded predicted rollout as base64
        PNGs when ``--decode-video`` is set; otherwise ``video`` is an empty list (the action
        is computed independently of the decode, so eval can skip it).
        """
        t0 = time.monotonic()

        # Get or assign request ID
        injected_id = req.get("request_id", None)
        if isinstance(injected_id, int) and injected_id > 0:
            request_id = int(injected_id)
        else:
            with self._req_id_lock:
                self._req_id += 1
                request_id = int(self._req_id)

        # Per-item preprocessing (validation, decode/resize/pad, prompt, sequence_plan).
        t_decode0 = time.monotonic()
        prep = self._prep_policy_item(req)
        t_decode1 = time.monotonic()
        img_chw_uint8 = prep["img_chw_uint8"]
        video_padded = prep["video_padded"]
        padded_image_size = prep["padded_image_size"]
        augmented_prompt = prep["augmented_prompt"]
        sequence_plan = prep["sequence_plan"]
        domain_name = prep["domain_name"]
        image_size = prep["image_size"]
        ratio = prep["video_freq_ratio"]
        num_video_frames = prep["num_video_frames"]

        # Action: zeros noise-placeholder (+ clean state-prefix row when enabled).
        action_t_d = self._build_action_input(prep)
        input_video_key = self._input_video_key()

        batch: dict[str, Any] = {
            input_video_key: [[video_padded]],
            # Provide BOTH raw_action_dim and the action_processing_record the model
            # needs to externalize (invert) the generated action; building the batch
            # by hand previously omitted the record -> "cannot be externalized".
            **make_batched_action_processing_fields(
                ActionProcessingRecord(raw_action_dim=self.raw_action_dim, action_normalizer=None),
                batch_size=1,
            ),
            "action": [[action_t_d]],
            "mode": ["policy"],
            "ai_caption": [augmented_prompt],
            "prompt": [augmented_prompt],
            # Per-modality FPS, mirroring the training dataset (see _prep_policy_item):
            # fps_vision = conditioning_fps = fps/ratio (strided video), fps_action =
            # conditioning_fps_action = fps (native). The current model reads these two keys
            # directly (get_data_and_condition) -- it does NOT scale by video_freq_ratio --
            # so both must be set or the sparser video latents desync from the native-rate
            # actions. ratio=1 -> native fps, no action key (dense/paper byte-identical).
            "conditioning_fps": [torch.tensor(prep["video_fps"])],
            # video_freq_ratio still feeds the sequence plan / history mRoPE offset.
            "video_freq_ratio": [torch.tensor(ratio, dtype=torch.long)],
            "image_size": padded_image_size.unsqueeze(0).to(device="cuda"),
            "domain_id": [torch.tensor(get_domain_id(domain_name), dtype=torch.long)],
            "sequence_plan": [sequence_plan],
        }
        if ratio > 1:
            batch["conditioning_fps_action"] = [torch.tensor(float(self.cfg.fps), dtype=torch.float32)]

        if getattr(self.model, "training", False):
            log.warning(f"[action-server] request_id={request_id} WARNING: model.training=True")

        log.info(
            f"[action-server] request_id={request_id} mode=policy "
            f"prompt={augmented_prompt!r} domain_name={domain_name!r} image_size={image_size} "
            f"img={tuple(img_chw_uint8.shape)} hist_latents={self.cfg.num_history_video_latents} "
            f"video_freq_ratio={ratio} video_frames={num_video_frames} "
            f"steps={self.cfg.num_steps} guidance={self.cfg.guidance}"
        )

        # Run inference
        t_inf0 = time.monotonic()
        with self._lock:
            seed = self._draw_seed()
            with torch.inference_mode():
                if self._dit4dit:
                    # No sampler, no preds_vision: the head integrates its own flow
                    # matching over one captured feature (see _predict_actions_dit4dit).
                    samples = {"action": [self._predict_actions_dit4dit(batch, [seed])[0]]}
                elif self.cfg.action_after_video_steps > 0:
                    # Video on the joint sampler for num_steps (expert not computed); the expert then integrates alone
                    # on the last step's K/V (see _predict_actions_after_video). The sampler's
                    # video stays available for --decode-video.
                    av_pred, joint = self._predict_actions_after_video(batch, [seed])
                    samples = {"action": [av_pred[0]], "vision": joint["vision"]}
                elif self.cfg.action_prefill_steps > 0:
                    # Same shape for the ActionDiT: one backbone forward, then the expert
                    # integrates alone (see _predict_actions_prefill).
                    samples = {"action": [self._predict_actions_prefill(batch, [seed])[0]]}
                else:
                    samples = self.model.generate_samples_from_batch(
                        batch,
                        guidance=self.cfg.guidance,
                        seed=[seed],
                        num_steps=self.cfg.num_steps,
                        shift=self.cfg.shift_video,
                        has_negative_prompt=False,
                    )
                pred_action = samples["action"][0]  # [T,D] or [1,T,D]

                # Decode vision for rollout video (samples["vision"] is a list; take first
                # sample). Skipped unless --decode-video: the action above does not depend
                # on the decoded pixels, so for closed-loop eval the VAE decode is pure
                # overhead.
                pred_video_c_t_h_w: torch.Tensor | None = None
                if self.cfg.decode_video and self._dit4dit:
                    raise ValueError(
                        "--decode-video is not available with coupling='dit4dit': the head "
                        "path never runs the video sampler, so there are no vision samples "
                        "to decode. Re-run the server without --decode-video."
                    )
                if self.cfg.decode_video:
                    pred_video_c_t_h_w = self.model.decode(samples["vision"][0]).squeeze(0)  # [C,T,H,W]
                    # Remove reflection padding so the reported video matches the original resolution
                    pred_video_c_t_h_w = remove_reflection_padding(pred_video_c_t_h_w, padded_image_size)
        t_inf1 = time.monotonic()

        # Extract actions: return all dimensions — (T, D) or (1, T, D)
        pred_action = pred_action.float().squeeze(0)  # [T,D]
        # Drop the clean state-prefix row (conditioning, not a prediction).
        pred_action = pred_action[self._num_state_prefix_rows :]
        pred_action = self._denormalize_action(pred_action)
        pred_action_np = pred_action.detach().cpu().numpy()  # [T,D]
        pred_action_list = pred_action_np.tolist()  # List of [a0, a1, ..., aD]

        # Convert video to base64-encoded PNG frames (empty when --decode-video is off)
        pred_video_b64: list[str] = []
        if pred_video_c_t_h_w is not None:
            for frame in _video_tensor_to_pil_images(pred_video_c_t_h_w):
                buf = io.BytesIO()
                frame.save(buf, format="PNG")
                pred_video_b64.append(base64.b64encode(buf.getvalue()).decode("ascii"))

        # Optional offline debug dump. Video is optional: with coupling='dit4dit'
        # there are no vision samples, and the observation + action pair is exactly
        # what a serving-parity check needs.
        if self._should_dump(request_id):
            dump_dir = self.cfg.dump_dir
            assert dump_dir is not None
            dump_root = Path(dump_dir)
            dump_root.mkdir(parents=True, exist_ok=True)
            try:
                log.info(f"[action-server] request_id={request_id} dumping to {str(dump_root)}")
                _save_policy_request_dump(
                    dump_root=dump_root,
                    request_id=request_id,
                    request_json=req,
                    obs_chw_uint8=img_chw_uint8,
                    pred_action=pred_action_list,
                    pred_video_c_t_h_w=pred_video_c_t_h_w,
                    fps=int(self.cfg.fps),
                )
            except Exception as e:
                # Never fail serving a request due to dump failures
                log.error(f"[action-server] dump failed for request_id={request_id}: {e}")

        dt_total_ms = (time.monotonic() - t0) * 1000.0
        dt_decode_ms = (t_decode1 - t_decode0) * 1000.0
        dt_inf_ms = (t_inf1 - t_inf0) * 1000.0
        log.info(
            f"[action-server] request_id={request_id} done action_steps={len(pred_action_list)} "
            f"video_frames={len(pred_video_b64)} "
            f"ms_total={dt_total_ms:.1f} ms_decode={dt_decode_ms:.1f} ms_infer={dt_inf_ms:.1f}"
        )
        return {"action": pred_action_list, "video": pred_video_b64}

    # ------------------------------------------------------------------
    # Developer validation (optional, --run-validation)
    # ------------------------------------------------------------------

    def _run_developer_validation(self) -> None:
        """Run a single validation/training batch through the model on startup."""
        # Re-instantiate config so we can spin up dataloaders without the
        # inference-time freezes applied to the model config.
        if self.setup_args.config_file_type != ConfigFileType.MODULE:
            log.warning(
                "[action-server] --run-validation requires a .py config-file (got "
                f"{self.setup_args.config_file_type}); skipping."
            )
            return

        try:
            config = self.setup_args.load_config()
        except Exception as e:
            log.warning(f"[action-server] --run-validation could not load config: {e}; skipping.")
            return

        try:
            val_dataset = instantiate(config.dataloader_val)
            train_dataset = instantiate(config.dataloader_train)
        except Exception as e:
            log.warning(f"[action-server] --run-validation could not instantiate datasets: {e}; skipping.")
            return

        val_batch = next(iter(val_dataset))  # pyrefly: ignore[no-matching-overload]
        train_batch = next(iter(train_dataset))  # pyrefly: ignore[no-matching-overload]

        with torch.inference_mode():
            self.model.training_step(val_batch, 0)
            sample_num = 1
            val_result = self.model.generate_samples_from_batch(
                val_batch,
                guidance=1.0,
                seed=[0 for _ in range(sample_num)],
                num_steps=8,
                n_sample=sample_num,
            )
            video_mse_list = []
            action_mse_list = []
            for i in range(sample_num):
                val_video = self.model.decode(val_result["vision"][i]).detach().cpu()
                val_video_mse = torch.nn.functional.mse_loss(val_video, val_batch["video"][i].cpu())
                val_action = val_result["action"][i].detach().cpu()
                val_action_mse = torch.nn.functional.mse_loss(val_action[:, :6], val_batch["action"][i][0][:, :6].cpu())
                video_mse_list.append(val_video_mse.item())
                action_mse_list.append(val_action_mse.item())
            log.info(f"Val video MSE: {np.mean(video_mse_list)}")
            log.info(f"Val action MSE: {np.mean(action_mse_list)}")

            self.model.training_step(train_batch, 0)
            train_result = self.model.generate_samples_from_batch(
                train_batch,
                guidance=1.0,
                seed=list(range(20)),
                num_steps=8,
                n_sample=20,
            )
            train_video = self.model.decode(train_result["vision"][0])
            train_action = train_result["action"][0]
            train_action_mse = torch.nn.functional.mse_loss(train_action[:, :6], train_batch["action"][0][:, :6])
            train_video_mse = torch.nn.functional.mse_loss(train_video, train_batch["video"][0])
            log.info(f"Train action MSE: {train_action_mse}; Train video MSE: {train_video_mse}")


# ---------------------------------------------------------------------------
# HTTP handler
# ---------------------------------------------------------------------------


class _ActionHandler(BaseHTTPRequestHandler):
    """
    ThreadingHTTPServer handler.

    The service instance is injected via ``server.service``.
    """

    server: ThreadingHTTPServer  # type: ignore[assignment]

    def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")
        # Avoid caches/proxies returning stale results.
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            # Client closed the connection (often due to request timeout).
            # Avoid noisy tracebacks; nothing to do server-side.
            return

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/info":
            service: ActionModelService = getattr(self.server, "service")  # type: ignore[attr-defined]
            self._send_json(200, service.get_info())
        elif self.path == "/":
            self._send_json(200, {"status": "ok"})
        else:
            self._send_json(404, {"error": "Not found"})

    def do_POST(self) -> None:  # noqa: N802
        if self.path not in ("/", "/predict", "/predict_batch"):
            self._send_json(404, {"error": "Not found"})
            return

        content_type = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
        if content_type != "application/json":
            self._send_json(415, {"error": "Content-Type must be application/json"})
            return

        try:
            length = int(self.headers.get("Content-Length") or "0")
        except ValueError:
            self._send_json(400, {"error": "Invalid Content-Length"})
            return

        body = self.rfile.read(max(0, length))
        try:
            req = json.loads(body.decode("utf-8"))
        except Exception as e:
            self._send_json(400, {"error": f"Invalid JSON: {e}"})
            return

        if not isinstance(req, dict):
            self._send_json(400, {"error": "JSON body must be an object"})
            return

        service: ActionModelService = getattr(self.server, "service")  # type: ignore[attr-defined]

        # Generate a per-request id at the HTTP layer to correlate logs and dumps.
        req_id_lock: threading.Lock | None = getattr(self.server, "_req_id_lock", None)  # type: ignore[attr-defined]
        if req_id_lock is None:
            req_id_lock = threading.Lock()
            setattr(self.server, "_req_id_lock", req_id_lock)  # type: ignore[attr-defined]
            setattr(self.server, "_req_id", 0)  # type: ignore[attr-defined]
        with req_id_lock:
            next_id = int(getattr(self.server, "_req_id")) + 1  # type: ignore[attr-defined]
            setattr(self.server, "_req_id", next_id)  # type: ignore[attr-defined]
        req["request_id"] = next_id

        log.info(
            f"[action-server] HTTP request_id={next_id} from={self.client_address[0]}:{self.client_address[1]} "
            f"path={self.path} bytes={length}"
        )

        is_batch = self.path == "/predict_batch"
        try:
            if is_batch:
                out = service.predict_policy_batch(req.get("items", []))
            else:
                out = service.predict_policy(req)
        except Exception as e:
            err = str(e)
            traceback.print_exc()

            payload = (
                {"actions": [], "error": err}
                if is_batch
                else {"action": [], "error": err, "request_id": req.get("request_id")}
            )
            log.error(f"[action-server] request_id={req.get('request_id')} ERROR: {err}")

            # Dump failed request for offline debugging if enabled.
            if service.cfg.dump_dir is not None:
                try:
                    dump_root = Path(service.cfg.dump_dir)
                    dump_root.mkdir(parents=True, exist_ok=True)
                    _save_failed_request_dump(
                        dump_root=dump_root,
                        request_id=int(req.get("request_id") or 0),
                        request_json=req,
                        error=err,
                    )
                except Exception:
                    pass

            status = 400 if service.cfg.http_400_on_error else 200
            self._send_json(status, payload)
            return

        self._send_json(200, out)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Silence default request logging (the simulator can be chatty).
        return


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------


def serve(args: ActionServerArgs) -> None:
    if args.dump_dir is not None:
        # Create dump dir up front so it's obvious where outputs will go.
        dump_root = Path(args.dump_dir).resolve()
        dump_root.mkdir(parents=True, exist_ok=True)
        log.info(f"[action-server] dump_root={str(dump_root)} dump_every={args.dump_every}")

    service = ActionModelService(args)

    local_ip = get_local_ip()
    log.info(
        f"[action-server] starting host={args.host} port={int(args.port)} "
        f"experiment_name={service.cfg.experiment_name!r} "
        f"steps={service.cfg.num_steps} guidance={service.cfg.guidance} fps={service.cfg.fps} "
        f"action_chunk_size={service.cfg.action_chunk_size} "
        f"video_chunk_length={service.cfg.video_chunk_length} "
        f"action_video_freq_ratio={service.cfg.action_video_freq_ratio} "
        f"num_history_video_latents={service.cfg.num_history_video_latents} "
        f"video_temporal_downsample={service.cfg.video_temporal_downsample} "
        f"max_action_dim={service.cfg.max_action_dim} "
        f"raw_action_dim={service.cfg.raw_action_dim} "
        f"dump_dir={service.cfg.dump_dir} dump_every={service.cfg.dump_every} "
        f"http_400_on_error={service.cfg.http_400_on_error}"
    )
    log.info(f"[action-server] Server accessible at: http://{local_ip}:{int(args.port)}/")
    log.info("[action-server] Endpoints:")
    log.info("  - GET  /       : Health check")
    log.info("  - GET  /info   : Model info (run_name, checkpoint, sampling params)")
    log.info("  - POST /predict: Policy inference (image + prompt + domain_name + image_size -> action)")

    httpd: ThreadingHTTPServer = ThreadingHTTPServer((args.host, int(args.port)), _ActionHandler)
    setattr(httpd, "service", service)
    httpd.serve_forever()


def main() -> None:
    args = tyro_cli(
        ActionServerArgs,
        description=__doc__,
        config=(
            tyro.conf.OmitArgPrefixes,
            tyro.conf.CascadeSubcommandArgs,
            tyro.conf.OmitSubcommandPrefixes,
        ),
    )
    serve(args)


if __name__ == "__main__":
    main()
