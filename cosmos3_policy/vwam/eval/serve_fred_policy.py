# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""Serve a Video-WAM (Cosmos3 action-expert) checkpoint to FRED's simulator rollout client.

The model side is this repository's serving code, unchanged: ``cosmos_framework.scripts.action_policy_server_libero``
(``ActionModelService``) loads the DCP checkpoint, composes the conditioning exactly as at training time,
runs the coupling's own sampler (one_way: the joint UniPC sampler; dit4dit: the Cosmos3 action head integrating
over one sigma=1 capture) and denormalizes the action. This file only translates between that service and FRED's
ZMQ policy server (``fred/policy/server_client.py`` in the FRED repository: get_modality_config / get_action /
reset), so the rollout client, the env seeds, the 720-step budget and the render check are FRED's own. FRED_ROOT
must point at a FRED checkout; the policy protocol is imported from it.

Observation -> request: the three RoboCasa views become the training T-stack (wrist 256x256 on top, left
and right bilinear-halved to 128x128 underneath = 384x256, ``RoboCasaGr00tLeRobotDataset._load_concat_video``),
one per requested frame. History checkpoints (``num_history_video_latents`` > 0 in the run config) declare
the past frames in their modality config (-8, -6, -4, -2 at the training stride) and the client sends them;
a request without them is refused instead of the server's silent replication of the current frame.

Action -> response: the denormalized 12-D GR00T action is split by the dataset's ``meta/modality.json``
into FRED's action keys.

Weights: given the run's config.yaml, the server loads ``net.*`` strictly (Cosmos3OmniModel.from_pretrained_dcp,
EMA disabled), i.e. the raw training weights of a training checkpoint, not the EMA. Video-WAM evaluates the EMA, so
serve the eval-minimal copy (vwam/eval/export_eval_minimal.py: EMA written as ``net.*``, EVAL_MINIMAL.json beside
config.yaml). A checkpoint without that manifest is refused unless --allow-raw-weights is given.

Sampler defaults = the Video-WAM eval rule: joint sampler, 1 step (video 1 + action 1), CFG off (guidance 1.0),
UniPC at the training shift. Pass ``-- --num-steps 4`` for the 4-step joint sampler.

Run with this repository's venv (Python 3.13, torch cu128) from the repository root; everything after ``--`` is
passed to the server's argument parser:

    FRED_ROOT=<FRED checkout> .venv/bin/python vwam/eval/serve_fred_policy.py \\
        --port 5555 --dataset-meta-dir <robocasa_mg_gr00t_300>/meta -- \\
        --checkpoint-path <eval-minimal run>/checkpoints/iter_000060000 --config-file <eval-minimal run>/config.yaml
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np

_VWAM_ROOT = Path(__file__).resolve().parents[2]
_FRED_ROOT = os.environ.get("FRED_ROOT", "")
if not _FRED_ROOT or not (Path(_FRED_ROOT) / "fred" / "policy" / "server_client.py").is_file():
    sys.exit(
        f"FRED_ROOT={_FRED_ROOT!r} is not a FRED checkout (no fred/policy/server_client.py): "
        "the rollout client's policy protocol is imported from it"
    )
for _p in (_FRED_ROOT, str(_VWAM_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fred.data.types import ModalityConfig  # noqa: E402
from fred.policy.policy import BasePolicy  # noqa: E402
from fred.policy.server_client import PolicyServer  # noqa: E402

# The upstream fork's RoboCasa serving recipe except the step count (1, the Video-WAM eval rule) and guidance
# (CFG off); the run's own config.yaml supplies chunk, stride, history and coupling.
_UPSTREAM_DEFAULTS = [
    "--action-normalization", "meanstd",
    "--action-stats-path", "cosmos_framework/data/generator/action/normalizer_stats/robocasa_gr00t_lerobot_stats.json",
    "--resolution-text", "bucket",
    "--prompt-format", "json",
    "--viewpoint", "concat_view",
    "--view-description",
    "The top view is the wrist-mounted camera. The bottom row contains two horizontally concatenated "
    "third-person perspective views of the scene from opposite sides (left and right), with the robot visible.",
    "--num-steps", "1",
    # CFG off for every arm: --guidance is the MoT action expert's scale (upstream serves it at 3.0),
    # --dit4dit-guidance the Cosmos3 action head's.
    "--guidance", "1.0",
    "--dit4dit-guidance", "1.0",
    # The Cosmos3 action head samples on the UniPC shift grid (s*u/(1+(s-1)*u) at its own inference_time_shift 5:
    # 1, .938, .833, .625, 0) with the MoT action expert's scheduler (--head-sampler, set on the loaded head below).
    # No --shift: the MoT expert's grids follow the checkpoint's training shift (the server's [SERVE-SHIFT] line).
    "--dit4dit-time-schedule", "shift",
]

VIDEO_KEYS = ("left_view", "right_view", "wrist_view")
# policy view key -> env camera name (the same aliases as fred.policy.fred_policy.FredSimPolicyWrapper)
VIDEO_KEY_ALIASES = {"left_view": "res256_image_side_0", "right_view": "res256_image_side_1", "wrist_view": "res256_image_wrist_0"}
STATE_KEYS = (
    "end_effector_position_relative",
    "end_effector_rotation_relative",
    "gripper_qpos",
    "base_position",
    "base_rotation",
)
ACTION_KEYS = ("end_effector_position", "end_effector_rotation", "gripper_close", "base_motion", "control_mode")
LANGUAGE_KEY = "annotation.human.action.task_description"
IMAGE_SIZE = 384  # T-stack height: no server-side resize


def _png_b64(img_hwc_uint8: np.ndarray) -> str:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(img_hwc_uint8).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def compose_tstack(wrist: np.ndarray, left: np.ndarray, right: np.ndarray, eval_crop: bool = False) -> np.ndarray:
    """[H,W,3] uint8 views -> [1.5H, W, 3] uint8 T-stack: the training composition (float bilinear,
    align_corners=False) brought back to uint8 by rounding. Training converts with a plain ``.to(torch.uint8)``
    (robocasa_gr00t_lerobot_dataset.py), which truncates, so an interpolated side-view pixel can differ by one level;
    kept as is so that numbers stay comparable with every earlier eval served this way.

    ``eval_crop``, for a checkpoint trained with FRED's image augmentation: every view first gets the augmentation's
    deterministic serving counterpart, a centred crop of 0.9 of the area resized back
    (``image_aug.apply_cosmos_image_aug_eval``), as FRED serves such checkpoints."""
    import torch
    import torch.nn.functional as F

    def _t(x):
        t = torch.from_numpy(np.ascontiguousarray(x)).permute(2, 0, 1).unsqueeze(0)  # [1, C, H, W] uint8
        if eval_crop:
            from cosmos_framework.data.generator.action.image_aug import apply_cosmos_image_aug_eval

            t = apply_cosmos_image_aug_eval(t)
        return t.float() / 255.0

    w = _t(wrist)
    h, wd = w.shape[-2:]
    half = (h // 2, wd // 2)
    lr = [F.interpolate(_t(v), size=half, mode="bilinear", align_corners=False) for v in (left, right)]
    out = torch.cat([w, torch.cat(lr, dim=-1)], dim=-2)[0]
    return (out.clamp(0, 1) * 255.0).round().to(torch.uint8).permute(1, 2, 0).numpy()


def training_image_aug(config_file: str) -> str | None:
    """The training image augmentation of a run (the RoboCasa dataset's ``image_aug``), read from its config.yaml.
    None for a run trained without it, including every run that predates the option."""
    import re

    import yaml

    values = set()
    for line in open(config_file):
        m = re.match(r"^\s*image_aug:(.*)$", line)
        if m:
            values.add(yaml.safe_load(m.group(1)) if m.group(1).strip() else None)
    if len(values) > 1:
        raise SystemExit(f"{config_file} names more than one image_aug: {sorted(map(str, values))}")
    value = values.pop() if values else None
    if value not in (None, "moderate_allview"):
        raise SystemExit(f"{config_file}: image_aug={value!r} has no serving counterpart here")
    return value


def flag_values(argv: list[str], flag: str) -> list[str]:
    """Every value given to ``flag`` in ``argv``, as ``flag value`` or ``flag=value``, in order (the parser keeps
    the last)."""
    out = []
    for i, tok in enumerate(argv):
        if tok == flag and i + 1 < len(argv):
            out.append(argv[i + 1])
        elif tok.startswith(flag + "="):
            out.append(tok[len(flag) + 1 :])
    return out


def absolutize_path_flags(argv: list[str], flags: tuple[str, ...]) -> list[str]:
    """``argv`` with the values of ``flags`` made absolute against the current directory (lexically: a symlinked
    run dir keeps its own parent, where its manifest is). A ``.py`` config is a module path relative to the
    repository root (config_helper turns its slashes into dots) and is left as is."""

    def _abs(v: str) -> str:
        return v if v.endswith(".py") else os.path.abspath(v)

    out = list(argv)
    for i, tok in enumerate(out):
        for flag in flags:
            if tok == flag and i + 1 < len(out):
                out[i + 1] = _abs(out[i + 1])
            elif tok.startswith(flag + "="):
                out[i] = f"{flag}={_abs(tok[len(flag) + 1 :])}"
    return out


def check_eval_minimal(ckpt: Path, allow_raw_weights: bool) -> str:
    """Refuse to serve anything but the EMA copy written by export_eval_minimal.py for this very checkpoint:
    <run>/EVAL_MINIMAL.json must exist, say weights=ema and name ``ckpt``'s iteration. Returns the log line."""
    manifest = ckpt.parent.parent / "EVAL_MINIMAL.json"
    if not manifest.is_file():
        if not allow_raw_weights:
            raise SystemExit(
                f"{ckpt} has no {manifest.name} two levels up: serving it would load the raw training weights "
                "(net.*), not the EMA. Serve the vwam/eval/export_eval_minimal.py copy, or pass --allow-raw-weights."
            )
        return "weights=RAW training net.* (no EMA) -- --allow-raw-weights"
    m = json.loads(manifest.read_text())
    if m.get("weights") != "ema" or m.get("iter") != ckpt.name:
        raise SystemExit(f"{manifest} is for weights={m.get('weights')!r} iter={m.get('iter')!r}, not the EMA of {ckpt.name}")
    return f"weights={m['weights']} as {m.get('written_as', '?')} from {m.get('source')}"


class Cosmos3RoboCasaPolicy(BasePolicy):
    def __init__(
        self,
        upstream_argv: list[str],
        dataset_meta_dir: str,
        strict: bool = True,
        head_sampler: str = "unipc",
        allow_raw_weights: bool = False,
    ):
        super().__init__(strict=strict)
        # Caller-relative paths are made absolute before the chdir below; the checkpoint checked here is the one the
        # server's parser will load (the last --checkpoint-path, in either spelling).
        upstream_argv = absolutize_path_flags(upstream_argv, ("--checkpoint-path", "--config-file"))
        dataset_meta_dir = os.path.abspath(dataset_meta_dir)
        ckpts = flag_values(upstream_argv, "--checkpoint-path")
        if not ckpts:
            raise SystemExit("no --checkpoint-path after --")
        print(f"[COSMOS3-SERVE] {check_eval_minimal(Path(ckpts[-1]), allow_raw_weights)}", flush=True)
        configs = flag_values(upstream_argv, "--config-file")
        self.image_aug = training_image_aug(configs[-1]) if configs else None
        print(
            f"[COSMOS3-SERVE] image_aug={self.image_aug}: "
            + ("centred 0.9-area crop on every view before the T-stack" if self.image_aug else "views served as captured"),
            flush=True,
        )
        os.chdir(_VWAM_ROOT)  # the server resolves its relative assets (stats, configs) from the repository root
        from cosmos_framework.scripts.action_policy_server_libero import ActionModelService, ActionServerArgs
        from cosmos_framework.inference.common.args import tyro_cli
        import tyro

        args = tyro_cli(
            ActionServerArgs,
            args=_UPSTREAM_DEFAULTS + list(upstream_argv),
            config=(tyro.conf.OmitArgPrefixes, tyro.conf.CascadeSubcommandArgs, tyro.conf.OmitSubcommandPrefixes),
        )
        self.service = ActionModelService(args)
        cfg = self.service.cfg
        if self.service._dit4dit:
            # The Cosmos3 action head integrates with the scheduler the MoT action expert is sampled with
            # (FlowUniPCMultistepScheduler on the shift-5 grid). Upstream's server has no flag for it, so it is
            # set on the loaded head; the head refuses it off the 'shift' grid.
            head = self.service.model.net.action_dit
            head_cfg = head.config
            head_cfg.inference_sampler = head_sampler
            # Upstream's --num-steps does not reach the head (it keeps num_inference_timesteps=4). The head takes it
            # here: video stays one sigma=1 capture, the action head integrates --num-steps steps.
            head.num_inference_timesteps = int(args.num_steps)
            print(
                f"[COSMOS3-SERVE] Cosmos3 action head sampler={head_cfg.inference_sampler} "
                f"grid={head_cfg.inference_time_schedule} shift={head_cfg.inference_time_shift} "
                f"steps={head.num_inference_timesteps} (from --num-steps)",
                flush=True,
            )
        self.num_hist_frames = int(cfg.num_history_video_latents) * int(cfg.video_temporal_downsample)
        ratio = int(cfg.action_video_freq_ratio)
        self.video_delta_indices = [-(self.num_hist_frames - i) * ratio for i in range(self.num_hist_frames)] + [0]
        self.chunk = int(cfg.action_chunk_size)

        modality = json.loads((Path(dataset_meta_dir) / "modality.json").read_text())
        self.action_slices = {k: (int(v["start"]), int(v["end"])) for k, v in modality["action"].items()}
        missing = [k for k in ACTION_KEYS if k not in self.action_slices]
        assert not missing, f"modality.json has no action keys {missing}"
        self.action_dim = max(e for _, e in self.action_slices.values())
        print(
            f"[COSMOS3-SERVE] coupling={'dit4dit (Cosmos3 action head)' if self.service._dit4dit else 'MoT action expert'} "
            f"history_frames={self.num_hist_frames} "
            f"video_delta_indices={self.video_delta_indices} chunk={self.chunk} action_slices={self.action_slices}",
            flush=True,
        )
        self._requests = 0

    # ---- FRED policy contract ----------------------------------------------------------------
    def get_modality_config(self) -> dict[str, ModalityConfig]:
        return {
            "video": ModalityConfig(delta_indices=list(self.video_delta_indices), modality_keys=list(VIDEO_KEYS)),
            "state": ModalityConfig(delta_indices=[0], modality_keys=list(STATE_KEYS)),
            "action": ModalityConfig(delta_indices=list(range(self.chunk)), modality_keys=list(ACTION_KEYS)),
            "language": ModalityConfig(delta_indices=[0], modality_keys=[LANGUAGE_KEY]),
        }

    def reset(self, options: dict[str, Any] | None = None) -> dict[str, Any]:
        return {}

    def _view(self, observation: dict[str, Any], key: str) -> np.ndarray:
        for name in (f"video.{key}", f"video.{VIDEO_KEY_ALIASES[key]}"):
            if name in observation:
                return observation[name]
        raise KeyError(f"observation has neither video.{key} nor video.{VIDEO_KEY_ALIASES[key]}")

    def check_observation(self, observation: dict[str, Any]) -> None:
        n_t = len(self.video_delta_indices)
        for key in VIDEO_KEYS:
            v = self._view(observation, key)
            assert isinstance(v, np.ndarray) and v.dtype == np.uint8 and v.ndim == 5 and v.shape[-1] == 3, (
                f"video {key}: expected uint8 (B, T, H, W, 3), got {getattr(v, 'dtype', type(v))} {getattr(v, 'shape', '')}"
            )
            # History is refused, not replicated: a history checkpoint run without it measures something else.
            assert v.shape[1] == n_t, f"video {key}: {v.shape[1]} frames, the checkpoint needs {n_t} ({self.video_delta_indices})"
        lang = observation.get(LANGUAGE_KEY)
        assert isinstance(lang, (tuple, list)) and all(isinstance(s, str) for s in lang), f"{LANGUAGE_KEY} must be a list of str"

    def check_action(self, action: dict[str, Any]) -> None:
        for key in ACTION_KEYS:
            a = action[f"action.{key}"]
            assert a.dtype == np.float32 and a.ndim == 3 and a.shape[1] == self.chunk, f"action.{key}: {a.dtype} {a.shape}"

    def _get_action(
        self, observation: dict[str, Any], options: dict[str, Any] | None = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        views = {k: self._view(observation, k) for k in VIDEO_KEYS}
        batch = views["wrist_view"].shape[0]
        lang = observation[LANGUAGE_KEY]
        out = {f"action.{k}": [] for k in ACTION_KEYS}
        for b in range(batch):
            stacks = [
                compose_tstack(
                    views["wrist_view"][b, t],
                    views["left_view"][b, t],
                    views["right_view"][b, t],
                    eval_crop=self.image_aug is not None,
                )
                for t in range(len(self.video_delta_indices))
            ]
            req = {
                "image": _png_b64(stacks[-1]),
                "prompt": str(lang[b]),
                "domain_name": "robocasa_gr00t",
                "image_size": IMAGE_SIZE,
            }
            if self.num_hist_frames > 0:
                req["history_images"] = [_png_b64(s) for s in stacks[:-1]]  # oldest first
            pred = np.asarray(self.service.predict_policy(req)["action"], dtype=np.float32).reshape(-1, self.action_dim)
            assert pred.shape[0] >= self.chunk, f"server returned {pred.shape[0]} action rows, chunk={self.chunk}"
            pred = pred[: self.chunk]
            for k in ACTION_KEYS:
                s, e = self.action_slices[k]
                out[f"action.{k}"].append(pred[:, s:e])
            if self._requests == 0:
                print(
                    f"[COSMOS3-SERVE] first request: frames/view={len(stacks)} tstack={stacks[-1].shape} "
                    f"history_images={len(req.get('history_images', []))} prompt={req['prompt']!r} action={pred.shape}",
                    flush=True,
                )
            self._requests += 1
        return {k: np.stack(v).astype(np.float32) for k, v in out.items()}, {}


def main() -> None:
    argv = sys.argv[1:]
    upstream = []
    if "--" in argv:
        i = argv.index("--")
        argv, upstream = argv[:i], argv[i + 1 :]
    # No abbreviations: eval_robocasa_task.sh refuses the flags it sets itself, and only full names can be checked.
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], allow_abbrev=False)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5555)
    ap.add_argument("--dataset-meta-dir", required=True, help="robocasa_mg_gr00t_300/meta (modality.json: action layout)")
    ap.add_argument("--no-strict", action="store_true")
    ap.add_argument(
        "--head-sampler",
        choices=("unipc", "euler"),
        default="unipc",
        help="Cosmos3 action head (dit4dit) integrator; unipc = the MoT serving scheduler. Ignored for MoT checkpoints.",
    )
    ap.add_argument("--allow-raw-weights", action="store_true", help="serve a training checkpoint's raw net.* (not the EMA)")
    a = ap.parse_args(argv)
    policy = Cosmos3RoboCasaPolicy(
        upstream, a.dataset_meta_dir, strict=not a.no_strict, head_sampler=a.head_sampler, allow_raw_weights=a.allow_raw_weights
    )
    server = PolicyServer(policy=policy, host=a.host, port=a.port)  # binds the port
    # Announced only once this process holds the port: eval_robocasa_task.sh waits for this line.
    print(f"[COSMOS3-SERVE] ready on tcp://{a.host}:{a.port}", flush=True)
    server.run()


if __name__ == "__main__":
    main()
