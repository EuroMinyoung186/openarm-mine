# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""XPolicyLab adapter for a Video-WAM checkpoint on RoboDojo and RoboTwin 2.0: an HTTP client of this repository's
policy server (``cosmos_framework.scripts.action_policy_server_libero``), which ``vwam/eval/eval_robodojo_task.sh`` /
``eval_robotwin_task.sh`` start once per task and name in ``COSMOS3_URL``. It runs in XPolicyLab's policy-server process
and needs numpy only (``cosmos3_io.py``).

Request = the training contract of ``robodojo_lerobot_dataset.py`` (``canvas_layout: t320``, ``canvas: stretch``),
which ``robotwin_lerobot_dataset.py`` inherits: the three RGB views in a T-stack, ``cam_head`` (the datasets'
``cam_high``) on top, ``cam_left_wrist`` | ``cam_right_wrist`` underneath, the 320h x 256w canvas of
``cosmos3_io.canvas`` (image_size 320). The simulators render the views at the datasets' sizes: RoboDojo 640x480,
RoboTwin 320x240. With ``COSMOS3_IMAGE_AUG=moderate_allview`` (the run trained with FRED's image augmentation) every
view first gets the serving crop (``cosmos3_io.eval_crop``); with ``none`` the views are served as captured.
``prompt`` = the observation's instruction (RoboTwin: the episode's seen or unseen instruction), ``domain_name`` =
``COSMOS3_DOMAIN`` (``robodojo`` | ``aloha_agilex``), and, when the server's ``/info`` says ``state_prefix``, ``state`` =
the raw 14-D absolute joint state [left arm 6, left gripper, right arm 6, right gripper] (``pack_robot_state``, the
order of both datasets' ``observation.state``). The server normalizes it into the clean prefix row and returns the
denormalized 14-D absolute-joint chunk of ``action_chunk_size`` rows (from the run's config.yaml).

``get_action`` returns the first ``COSMOS3_EXEC_STEPS`` rows of the chunk (default: all of them); the benchmark
executes one action per env step (RoboDojo: ``deploy.py``'s loop, RoboTwin: its own evaluator) and the next call
replans from the newest observation.

Several environments per server (docs/vwam/eval.md, "Several environments per GPU"):
- RoboDojo with ``NUM_ENVS`` > 1 runs N envs in one simulator, and the task script sets ``eval_batch: true`` in its own
  copy of ``deploy.yml``. ``update_obs_batch`` keeps each env's views, state and instruction under its ``env_idx``;
  ``get_action_batch`` builds each env's request exactly as ``get_action`` does and returns one chunk per env: one
  ``POST /predict`` per env, one after another, or a single ``POST /predict_batch`` when ``/info`` says
  ``predict_batch`` (the server then samples each item as ``/predict`` would) and ``COSMOS3_PREDICT_BATCH`` is not 0.
  RoboDojo's ``reset`` starts a new episode in every env.
- RoboTwin with ``WORKERS`` > 1 runs N simulator processes, each its own XPolicyLab client of this one adapter
  (``COSMOS3_WORKERS`` = N). XPolicyLab runs one model call at a time but does not say whose it is, so the adapter
  reads each call's client from its frame (``_key_calls_by_client``) and keeps every client's observation apart.

env: COSMOS3_URL (http://127.0.0.1:<port>), COSMOS3_DOMAIN, COSMOS3_IMAGE_AUG (none | moderate_allview),
COSMOS3_EXEC_STEPS, COSMOS3_TIMEOUT_S (300, per HTTP call), COSMOS3_FIRST_CANVAS (where to save the first canvas
sent, as PNG, for a visual check of the tiles; unset: not saved), COSMOS3_PREDICT_BATCH (1; 0 = one /predict per env
even when the server offers /predict_batch), COSMOS3_WORKERS (1; the number of simulator clients sharing the adapter).
"""

from __future__ import annotations

import base64
import contextvars
import os
import sys
from typing import Any

import numpy as np

from XPolicyLab.model_template import ModelTemplate
from XPolicyLab.utils.process_data import get_robot_action_dim_info, pack_robot_state, unpack_robot_state

sys.path.append(os.path.dirname(os.path.realpath(__file__)))  # appended: must not shadow other top-level modules
from cosmos3_io import IMAGE_SIZE, canvas, eval_crop, http, png  # noqa: E402

HEAD = ("cam_head", "cam_high", "head_camera", "top_camera")
LW = ("cam_left_wrist", "left_camera", "left_wrist", "wrist_left")
RW = ("cam_right_wrist", "right_camera", "right_wrist", "wrist_right")
IMAGE_AUGS = ("none", "moderate_allview")
# The XPolicyLab client a model call comes from: its evaluation_id with several clients, "" otherwise.
_CLIENT = contextvars.ContextVar("cosmos3_client", default="")


def _key_calls_by_client() -> None:
    """Name each model call's client in ``_CLIENT``: every frame a client sends carries its ``evaluation_id``
    (RoboTwin gives each worker its own), and XPolicyLab's server awaits ``process_frame`` per frame and runs the model
    method in a thread that inherits the frame's context. Relies on that server running one model call at a time, as
    it does."""
    from client_server.ws.model_server import PolicyServer

    handle = PolicyServer.process_frame
    if getattr(handle, "keyed_by_client", False):
        return

    async def process_frame(self, frame):
        _CLIENT.set(frame.evaluation_id)
        return await handle(self, frame)

    process_frame.keyed_by_client = True
    PolicyServer.process_frame = process_frame


def _image(obs: dict, names: tuple[str, ...]) -> np.ndarray:
    """The first camera of ``names`` in ``obs["vision"]`` as a contiguous HWC uint8 RGB image."""
    vision = obs.get("vision", {})
    for n in names:
        if n in vision:
            v = vision[n]
            img = np.asarray(v.get("color", v.get("rgb")) if isinstance(v, dict) else v)
            if img.ndim != 3:
                raise ValueError(f"{n}: expected an HWC image, got {img.shape}")
            if img.shape[0] in (1, 3) and img.shape[-1] not in (1, 3):
                img = np.transpose(img, (1, 2, 0))
            if img.dtype != np.uint8:
                floating = np.issubdtype(img.dtype, np.floating)
                img = (np.clip(img, 0, 1) * 255).astype(np.uint8) if floating else img.astype(np.uint8)
            return np.ascontiguousarray(img)
    raise KeyError(f"no camera among {names}; have {sorted(vision)}")


def _env(name: str) -> str:
    value = os.environ.get(name) or ""
    if not value:
        raise RuntimeError(f"{name} is not set (vwam/eval/eval_robodojo_task.sh and eval_robotwin_task.sh export it)")
    return value


class Model(ModelTemplate):
    def __init__(self, model_cfg: dict[str, Any]):
        self.cfg = model_cfg
        if model_cfg.get("action_type", "joint") != "joint":
            raise ValueError("the Video-WAM recipes predict 14-D absolute joints only (action_type joint)")
        self.dims = get_robot_action_dim_info(model_cfg["env_cfg_type"])
        self.real_dim = int(sum(self.dims["arm_dim"]) + sum(self.dims["ee_dim"]))
        self.url = _env("COSMOS3_URL").rstrip("/")
        self.domain = _env("COSMOS3_DOMAIN")
        self.image_aug = _env("COSMOS3_IMAGE_AUG")
        if self.image_aug not in IMAGE_AUGS:
            raise ValueError(f"COSMOS3_IMAGE_AUG={self.image_aug!r}, expected one of {IMAGE_AUGS}")
        self.timeout = float(os.environ.get("COSMOS3_TIMEOUT_S") or 300)
        info = http(f"{self.url}/info", timeout=self.timeout)
        self.chunk = int(info["action_chunk_size"])
        self.exec_steps = int(os.environ.get("COSMOS3_EXEC_STEPS") or self.chunk)
        if not 1 <= self.exec_steps <= self.chunk:
            raise ValueError(f"exec {self.exec_steps} is outside [1, chunk {self.chunk}] of this checkpoint")
        self.state_prefix = bool(info.get("state_prefix"))
        if self.state_prefix and info.get("state_dim") != self.real_dim:
            raise ValueError(f"server state_dim {info.get('state_dim')} != the robot's {self.real_dim}")
        self.first_canvas = os.environ.get("COSMOS3_FIRST_CANVAS") or None
        self.predict_batch = info.get("predict_batch") is True and os.environ.get("COSMOS3_PREDICT_BATCH", "1") != "0"
        workers = int(os.environ.get("COSMOS3_WORKERS") or 1)
        if workers > 1:
            _key_calls_by_client()
        print(
            f"[Cosmos3] server {self.url}: domain={self.domain} chunk={self.chunk} exec={self.exec_steps} "
            f"state_prefix={self.state_prefix} num_steps={info.get('num_steps')} guidance={info.get('guidance')} "
            f"shift_video={info.get('shift_video')} fps={info.get('fps')} json_prompt={info.get('format_prompt_as_json')} "
            f"image_aug={self.image_aug}: "
            + ("views served as captured" if self.image_aug == "none" else "centred 0.9-area crop on every view before the T-stack")
            + f"; several envs: {'one /predict_batch' if self.predict_batch else 'one /predict per env'}"
            + f"; clients: {workers}",
            flush=True,
        )
        self.obs = {}  # (client, env_idx or None) -> (views, state, instruction)
        self.batch_envs = []
        self.reset()

    def reset(self):
        # A new episode of every env of this client (RoboDojo resets all its envs together).
        client = _CLIENT.get()
        self.obs = {k: v for k, v in self.obs.items() if k[0] != client}

    def _observe(self, key, obs):
        # Every env step of the benchmark's loop: keep the raw views; the canvas is built per query. An observation
        # without an instruction keeps the env's last one.
        ins = obs.get("instruction")
        if isinstance(ins, (list, tuple)):
            ins = ins[0] if ins else ""
        views = tuple(_image(obs, names) for names in (HEAD, LW, RW))
        state = pack_robot_state(obs, "joint", self.dims, source_type="obs").astype(np.float32).reshape(-1)
        self.obs[key] = (views, state, str(ins) if ins else self.obs.get(key, (None, None, None))[2])

    def update_obs(self, obs):
        self._observe((_CLIENT.get(), None), obs)

    def update_obs_batch(self, obs_list):
        # RoboDojo's batched loop: one observation per running env, each with its env_idx.
        self.batch_envs = [o.get("env_idx", i) for i, o in enumerate(obs_list)]
        for env, obs in zip(self.batch_envs, obs_list):
            self._observe((_CLIENT.get(), env), obs)

    def _request(self, key) -> dict:
        if key not in self.obs:
            raise RuntimeError(f"no observation of env {key[1]} before its action request")
        imgs, state, instruction = self.obs[key]
        if not instruction:
            raise RuntimeError("no instruction in the observation")
        views = imgs if self.image_aug == "none" else tuple(eval_crop(v) for v in imgs)
        img = png(canvas(views))
        if self.first_canvas:
            with open(self.first_canvas, "wb") as f:
                f.write(img)
            self.first_canvas = None
        req = {
            "image": base64.b64encode(img).decode("ascii"),
            "prompt": instruction,
            "domain_name": self.domain,
            "image_size": IMAGE_SIZE,
        }
        if self.state_prefix:
            req["state"] = state.tolist()
        return req

    def _actions(self, action, error):
        a = np.asarray(action or [], dtype=np.float32)
        if a.shape != (self.chunk, self.real_dim):
            raise RuntimeError(
                f"the server returned actions {a.shape}, expected ({self.chunk}, {self.real_dim}): {error}"
            )
        return unpack_robot_state(a[: self.exec_steps], "joint", self.dims, source_type="obs")

    def _predict(self, req):
        out = http(f"{self.url}/predict", req, self.timeout)
        return self._actions(out.get("action"), out.get("error"))

    def get_action(self):
        return self._predict(self._request((_CLIENT.get(), None)))

    def get_action_batch(self, env_idx_list=None):
        envs = self.batch_envs if env_idx_list is None else list(env_idx_list)
        reqs = [self._request((_CLIENT.get(), env)) for env in envs]
        if not self.predict_batch or len(reqs) == 1:
            return [self._predict(r) for r in reqs]
        out = http(f"{self.url}/predict_batch", {"items": reqs}, self.timeout)
        actions = out.get("actions") or []
        if len(actions) != len(reqs):
            raise RuntimeError(
                f"/predict_batch returned {len(actions)} chunks for {len(reqs)} envs: {out.get('error')}"
            )
        return [self._actions(a, out.get("error")) for a in actions]
