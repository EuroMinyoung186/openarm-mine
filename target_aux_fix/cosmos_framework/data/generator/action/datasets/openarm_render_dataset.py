# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""OpenArm (openarm_rh56f1, 28-D joints) LeRobot v2.1 sets with the robot render clip, in the Video-WAM sample format
(2026-11-22, RLDX-2 runs: rgb / rgb + render / rgb current + render  x  sim / sim + teleop v3).

Sources (all the same LeRobot v2.1 layout, GR00T-style ``modality.json``):
  * real teleop v3 (``openarm_wam_v1/robot/openarm_teleop_v3/{bottle,cup,doll,snack}``), 20 fps
  * the openarm-sim export (seunghoon's ``sim2real-dpp/dataset/sim2lerobot``: base-DPP success demos, kinematic replay
    through the calibrated ZED pose, written in the v3 schema), 20 fps
  state / action 28-D = neck 2 | left arm 7 | right arm 7 | left hand 6 | right hand 6 (action = joint command).
  rgb = ``observation.images.camera_ego_left`` (256 x 192).
  render = ``observation.images.render_an``: arms + hands only from the F3A an24 ActionNet camera placed in the OpenArm
  base frame (512 x 320, ``rj/openarm_render_an.py``) -- not aligned with the rgb camera, as in an24. It is letterboxed
  here onto the rgb clip's canvas (the rj plumbing resizes render_video together with video, so they must share H, W).

The index (``rj/prep_openarm_index.py``) lists the roots, the episodes (root, episode_index, length, caption, split) and
one quantile table (q01/q99 of state and action over the index's train episodes) shared by every source in it.

Sample = the an24 one: ``video`` (rgb) and ``render_video`` uint8 [C,T,H,W] on the same frame indexes, 32 actions at
20 Hz against every 4th frame (9 frames), the conditioning frame's state as a clean prefix row.
"""

from __future__ import annotations

import functools
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from cosmos_framework.data.generator.action.datasets.an24_render_dataset import quantile_normalize
from cosmos_framework.data.generator.action.domain_utils import get_domain_id

_VIEW_DESCRIPTION = (
    "This is an egocentric first-person view from the left lens of the bimanual robot's head stereo camera, "
    "looking down at a tabletop with the robot's two arms and dexterous hands visible."
)


def letterbox(clip: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """[T,C,H0,W0] float 0..1 -> [T,C,h,w]: resized keeping the aspect ratio, zero (black, the render background) pad."""
    t, c, h0, w0 = clip.shape
    if (h0, w0) == (h, w):
        return clip
    s = min(h / h0, w / w0)
    nh, nw = max(1, round(h0 * s)), max(1, round(w0 * s))
    small = F.interpolate(clip, size=(nh, nw), mode="bilinear", align_corners=False, antialias=True)
    out = clip.new_zeros((t, c, h, w))
    y0, x0 = (h - nh) // 2, (w - nw) // 2
    out[:, :, y0 : y0 + nh, x0 : x0 + nw] = small
    return out


class OpenArmRenderDataset(Dataset):
    def __init__(
        self,
        index_path: str,
        split: str = "train",
        chunk_length: int = 32,
        action_video_freq_ratio: int = 4,
        fps: float = 20.0,
        mode: str = "policy",
        state_prefix: bool = True,
        use_render: bool = True,
        rgb_key: str = "observation.images.camera_ego_left",
        render_key: str = "observation.images.render_an",
        tolerance_s: float = 2e-2,
        rgb_aug: str | None = None,
        critical_phase: bool = False,
        task_balance: str | None = None,
        hand_npz: str | None = None,
    ) -> None:
        super().__init__()
        if chunk_length % action_video_freq_ratio:
            raise ValueError(f"chunk_length {chunk_length} must be divisible by ratio {action_video_freq_ratio}")
        index = json.loads(Path(index_path).read_text())
        self._roots: list[dict] = index["roots"]
        st, ac = index["stats"]["state"], index["stats"]["action"]
        self._state_q = (torch.tensor(st["q01"]).float(), torch.tensor(st["q99"]).float())
        self._action_q = (torch.tensor(ac["q01"]).float(), torch.tensor(ac["q99"]).float())
        self._chunk_length, self._ratio, self._fps = int(chunk_length), int(action_video_freq_ratio), float(fps)
        self._mode, self._state_prefix, self._use_render = mode, bool(state_prefix), bool(use_render)
        self._rgb_key, self._render_key, self._tolerance_s = rgb_key, render_key, float(tolerance_s)
        self._domain_id = get_domain_id("openarm")
        # rgb augmentation (11-23 user "rgb 넣을 때는 crop 이나 camera move ... 너무 과하게만 하지 말아"), train split only,
        # rgb only (the render is the predicted stream, left as drawn): image_aug.py's cosmos recipe in its mild form --
        # a 0.9-area crop at a random position resized back (a small camera shift / zoom) + weak photometry
        # (brightness / contrast / saturation U(0.8, 1.2)); no rotation, no hue. One draw per clip, every frame.
        # Serve a checkpoint trained with it on a centred 0.9 crop (image_aug.apply_cosmos_image_aug_eval).
        # OA_RGB_AUG = crop_weak (default) | none
        aug = rgb_aug if rgb_aug is not None else os.environ.get("OA_RGB_AUG", "crop_weak")
        if aug not in ("crop_weak", "none"):
            raise ValueError(f"OA_RGB_AUG={aug!r}; expected crop_weak or none")
        self._rgb_aug = aug if split == "train" else "none"
        self.shard_world_size, self.shard_rank = 1, 0

        # "start" (sim, rj/openarm_crop.py, user-approved crop v2b): windows only from the final approach on
        eps = [e for e in index["episodes"]
               if e["split"] == split and e["length"] - e.get("start", 0) > self._chunk_length + 1]
        if not eps:
            raise FileNotFoundError(f"no OpenArm episodes for split={split!r} in {index_path}")
        self._episodes = eps
        n_win = np.asarray([e["length"] - e.get("start", 0) - self._chunk_length for e in eps], dtype=np.int64)
        self._win_offsets = np.concatenate([[0], np.cumsum(n_win)])  # [E+1]
        self._init_sampling_weights(index_path, n_win, bool(critical_phase), task_balance, hand_npz)

    # ---- release-2026-11 training-stream options (rj 11-26) -------------------------------------------------
    def _task_of(self, ep: dict) -> str:
        """Task = source + object: sim_<obj> (sim_left_<obj> for the mirrored left-hand set) or v3_<obj>."""
        parts = Path(self._roots[ep["root"]]["data"]).parts
        obj = parts[-2] if parts[-1] == "lerobot" else parts[-1]
        path = "/".join(parts)
        src = "v3" if "teleop_v3" in path else ("sim_left" if "s2l_left" in path else "sim")
        return f"{src}_{obj}"

    def _init_sampling_weights(self, index_path, n_win, critical_phase, task_balance, hand_npz) -> None:
        """critical_phase.py on OpenArm: window density from the hands' closing / opening (the release weights
        RoboDojo's gripper transitions), block weights for equal windows per task. Both None when off; deterministic
        numpy, so every rank and worker gets the same arrays."""
        from cosmos_framework.data.generator.action.critical_phase import (critical_phase_scores, parse_task_balance,
                                                                         task_block_weights, window_density)

        self._window_density = self._block_weight = None
        task_balance = parse_task_balance(task_balance)
        if not (critical_phase or task_balance):
            return
        eps, msg = self._episodes, [f"{len(n_win)} episode blocks, {int(n_win.sum())} windows"]
        if task_balance:
            tasks = np.asarray([self._task_of(e) for e in eps])
            self._block_weight = task_block_weights(tasks, n_win, task_balance)
            uniq = {t: round(float(self._block_weight[tasks == t][0]), 3) for t in np.unique(tasks)}
            msg.append(f"task_balance={task_balance} weight per task {uniq}")
            _w = np.asarray(n_win, dtype=np.float64) * self._block_weight   # rj 12-05: resulting window share per task
            msg.append("share " + str({t: round(float(_w[tasks == t].sum() / _w.sum()), 3) for t in np.unique(tasks)}))
        if critical_phase:
            npz = np.load(hand_npz or str(Path(index_path).with_name(Path(index_path).stem + "_hand.npz")))
            row = {k: i for i, k in enumerate(npz["keys"].tolist())}
            off, tr = npz["offsets"], npz["trace"]
            sig, starts, counts, s0 = [], [], [], 0
            for e in eps:   # the window rows [start, length): windows = n - chunk, as critical_phase_scores counts them
                i = row[f"{e['root']}:{int(e['episode_index'])}"]
                t = tr[off[i] + int(e.get("start", 0)) : off[i] + int(e["length"])]
                sig.append(t), starts.append(s0), counts.append(len(t))
                s0 += len(t)
            scores, first_k, n_events = critical_phase_scores(np.concatenate(sig), starts, counts, self._chunk_length)
            assert scores.size == int(n_win.sum()), (scores.size, int(n_win.sum()))
            density, st = window_density(scores, first_k, block_lengths=n_win, block_weights=self._block_weight)
            self._window_density = None if bool((density == 1.0).all()) else density
            msg.append(f"critical_phase hands events/episode={n_events / len(eps):.2f} scored={st['frac_scored']:.3f} "
                       f"rho={st['rho']:.3f} density min/median/max={density.min():.2f}/{np.median(density):.2f}/"
                       f"{density.max():.2f} fallback={st['fallback']}")
        print("[rj] OpenArmRenderDataset sampling: " + " | ".join(msg), flush=True)

    def get_window_density(self):
        return self._window_density

    def get_block_weights(self):
        return self._block_weight

    # ---- paths / IO -------------------------------------------------------------------------------------------
    def _paths(self, ep: dict) -> tuple[Path, Path, Path]:
        root, e = self._roots[ep["root"]], int(ep["episode_index"])
        chunk = f"chunk-{e // 1000:03d}"
        data = Path(root["data"])
        rgb = data / "videos" / chunk / self._rgb_key / f"episode_{e:06d}.mp4"
        parquet = data / "data" / chunk / f"episode_{e:06d}.parquet"
        render = Path(root["render"]) / "videos" / chunk / self._render_key / f"episode_{e:06d}.mp4"
        return rgb, render, parquet

    @functools.lru_cache(maxsize=64)
    def _arrays(self, ep_i: int) -> tuple[np.ndarray, np.ndarray]:
        _, _, parquet = self._paths(self._episodes[ep_i])
        t = pq.read_table(parquet, columns=["observation.state", "action"])
        state = np.stack(t.column("observation.state").to_pylist()).astype(np.float32)
        action = np.stack(t.column("action").to_pylist()).astype(np.float32)
        assert state.shape[1] == 28 and action.shape[1] == 28, (parquet, state.shape, action.shape)
        return state, action

    def _decode(self, path: Path, frame_indexes: list[int]) -> torch.Tensor:
        from lerobot.datasets.video_utils import decode_video_frames  # heavy optional dep, as in the GR1 loader

        return decode_video_frames(path, [i / self._fps for i in frame_indexes], self._tolerance_s)  # [T,C,H,W] 0..1

    # ---- protocol ---------------------------------------------------------------------------------------------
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
        return 28

    def __len__(self) -> int:
        return int(self._win_offsets[-1])

    def get_shuffle_blocks(self) -> list[tuple[int, int]]:
        """One block per episode (ActionIterableShuffleDataset shuffles the block order, sequential inside)."""
        return [(int(a), int(b - a)) for a, b in zip(self._win_offsets[:-1], self._win_offsets[1:])]

    def __getitem__(self, idx: int) -> dict[str, Any]:
        ep_i = int(np.searchsorted(self._win_offsets, int(idx), side="right") - 1)
        ep = self._episodes[ep_i]
        start = int(ep.get("start", 0)) + int(idx) - int(self._win_offsets[ep_i])
        rgb_path, render_path, _ = self._paths(ep)
        frames = list(range(start, start + self._chunk_length + 1, self._ratio))

        def u8(clip: torch.Tensor) -> torch.Tensor:
            return (clip * 255.0).clamp(0.0, 255.0).to(torch.uint8).permute(1, 0, 2, 3).contiguous()  # [C,T,H,W]

        state, action = self._arrays(ep_i)
        raw_action = torch.from_numpy(action[start : start + self._chunk_length].copy())  # [32,28]
        rgb = self._decode(rgb_path, frames)
        rgb_u8 = u8(rgb)  # [C,T,H,W]
        if self._rgb_aug == "crop_weak":
            from cosmos_framework.data.generator.action.image_aug import (apply_cosmos_image_aug_train,
                                                                          sample_cosmos_aug_params)

            tchw = rgb_u8.permute(1, 0, 2, 3).contiguous()
            prm = sample_cosmos_aug_params(tchw.shape[-2], tchw.shape[-1], stronger=False, moderate=False)
            tchw = apply_cosmos_image_aug_train(tchw, prm, do_crop=True, do_rotate=False, do_hue=False)
            rgb_u8 = tchw.permute(1, 0, 2, 3).contiguous()
        _bx = ""
        # rj 12-02 (user "history 개념으로 i2v처럼만 넣게 해줘 처음애만 알게끔"): the reasoner sees the episode's FIRST frame
        # (image + its object boxes) as a fixed condition, so a rollout grounds the scene once at the start; the rgb aug of
        # this window (same crop params) is applied to that frame too. OA_REASONER_FRAME=current = the old current frame.
        _first = os.environ.get("OA_REASONER_FRAME", "first") == "first"
        _f0 = 0   # the video's frame 0 = the rollout's start pose; the boxes are made at frame 0 (boxes_sim --first_only)
        _box_frame, _where = (_f0, "first image of the episode") if _first else (start, "current image")
        if os.environ.get("OA_BOXES_ROOT"):  # rj reasoner: object boxes (first or current frame)
            from cosmos_framework.model.generator.rj_reasoner_image import boxes_for, boxes_text, crop_boxes
            _rp = Path(rgb_path)                      # <lerobot>/videos/chunk-*/<cam>/episode_XXXXXX.mp4
            _objs = boxes_for(os.environ["OA_BOXES_ROOT"], str(_rp.parents[3]), int(_rp.stem.split("_")[-1]), _box_frame)
            # rj 12-02 (user "이렇게 하고"): only the task scene objects -- the AI2-THOR distractors depend on the env slot of the
            # replay batch, so their boxes need not match the rgb video. OA_REASONER_THOR=1 keeps them.
            if os.environ.get("OA_REASONER_THOR") != "1":
                _objs = [o for o in _objs if o.get("label") in ("bottle", "snack box", "tennis ball", "yellow marker", "container")]
            _objs = crop_boxes(_objs, prm if self._rgb_aug == "crop_weak" else None, rgb.shape[-2], rgb.shape[-1])
            _bx = boxes_text(_objs, _where)
        sample = {
            "ai_caption": ep["caption"],
            "video": rgb_u8,
            "action": quantile_normalize(raw_action, *self._action_q),
            "conditioning_fps": torch.tensor(self._fps / self._ratio, dtype=torch.float32),
            "conditioning_fps_action": torch.tensor(self._fps, dtype=torch.float32),
            "video_freq_ratio": torch.tensor(self._ratio, dtype=torch.long),
            "num_history_video_latents": torch.tensor(0, dtype=torch.long),
            "strict_history_video_latents": torch.tensor(0, dtype=torch.long),
            "mode": self._mode,
            "domain_id": torch.tensor(self._domain_id, dtype=torch.long),
            "viewpoint": "ego_view",  # 11-23: was "camera_ego_left" -> not a known viewpoint, template dropped (an24: ego_view)
            "idle_frames": torch.tensor(0, dtype=torch.long),
            "additional_view_description": _VIEW_DESCRIPTION,
        }
        if _bx:
            sample["rj_boxes_text"] = _bx
        if os.environ.get("OA_REASONER_RGB") == "1":  # rj reasoner: first (default) or current rgb frame, after the rgb aug
            if _first and _f0 != start:
                f0 = u8(self._decode(rgb_path, [_f0]))                      # [C,1,H,W]
                if self._rgb_aug == "crop_weak":
                    f0 = apply_cosmos_image_aug_train(f0.permute(1, 0, 2, 3).contiguous(), prm, do_crop=True,
                                                      do_rotate=False, do_hue=False).permute(1, 0, 2, 3)
                sample["reasoner_image"] = f0[:, 0].contiguous()
            else:
                sample["reasoner_image"] = rgb_u8[:, 0].contiguous()
        if os.environ.get("OA_TARGET_ROOT"):  # rj target aux: target box corners in the render image
            from cosmos_framework.model.generator.rj_target_aux import target_labels
            _rp2 = Path(rgb_path)
            # rj 12-06: rgb-item labels (OA_TARGET_ITEM=rgb) get this window's rgb crop, as the rgb frames did
            _tcrop = prm if (os.environ.get("OA_TARGET_ITEM") == "rgb" and self._rgb_aug == "crop_weak") else None
            sample["rj_target_kp"], sample["rj_target_vis"] = target_labels(
                os.environ["OA_TARGET_ROOT"], str(_rp2.parents[3]), int(_rp2.stem.split("_")[-1]), frames, crop=_tcrop)
        if self._use_render:
            render = letterbox(self._decode(render_path, frames), rgb.shape[-2], rgb.shape[-1])
            sample["render_video"] = u8(render)
        if self._state_prefix:
            cur = torch.from_numpy(state[start : start + 1].copy())  # [1,28]
            sample["history_action"] = quantile_normalize(cur, *self._state_q)
        return sample
