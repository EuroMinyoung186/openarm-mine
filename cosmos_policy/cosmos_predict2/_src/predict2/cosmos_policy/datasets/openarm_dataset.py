# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.
"""
OpenArm (openarm_rh56f1, 28-D joints) for Cosmos Policy (Predict2.5), 2026-12-23.

Reads the RLDX-2 OpenArm index (``vwam/openarm_index/oa_*.json``, written by ``rj/prep_openarm_index.py``) directly:
LeRobot v2.1 roots (parquet state / action, ``observation.images.camera_ego_left`` 256x192 h264) plus the robot render
root (``observation.images.render_an`` 512x320, the fixed ActionNet-camera arm render). No conversion to HDF5.

Latent layout (the LIBERO one, 9 latents = 1 blank + 8 x 4 duplicated images, ``state_t=9``, ``chunk_duration=33``):
    0 blank | 1 proprio | 2 rgb (t) | 3 render (t) | 4 action chunk | 5 proprio (t+K) | 6 rgb (t+K) | 7 render (t+K) | 8 value
The rgb goes in the "primary" slot (``current_image_latent_idx``), the render in the "secondary" slot
(``current_image2_latent_idx``), no wrist slot. Conditioning = latents 0..3 (``min/max_num_conditional_frames=4``).

Differences from RoboCasaDataset (on purpose):
  * image augmentation only on the rgb (current + future share one draw); the render is left as drawn (it is the
    domain-free stream -- same policy as RLDX-2 ``OA_RGB_AUG``).
  * state / action normalisation: the index's q01 / q99 table -> [-1, 1] (the RLDX-2 ``quantile_normalize``), clipped.
  * text: a small ``text_id`` per sample into a text table (``text_table_path``: torch file {"captions": [...],
    "emb": [N,512,D] bf16}, row 0 = the empty string). The model (``OpenArmCosmosPolicyModel``) keeps the table on the
    GPU and gathers it -- the full Reason1 embedding is 512 x 100352 (103 MB) per sample, so collating it would move
    ~2.6 GB per batch of 25 through the workers.
  * state / action of the whole index are read once into one ``.npy`` pair (``arrays_cache``) and memory-mapped
    (a parquet read per sample was 126 ms).
  * windows start at the episode's ``start`` (sim: the final approach crop, as in RLDX-2).
  * value targets: demos = Monte-Carlo returns with terminal reward 1 (``compute_monte_carlo_returns``); an episode may
    carry ``"success": false`` in the index (rollouts) -> terminal reward 0, and it is then a rollout sample
    (world-model / value), never a policy sample.
"""

from __future__ import annotations

import functools
import json
import os
import pickle
import random
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset

from cosmos_predict2._src.predict2.cosmos_policy.datasets.dataset_common import compute_monte_carlo_returns
from cosmos_predict2._src.predict2.cosmos_policy.datasets.dataset_utils import preprocess_image
from cosmos_predict2._src.predict2.cosmos_policy.utils.utils import duplicate_array

STATE_DIM = ACTION_DIM = 28  # neck 2 | left arm 7 | right arm 7 | left hand 6 | right hand 6


def quantile_normalize(x: np.ndarray, q01: np.ndarray, q99: np.ndarray) -> np.ndarray:
    """RLDX-2 rule: q01 -> -1, q99 -> +1, clipped; constant dims (q99 == q01) -> 0."""
    span = q99 - q01
    safe = np.where(span > 1e-8, span, 1.0)
    out = 2.0 * (x - q01) / safe - 1.0
    out = np.where(span > 1e-8, out, 0.0)
    return np.clip(out, -1.0, 1.0).astype(np.float32)


def _read_parquet(path: str) -> tuple[np.ndarray, np.ndarray]:
    t = pq.read_table(path, columns=["observation.state", "action"])
    state = np.stack(t.column("observation.state").to_pylist()).astype(np.float32)
    action = np.stack(t.column("action").to_pylist()).astype(np.float32)
    assert state.shape[1] == STATE_DIM and action.shape[1] == ACTION_DIM, (path, state.shape, action.shape)
    return state, action


class OpenArmCosmosPolicyDataset(Dataset):
    def __init__(
        self,
        index_path: str,
        split: str = "train",
        chunk_size: int = 32,
        final_image_size: int = 224,
        text_table_path: str = "",
        arrays_cache: str = "",
        use_image_aug: bool = True,
        use_stronger_image_aug: bool = False,
        use_render: bool = True,
        use_proprio: bool = True,
        num_duplicates_per_image: int = 4,
        return_value_function_returns: bool = True,
        gamma: float = 0.99,
        p_world_model: float = 0.5,
        rgb_key: str = "observation.images.camera_ego_left",
        render_key: str = "observation.images.render_an",
        max_episodes: int = 0,
        **inherited,
    ) -> None:
        super().__init__()
        if inherited:  # the parent experiment's (LIBERO) dataset kwargs survive the Hydra merge; not ours
            print(f"[openarm-cp] ignoring inherited dataset kwargs: {sorted(inherited)}", flush=True)
        index = json.loads(Path(index_path).read_text())
        self._roots = index["roots"]
        st, ac = index["stats"]["state"], index["stats"]["action"]
        self._state_q = (np.asarray(st["q01"], np.float32), np.asarray(st["q99"], np.float32))
        self._action_q = (np.asarray(ac["q01"], np.float32), np.asarray(ac["q99"], np.float32))
        self.chunk_size = int(chunk_size)
        self.final_image_size = int(final_image_size)
        self.use_image_aug = bool(use_image_aug) and split == "train"
        self.use_stronger_image_aug = bool(use_stronger_image_aug)
        self.use_render = bool(use_render)
        self.use_proprio = bool(use_proprio)
        self.num_dup = int(num_duplicates_per_image)
        self.return_value = bool(return_value_function_returns)
        self.gamma = float(gamma)
        self.p_world_model = float(p_world_model)
        self.rgb_key, self.render_key = rgb_key, render_key

        eps = [e for e in index["episodes"] if e["split"] == split and e["length"] - e.get("start", 0) > 1]
        if max_episodes:
            eps = eps[: int(max_episodes)]
        if not eps:
            raise FileNotFoundError(f"no OpenArm episodes for split={split!r} in {index_path}")
        self._episodes = eps
        # one window per step from the crop start (RoboCasa: one per step; the future frame is clipped at the end)
        n_win = np.asarray([e["length"] - e.get("start", 0) for e in eps], dtype=np.int64)
        self._win_offsets = np.concatenate([[0], np.cumsum(n_win)])

        # text: caption -> row of the text table (row 0 = empty string, the fallback)
        self._text_rows = {"": 0}
        if text_table_path:
            caps = torch.load(text_table_path, map_location="cpu", weights_only=False)["captions"]
            self._text_rows = {c: i for i, c in enumerate(caps)}
        captions = sorted({e["caption"] for e in eps})
        missing = [c for c in captions if c not in self._text_rows]

        # state / action: one memory-mapped array pair for the whole index (built once)
        self._state = self._action = None
        if arrays_cache:
            self._load_or_build_arrays(index_path, arrays_cache)
        print(
            f"[openarm-cp] {index_path} split={split}: {len(eps)} episodes, {int(n_win.sum())} windows, "
            f"captions={captions}, empty-text fallback for {missing}, arrays_cache={bool(arrays_cache)}",
            flush=True,
        )

    def _load_or_build_arrays(self, index_path: str, cache: str) -> None:
        """<cache>.{state,action}.npy [sum len, 28] float32 + <cache>.rows.json {root:episode_index: offset}."""
        base = Path(cache)
        rows_p = base.with_suffix(".rows.json")
        st_p, ac_p = base.with_suffix(".state.npy"), base.with_suffix(".action.npy")
        if not rows_p.exists():
            from multiprocessing import Pool

            keys = sorted({(int(e["root"]), int(e["episode_index"])) for e in self._episodes_all(index_path)})
            jobs = [str(self._paths({"root": r, "episode_index": i})[2]) for r, i in keys]
            with Pool(min(16, os.cpu_count() or 4)) as pool:
                arrs = pool.map(_read_parquet, jobs, chunksize=16)
            off, rows = 0, {}
            for (r, i), (s, _) in zip(keys, arrs):
                rows[f"{r}:{i}"] = off
                off += len(s)
            base.parent.mkdir(parents=True, exist_ok=True)
            tmp = str(base) + f".tmp{os.getpid()}"
            np.save(tmp + ".s.npy", np.concatenate([s for s, _ in arrs]))
            np.save(tmp + ".a.npy", np.concatenate([a for _, a in arrs]))
            os.replace(tmp + ".s.npy", st_p)
            os.replace(tmp + ".a.npy", ac_p)
            rows_p.write_text(json.dumps(rows))
            print(f"[openarm-cp] built arrays cache {base} ({off} rows, {len(keys)} episodes)", flush=True)
        self._rows = json.loads(rows_p.read_text())
        self._state = np.load(st_p, mmap_mode="r")
        self._action = np.load(ac_p, mmap_mode="r")

    @staticmethod
    def _episodes_all(index_path: str) -> list[dict]:
        return json.loads(Path(index_path).read_text())["episodes"]

    # ---- IO ---------------------------------------------------------------------------------------------------
    def _paths(self, ep: dict) -> tuple[Path, Path, Path]:
        root, e = self._roots[ep["root"]], int(ep["episode_index"])
        chunk = f"chunk-{e // 1000:03d}"
        data = Path(root["data"])
        rgb = data / "videos" / chunk / self.rgb_key / f"episode_{e:06d}.mp4"
        parquet = data / "data" / chunk / f"episode_{e:06d}.parquet"
        render = Path(root["render"]) / "videos" / chunk / self.render_key / f"episode_{e:06d}.mp4"
        return rgb, render, parquet

    def _arrays(self, ep_i: int) -> tuple[np.ndarray, np.ndarray]:
        ep = self._episodes[ep_i]
        if self._state is not None:
            o, n = self._rows[f"{int(ep['root'])}:{int(ep['episode_index'])}"], int(ep["length"])
            return self._state[o : o + n], self._action[o : o + n]
        return self._arrays_parquet(ep_i)

    @functools.lru_cache(maxsize=64)
    def _arrays_parquet(self, ep_i: int) -> tuple[np.ndarray, np.ndarray]:
        _, _, parquet = self._paths(self._episodes[ep_i])
        return _read_parquet(str(parquet))

    @staticmethod
    def _decode(path: Path, frames: list[int]) -> np.ndarray:
        """-> [len(frames), H, W, 3] uint8 (decord: seeks, decodes only what it needs)."""
        import decord

        vr = decord.VideoReader(str(path), ctx=decord.cpu(0), num_threads=1)
        frames = [min(int(f), len(vr) - 1) for f in frames]
        return vr.get_batch(frames).asnumpy()

    # ---- protocol ---------------------------------------------------------------------------------------------
    def __len__(self) -> int:
        return int(self._win_offsets[-1])

    def _blank(self, like: np.ndarray, dup: bool = True) -> np.ndarray:
        b = np.zeros_like(like)
        return duplicate_array(b, total_num_copies=self.num_dup) if dup else b[None]

    def __getitem__(self, idx: int) -> dict:
        ep_i = int(np.searchsorted(self._win_offsets, int(idx), side="right") - 1)
        ep = self._episodes[ep_i]
        start = int(ep.get("start", 0))
        t = start + int(idx) - int(self._win_offsets[ep_i])
        n = int(ep["length"])
        tf = min(t + self.chunk_size, n - 1)  # future frame (RoboCasa rule)
        success = bool(ep.get("success", True))
        is_rollout = not success or bool(ep.get("rollout", False))

        state, action = self._arrays(ep_i)
        rgb_path, render_path, _ = self._paths(ep)
        rgb = self._decode(rgb_path, [t, tf])  # [2,H,W,3]
        S = self.final_image_size

        # rgb (current, future): resize + one shared augmentation draw on the 2 distinct frames, then x4 each
        # (the same result as RoboCasa's aug over the 8 duplicates -- it de-duplicates -- at a quarter of the cost)
        d = self.num_dup
        rgb_t = preprocess_image(np.ascontiguousarray(rgb), S, normalize_images=False,
                                 use_image_aug=self.use_image_aug,
                                 stronger_image_aug=self.use_stronger_image_aug).repeat_interleave(d, dim=1)
        if self.use_render:
            ren = self._decode(render_path, [t, tf])
            ren_t = preprocess_image(np.ascontiguousarray(ren), S, normalize_images=False,
                                     use_image_aug=False).repeat_interleave(d, dim=1)  # [3, 8, S, S]
        blank4 = torch.zeros((3, d, S, S), dtype=torch.uint8)
        blank1 = torch.zeros((3, 1, S, S), dtype=torch.uint8)

        parts, li = [blank1], 1
        idx_of = {}
        if self.use_proprio:
            parts.append(blank4); idx_of["current_proprio"] = li; li += 1
        parts.append(rgb_t[:, :d]); idx_of["current_image"] = li; li += 1
        if self.use_render:
            parts.append(ren_t[:, :d]); idx_of["current_image2"] = li; li += 1
        parts.append(blank4); idx_of["action"] = li; li += 1
        if self.use_proprio:
            parts.append(blank4); idx_of["future_proprio"] = li; li += 1
        parts.append(rgb_t[:, d:]); idx_of["future_image"] = li; li += 1
        if self.use_render:
            parts.append(ren_t[:, d:]); idx_of["future_image2"] = li; li += 1
        if self.return_value:
            parts.append(blank4); idx_of["value"] = li; li += 1
        video = torch.cat(parts, dim=1)  # [3, 1 + 4*(li-1), S, S]

        a = action[t : t + self.chunk_size]
        if len(a) < self.chunk_size:
            a = np.concatenate([a, np.tile(action[-1], (self.chunk_size - len(a), 1))], 0)
        a = quantile_normalize(a, *self._action_q)
        proprio = quantile_normalize(state[t], *self._state_q)
        future_proprio = quantile_normalize(state[tf], *self._state_q)

        if self.return_value:
            returns = compute_monte_carlo_returns(n, terminal_reward=1.0 if success else 0.0, gamma=self.gamma)
            value_return = float(returns[tf])
        else:
            value_return = float("-100")
        wm = vf = 0
        if is_rollout:
            if self.return_value and random.random() >= self.p_world_model:
                vf = 1
            else:
                wm = 1

        cap = ep["caption"]
        g = lambda k: idx_of.get(k, -1)  # noqa: E731
        return {
            "video": video,
            "command": cap,
            "actions": a,
            "text_id": self._text_rows.get(cap, 0),
            "t5_text_embeddings": torch.zeros(1),  # replaced on the GPU from the text table (OpenArmCosmosPolicyModel)
            "ai_caption": cap,
            "t5_text_mask": torch.ones(512, dtype=torch.int64),
            "fps": 16,
            "padding_mask": torch.zeros(1, S, S),
            "image_size": S * torch.ones(4),
            "proprio": proprio,
            "future_proprio": future_proprio,
            "__key__": idx,
            "rollout_data_mask": int(is_rollout),
            "rollout_data_success_mask": int(is_rollout and success),
            "world_model_sample_mask": wm,
            "value_function_sample_mask": vf,
            "global_rollout_idx": idx if is_rollout else -1,
            "action_latent_idx": g("action"),
            "value_latent_idx": g("value"),
            "current_proprio_latent_idx": g("current_proprio"),
            "current_wrist_image_latent_idx": -1,
            "current_image_latent_idx": g("current_image"),
            "current_image2_latent_idx": g("current_image2"),
            "future_proprio_latent_idx": g("future_proprio"),
            "future_wrist_image_latent_idx": -1,
            "future_image_latent_idx": g("future_image"),
            "future_image2_latent_idx": g("future_image2"),
            "value_function_return": value_return,
        }


if __name__ == "__main__":  # quick check: python -m ...openarm_dataset <index.json> [out_dir]
    import sys

    from PIL import Image

    ds = OpenArmCosmosPolicyDataset(
        sys.argv[1],
        text_table_path=os.environ.get("CP_TEXT_TABLE", ""),
        arrays_cache=os.environ.get("CP_ARRAYS", ""),
        max_episodes=int(os.environ.get("CP_MAX_EP", "0")),
    )
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    import time

    ds[0]
    t0 = time.time()
    for k in range(40):
        s = ds[random.randrange(len(ds))]
    print(f"{(time.time() - t0) / 40 * 1000:.1f} ms/sample (40 random windows)")
    print({k: (tuple(v.shape), v.dtype) if hasattr(v, "shape") else v for k, v in s.items()})
    if out:
        out.mkdir(parents=True, exist_ok=True)
        v = s["video"].permute(1, 2, 3, 0).numpy()  # [T,S,S,3]
        keep = [0] + list(range(1, v.shape[0], 4))
        Image.fromarray(np.concatenate([v[i] for i in keep], 1)).save(out / "sample_strip.png")
        print("saved", out / "sample_strip.png")
