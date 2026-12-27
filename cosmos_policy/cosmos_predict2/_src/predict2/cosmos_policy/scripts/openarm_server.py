# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.
"""
Policy server for the OpenArm Cosmos Policy (Predict2.5 2B, rgb + robot render, 28-D joint commands, 32 steps at 20 Hz).

Same HTTP protocol as the RLDX-2 server (rj/policy_server_openarm.py), so the same robot client works:
    POST /act {"items": [{"rgb": <b64 png>, "render": <b64 png>, "state": [28], "caption": str,
                          "pred_video": bool (optional)}]}
      -> {"actions": [[[28] x 32], ...], "value": [float, ...], "pred_video": [[[png rgb t+32], [png render t+32]] | null]}
    GET /     -> settings, joint order and the captions the text table holds

    python -m cosmos_predict2._src.predict2.cosmos_policy.scripts.openarm_server \
        --ckpt model.pt --stats stats.json --text text_table_v5sq20.pt --vae tokenizer.pth --port 8100

The sampling is the repo's own (``generate_samples_from_batch``); the sequence layout, resizing and normalisation follow
``datasets/openarm_dataset.py`` and the settings (5 steps, shift 5, no guidance, 0.9-area centre crop on the augmented
stream) follow ``experiments/robot/cosmos_utils.py:get_action``. The render is NOT cropped: it was never augmented.
Send raw images: the server does the crop and the resizing to 224 x 224.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image

S, DUP, CHUNK, DIM = 224, 4, 32, 28
# latents: 0 blank | 1 proprio | 2 rgb (t) | 3 render (t) | 4 action | 5 proprio (t+K) | 6 rgb (t+K) | 7 render (t+K) | 8 value
IDX = {
    "current_proprio": 1, "current_image": 2, "current_image2": 3, "action": 4, "future_proprio": 5, "future_image": 6,
    "future_image2": 7, "value": 8, "current_wrist_image": -1, "current_wrist_image2": -1, "future_wrist_image": -1,
    "future_wrist_image2": -1,
}
CONFIG = "cosmos_predict2/_src/predict2/cosmos_policy/config/config.py"


def png(b64: str) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB"), dtype=np.uint8)


def to_png(x: np.ndarray) -> str:
    b = io.BytesIO()
    Image.fromarray(x).save(b, format="PNG")
    return base64.b64encode(b.getvalue()).decode()


def video_of(rgb: np.ndarray, render: np.ndarray) -> torch.Tensor:
    """[H,W,3] uint8 x 2 -> the 33-frame sequence [3,33,S,S] uint8 (the future frames are placeholders, sampled from noise)."""
    from cosmos_predict2._src.predict2.cosmos_policy.datasets.dataset_utils import preprocess_image

    r = preprocess_image(np.ascontiguousarray(rgb)[None], S, normalize_images=False, use_image_aug=False)  # [3,1,S,S]
    n = preprocess_image(np.ascontiguousarray(render)[None], S, normalize_images=False, use_image_aug=False)
    c = int(S * 0.9**0.5)  # training: random 0.9-area crop of the rgb -> centre crop here
    r = TF.resize(TF.center_crop(r[:, 0], c), [S, S], antialias=True)[:, None]
    blank = torch.zeros((3, DUP, S, S), dtype=torch.uint8)
    r4, n4 = r.repeat(1, DUP, 1, 1), n.repeat(1, DUP, 1, 1)
    return torch.cat([blank[:, :1], blank, r4, n4, blank, blank, r4, n4, blank], dim=1)


class Policy:
    def __init__(self, ckpt: str, stats: str, text: str, vae: str, steps: int = 5, shift: float = 5.0, seed: int = 1,
                 compile_blocks: bool = True):
        self.steps, self.shift, self.seed = steps, shift, seed
        st = json.load(open(stats))
        # a run trained with the rgb block must be served with it (the weights load either way): stats.json says which it is
        self.block_rgb = bool(st.get("block_action_rgb", False))
        os.environ["CP_BLOCK_RGB"] = "1" if self.block_rgb else "0"
        print(f"[cp-server] block_action_rgb={self.block_rgb} (from {stats})", flush=True)
        st = st.get("stats", st)  # an openarm_index/*.json works too
        f32 = lambda v: np.asarray(v, np.float32)  # noqa: E731
        self.state_q = (f32(st["state"]["q01"]), f32(st["state"]["q99"]))
        self.action_q = (f32(st["action"]["q01"]), f32(st["action"]["q99"]))
        tab = torch.load(text, map_location="cpu", weights_only=False)
        self.rows, self.emb = {c: i for i, c in enumerate(tab["captions"])}, tab["emb"]

        os.environ["CP_VAE"] = vae
        os.environ["CP_COMPILE"] = "0"  # compile after loading: torch.compile wrappers rename the state-dict keys
        from cosmos_predict2._src.predict2.utils.model_loader import load_model_from_checkpoint

        self.model, _ = load_model_from_checkpoint("cosmos_policy_openarm", ckpt, config_file=CONFIG, load_ema_to_reg=False)
        self.model.eval()
        self._check(ckpt)
        if compile_blocks:
            for blk in self.model.net.blocks.children():
                getattr(blk, "_checkpoint_wrapped_module", blk).compile(dynamic=False)  # in place, names unchanged

    def _check(self, ckpt: str) -> None:
        """load_model_from_checkpoint loads with strict=False and says nothing: make sure the weights really arrived."""
        sd = torch.load(ckpt, map_location="cpu", weights_only=False, mmap=True)
        own = {k: v for k, v in self.model.state_dict().items() if k.startswith("net.") and "_extra_state" not in k}
        miss = [k for k in own if k not in sd]
        diff = [k for k in own if k in sd and not torch.equal(own[k].float().cpu(), sd[k].to(own[k].dtype).float())]
        assert not miss and not diff, f"checkpoint not loaded: missing {miss[:5]} different {diff[:5]}"
        print(f"[cp-server] {ckpt}: {len(own)} tensors loaded and compared", flush=True)

    def batch(self, reqs: list[dict]) -> dict:
        from cosmos_predict2._src.predict2.cosmos_policy.datasets.openarm_dataset import quantile_normalize

        B, caps = len(reqs), [r["caption"] for r in reqs]
        bad = [c for c in caps if c not in self.rows or not c]
        if bad:  # never fall back silently to the empty instruction
            raise ValueError(f"caption not in the text table: {bad}; have {[c for c in self.rows if c]}")
        state = np.stack([np.asarray(r["state"], np.float32) for r in reqs])
        assert state.shape == (B, DIM), state.shape
        out = {
            "dataset_name": "video_data",
            "video": torch.stack([video_of(png(r["rgb"]), png(r["render"])) for r in reqs]).cuda(),
            "t5_text_embeddings": self.emb[[self.rows[c] for c in caps]].to(torch.bfloat16).cuda(),
            "fps": torch.full((B,), 16, dtype=torch.bfloat16).cuda(),
            "padding_mask": torch.zeros((B, 1, S, S), dtype=torch.bfloat16).cuda(),
            "num_conditional_frames": 4,
            "proprio": torch.from_numpy(quantile_normalize(state, *self.state_q)).to(torch.bfloat16).cuda(),
        }
        out.update({f"{k}_latent_idx": torch.full((B,), v, dtype=torch.int64).cuda() for k, v in IDX.items()})
        return out

    @torch.inference_mode()
    def act(self, reqs: list[dict]) -> dict:
        B, batch = len(reqs), self.batch(reqs)
        lat, clean = self.model.generate_samples_from_batch(
            batch, n_sample=B, num_steps=self.steps, seed=self.seed, shift=self.shift, guidance=0,
            is_negative_prompt=False, return_orig_clean_latent_frames=True,
        )  # [B,16,9,28,28]
        flat = lat[:, :, IDX["action"]].float().reshape(B, -1)
        n = flat.shape[1] // (CHUNK * DIM)  # the chunk is repeated to fill the latent: average the copies
        a = flat[:, : n * CHUNK * DIM].reshape(B, n, CHUNK, DIM).mean(1).cpu().numpy()
        q01, q99 = self.action_q
        a = (np.clip(a, -1.0, 1.0) + 1.0) / 2.0 * (q99 - q01) + q01
        value = ((lat[:, :, IDX["value"]].float().mean((1, 2, 3)) + 1) / 2).clamp(0, 1).cpu().tolist()
        out = {"actions": a.round(5).tolist(), "value": [round(v, 4) for v in value]}
        if any(r.get("pred_video") for r in reqs):
            z = lat.clone()
            for i in (0, IDX["current_proprio"], IDX["action"], IDX["future_proprio"]):  # injected latents are not images
                z[:, :, i] = clean[:, :, i]
            v = self.model.decode(z).float().clamp(-1, 1).cpu()  # [B,3,33,S,S]
            v = ((v + 1) * 127.5).round().to(torch.uint8).permute(0, 2, 3, 4, 1).numpy()
            at = [DUP * (IDX[k] - 1) + 1 for k in ("future_image", "future_image2")]
            out["pred_video"] = [[[to_png(v[i, t])] for t in at] if r.get("pred_video") else None
                                 for i, r in enumerate(reqs)]
        return out


def serve(pol: Policy, host: str, port: int) -> None:
    lock = threading.Lock()

    class H(BaseHTTPRequestHandler):
        def _send(self, code: int, obj: dict) -> None:
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            self._send(200, {"model": "cosmos_policy_openarm", "num_steps": pol.steps, "shift": pol.shift, "render": True, "block_action_rgb": pol.block_rgb,
                             "chunk": CHUNK, "action_hz": 20, "captions": [c for c in pol.rows if c],
                             "joints": "neck 2 | left arm 7 | right arm 7 | left hand 6 | right hand 6"})

        def do_POST(self):
            try:
                reqs = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))["items"]
                t0 = time.time()
                with lock:
                    out = pol.act(reqs)
                print(f"[cp-server] act n={len(reqs)} {time.time() - t0:.2f}s", flush=True)
                self._send(200, out)
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                self._send(500, {"error": repr(e)})

        def log_message(self, *a):
            pass

    print(f"[cp-server] ready on {host}:{port}", flush=True)
    ThreadingHTTPServer((host, port), H).serve_forever()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True, help="consolidated model.pt")
    p.add_argument("--stats", required=True, help="stats.json or the openarm_index json of the run")
    p.add_argument("--text", required=True, help="text_table_*.pt {'captions', 'emb' [N,512,D]}")
    p.add_argument("--vae", required=True, help="tokenizer.pth of nvidia/Cosmos-Predict2.5-2B")
    p.add_argument("--port", type=int, default=8100)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--steps", type=int, default=5)
    p.add_argument("--shift", type=float, default=5.0)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--no-compile", action="store_true")
    a = p.parse_args()
    serve(Policy(a.ckpt, a.stats, a.text, a.vae, a.steps, a.shift, a.seed, not a.no_compile), a.host, a.port)
