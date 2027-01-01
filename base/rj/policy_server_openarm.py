"""rj 11-23 closed loop (user "isaac lab 에서 하는 거 그대로 한번 task 시켜 봐"): HTTP policy server for one RLDX-2
OpenArm checkpoint, the counterpart of sim2real-dpp dataset/sim2lerobot/collect/closed_loop_rldx2.py.

Every request is built the way training built its samples, so nothing about the prompt / fps / state prefix can drift:
the run's own dataset node (config.yaml, split=test, no prompt dropout) gives the OpenArmRenderDataset (quantile stats,
fps, ratio, mode=policy, viewpoint ego_view, view description) and the ActionTransformPipeline; a live sample takes the
fields of OpenArmRenderDataset.__getitem__ with the current frame in place of the clip (the future frames are noise at
generation) and zeros for the action rows; then custom_collate_fn + the PackingDataLoader per-sample split / merge, then
model.generate_samples_from_batch (the policy server's call, 256-bucket training shift). rgb gets the centre 0.9 crop
(apply_cosmos_image_aug_eval), the serving side of the training crop.
  POST /act  {"items": [{"rgb": <b64 png HxWx3 uint8>, "state": [28], "caption": str, "render": <b64 png> (render runs)}]}
          -> {"actions": [[[28] x 32], ...]}   raw 28-D joint commands at 20 Hz (canonical order, sim2lerobot)
  GET  /info
    python rj/policy_server_openarm.py <run dir> <iter> <port> [num_steps=4] [guidance=3.0] [max_batch=16]
  OA_STILL_JOINTS=auto|hold|live: joints that never moved in training are fed at their training value (rj/still_joints.py)
"""
from cosmos_framework.inference.common.init import init_script  # noqa: I001

init_script()

import base64  # noqa: E402
import copy  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer  # noqa: E402
from pathlib import Path  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from cosmos_framework.data.generator.action.datasets import openarm_render_dataset as oard  # noqa: E402
from cosmos_framework.data.generator.action.image_aug import apply_cosmos_image_aug_eval  # noqa: E402
from cosmos_framework.data.generator.joint_dataloader import PackingDataLoader, custom_collate_fn  # noqa: E402
from cosmos_framework.inference.args import OmniSetupOverrides  # noqa: E402
from cosmos_framework.inference.common.init import init_output_dir  # noqa: E402
from cosmos_framework.inference.inference import OmniInference  # noqa: E402
from cosmos_framework.scripts.action_policy_server_utils import (  # noqa: E402
    disable_runtime_ema_for_frozen_config,
    maybe_init_distributed,
)
from cosmos_framework.utils.lazy_config import instantiate  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import still_joints  # noqa: E402

run_dir, it, port = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
STEPS = int(sys.argv[4]) if len(sys.argv) > 4 else 4
GUID = float(sys.argv[5]) if len(sys.argv) > 5 else 3.0
MAXB = int(sys.argv[6]) if len(sys.argv) > 6 else 16
ckpt = run_dir / "checkpoints" / f"iter_{it:09d}"
assert ckpt.is_dir(), ckpt

import os  # noqa: E402

os.environ.setdefault("RJ_RETURN_ALL_VISION", "1")   # 11-24: keep every generated vision item (decoded on request)
maybe_init_distributed()
ov = OmniSetupOverrides.model_validate({"checkpoint_path": str(ckpt), "config_file": str(run_dir / "config.yaml")})
ov.output_dir = Path(f"/tmp/minyoung_cl_server_{run_dir.name}_{it}")
ov.guardrails = False
setup = disable_runtime_ema_for_frozen_config(ov.build_setup())
init_output_dir(setup.output_dir)
model = OmniInference.create(setup).model.eval()
_rf = model.config.rectified_flow_training_config
_sh = _rf.get("shift") if hasattr(_rf, "get") else getattr(_rf, "shift", None)
SHIFT = float(_sh["256"] if hasattr(_sh, "keys") else _sh)

cfg = OmegaConf.load(run_dir / "config.yaml")
dsc = copy.deepcopy(cfg.dataloader_train.dataloader.datasets.openarm.dataset)
dsc.split, dsc.cfg_dropout_rate, dsc.iterable_shuffle = "test", 0.0, False
sft = instantiate(dsc)                      # ActionSFTDataset(OpenArmRenderDataset, ActionTransformPipeline, resolution)
base, transform, resolution = sft._dataset, sft._transform, sft._resolution
T_CLIP = base._chunk_length // base._ratio + 1
STILL_MASK, STILL_VALUE, STILL_INFO = still_joints.plan(str(dsc.index_path), *base._state_q)
print(f"[cl-server] {ckpt} shift={SHIFT} steps={STEPS} guidance={GUID} render={base._use_render} "
      f"state_prefix={base._state_prefix} clip={T_CLIP} chunk={base._chunk_length} still_joints={STILL_INFO}", flush=True)


def _png(b64: str) -> np.ndarray:
    a = cv2.imdecode(np.frombuffer(base64.b64decode(b64), np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(a, cv2.COLOR_BGR2RGB)


def live_sample(req: dict) -> dict:
    """OpenArmRenderDataset.__getitem__ with the live frame / state (keep the two in step)."""
    rgb = torch.from_numpy(_png(req["rgb"])).permute(2, 0, 1)[None]                 # [1,C,H,W] uint8
    rgb = apply_cosmos_image_aug_eval(rgb, do_crop=True)
    H, W = rgb.shape[-2:]
    sample = {
        "ai_caption": req["caption"],
        "video": rgb.expand(T_CLIP, -1, -1, -1).permute(1, 0, 2, 3).contiguous(),     # [C,T,H,W]
        "action": torch.zeros(base._chunk_length, 28),
        "conditioning_fps": torch.tensor(base._fps / base._ratio, dtype=torch.float32),
        "conditioning_fps_action": torch.tensor(base._fps, dtype=torch.float32),
        "video_freq_ratio": torch.tensor(base._ratio, dtype=torch.long),
        "num_history_video_latents": torch.tensor(0, dtype=torch.long),
        "strict_history_video_latents": torch.tensor(0, dtype=torch.long),
        "mode": base._mode,
        "domain_id": torch.tensor(base._domain_id, dtype=torch.long),
        "viewpoint": "ego_view",
        "idle_frames": torch.tensor(0, dtype=torch.long),
        "additional_view_description": oard._VIEW_DESCRIPTION,
    }
    if base._use_render:
        r = torch.from_numpy(_png(req["render"])).permute(2, 0, 1)[None].float() / 255.0   # [1,C,h,w]
        r = oard.letterbox(r, H, W)
        sample["render_video"] = (r * 255.0).clamp(0, 255).to(torch.uint8).expand(T_CLIP, -1, -1, -1) \
            .permute(1, 0, 2, 3).contiguous()
    if base._state_prefix:
        state = still_joints.apply(torch.tensor(req["state"], dtype=torch.float32), STILL_MASK, STILL_VALUE)
        sample["history_action"] = oard.quantile_normalize(state[None], *base._state_q)
    return sample


def pack(items: list[dict]) -> dict:
    """custom_collate_fn, then PackingDataLoader._get_next_sample's split and _update_output_batch's merge."""
    batch = custom_collate_fn(items)
    out: dict = {}
    for i in range(len(items)):
        s = {}
        for k, v in batch.items():
            if isinstance(v, list) and k in PackingDataLoader._MULTI_ITEM_KEYS:
                s[k] = v[i] if isinstance(v[i], list) else v[i: i + 1]
            elif isinstance(v, list):
                s[k] = v[i]
            elif torch.is_tensor(v):
                s[k] = v[i: i + 1]
            else:
                s[k] = v
        s["dataset_name"] = "action_openarm"
        for k, v in s.items():
            if k in PackingDataLoader._FLATTEN_LIST_KEYS and isinstance(v, list):
                out.setdefault(k, []).extend(v)
            else:
                out.setdefault(k, []).append(v)
    return out


def denorm(y: torch.Tensor) -> torch.Tensor:
    q01, q99 = base._action_q
    return (y + 1.0) * (q99 - q01).clamp(min=1e-6) / 2.0 + q01


LOCK, NREQ = threading.Lock(), [0]


def act(reqs: list[dict]) -> list:
    out = []
    for b0 in range(0, len(reqs), MAXB):
        part = reqs[b0: b0 + MAXB]
        batch = pack([transform(live_sample(r), resolution) for r in part])
        with LOCK, torch.inference_mode():
            seeds = list(range(NREQ[0], NREQ[0] + len(part)))
            NREQ[0] += len(part)
            smp = model.generate_samples_from_batch(batch, guidance=GUID, seed=seeds, num_steps=STEPS, shift=SHIFT,
                                                    has_negative_prompt=False)
        for i in range(len(part)):
            a = smp["action"][i].float().cpu().reshape(-1, smp["action"][i].shape[-1])
            a = a[1:] if base._state_prefix else a                                # row 0 = clean state prefix
            pv = None
            if part[i].get("pred_video") and "vision_all" in smp:   # 11-24: decoded predicted clips, every vision item
                pv = []
                with LOCK, torch.inference_mode():
                    for lat in smp["vision_all"][i]:
                        v = model.decode(lat[None] if lat.dim() == 4 else lat).squeeze(0).float().cpu()   # [C,T,H,W]
                        v = (v.clamp(-1, 1) + 1) * 127.5 if v.min() < -0.01 else v.clamp(0, 1) * 255.0
                        fr = v.round().to(torch.uint8).permute(1, 2, 3, 0).numpy()                      # [T,H,W,C]
                        pv.append([base64.b64encode(cv2.imencode(".png", cv2.cvtColor(f, cv2.COLOR_RGB2BGR))[1]
                                                    .tobytes()).decode() for f in fr])
            out.append((denorm(a[: base._chunk_length, :28]).numpy().round(5).tolist(), pv))
    return out


class H(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        self._send(200, {"run": run_dir.name, "iter": it, "num_steps": STEPS, "guidance": GUID, "shift": SHIFT,
                         "render": bool(base._use_render), "chunk": base._chunk_length, "ratio": int(base._ratio),
                         "clip": T_CLIP, "still_joints": STILL_INFO})

    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length", 0))
            reqs = json.loads(self.rfile.read(n))["items"]
            t0 = time.time()
            res = act(reqs)
            print(f"[cl-server] act n={len(reqs)} {time.time() - t0:.2f}s", flush=True)
            out = {"actions": [a for a, _ in res]}
            if any(p is not None for _, p in res):
                out["pred_video"] = [p for _, p in res]     # per item: None or [[png per frame] per vision item]
            self._send(200, out)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            self._send(500, {"error": repr(e)})

    def log_message(self, *a):
        pass


print(f"[cl-server] ready on port {port}", flush=True)
ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
