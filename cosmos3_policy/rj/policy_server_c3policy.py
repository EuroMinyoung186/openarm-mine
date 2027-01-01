"""HTTP policy server for the Cosmos 3 policy (Edge) on OpenArm: rgb only, rgb + render, and "render + current rgb" runs.

Same /act protocol as rj/policy_server_openarm.py (RLDX-2), so the same robot / simulation client can call it. The sampler
is the official one (OmniMoTModel.generate_samples_from_batch, as in cosmos_framework/scripts/action_policy_server_robolab.py).
Every request is built the way training built its samples: the run's own dataset node (config.yaml) gives the joint
normalization, fps, prompt text and transforms, and the live frame takes the place of the clip. What the action may read is
read from the run's config.yaml, nothing has to be set by hand.

    python rj/policy_server_c3policy.py --run <run dir> --port 8100
        [--iter 60000] [--weights ema|net] [--steps 4] [--guidance 3.0] [--no-compile] [--max-batch 16] [--host 127.0.0.1]
        [--index oa_v5sq20.json] [--vae Wan2.2_VAE.pth] [--tokenizer <Cosmos3-Edge text_tokenizer folder>]
        [--still-joints auto|hold|live]   joints that never moved in training: see rj/still_joints.py
  <run dir> holds config.yaml and checkpoints/iter_<9 digits>/model. --index / --vae / --tokenizer replace the training
  cluster's paths in config.yaml; the index is also found by itself in <run dir>/../../openarm_index (Hugging Face layout).

  POST /act  {"items": [{"rgb": <b64 png>, "state": [28], "caption": str, "render": <b64 png, render runs only>,
                         "seed": int (optional), "pred_video": bool (optional)}]}
          -> {"actions": [[[28] x 32], ...]}   absolute joint commands at 20 Hz: neck 2, left arm 7, right arm 7,
                                               left hand 6, right hand 6.  rgb = full camera image, not cropped.
  GET  /info
"""
import argparse
import os
import sys

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--run", required=True)
ap.add_argument("--iter", type=int, default=60000)
ap.add_argument("--port", type=int, default=8100)
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--weights", choices=("ema", "net"), default="ema", help="averaged weights (official default) or the raw ones")
ap.add_argument("--steps", type=int, default=4)
ap.add_argument("--guidance", type=float, default=3.0)
ap.add_argument("--max-batch", type=int, default=16)
ap.add_argument("--no-compile", action="store_true")
ap.add_argument("--index")
ap.add_argument("--vae")
ap.add_argument("--tokenizer")
ap.add_argument("--still-joints", choices=("auto", "hold", "live"), default=None, help="default: OA_STILL_JOINTS or auto")
A = ap.parse_args()
sys.argv = sys.argv[:1]   # the framework parses sys.argv too
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # this repo's cosmos_framework, not another installed copy
os.environ["RJ_RETURN_ALL_VISION"] = "1"   # keep every generated clip, decoded only when a request asks for it

from cosmos_framework.inference.common.init import init_script  # noqa: E402

init_script()

import base64  # noqa: E402
import copy  # noqa: E402
import json  # noqa: E402
import tempfile  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer  # noqa: E402
from pathlib import Path  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.distributed.checkpoint as dcp  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
from torch.distributed.checkpoint.state_dict import get_model_state_dict  # noqa: E402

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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import still_joints  # noqa: E402

run_dir = Path(A.run).resolve()
ckpt = run_dir / "checkpoints" / f"iter_{A.iter:09d}"
if not (ckpt / "model" / ".metadata").is_file():
    sys.exit(f"no checkpoint in {ckpt}/model")

# ---- config: local paths in place of the training cluster's ------------------------------------------------------------
cfg = OmegaConf.load(run_dir / "config.yaml")
ds_cfg, m_cfg = cfg.dataloader_train.dataloader.datasets.openarm.dataset, cfg.model.config
near = run_dir.parent.parent / "openarm_index" / Path(str(ds_cfg.index_path)).name
index_path = Path(A.index or (near if near.is_file() else str(ds_cfg.index_path)))
vae_path = Path(A.vae or str(m_cfg.tokenizer.vae_path))
tok_path = Path(A.tokenizer or str(m_cfg.vlm_config.tokenizer.path))
for flag, p in (("--index", index_path), ("--vae", vae_path), ("--tokenizer", tok_path)):
    if not p.exists():
        sys.exit(f"{p} does not exist: pass {flag}")
if index_path.name != Path(str(ds_cfg.index_path)).name:
    sys.exit(f"this run was normalized with {Path(str(ds_cfg.index_path)).name}, got {index_path.name}")
ds_cfg.index_path = str(index_path.resolve())
m_cfg.tokenizer.vae_path = str(vae_path.resolve())
m_cfg.vlm_config.tokenizer.path = str(tok_path.resolve())
ds_cfg.tokenizer_config.path = str(tok_path.resolve())
tmp = Path(tempfile.mkdtemp(prefix="c3policy_server_"))
OmegaConf.save(cfg, tmp / "config.yaml")

# ---- model -------------------------------------------------------------------------------------------------------------
maybe_init_distributed()
ov = OmniSetupOverrides.model_validate({"checkpoint_path": str(ckpt), "config_file": str(tmp / "config.yaml")})
ov.output_dir, ov.guardrails, ov.use_torch_compile = tmp / "out", False, not A.no_compile
setup = disable_runtime_ema_for_frozen_config(ov.build_setup())
init_output_dir(setup.output_dir)
model = OmniInference.create(setup).model.eval()   # strict: a tensor missing from the checkpoint is an error
if A.weights == "ema":   # the loader above reads net.* (raw) only for a frozen config
    sd = {("net_ema." + k[len("net."):]): v for k, v in get_model_state_dict(model).items() if k.startswith("net.")}
    assert sd, "no net.* tensors in the model"
    with torch.no_grad():
        dcp.load(sd, storage_reader=dcp.FileSystemReader(str(ckpt / "model")))
SHIFT = float(m_cfg.rectified_flow_training_config.shift["256"])   # the training shift of this resolution

dsc = copy.deepcopy(ds_cfg)
dsc.split, dsc.cfg_dropout_rate, dsc.iterable_shuffle, dsc.critical_phase, dsc.task_balance = "test", 0.0, False, False, None
sft = instantiate(dsc)
base, transform, resolution = sft._dataset, sft._transform, sft._resolution
T_CLIP = base._chunk_length // base._ratio + 1
CAPTIONS = sorted({e["caption"] for e in json.loads(index_path.read_text())["episodes"]})
READS = ("rgb" if not base._use_render else "rgb and render" if not m_cfg.rj_block_action_rgb
         else "render and the current rgb frame" if m_cfg.rj_block_keep_rgb_current else "render")
STILL_MASK, STILL_VALUE, STILL_INFO = still_joints.plan(index_path, *base._state_q, A.still_joints)
INFO = {"run": run_dir.name, "iter": A.iter, "weights": A.weights, "num_steps": A.steps, "guidance": A.guidance,
        "shift": SHIFT, "render": bool(base._use_render), "action_reads": READS, "chunk": base._chunk_length,
        "ratio": int(base._ratio), "clip": T_CLIP, "compile": not A.no_compile, "still_joints": STILL_INFO, "captions": CAPTIONS}
print(f"[c3policy-server] {INFO}", flush=True)


def _png(b64: str) -> np.ndarray:
    a = cv2.imdecode(np.frombuffer(base64.b64decode(b64), np.uint8), cv2.IMREAD_COLOR)
    if a is None:
        raise ValueError("image is not a readable png / jpg")
    return cv2.cvtColor(a, cv2.COLOR_BGR2RGB)


def live_sample(req: dict) -> dict:
    """OpenArmRenderDataset.__getitem__ with the live frame / state (keep the two in step)."""
    state = torch.tensor(req["state"], dtype=torch.float32)
    if state.shape != (28,) or not bool(torch.isfinite(state).all()):
        raise ValueError(f"state must be 28 finite numbers, got shape {tuple(state.shape)}")
    if base._use_render and not req.get("render"):
        raise ValueError("this run needs the robot render: send 'render'")
    if req["caption"] not in CAPTIONS:
        print(f"[c3policy-server] caption not in the training data: {req['caption']!r}", flush=True)
    rgb = torch.from_numpy(_png(req["rgb"])).permute(2, 0, 1)[None]                 # [1,C,H,W] uint8
    rgb = apply_cosmos_image_aug_eval(rgb, do_crop=True)                            # centre 0.9 crop, as the training crop
    if rgb.shape[-2:] != (192, 256):                                                # the training frames' size
        rgb = torch.from_numpy(cv2.resize(rgb[0].permute(1, 2, 0).numpy(), (256, 192), interpolation=cv2.INTER_AREA)) \
            .permute(2, 0, 1)[None]
    H, W = rgb.shape[-2:]
    sample = {
        "ai_caption": req["caption"],
        "video": rgb.expand(T_CLIP, -1, -1, -1).permute(1, 0, 2, 3).contiguous(),     # [C,T,H,W], later frames are noise
        "action": torch.zeros(base._chunk_length, 28),
        "conditioning_fps": torch.tensor(base._fps / base._ratio, dtype=torch.float32),
        "conditioning_fps_action": torch.tensor(base._fps, dtype=torch.float32),
        "video_freq_ratio": torch.tensor(base._ratio, dtype=torch.long),
        "num_history_video_latents": torch.tensor(0, dtype=torch.long),
        "strict_history_video_latents": torch.tensor(0, dtype=torch.long),
        "mode": base._mode,
        "rj_act_loss_off": torch.tensor(0, dtype=torch.long),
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
        state = still_joints.apply(state, STILL_MASK, STILL_VALUE)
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


def _clip_b64(lat: torch.Tensor) -> list[str]:
    v = model.decode(lat[None] if lat.dim() == 4 else lat).squeeze(0).float().cpu()   # [C,T,H,W] in [-1, 1]
    fr = ((v.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).permute(1, 2, 3, 0).numpy()
    return [base64.b64encode(cv2.imencode(".png", cv2.cvtColor(f, cv2.COLOR_RGB2BGR))[1].tobytes()).decode() for f in fr]


LOCK, NREQ = threading.Lock(), [0]


def act(reqs: list[dict]) -> list:
    out, n_rows = [], base._chunk_length + int(base._state_prefix)
    for b0 in range(0, len(reqs), A.max_batch):
        part = reqs[b0: b0 + A.max_batch]
        batch = pack([transform(live_sample(r), resolution) for r in part])
        with LOCK, torch.inference_mode():
            seeds = [int(r["seed"]) if r.get("seed") is not None else NREQ[0] + i for i, r in enumerate(part)]
            NREQ[0] += len(part)
            smp = model.generate_samples_from_batch(batch, guidance=A.guidance, seed=seeds, num_steps=A.steps, shift=SHIFT,
                                                    has_negative_prompt=False)
            for i, r in enumerate(part):
                a = smp["action"][i].float().cpu()
                a = a.reshape(-1, a.shape[-1])
                assert a.shape[0] == n_rows and a.shape[1] >= 28, a.shape
                a = denorm(a[int(base._state_prefix):, :28])                          # row 0 = the clean state prefix
                assert bool(torch.isfinite(a).all()), "the model returned a non-finite action"
                pv = [_clip_b64(lat) for lat in smp["vision_all"][i]] if r.get("pred_video") else None
                out.append((a.numpy().round(5).tolist(), pv))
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
        self._send(200, INFO)

    def do_POST(self):
        try:
            reqs = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))["items"]
            t0 = time.time()
            res = act(reqs)
            print(f"[c3policy-server] act n={len(reqs)} {time.time() - t0:.2f}s", flush=True)
            out = {"actions": [a for a, _ in res]}
            if any(p is not None for _, p in res):
                out["pred_video"] = [p for _, p in res]     # per item: None or [[png per frame] per clip: rgb, render]
            self._send(200, out)
        except (ValueError, KeyError) as e:
            self._send(400, {"error": repr(e)})
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            self._send(500, {"error": repr(e)})

    def log_message(self, *a):
        pass


def warm_up() -> None:
    """torch.compile runs here and not on the robot's first request."""
    blank = base64.b64encode(cv2.imencode(".png", np.zeros((192, 256, 3), np.uint8))[1].tobytes()).decode()
    req = {"rgb": blank, "render": blank, "caption": CAPTIONS[0], "seed": 0,
           "state": ((base._state_q[0] + base._state_q[1]) / 2).tolist()}
    for k in range(3):
        t0 = time.time()
        act([req])
        print(f"[c3policy-server] warm-up {k + 1}/3 {time.time() - t0:.2f}s", flush=True)


if __name__ == "__main__":
    warm_up()
    print(f"[c3policy-server] ready on {A.host}:{A.port}", flush=True)
    ThreadingHTTPServer((A.host, A.port), H).serve_forever()
