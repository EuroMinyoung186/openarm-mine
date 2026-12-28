# Cosmos Policy (Predict2.5-2B) for OpenArm

Snapshot of NVIDIA `cosmos-predict2.5` (commit `102f032`, Apache-2.0) plus the OpenArm code. The media in `assets/` are left
out. This is a different model and a different environment from the RLDX-2 folders of this repository.

- Input: rgb + robot render + 28-D joint state + instruction. Output: 32 joint commands at 20 Hz (1.6 s).
- Trained on 7,412 simulated pick-and-place episodes (343 of them held out), batch 100. No real robot data.
- Three models are released, see the table. **Render only** means that the action cannot read the rgb, as in the RLDX-2 `oursie`
  runs. See "The rgb block".
- The server was run on a GPU on 2026-12-28. **Never run on the robot yet.** See "What was checked".

| folder on Hugging Face | the action reads | steps |
|---|---|---|
| `serve_render_only_5k/` | render only | 5k of 40k (the run is still training) |
| `serve_rgb_and_render_5k/` | rgb + render | 5k of 40k, to compare with the row above |
| `serve/` | rgb + render | 40k (final) |

**Update 2026-12-28: pull this folder again.** With the version of 2026-12-27 every request failed with an `AssertionError` as soon as
`torch.compile` was on (the default). The fix is in `cosmos_predict2/_src/predict2/networks/attention.py`. With the old version,
`--no-compile` avoids the error.

## Files added for OpenArm

All under `cosmos_predict2/_src/predict2/cosmos_policy/`:

| file | what it is |
|---|---|
| `scripts/openarm_server.py` | **policy server**, same `/act` protocol as the RLDX-2 `rj/policy_server_openarm.py` |
| `datasets/openarm_dataset.py` | training data: sequence layout, resizing, normalisation |
| `models/openarm_policy_model.py` | text table on the GPU, block compile, speed log, rgb block switch |
| `models/openarm_rgb_block.py` | **rgb block** (`CP_BLOCK_RGB=1`) and its self-check |
| `scripts/openarm_export.py` | training checkpoint -> `model.pt` + `stats.json` for the server |
| `config/experiment/openarm_experiment_configs.py` | experiment `cosmos_policy_openarm` |
| `scripts/openarm_train.py`, `scripts/train_openarm_bs.sbatch` | training |
| `scripts/cp_reason1_embed.py`, `scripts/cp_text_table.py` | instruction embeddings (Cosmos-Reason1-7B) |

## Setup

NVIDIA driver 570.124.06 or newer, Linux x86-64.

```
cd cosmos_policy
uv python install && uv sync --extra=cu128
uv pip install h5py
hf download Eurong2/cosmos-policy-openarm-simonly --include "serve*/*" --local-dir ckpt    # all three models, 12.8 GB
hf download nvidia/Cosmos-Predict2.5-2B tokenizer.pth --local-dir ckpt/base      # may ask you to accept NVIDIA's terms
```

`flash-attn` comes with `--extra=cu128` and must import: the code asserts it at start-up.

## Serve

```
PYTHONPATH=$PWD .venv/bin/python -m cosmos_predict2._src.predict2.cosmos_policy.scripts.openarm_server \
    --ckpt ckpt/serve_render_only_5k/model.pt --stats ckpt/serve_render_only_5k/stats.json \
    --text ckpt/serve/text_table_v5sq20.pt --vae ckpt/base/tokenizer.pth --port 8100
```

For another model, change the folder in **both** `--ckpt` and `--stats`. The instruction table is in `serve/` for all three.

```
POST /act {"items": [{"rgb": <b64 png>, "render": <b64 png>, "state": [28 floats], "caption": str, "pred_video": false}]}
  -> {"actions": [[[28] x 32], ...], "value": [...], "pred_video": [...]}
```

- **State and action order:** neck 2, left arm 7, right arm 7, left hand 6, right hand 6 (absolute joint targets).
- **rgb:** the full ego-left camera image. The server resizes it and takes the centre 0.9-area crop itself.
- **render:** the same grey robot render (512 x 320) that the RLDX-2 render runs take. It is not cropped.
- **caption:** only these three, exactly as written. Any other text returns an error, because its embedding is not in the table.
  - `Move the bottle to the container`
  - `Move the snack box to the container`
  - `Move the tennis ball to the container`
- **Options:** `--steps` (5), `--shift` (5), `--seed` (1), `--no-compile`. The first request takes 15-20 s because of
  `torch.compile`, so send one before the robot moves. On an A100, `--no-compile` is equally fast (0.6 s per request) and has no slow
  first request.

## The rgb block

| run | action side reads | status |
|---|---|---|
| `oa_v5sq20_sim_r1cap_b100_40k` | rgb + render | 5k and 40k released, `block_action_rgb: false` |
| `oa_v5sq20_sim_r1cap_rgbblock_b100_40k` | render only | 5k released, still training (2026-12-28), `block_action_rgb: true` |

With `CP_BLOCK_RGB=1`, the self-attention of every DiT block hides the current and future rgb from the action, the joint states
and the value. The render still reads the rgb. The render shows only the robot, so the object position reaches the action as
rgb -> render -> action, the same as in the RLDX-2 `oursie` runs.

You do not set anything when serving. The weights load either way, so the server takes the switch from `block_action_rgb` in
`stats.json` and prints it at start-up. **Always use the `stats.json` that came with the checkpoint.**

## Check the installation

`openarm_example/example.json` holds three held-out simulated requests, the recorded actions and this server's own output.

```
python openarm_example/check_server.py http://127.0.0.1:8100
```

It prints the difference to the stored output and to the recorded actions. The stored output is from a CPU run in fp32 of the 40k
model (`serve/`), so compare it only with that model; small differences on a GPU are normal. Run it before connecting the robot.

## What was checked

2026-12-28, on a **GPU** (A100 80 GB PCIe, bf16, torch 2.7.0+cu128), from a clone of this repository with the fix and the files downloaded
from Hugging Face. 60 held-out simulated scenes (20 per object), one request at a time. Mean absolute error of the 32 predicted joint
commands over the 13 joints that move in the training data, against the recorded actions:

| model | bottle | snack box | tennis ball | mean | action change, other rgb | action change, other render |
|---|---|---|---|---|---|---|
| render only, 5k | 0.189 | 0.211 | 0.133 | 0.177 rad | 0.057 rad | 0.087 rad |
| rgb + render, 5k | 0.176 | 0.175 | 0.136 | 0.162 rad | 0.072 rad | 0.077 rad |
| rgb + render, 40k | 0.100 | 0.120 | 0.059 | 0.093 rad | 0.096 rad | 0.112 rad |
| holding still | | | | 0.304 rad | | |

- 0.59-0.65 s per request, 8.5 GB of GPU memory, about 1 minute to load.
- `torch.compile` on and off give the same actions (mean difference 0.0005 rad).
- This is an open-loop check on simulated images. It says that the server and the weights work, not how often the robot succeeds.

2026-12-27, on **CPU in fp32**, with the GPU-only kernels replaced by the same formulas in plain PyTorch. Three held-out simulated
requests, one per caption, released 40k checkpoint.

- All 576 weight tensors in the model equal the file. The start-up check of the server does this every time.
- The input sequence equals the one of the training dataset for the same frame (the rgb differs by the crop, as intended).
- Mean absolute error over the 13 joints that move in the training data:

| request | server vs recorded action | holding still vs recorded action | action change, other rgb | action change, other render |
|---|---|---|---|---|
| bottle | 0.075 rad | 0.353 rad | 0.045 rad | 0.034 rad |
| snack box | 0.205 rad | 0.331 rad | 0.045 rad | 0.111 rad |
| tennis ball | 0.191 rad | 0.302 rad | 0.055 rad | 0.038 rad |

"Other rgb" / "other render" means that only that image was taken from another episode, with the same noise. Three requests show
that the server works. They are not an evaluation of the policy.

- The rgb block: equal to attention with an explicit mask. In a blocked layer, a different rgb changes the action side by
  exactly 0. The check also passes on all 28 layers of the real model.

**Not checked:** a fresh `uv sync` (the GPU run used the environment of the training cluster), any closed-loop rollout, the robot.
