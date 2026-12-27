# Cosmos Policy (Predict2.5-2B) for OpenArm

Snapshot of NVIDIA `cosmos-predict2.5` (commit `102f032`, Apache-2.0) plus the OpenArm code. The media in `assets/` are left
out. This is a different model and a different environment from the RLDX-2 folders of this repository.

- Input: rgb + robot render + 28-D joint state + instruction. Output: 32 joint commands at 20 Hz (1.6 s).
- Trained on 7,412 simulated pick-and-place episodes (343 of them held out), 40k steps, batch 100. No real robot data.
- **In the released 40k checkpoint the action reads the rgb directly**, unlike the RLDX-2 `oursie` runs. A second run with the
  rgb block of those runs was submitted on 2026-12-27 and has no checkpoint yet. See "The rgb block".
- **Never run on the robot, and never run on a GPU through this server yet.** See "What was checked".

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
hf download Eurong2/cosmos-policy-openarm-simonly --include "serve/*" --local-dir ckpt
hf download nvidia/Cosmos-Predict2.5-2B tokenizer.pth --local-dir ckpt/base      # may ask you to accept NVIDIA's terms
```

`flash-attn` comes with `--extra=cu128` and must import: the code asserts it at start-up.

## Serve

```
PYTHONPATH=$PWD .venv/bin/python -m cosmos_predict2._src.predict2.cosmos_policy.scripts.openarm_server \
    --ckpt ckpt/serve/model.pt --stats ckpt/serve/stats.json --text ckpt/serve/text_table_v5sq20.pt \
    --vae ckpt/base/tokenizer.pth --port 8100
```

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
- **Options:** `--steps` (5), `--shift` (5), `--seed` (1), `--no-compile`. The first request is slow because of
  `torch.compile`.

## The rgb block

| run | action side reads | status |
|---|---|---|
| `oa_v5sq20_sim_r1cap_b100_40k` | rgb + render | released, `block_action_rgb: false` |
| `oa_v5sq20_sim_r1cap_rgbblock_b100_40k` | render only | training submitted 2026-12-27, not released |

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

It prints the difference to the stored output and to the recorded actions. The stored output is from a CPU run in fp32, so small
differences on a GPU are normal. Run it before connecting the robot.

## What was checked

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

**Not checked:** a GPU run of this server (speed, bf16, `torch.compile`, flash-attn), a fresh `uv sync`, any closed-loop rollout,
the robot.
