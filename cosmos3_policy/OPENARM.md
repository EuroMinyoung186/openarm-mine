# Cosmos 3 policy (Edge) for OpenArm

NVIDIA's Cosmos 3 policy (the action tokens sit inside the generator tower, no separate action network) with the Edge backbone,
fine-tuned on OpenArm. It is a different model from the RLDX-2 folders of this repository and from `cosmos_policy/`
(Predict2.5-2B). The robot client stays the same: the server speaks the same `/act` protocol.

- Input: head-camera rgb, 28-D joint state, instruction, and for the render run also the robot render.
- Output: 32 absolute joint commands at 20 Hz (1.6 s).
- Trained for 60,000 steps on 7,069 simulated pick-and-place episodes. No real robot data.
- **Never run on the robot, and no closed-loop test yet.** See "What was checked".

| Hugging Face repository | run folder | the action reads |
|---|---|---|
| `Eurong2/cosmos3-policy-edge-openarm-rgb-only` | `c3edge_v5sq20_rgbonly_b32_60k` | rgb |
| `Eurong2/cosmos3-policy-edge-openarm-rgb-render` | `c3edge_v5sq20_rgbrender_b32_60k` | rgb and render |

## Setup

Linux x86-64, one NVIDIA GPU (tested on an A100).

```
cd cosmos3_policy
uv sync

R=rgb-only                      # or rgb-render
hf download Eurong2/cosmos3-policy-edge-openarm-$R --local-dir ckpt/$R                              # 20 GB
hf download nvidia/Cosmos3-Edge --include "text_tokenizer/*" --local-dir ckpt/Cosmos3-Edge           # tokenizer only
hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth --local-dir ckpt/wan22_vae                          # 2.8 GB
```

The NVIDIA repository may ask you to accept its terms first.

## Serve

```
PYTHONPATH=$PWD .venv/bin/python rj/policy_server_c3policy.py \
    --run ckpt/rgb-only/slurm/c3edge_v5sq20_rgbonly_b32_60k --port 8100 \
    --vae ckpt/wan22_vae/Wan2.2_VAE.pth --tokenizer ckpt/Cosmos3-Edge/text_tokenizer
```

For the other model use `ckpt/rgb-render/slurm/c3edge_v5sq20_rgbrender_b32_60k`. Wait for the line `ready on ...`: before it, the server
runs three warm-up requests so that `torch.compile` does not delay the robot's first request.

```
POST /act {"items": [{"rgb": <b64 png>, "state": [28 floats], "caption": str, "render": <b64 png, render run only>,
                      "seed": int (optional), "pred_video": bool (optional)}]}
  -> {"actions": [[[28] x 32], ...]}
GET /info -> model, options and training captions
```

- **State and action order:** neck 2, left arm 7, right arm 7, left hand 6, right hand 6 (absolute joint targets).
- **The neck, the left arm and the left hand never moved in the training data.** The model always returns one fixed pose for
  them. Move the robot to that pose slowly before the first action, or keep those joints where they are in your client.
  Since 2027-01-01 the server also feeds those joints to the model at their usual training pose (`--still-joints auto`), because a
  small offset there made the first command jump. Keep sending the live state. Runs fine-tuned on real rollouts are not changed.
- **rgb:** the full ego-left camera image. The server takes the centre 0.9-area crop itself.
- **render:** the same grey robot render (512 x 320) that the RLDX-2 render runs take.
- **caption:** training used three sentences. Another text is accepted, but the model has never seen it.
  - `Move the bottle to the container`
  - `Move the snack box to the container`
  - `Move the tennis ball to the container`
- **Send one item per request.** Each new number of items per request triggers another compile, which took 1-2.5 minutes.
- **Options:** `--steps` (4), `--guidance` (3.0), `--weights ema|net` (`ema`), `--no-compile`, `--host` (127.0.0.1, this machine only),
  `--still-joints auto|hold|live` (`auto`).

### Fine-tuned on real rollouts (2026-12-31)

`Eurong2/cosmos3-policy-edge-openarm-real-retrain-1231` has four fine-tunes. Each starts from the simulation-only 60,000-step model
with the same input and adds 18 real rollouts of that model (all failed attempts).

| run folder | `--iter` | input |
|---|---|---|
| `c3edge_s1229_renderrgbcur_rgbdrop_b32_1k` | 1000 | rgb and render |
| `c3edge_s1229_renderrgbcur_idm_b32_10k` | 10000 | rgb and render |
| `c3edge_s1229_rgbonly_rgbdrop_b32_1k` | 1000 | rgb |
| `c3edge_s1229_rgbonly_idm_b32_10k` | 10000 | rgb |

```
hf download Eurong2/cosmos3-policy-edge-openarm-real-retrain-1231 --local-dir ckpt/retrain \
    --include "slurm/c3edge_s1229_renderrgbcur_idm_b32_10k/*" "openarm_index/*"
PYTHONPATH=$PWD .venv/bin/python rj/policy_server_c3policy.py \
    --run ckpt/retrain/slurm/c3edge_s1229_renderrgbcur_idm_b32_10k --iter 10000 --port 8100 \
    --vae ckpt/wan22_vae/Wan2.2_VAE.pth --tokenizer ckpt/Cosmos3-Edge/text_tokenizer
```

The server was tested on a GPU with short test runs of these four kinds. The final weights have not been run on the robot, and
`openarm_example/check_server.py` compares with the stored output of the 60,000-step models, so its numbers do not apply here.
In that test the first predicted joint command was up to 0.62 rad away from the current right-arm joints: move there slowly.

## Check the installation

```
python openarm_example/check_server.py http://127.0.0.1:8100
```

It sends three stored simulated requests and prints the difference to this server's own stored output and to the recorded
actions. Run it before connecting the robot.

## What was checked

Checked on 2026-12-29 on one A100 80 GB, on the training cluster, with requests from 60 simulated windows (20 per object) of
episodes that were not used for training. The error is the mean absolute difference to the recorded action over the right arm
and hand, in rad.

| model | error | bottle | snack box | tennis ball | median time per request |
|---|---|---|---|---|---|
| rgb only | 0.100 | 0.103 | 0.121 | 0.075 | 0.24 s |
| rgb and render | 0.109 | 0.104 | 0.140 | 0.083 | 0.33 s |
| holding still (no model) | 0.291 | | | | |

- The model reads its inputs: with the camera image of a different request the action changes by 0.20 rad (rgb only) and 0.16 rad
  (rgb and render); with a different render it changes by 0.23 rad.
- rgb only: EMA and raw weights give the same error (0.100). Without `torch.compile` the error is the same and a request takes
  0.48 s. The GPU was shared with another program during these two runs.
- Loading takes about 1 minute once the files are cached, and the first warm-up request about 30 s.

**Not checked:** the real robot, closed-loop simulation, `uv sync` from a fresh clone, other GPUs, and raw weights for the
rgb and render model. These errors compare single predictions with recorded actions. They do not say how often a grasp succeeds.

## Files added for OpenArm

| file | what it is |
|---|---|
| `rj/policy_server_c3policy.py` | the policy server |
| `cosmos_framework/configs/base/experiment/action/posttrain_config/action_policy_openarm_rj_nano.py` | experiment config (Edge backbone, `C3P_MODE`) |
| `cosmos_framework/data/generator/action/datasets/openarm_render_dataset.py` | training data |
| `cosmos_framework/model/generator/mot/rj_block.py` | render as second clip, and the switch that hides rgb from the action |
| `rj/train_c3policy.sh` | training launcher |
