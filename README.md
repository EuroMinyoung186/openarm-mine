# openarm-mine

RLDX-2 (release 2026-11, Cosmos3-Nano backbone) OpenArm policy code, one folder per tree, for running rollouts outside the
training cluster. Each folder is a self-contained snapshot of the RLDX-2-VWAM working tree it was trained with.

| folder | source tree (cluster) | runs it serves |
|---|---|---|
| `base/` | `vwam/vwam_rj2`, branch render-joint-rel2611 | rgb only (`norender`), rgb + robot render (`oursie`), current rgb + render (`rgbcurie`) |
| `target_aux/` | `vwam/vwam_rj3`, branch reasoner-target-rel2611 | the same variants plus the target-aux head (`tgtcorners`, `tgtcentre`, `tgtmask` runs) and the reasoner runs |
| `target_aux_fix/` | `vwam/vwam_rj7`, commit 4c1bd25 | target-aux runs trained after the head-init fix: every `*_tgt*fix_*` run (head on the render tokens) and the rgb-only target runs `norender_tgtrgb*` (head on the rgb tokens). Use this folder for all v5sq20 target runs |
| `real_retrain/` | `vwam/vwam_rj18` 96b94a8, branch rj18_rgblora | the 12-15 ~ 12-20 real-rollout retrain runs (HF `Eurong2/rldx2-openarm-real-retrain`, `Eurong2/rldx2-openarm-real-retrain-<MMDD>`), DiT and LoRA, and the rgb-only LoRA run `rgbonly_lora_rgbdrop_1k`, which loads only from this folder |
| `cosmos_policy/` | `cosmos-predict2.5` (NVIDIA `102f032`) + OpenArm files | **a different model**: Cosmos Policy on Predict2.5-2B, `Eurong2/cosmos-policy-openarm-simonly`. Own environment, own server, see [`cosmos_policy/OPENARM.md`](cosmos_policy/OPENARM.md) |
| `cosmos3_policy/` | `vwam/vwam_c3po` 5b6b8d9, branch c3po | **a different model**: Cosmos 3 policy (Edge), `Eurong2/cosmos3-policy-edge-openarm-rgb-only` and `Eurong2/cosmos3-policy-edge-openarm-rgb-render`. Own environment, own server, see [`cosmos3_policy/OPENARM.md`](cosmos3_policy/OPENARM.md) |

`target_aux/` differs from `base/` by an extra head on the render tokens (`cosmos_framework/model/generator/rj_target_aux.py`,
built in `action_expert/network.py` only when `OA_TARGET_AUX=1`) that predicts where the target object is in the render
view. It is a training-time loss; the action path is the same.

## Checkpoints

Hugging Face: https://huggingface.co/Eurong2/rldx2-openarm-augonly1203 (upload in progress)

| run | folder to use | data |
|---|---|---|
| `slurm/oa_augonly1203_v3_norender_rel_b32_60k` (60k) | `base/` | centre-bin position augmentation (<=15 per 1 cm cell) + 348 real teleop v3 episodes |
| `slurm/oa_augonly1203_v3_oursie_rel_b32_60k` (50k) | `base/` | same, rgb + grey-background robot render |

Earlier type3k runs: https://huggingface.co/Eurong2/rldx2-openarm-type3k1201b (use `base/`).


## target_aux_fix/ (v5sq20 target runs)

Differences from `target_aux/`:
- The head's attention layer is initialised explicitly. In the older tree a meta-device build left it uninitialised, and
  the target loss went NaN on some clusters.
- Labels v2: `corners` (8 box corners), `centre` (1 point) and `mask` (object mask), all chosen by `OA_TARGET_MODE`.
- `OA_TARGET_ITEM=rgb` puts the head on the rgb tokens, with labels in rgb-camera pixels. This is for the rgb-only runs.

The head is a training-time loss only, so the action path is the same. The serving flags are needed only so that the
head exists when the checkpoint loads.

Checkpoints: https://huggingface.co/Eurong2/rldx2-openarm-v5sq20 (7,412 sim episodes from v5 position augmentation,
<=20 per object / bin spot in each 5 cm square, plus the 348 real teleop v3 episodes at 10 %).

| run (`slurm/...`) | policy input | target head | folder | serve with |
|---|---|---|---|---|
| `oa_v5sq20_v3_norender_rel_b32_60k` | rgb | none | `base/` | - |
| `oa_v5sq20_v3_oursie_rel_b32_60k` | rgb + robot render | none | `base/` | - |
| `oa_v5sq20_v3_rgbcurie_rel_b32_60k` | current rgb + render | none | `base/` | - |
| `oa_v5sq20_v3_oursie_tgt{corners,mask,centre}fix_rel_b32_60k` | rgb + robot render | on render tokens | `target_aux_fix/` | `OA_TARGET_AUX=1 OA_TARGET_MODE=<corners\|mask\|centre>` |
| `oa_v5sq20_v3_rgbcurie_tgt{corners,mask,centre}fix_rel_b32_60k` | current rgb + render | on render tokens | `target_aux_fix/` | `OA_TARGET_AUX=1 OA_TARGET_MODE=<mode>` |
| `oa_v5sq20_v3_norender_tgtrgb{corners,mask}_rel_b32_60k` | rgb | on rgb tokens | `target_aux_fix/` | `OA_TARGET_AUX=1 OA_TARGET_ITEM=rgb OA_TARGET_MODE=<mode>` |

```
cd target_aux_fix && uv sync
OA_TARGET_AUX=1 OA_TARGET_MODE=centre .venv/bin/python rj/policy_server_openarm.py \
    <downloaded>/slurm/oa_v5sq20_v3_oursie_tgtcentrefix_rel_b32_60k 50000 <port>
```

## Setup

```
cd base            # or target_aux
uv sync            # creates .venv (torch etc. pinned by the repo)
```

Base weights the run config points to: Cosmos3-Nano and the Wan2.2 VAE (`examples/checkpoints/...` in the config).
A downloaded run folder's `config.yaml` holds cluster paths (`/rlwrld-unified-checkpoints/...`, `OA_INDEX`); point
them at local copies. The episode index files are in the Hugging Face repo under `openarm_index/`.

### Simulation-only and GR1 runs (2026-12-13 ~ 12-28)

All of them serve from `base/` at iteration 60000 with rgb + robot render. None uses real robot actions.

| run (`slurm/...`) | Hugging Face | training data | index file | caption |
|---|---|---|---|---|
| `oa_v5sq20_oursie_rel_b32_60k` | `Eurong2/rldx2-openarm-simonly` | simulation | `oa_v5sq20.json` | the task sentence |
| `oa_v5sq20sf_oursie_rel_b32_60k` | `Eurong2/rldx2-openarm-simonly` | simulation + simulated failures | `oa_v5sq20sf.json` | `Outcome: success. ` + the task sentence |
| `oa_v5sq20gr1_oursie_rel_b32_60k` | `Eurong2/rldx2-openarm-gr1mix-1227` | simulation + GR1 demonstrations converted to OpenArm | `oa_v5sq20gr1.json` | the task sentence |
| `oa_v5sq20gr1rv_oursie_rel_b32_60k` | `Eurong2/rldx2-openarm-gr1mix-1227` | the same + real teleoperation, video prediction only | `oa_v5sq20gr1rv.json` | the task sentence |

Every run needs **its own index file**: it holds the joint normalization. Example:

```
hf download Eurong2/rldx2-openarm-gr1mix-1227 --include "slurm/oa_v5sq20gr1_oursie_rel_b32_60k/config.yaml" \
    "slurm/oa_v5sq20gr1_oursie_rel_b32_60k/checkpoints/iter_000060000/*" "openarm_index/oa_v5sq20gr1*" --local-dir ckpt

# point the three cluster paths of config.yaml at local copies: index, Cosmos3-Nano, Wan2.2 VAE
C=ckpt/slurm/oa_v5sq20gr1_oursie_rel_b32_60k/config.yaml
sed -i "s#/rlwrld-unified-checkpoints/minyoung/vwam/openarm_index#$PWD/ckpt/openarm_index#" $C
sed -i "s#/rlwrld-unified-checkpoints/minyoung/vwam/vwam_rj2/examples/checkpoints#<folder with Cosmos3-Nano and wan22_vae>#" $C

cd base && .venv/bin/python rj/policy_server_openarm.py ../ckpt/slurm/oa_v5sq20gr1_oursie_rel_b32_60k 60000 <port>
```

## Rollout server

```
cd base
.venv/bin/python rj/policy_server_openarm.py <run dir> <iter> <port> [num_steps=4] [guidance=3.0]
#   POST /act {"items": [{"rgb": <b64 png>, "state": [28], "caption": str, "render": <b64 png, render runs only>}]}
#   -> {"actions": [[[28] x 32], ...]}     28-D OpenArm joint commands, 32 steps at 20 Hz
```

Target-aux runs (`*_tgt*` in the run name) need the head built before the checkpoint loads:

```
cd target_aux
OA_TARGET_AUX=1 OA_TARGET_MODE=corners .venv/bin/python rj/policy_server_openarm.py <run dir> <iter> <port>
#   OA_TARGET_MODE = corners | centre | mask, as in the run name
```

The client used on the cluster is `sim2real-dpp/dataset/sim2lerobot/collect/closed_loop_rldx2.py`.

### 2027-01-01: pull again, joints that never moved in training

In the simulation-only sets the neck, the left arm and the left hand stand still, so their training range is almost zero. The
real robot holds them slightly elsewhere (the left hand about 0.1 rad off), and dividing by that range pushed the input to its
clipping limit. The first predicted command then jumped away from the current right-arm pose. The servers now feed those joints
at the pose that more than 90 % of the simulation frames have.

- **Automatic.** It is on for runs trained on simulation only. It is off for runs that also saw real rollouts, teleoperation,
  simulated twins of real rollouts or converted GR1 data. The start log and `GET /info` list the joints under `still_joints`.
- `OA_STILL_JOINTS=live` gives the old behaviour, `OA_STILL_JOINTS=hold` always holds the still joints.
- Only the model input changes. Keep sending the live 28-D state, and keep drawing the render from the live state.
- Changed in `base/`, `target_aux/`, `target_aux_fix/`, `real_retrain/` and `cosmos3_policy/`, not in `cosmos_policy/`.

Distance from the current right-arm pose to the first predicted command (median, rad), simulation-only 60k models, open loop:

| model | real frames (36), before | after | held-out simulation frames (72), before | after |
|---|---|---|---|---|
| RLDX-2, rgb + render | 0.299 | **0.152** | 0.157 | 0.152 |
| RLDX-2, rgb only | 0.455 | **0.168** | 0.167 | 0.165 |
| Cosmos 3 policy (Edge), render + current rgb | 0.285 | **0.119** | 0.153 | 0.154 |
| Cosmos 3 policy (Edge), rgb only | 0.488 | **0.196** | 0.156 | 0.154 |
| Cosmos 3 policy (Edge), rgb + render | 0.281 | **0.135** | 0.148 | 0.141 |

The joint error on the simulation frames stays close (up to 0.005 rad higher). Not run on the robot yet.


## real_retrain/ (real-rollout retrain runs, 12-15 ~ 12-20)

Snapshot of `vwam/vwam_rj18` at 96b94a8. The other folders are unchanged. This tree contains everything in the rj17 tree
that the 12-15 ~ 12-19 retrain runs were trained with, so those runs serve from here without any change. It adds:

- LoRA preset `rj_gen_attn_dit_rgb` (`cosmos_framework/model/generator/action_expert/rj_lora.py`) and the token mask
  (`cosmos_framework/model/generator/mot/rj_lora_mask.py`): the gen-tower LoRA delta is applied on the rgb tokens only, and
  the render tokens keep the sim weights. `rgb_render/rgbonly_lora_rgbdrop_1k` needs it. The preset is read from the
  checkpoint's `config.yaml`, so no extra flag is needed.
- Training-only changes: an FSDP hang fix for ranks without noisy vision tokens, and the own-success index scripts
  (`rj/mk_succ_index.py`, `rj/train_succ_bs.sbatch`). They do not change serving.

Checkpoints: https://huggingface.co/Eurong2/rldx2-openarm-real-retrain and https://huggingface.co/Eurong2/rldx2-openarm-real-retrain-1220
(one repository per day).

```
cd real_retrain && uv sync
hf download Eurong2/rldx2-openarm-real-retrain-1220 --include "rgb_render/rgbonly_lora_rgbdrop_1k/*" "openarm_index/*" --local-dir ckpt
.venv/bin/python rj/policy_server_openarm.py ckpt/rgb_render/rgbonly_lora_rgbdrop_1k 1000 <port>
```


### Real rollouts + simulated twins (2026-12-31)

Twelve runs: IDM 8:2 / rgb dropout / all-token LoRA, each with and without domain adaptation and with two kinds of simulated twin.
The table is in https://huggingface.co/Eurong2/rldx2-openarm-real-retrain-1231. They need the 2026-12-31 version of `real_retrain/`
(pull again): it adds the domain head (`cosmos_framework/model/generator/action_expert/rj_da.py`, read from the checkpoint's
`config.yaml`, not used when serving) and the LoRA preset `rj_gen_attn_ditfull`. **None of the twelve has been run on the robot yet.**

```
cd real_retrain
hf download Eurong2/rldx2-openarm-real-retrain-1231 --include "rgb_render/r2s1215_phys_idm82_da_b32_10k/*" "openarm_index/*" --local-dir ckpt
# point the cluster paths of config.yaml at local copies, as in "Simulation-only and GR1 runs"
.venv/bin/python rj/policy_server_openarm.py ckpt/rgb_render/r2s1215_phys_idm82_da_b32_10k 10000 <port>
```

The iteration is 10000 for the `idm82` runs and 1000 for the others.


## cosmos_policy/ (Cosmos Policy, Predict2.5-2B)

Not an RLDX-2 tree: a snapshot of NVIDIA's `cosmos-predict2.5` with the OpenArm dataset, training script and policy server.
The server speaks the same `/act` protocol as `rj/policy_server_openarm.py`, so the same client can call it.

- Checkpoints: https://huggingface.co/Eurong2/cosmos-policy-openarm-simonly, simulation only: `serve_render_only_5k/` (the action
  reads the render only), `serve_rgb_and_render_5k/` and `serve/` (40k), where the action reads the rgb and the render.
- **2026-12-28: pull again.** The first version of the server failed on every request (`torch.compile`). Fixed and run on a GPU.
- Setup, start command, captions and what was checked: [`cosmos_policy/OPENARM.md`](cosmos_policy/OPENARM.md).


## cosmos3_policy/ (Cosmos 3 policy, Edge)

Not an RLDX-2 tree and not `cosmos_policy/`: the Cosmos 3 policy, where the action tokens sit inside the generator tower.
The server speaks the same `/act` protocol, so the same client can call it. Simulation-only training, 60,000 steps.

- Checkpoints: https://huggingface.co/Eurong2/cosmos3-policy-edge-openarm-rgb-only (the action reads the rgb) and
  https://huggingface.co/Eurong2/cosmos3-policy-edge-openarm-rgb-render (the action reads the rgb and the render).
- Checked with simulated requests on a GPU. Not run on the robot yet.
- 2026-12-31: fine-tunes on 18 own real rollouts (IDM and rgb dropout, rgb only and render + current rgb):
  https://huggingface.co/Eurong2/cosmos3-policy-edge-openarm-real-retrain-1231. They need the 2026-12-31 version of this folder.
- Setup, start command, captions and what was checked: [`cosmos3_policy/OPENARM.md`](cosmos3_policy/OPENARM.md).
