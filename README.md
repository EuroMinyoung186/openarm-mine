# openarm-mine

RLDX-2 (release 2026-11, Cosmos3-Nano backbone) OpenArm policy code, two trees, for running rollouts outside the
training cluster. Each folder is a self-contained snapshot of the RLDX-2-VWAM working tree it was trained with.

| folder | source tree (cluster) | runs it serves |
|---|---|---|
| `base/` | `vwam/vwam_rj2`, branch render-joint-rel2611 | rgb only (`norender`), rgb + robot render (`oursie`), current rgb + render (`rgbcurie`) |
| `target_aux/` | `vwam/vwam_rj3`, branch reasoner-target-rel2611 | the same variants plus the target-aux head (`tgtcorners`, `tgtcentre`, `tgtmask` runs) and the reasoner runs |
| `target_aux_fix/` | `vwam/vwam_rj7`, commit 4c1bd25 | target-aux runs trained after the head-init fix: every `*_tgt*fix_*` run (head on the render tokens) and the rgb-only target runs `norender_tgtrgb*` (head on the rgb tokens). Use this folder for all v5sq20 target runs |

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
