# Training throughput

This branch makes a training step about 2× faster without changing what is trained. The changes are ported from our
throughput work on the same framework (cosmos-framework-opt) or added here. Each one is marked in code as
"throughput patch <ID>", has one commit whose subject names the ID, and has a provenance entry in
[`UPSTREAM.md`](../../UPSTREAM.md#throughput-patches-from-cosmos-framework-opt-re-apply-after-any-re-sync-with-upstream).
This page is the overview: what changed where, what each change does to speed and memory, how to turn it off, and how
it was checked.

- [Result](#result)
- [What changed, by area](#what-changed-by-area)
- [Switches](#switches)
- [Which recipes get what](#which-recipes-get-what)
- [Memory](#memory)
- [Correctness](#correctness)
- [Measuring a change](#measuring-a-change)
- [Troubleshooting](#troubleshooting)
- [Tried and left off](#tried-and-left-off)

## Result

Base WAM (MoT) on RoboDojo (`vwam/configs/base_wam_robodojo.yaml` with `VWAM_INIT=interp_from_gen`,
`VWAM_IMAGE_AUG=color_jitter`), global batch 64 = 4 GPUs × 16 clips, SKT H100 × 4.

| | Before (`6930cb8`, this repository's `main`) | After (`1cfe510`) |
|---|---|---|
| s/it | 1.31 (48xl-4) – 1.50 (48xl-3) | 0.72 mean over a full 60K run |
| 60K training time | 21.8 – 25.0 h | 12.7 h |
| GPU-hours (H100) | 87 – 100 | 51 |
| Peak memory per GPU | – | ~63 GB allocated, ~76 GB reserved |

The before numbers come from two SKT jobs (14414, 14475) on different nodes; the after numbers from the full run
`vwam_opt_5d06d54_es_w20_c3rd_b64_60k_r4` (SKT 15318, 60K iterations, checkpoints at 15K / 30K / 45K / 60K, wall time
including start-up and the four saves). Its code is `5d06d54` with expandable segments (`1cfe510` makes them the
default) and P12 (`c7e7cf2`), at 20 loader workers per rank. SKT nodes are shared by two 4-GPU jobs, so a single number
moves by up to ~15 % with the neighbour's load. The run with 8 workers (NW, withdrawn: it changed the samples, see
[`UPSTREAM.md`](../../UPSTREAM.md)) stepped at 0.695 s/it (SKT 14701, 11.6 h). With the opt-in NS (8 workers serving
the episode streams of 20) the same run stepped at 0.675 s/it (SKT 15316).

One step under Nsight Systems (iter 1054, same node, both jobs sharing it with another job, 8 loader workers; ms per
step, mean of 4 ranks):

| | Before | After | Change |
|---|---|---|---|
| Step | ~1,570 | ~862 | −45 % |
| GPU compute | ~825 | 601 | −27 % |
| GPU busy | 69 % | 88 % | +19 pt |
| GPU idle | ~490 | 102 | −79 % |
| Communication not hidden behind compute | ~245 | 149 | −39 % |
| Kernels | ~19,000 | ~5,500 | −71 % |

Where the time went: most of the idle GPU time was the host waiting on the device (a `.item()`, a `.cpu()`, a
non-pinned copy) or doing per-item Python work while the GPU had nothing queued. Removing those (G3b, HS, HM, IS, ET,
AE1, AP) and moving data preparation off the step's critical path (L2, HB) closes most of the idle gap; batching
per-item work (G2, F1, N1, SV, SG, TJ) and replaying the action expert as CUDA graphs (AE7) cut the kernel count; the
und K/V cache (Y1) and the interleaved action expert (AE2) remove compute; FSDP mesh and unit changes (U1, UG, RP, FG)
cut communication.

Measured steps on the way (SKT H100 × 4, same recipe; different jobs, so read them as indications):

| Code | s/it | Measurement |
|---|---|---|
| `6930cb8` (before) | 1.31 – 1.50 | SKT 14414 (48xl-4), 14475 (48xl-3) |
| `97d3f64` (through L2) | 0.79 | full 60K run, SKT 14533 |
| `89692ee` (und K/V cache cap 8 GB) | 0.67 | SKT 14603, iter 800 – 1,100 |
| `bc1a202` (NW: 8 loader workers instead of 20; withdrawn) | 0.79 → 0.68 / 0.70 | same job, alternating arms, SKT 14629 |
| `5d06d54` (FG on) | −2.5 % | same container, 3 alternating pairs, Modal H100 × 4 (on cosmos-framework-opt: −0.71 %, 95 % CI [−1.10, −0.33], SKT) |
| `1cfe510` | 0.695 | full 60K run with 8 workers, SKT 14701 |
| `f5ea089` (after: 20 workers, P12) | 0.72 | full 60K run, SKT 15318 (`5d06d54` + ES + P12) |
| opt-in NS (8 workers, 20 episode streams) | 0.675 | full 60K run, SKT 15316 (`5d06d54` + ES + P12 + NS; preempted once, resumed from 15K) |

## What changed, by area

Class: **bitwise** = the same values; **same-math** = the same computation, whose floating-point accumulation order or
kernel choice may differ (each checked numerically); **allocator / placement** = where memory or threads live, not what
is computed; **logging** = only what is printed or logged. Switches: [Switches](#switches). Paths are under
`cosmos_framework/` unless they start with `examples/`.

### Host work and host–device syncs

The host must stay ahead of the GPU. A sync (`.item()`, `.cpu()`, `.tolist()`, a blocking copy) stalls the host until
the queue drains, and the GPU then idles while the host prepares the next work.

| ID | Where | What it does | Class |
|---|---|---|---|
| G3b | `utils/host_values.py` (new), `omni_mot_model.py`, `diffusion/rectified_flow.py`, `sequence_packing/` | the per-step values the step reads on the host (image size, FPS, action dim, text tokens) are read once, before the VAE encode; training timesteps are drawn on the host; masks and index copies without syncs | bitwise |
| HM | `trainer/__init__.py`, `utils/host_values.mirror` | those values are taken from the CPU batch before its copy to the GPU, so no device value is read back | bitwise |
| HS | `callbacks/skip_nan_step.py`, `wandb_log.py`, `sigma_loss_analysis.py` | per-step checks keep their flags on the device; a non-finite loss is logged one step later | bitwise |
| IS | `callbacks/iter_speed.py` | the loss reaches the host without a sync and is printed one window later | logging |
| ET | `omni_mot_model.py` | the encode time is timed with CUDA events instead of a synchronising timer, only when wandb logs | logging |
| HB | `utils/host_values.to_device_many`, `PackedSequence.to_cuda` | the packed batch's host tensors go to the GPU in one pinned copy | bitwise |
| AE1 | `action_expert/packing.py`, `sequence_packing/runtime.py` | the action-expert pack is planned from the CPU indexes, not read back from the GPU | bitwise |
| AP | `action_expert/packing.py` | that plan is computed in numpy instead of small torch CPU ops (~130 ms of host time per step on Modal) | bitwise |
| PS | `utils/generator/param_slots.py` (new) | grad clip, EMA and the CUDA-graph runner find each parameter once instead of walking the module tree every step | bitwise |
| JG, TF | `color_jitter.py`, `mot/modeling_utils.py` | the jitter's gray weights and the timestep frequencies are built once per device | bitwise |

### Data loading

| ID | Where | What it does | Class |
|---|---|---|---|
| L2 | `data/.../datasets/video_decode.py` (new), `robodojo_lerobot_dataset.py` | RoboDojo views decoded as uint8 and resized one frame at a time, instead of allocating a native-resolution float32 clip per camera in every worker | bitwise |
| TJ | `color_jitter._jitter_tiles_batched` | the GPU colour jitter runs each operation once per group of equal-shape tiles | same-math (a tile's contrast mean can differ by 1 ulp) |
| A2 | `examples/_sft_launcher_common.sh` | tcmalloc preloaded into the ranks and their workers | allocator |

### VAE encode

| ID | Where | What it does | Class |
|---|---|---|---|
| G2 | `model/generator/utils/batched_encode.py` (new), `omni_mot_model._encode_vision_x0_tokens` | up to 16 same-shape clips per VAE call instead of one call per clip; AOT packages built per batch size | same-math |
| U4 | `tokenizers/wan2pt2_vae_4x16x16.py` | the VAE encoder runs channels-last (faster convolutions) | same-math (latents may differ in low bits) |
| K1 | `tokenizers/wan2pt2_vae_4x16x16._aot_cache_dir` | the compiled VAE packages are reused across runs (opt-in), saving the first minutes of a run | bitwise |
| K3 | `callbacks/compile_tokenizer.py` | no cuDNN autotuning while those packages are built | build time only |
| V2 | `action_expert_robodojo_nano.py` | `trainer.cudnn.benchmark=False`: a clip's latents are the same in every process | picks a cuDNN plan by heuristic |

### Backbone forward and backward

| ID | Where | What it does | Class |
|---|---|---|---|
| W1 | `mot/cosmos3_vfm_network.py` | the und (text) stream is detached when the und tower is frozen, so autograd does not keep its graph | same-math |
| Y1 | `mot/und_kv_cache.py` (new), `mot/unified_mot.py`, `mot/attention.py` | the frozen und tower's K/V is computed once per distinct prompt and reused; a step whose prompts were all seen skips the und forward | same-math |
| SG | `mot/modeling_utils.embed_timestep_runs` | each run of equal timesteps is embedded once instead of once per token | same-math |
| SV | `mot/batched_glue.py` | the per-sample glue around the MoT blocks (unpatchify, action unpack, normalisation) on a batch view | bitwise |
| F1 | `algorithm/loss/flow_matching.py` | the loss of same-shape items in one batched computation | same-math |
| N1 | `omni_mot_model._batched_noising` | same-shape items noised in one batch (noise still drawn per item) | bitwise |

### Action expert

| ID | Where | What it does | Class |
|---|---|---|---|
| AE2 | `action_expert/network._forward_interleaved` | each expert block runs right after its backbone layer, reading that layer's K/V directly instead of keeping all 36 layers' K/V for a second pass | bitwise |
| AE5 | `action_expert/attention.action_joint_attention` | grouped-query attention computed as multi-head attention over the KV heads | same-math (forward bit-identical) |
| AE7 | `action_expert/cuda_graphs.py` (new) | the expert blocks replay as CUDA graphs on K/V padded to grown capacities; checked against the plain compile at the first step | same-math (padded K/V can change FA3's split choice) |

### Distributed (FSDP2) communication

| ID | Where | What it does | Class |
|---|---|---|---|
| U1 | `utils/generator/parallelism.fsdp_mesh` | pure FSDP uses the 1-D shard mesh; the 2-D mesh with a size-1 replicate axis added a one-rank all-reduce per unit per step | bitwise |
| UG | `mot/und_all_gather.py` | a step served from the und K/V cache all-gathers only the gen tower's weights | bitwise |
| RP | `omni_mot_model.training_step` | the root unit's all-gather is issued before the VAE encode, so it overlaps it | bitwise |
| FG | `mot/parallelize_unified_mot.apply_fsdp` | two decoder blocks per FSDP unit: half as many all-gathers and reduce-scatters, one more block's weights unsharded at a time | bitwise |
| C32 | `scripts/train.py` | 32 CUDA hardware queues instead of 8, so compute, FSDP and EMA streams do not serialise | same-math |

### Optimizer, EMA, gradient clipping, checkpoint

| ID | Where | What it does | Class |
|---|---|---|---|
| D4 | `utils/generator/fused_adam.py` | FusedAdam reads DTensor local shards directly | bitwise |
| FC | `callbacks/grad_clip.py` | norm and clip on the local shards instead of through DTensor ops | same-math (norm within 1 fp32 ulp) |
| NF | `callbacks/grad_clip.py` | gradients sanitised only when the global norm is non-finite, not with one `nan_to_num` per gradient every step | bitwise |
| E1 | `utils/generator/dtensor_helper.py` | the EMA copies frozen parameters once and then skips them | bitwise for training (the EMA's frozen part equals the weights instead of drifting by ulps) |
| EO | `omni_mot_model.on_before_zero_grad` | the EMA update runs on a side CUDA stream, overlapping the next step's start | bitwise |
| C2 | `checkpoint/dcp.py` | cached pinned host memory released after a save | bitwise |
| P12 | `checkpoint/dcp.py` | the allocator's cached free blocks go back to the driver before a save, so the save's first NCCL collective can allocate (without it, 60K runs died at a save with `NCCL Error 1`) | allocator |
| ES | `scripts/train.py` | the CUDA caching allocator uses expandable segments (see [Memory](#memory)) | allocator |

### Opt-in, off by default

| ID | What it does |
|---|---|
| P1 | explicit FSDP2 prefetch of the next N blocks' all-gathers. No gain on this recipe (+0.7 – 0.8 % s/it, +2 – 2.5 GB) |
| H1 | pins each rank process and its loader workers to disjoint CPU cores |
| SS | `file_system` sharing strategy for the loader workers' tensors |
| NS | 8 loader workers per rank serve the episode streams of 20 (`episode_streams`): the same samples in the same order, other augmentation draws; 0.72 → 0.675 s/it, RD_MINI score ~0.85 lower in one training run |

## Switches

Every patch with a switch reads it at start-up or per step. Environment variables win over the code's default (the
`train.py` defaults use `os.environ.setdefault`), and config keys can be overridden on the command line like any other
key (`EXTRA_TAIL_OVERRIDES` with the launchers).

### On by default, any recipe (`scripts/train.py`)

| Variable | Default | Off | Patch |
|---|---|---|---|
| `CUDA_DEVICE_MAX_CONNECTIONS` | `32` | `8` (CUDA's default); sequence parallelism forces `1` | C32 |
| `COSMOS_FSDP_BLOCKS_PER_UNIT` | `2` | `1` | FG |
| `PYTORCH_ALLOC_CONF` | `expandable_segments:True` | set `PYTORCH_ALLOC_CONF` or `PYTORCH_CUDA_ALLOC_CONF` to anything else | ES |

### On by default, any recipe (code paths)

| Variable | Off | Patch | Read |
|---|---|---|---|
| `COSMOS_LOCAL_GRAD_CLIP` | `0` | FC | per step |
| `COSMOS_FSDP_1D_MESH` | `0` | U1 | when the model is wrapped |
| `COSMOS_EMA_SIDE_STREAM` | `0` (always off with FRED's self-distillation) | EO | per step |
| `COSMOS_TIMESTEP_RUNS` | `0` | SG | per step |
| `COSMOS_BATCHED_GLUE` | `0` | SV | per step |
| `COSMOS_PREFETCH_ROOT_ALL_GATHER` | `0` | RP | per step |
| `COSMOS_SKIP_UND_ALL_GATHER` | `0` | UG | per step |
| `COSMOS_AE_INTERLEAVE` | `0` (also turns AE7 off) | AE2 | per step |
| `COSMOS_AE_CUDA_GRAPHS` | `0` | AE7 | per step |
| `COSMOS_BATCHED_TILE_JITTER` | `0` | TJ | per step |
| `COSMOS_BATCHED_H2D` | `0` | HB | per step |
| `COSMOS_VAE_CHANNELS_LAST` | `0` | U4 | when the VAE is built |
| `COSMOS_UINT8_VIDEO_DECODE` | `0` | L2 | in the loader workers |

The other always-on patches (G3b, HM, HS, IS, ET, AE1, AP, PS, JG, TF, F1, N1, W1, D4, NF, E1, C2, K3) have no switch:
they are bitwise or same-math rewrites of the same computation.

### Set by the RoboDojo experiment (`action_expert_robodojo_nano.py`, also RoboTwin 2.0)

| Key | RoboDojo | Elsewhere | Patch |
|---|---|---|---|
| `model.config.vae_encode_batch_size` | `16` | `1` (one VAE call per clip) | G2 |
| `model.config.cache_frozen_und_kv` | `True` (RoboTwin: `False`) | `False` | Y1 |
| `model.config.cache_frozen_und_kv_max_gb` | `8.0` | `2.0` | Y1 |
| `trainer.cudnn.benchmark` | `False` | `True` | V2 |
| `TCMALLOC` (launcher env, `_vwam_robodojo.sh`) | `1` | `0` | A2 |

### Opt-in

| Variable | Value | Patch |
|---|---|---|
| `COSMOS_VAE_AOT_CACHE_DIR` | a directory; compiled VAE packages are stored and reused there | K1 |
| `COSMOS_FSDP_FORWARD_PREFETCH`, `COSMOS_FSDP_BACKWARD_PREFETCH` | `N` blocks (units with FG) | P1 |
| `COSMOS_RANK_CPU_CORES`, `COSMOS_WORKER_CPUS` | `N` cores per rank; `per_rank` | H1 |
| `COSMOS_LOADER_SHARING_STRATEGY` | `file_system` | SS |
| `COSMOS_UND_KV_PROBE` | `<n>`: capture and compare only, never serve from the cache | Y1 (check) |
| `TCMALLOC_LIB` | path of `libtcmalloc_minimal.so.4` if not Ubuntu's | A2 |
| `dataloader_train.dataloader.num_workers` + `dataloader_train.dataloader.datasets.<robodojo\|robotwin>.dataset.episode_streams` (config keys) | `8` + `20` (the recipes: `20` + `None`) | NS |

The launchers print the `COSMOS_*`, `CUDA_DEVICE_MAX_CONNECTIONS` and `TCMALLOC*` values a run starts with.

## Which recipes get what

- **RoboDojo and RoboTwin 2.0** (the RoboTwin experiment is a copy of the RoboDojo one, and its launcher sources the
  RoboDojo launcher): everything above, except that the RoboTwin experiment turns the und K/V cache (Y1) off. Its
  instruction is per episode (2,411 distinct prompts), so an 8 GB cache holds ~300 of them per rank and is rarely hit:
  0.73 s/it without it, 0.75 with it (Modal H100 x 4).
- **RoboCasa, with or without FRED**: every always-on patch and the `train.py` defaults (C32, FG, ES), but not the
  RoboDojo experiment's switches (G2, Y1, V2, A2). With FRED's self-distillation, which reads `net_ema`, E1 and EO
  turn themselves off. The RoboCasa cost table in the README was measured before these patches.
- L2 (uint8 decode) is in the RoboDojo loader, which the RoboTwin loader inherits; the RoboCasa loader is unchanged.

## Memory

After: ~63 GB allocated and ~76 GB reserved per H100 (80 GB) on the RoboDojo recipe, steady from about iter 4K to 60K.
What uses more memory than before:

| Source | Size | Why |
|---|---|---|
| Y1 und K/V tables | grows to ~7.5 GB per rank | one table per distinct prompt (~164 und rows × 147,456 B each). The RoboDojo prompt carries the window's idle-frame count, so there are 308 distinct prompts. A prompt that does not fit under `cache_frozen_und_kv_max_gb` is never stored: every step that draws it runs the full und forward on that rank while the other ranks wait. 8 GB holds all 308 |
| FG | +~2 GB | one more decoder block's weights unsharded at a time |
| AE7 CUDA graph pools | ~4.7 GB | the expert's graphs at their grown K/V capacities |

**Expandable segments (ES) are needed with Y1 and FG.** The cache grows over the first few thousand steps; with the
default allocator, freed blocks of the old sizes stay reserved but unusable. On SKT the RoboDojo recipe went out of
memory in backward at iter ~3,425 with 65 GB allocated and 12 GB reserved but unallocated (job 14689); with ES the same
run trained all 60K iterations (job 14701).

## Correctness

None of the default patches changes what is trained: each is bitwise, or the same computation checked numerically
(same-math), or touches only allocation, placement or logging. Each has a test, run on CPU unless marked GPU; the
patch's entry in [`UPSTREAM.md`](../../UPSTREAM.md) names it. The test files this branch adds or extends:

```bash
LD_LIBRARY_PATH= .venv/bin/python -m pytest $(git diff --name-only 6930cb8 -- 'cosmos_framework/**/*_test.py')
```

Tests that need a GPU skip without one: `fused_adam_test.py`, `test_joint_attention_kv_head_rows_match_per_head_attention`
and `test_cuda_graph_blocks_match_compiled_blocks` in `action_expert_test.py`, and the GPU case of
`wan2pt2_vae_channels_last_test.py` (which reports the low-bit difference of the channels-last latents).

Run-time checks: Y1 compares every newly captured prompt's K/V with the stored rows and raises on a mismatch; AE7
compares its graphs with the plain compile at the first step. A whole training run's gradients cannot be compared bit
for bit across code versions: FlashAttention-3's backward is not deterministic and the loader's batch order depends on
timing.

## Measuring a change

- Compare in the same job, alternating the arms (A B B A …), not across jobs: SKT nodes are shared and a single number
  moves by up to ~15 %. A switch above lets one job run both arms.
- Skip the first ~100 steps (compile, AOT build, the und K/V cache filling) and the logging steps: every 100th step
  runs the logging callbacks and every 5th a heavier one, so a profile of one step should avoid them (iter 1054 is
  clean).
- `iter_speed` prints the window mean. For a profile, the framework's Nsight Systems switch
  (`trainer.profiling.enable_nsys=True`, `utils/config.py` `Profiling`) under
  `nsys profile --capture-range=cudaProfilerApi`.

## Troubleshooting

| Symptom | First thing to try |
|---|---|
| Out of memory | check that `PYTORCH_ALLOC_CONF` is not overridden; then `COSMOS_FSDP_BLOCKS_PER_UNIT=1` (−2 GB), then a lower `cache_frozen_und_kv_max_gb` (slower: rarer prompts run the und forward) |
| Slower than expected on RoboDojo / RoboTwin | `cache_frozen_und_kv_max_gb` too small for the prompt count (a new dataset or prompt format changes it); too many loader workers for the node's CPUs |
| Y1 mismatch error | the und tower is not frozen, or a prompt's tokens changed between steps; `COSMOS_UND_KV_PROBE=<n>` checks without serving from the cache |
| Error or hang inside FSDP after a torch upgrade | `COSMOS_SKIP_UND_ALL_GATHER=0` (UG reaches into FSDP2's param group; checked against torch 2.10.0), then `COSMOS_FSDP_BLOCKS_PER_UNIT=1` |
| Error in the action expert's CUDA graphs | `COSMOS_AE_CUDA_GRAPHS=0`, then `COSMOS_AE_INTERLEAVE=0` |
| Need to rule the patches out | set every "Off" value above; the remaining always-on patches are bitwise or same-math |

## Tried and left off

- **P1** (explicit FSDP prefetch): no gain here, +0.7 – 0.8 % s/it and +2 – 2.5 GB; kept opt-in.
- **GI, TT** (`sys.setswitchinterval`, `torch.set_num_threads`): no effect on Modal; removed (`bedff87`).
- **NW** (8 loader workers per rank instead of 20): 0.79 → 0.68 s/it in the same SKT job, but withdrawn (`f5ea089`).
  Each worker streams one episode, so with fewer workers than a rank's 16 clips a batch holds adjacent windows of the
  same episode. Its 60K checkpoint scored RD_MINI Avg.-3 3.27 / 10.23 (SR / score) against 5.54 / 13.93 at 20
  workers. Keep the worker count at or above the per-rank batch, or set `episode_streams` (NS, opt-in).
- **Saving more activations instead of recomputing them** (a wider selective-checkpointing set): faster but more
  memory; not taken. The selective activation checkpointing set is upstream's.
- Not ported from cosmos-framework-opt: J1, E2, its RoboDojo launcher and ActionDiT port ([`UPSTREAM.md`](../../UPSTREAM.md)
  says why).
