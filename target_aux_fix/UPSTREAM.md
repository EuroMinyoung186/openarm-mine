# Upstream snapshot

This repository starts from a plain copy (no history) of the Cosmos3 training framework as extended by an action-expert
fork. This file is its provenance record and the list of what differs from that copy.

| | |
|---|---|
| base | NVIDIA Cosmos-Framework (Cosmos3) with the fork's additions: the RoboCasa / GR1 / LIBERO action datasets and experiment configs, the MoT action expert and the dit4dit action head |
| fork commit | `41121c559c6fed4be760c04678114be79c33acb1` (2026-09-11) |
| this repository | initial commit (2026-10-27): that tree with the local patches below and the Video-WAM files (last section) |

Left out of the fork's tree, none of it imported by the framework, the Video-WAM launchers or the package tests:
- The fork's experiment scaffolding: cluster job scripts, the per-experiment launchers and TOMLs other than the
  Base WAM (MoT) TOML, its closed-loop eval harness and eval records.
- Upstream parts Video-WAM does not use:
  - the separate vLLM / transformers packages (`packages/`);
  - demo inputs (`inputs/`);
  - docker and CI files; pre-commit, linter (ruff), type-checker and coverage configs;
  - `.gitattributes`: Git LFS rules for media files, of which this tree has none;
  - `sitecustomize.py`: Python imports it at startup when the repository root is on the path, but it does nothing
    unless `COSMOS_DL_FILE_SYSTEM_SHARING` (a DataLoader shared-memory switch) or `LOAD_TRACE_DIR` (a module-load
    tracer) is set, and nothing sets either;
  - agent skills (`.agents/`, `.claude/`);
  - the framework's own docs (`docs/` outside `docs/vwam/`), integration tests (`tests/`), and the examples for other
    recipes;
  - release notes and contribution notes.

The framework code under `cosmos_framework/` is complete.

## Policy

The framework stays in upstream form: recipes run through `python -m cosmos_framework.scripts.train
--sft-toml=<toml> -- <overrides>` exactly as upstream does. Our changes sit on top: the local patches and the
FRED components below (each marked in code), the Video-WAM launchers in `examples/`, and `vwam/`, `docs/vwam/`.
Everything else is upstream code.

## Local patches (re-apply after any re-sync with upstream)

- **P1** `cosmos_framework/checkpoint/dcp.py` `_replace_keys_with_ema_keys`: anchor the `net.` → `net_ema.`
  rename to the leading component. Upstream's `str.replace` also rewrites inner `ff.net.*` keys and
  breaks the strict EMA load (eval). Test: `cosmos_framework/checkpoint/dcp_ema_rename_test.py`.
- **P2** `cosmos_framework/model/generator/mot/unified_mot.py`: q/k → v dtype alignment inside
  `PackedAttentionMoT.forward`, active only within `wam_qk_dtype_align()` (the self-distillation teacher
  forward runs the fp32 EMA net under bf16 autocast). Outside that scope the code is unchanged and the
  framework's dtype check still fires. `WAM_QKV_DTYPE_CONTRACT_PATCHED` marks the patch.
- **P3** `cosmos_framework/model/generator/omni_mot_model.py` `denoise`: pass `loss_fred_sd` and
  `fred_sd_teacher_entropy` through the network-output whitelist, next to upstream's own
  `loss_action_dit4dit` pass-through. Without it the FRED self-distillation loss is dropped silently.
- **P4** `cosmos_framework/callbacks/wandb_log.py` `WandbCallback.on_training_step_end`: (a) aggregate `fred_sd_*`
  keys as well as `*loss*` ones (the FRED teacher entropy has no "loss" in its name and was silently dropped);
  (b) add a short `train/` section: `loss_video`, `loss_action` (the dit4dit head's loss when present),
  `fred_sd_loss`, `fred_sd_teacher_entropy`. Additive: every key upstream logged is still logged.
- **P5** `cosmos_framework/utils/wandb_util.py` `init_wandb`: an outer try makes every remaining init failure
  (network, DNS, timeout, an unexpected API error, a failed 403/401 recovery) non-fatal — fall back to
  `mode="offline"` under `path_local`, then to `mode="disabled"`. Upstream re-raised and stopped training at
  step 0.
- **P6** `cosmos_framework/scripts/action_policy_server_libero.py`: the action-only serving loop
  (`_integrate_action`, used by `--action-prefill-steps` and `--action-after-video-steps`) holds the padded action
  dims (`>= raw_action_dim`; RoboCasa: 12 of 64) at 0, at init and at every step, as training and the joint sampler
  do. Upstream's prefill loop drew noise on every dim and moved the padded ones with the expert's raw velocity,
  so each expert call saw 52 of 64 input dims off the training distribution. `--no-action-pad-zero` is refused.
  Scope: the MoT action expert (2026-10-27 decision). The dit4dit action head (`wam_action_head.py`) still noises all
  dims in training and serving alike and masks only its loss; changing it changes both sides for its checkpoints.

- **P7** internal defaults removed: `GR1LeRobotDataset` (`gr1_lerobot_dataset.py`) takes `root` without a default
  instead of defaulting to a site path. Every config already passes the root explicitly.

- **P8** `cosmos_framework/model/generator/action_expert/interp_init.py`: the module docstring cites Fast-WAM's paper
  and code for the warm start it ports. Documentation only.

- **P9** `cosmos_framework/utils/distributed.py` `init` and `cosmos_framework/data/generator/joint_dataloader.py`
  `RankPartitionedDataLoader`: DataLoader workers take back the CPUs their rank could use before `init()` pinned the
  rank to its GPU's NUMA-local CPUs (`restore_dataloader_worker_cpu_affinity`, run first as the `worker_init_fn`;
  `restore_worker_cpu_affinity=False` turns it off). init() keeps the set in the process it pinned, and the loader
  that process builds binds it into the `worker_init_fn`, so it reaches workers of any start method; a process forked
  from the rank does not use it. Upstream's workers inherit the pinning. On a 4-GPU share whose
  GPUs all sit on NUMA node 0, the 4 ranks and their 80 workers then all ran on that socket's 32 cores and their SMT
  siblings while the other socket stayed idle, and the CPU augmentation slowed the training threads themselves:
  1.21 s/it against 0.90 without augmentation, the main thread on a CPU 0.82 s per iteration against 0.56, with no
  wait for a CPU. The ranks keep their pinning, and the samples do not change. With the restore the workers moved
  partly to the other socket (1.09 s/it), but the scheduler still woke most of them next to the training threads.
  So `init()` also sets aside physical cores (both SMT siblings) on each rank's NUMA-local CPUs for its main and
  autograd threads: two per rank, one when fewer than four per rank share those CPUs, none below two, the core of
  CPU 0 left out, handed out in rank order so that no core goes to two ranks, the same choice in every rank of the
  node. Both this and the pinning find a rank's GPU in NVML by its PCI address (upstream took the local rank as NVML's
  index, which CUDA_VISIBLE_DEVICES can make wrong). The workers keep off every rank's set-aside cores, and
  iterating the loader moves the calling (main) thread onto its rank's once the workers and the pin-memory thread
  exist, so threads and processes started earlier keep their CPUs (`hold_training_threads`;
  `reserve_training_thread_cpus=False` turns it off). On the same share: 1.01 s/it, no worker ever on a training
  thread's SMT sibling, within the pod's CPU limit and on both sockets. Test:
  `cosmos_framework/data/generator/worker_cpu_affinity_test.py`.

- **P10** `cosmos_framework/utils/generator/fused_adam.py` `FusedAdam.step`: an empty local FSDP2 shard stays out of
  TransformerEngine's multi-tensor lists; its optimizer state is still created, so every rank's checkpoint keeps the
  same keys. A parameter with fewer rows than ranks leaves the trailing ranks an empty shard (the ActionDiT's 6-row
  modulation tables on rank 3 of 4). TransformerEngine's `multi_tensor_apply` books its launches per chunk, and an
  empty tensor takes a slot but no chunk: a parameter group that ends with one can leave the parameters before it
  without their update, silently (NVIDIA/TransformerEngine#3207), and an empty shard in the last of the 30 slots has
  the next tensor written out of bounds, an illegal memory access on that rank in the first optimizer step. Which rank
  hits either depends on the parameter order and the world size. TransformerEngine filters empty tensors out before
  the launch since #3212; the pinned 2.12 does not. Every non-empty shard is updated exactly as before.

- **P11** `cosmos_framework/scripts/action_policy_server_libero.py` and `model/generator/action_expert/network.py`:
  `/predict_batch` serves n requests as n `/predict` calls would. Upstream reused `--seed` for every item of every
  batch (every replan of every environment started from the same noise) and seeded one generator for a whole batch on
  the action-only paths. Now `_draw_seed` draws one seed per `/predict` call and one per batch item in item order, under
  the lock; the joint sampler gets them as its per-sample seed list (at `shift_video`, as `/predict`), and the
  prefill, after-video and dit4dit paths seed each item's action rows (`_seed_rows_noise`) and future latents
  (`_stamp_future_noise` takes one generator per vision item) from that item's seed, so an item's noise does not
  depend on the rest of the batch. A single request draws exactly what it drew before. A batch item's output is not
  bit-identical to a `/predict` with the same seed (the batched kernels run at another shape), and the dit4dit head's
  own action noise stays a global-RNG draw on both endpoints. `/info` says `predict_batch: true`, which the XPolicyLab
  adapter waits for before it batches. Test: `cosmos_framework/scripts/action_policy_server_predict_batch_test.py`.

- **P12** `cosmos_framework/checkpoint/dcp.py` `DistributedCheckpointer.save`: `torch.cuda.empty_cache()` before the
  save. The save's first collective (DCP's plan gather) sets up NCCL buffers outside the caching allocator; with
  training holding ~76 GB reserved on an 80 GB GPU, `cudaMalloc` failed and the save died with `NCCL Error 1:
  unhandled cuda error` (60k runs SKT 14859, 15137, 15300). With the call, 15316 and
  15318 saved at 15k / 30k / 45k / 60k. Allocator only: the values are the same.

- **P13** `cosmos_framework/scripts/action_policy_server_libero.py` `_predict_actions_after_video`: throughput patch AE2
  is off (`COSMOS_AE_INTERLEAVE=0`) for the joint sampler call of `--action-after-video-steps`, and the caller's value
  comes back after it. The after-video recorder replaces `net.action_dit.forward` and expects one call per backbone
  forward, but AE2's interleaved forward runs the expert's blocks between the backbone layers without calling
  `forward`, and its condition also holds in serving (one_way, `train_backbone` from the run's config, no
  `capture_sigma_future`, dropout 0, AE2 on by default): on a RoboDojo or RoboTwin checkpoint the recorder saw 0 calls
  and the first request failed on its call-count assert. The plain path is the same math (AE2 is bitwise); the joint
  sampler path is unchanged. Test: `scripts/action_policy_server_after_video_test.py`.

- **P14** `cosmos_framework/scripts/action_policy_server_libero.py` (`_resolve_video_chunk_length`, `_clip_num_frames`,
  `ActionServerArgs.video_chunk_length`, `_prep_policy_item`, `get_info`) and
  `data/generator/action/datasets/action_sft_dataset.py` (`get_action_robodojo_sft_dataset(video_chunk_length)`): a video
  clip longer than the action chunk. The factory passes `video_chunk_length` to the RoboDojo loader; the server builds
  each request's clip from the run's config.yaml (`video_chunk_length`, the action chunk when absent, as before) and
  reports it in `/info`; `--video-chunk-length` only checks it. Tests:
  `scripts/action_policy_server_video_chunk_test.py`, `action/datasets/robodojo_lerobot_options_test.py`.

- **P15** `cosmos_framework/model/generator/action_expert/config.py` (`visible_video_latents`, default None; one_way
  only), `kv_capture.py` (`KVCaptureMemoryState(hidden_index)`, `hidden_video_latent_index`) and `network.py`
  (`_new_capture`): the action's visibility window. A capture built with `hidden_index` compacts the vision tokens of
  the later latents out of every layer's gen K/V as it is written and recomputes the gen offsets; the backbone forward
  is untouched and the text stream is never dropped. Every one_way capture comes from `_new_capture`: the training
  forward, the interleaved forward of throughput patch AE2 (its `on_layer` consumer is handed each layer after the
  compaction) and `prefill_backbone_kv`, so training, the joint sampler and the action-only paths read the same window.
  Without the key every capture is the one of before. Test: `action_expert/visible_latents_test.py`.

- **P16** `cosmos_framework/model/generator/action_expert/config.py` (`num_backbone_layers`, `validate`),
  `kv_capture.py` (`KVCaptureMemoryState(layers)`) and `network.py` (`_new_capture`): a shallower ActionDiT. Fused blocks
  under a layer mapping read its first `num_layers` taps (identity: backbone layers 0 to n - 1), so `num_layers` may be
  below the tap count but never above it; `coupling="joint"` keeps the full depth (one block inside every backbone
  layer), and `num_layers` must be a positive int. The capture stores only the layers a block reads. With as many
  blocks as taps every mapping resolves and every capture stores as before. Tests: `action_expert/action_expert_test.py`,
  `action_expert/one_way_capture_sigma_test.py`, `action_expert/visible_latents_test.py`.

- **P17** `cosmos_framework/data/generator/action/datasets/action_sft_dataset.py`: the weighted training stream.
  `ActionSFTDataset` passes its dataset's `get_block_weights()` / `get_window_density()` through (None for a dataset
  without them); `ActionIterableShuffleDataset._stream_indices` streams each episode stream's shard through
  `critical_phase.epoch_block_indices`, which with both None is the plain stream index for index (the same permutation
  from seed + epoch, the same shards; `action_iterable_resume_test.py` and `action_episode_streams_test.py` pass
  unchanged), and otherwise streams each block floor(w) + Bernoulli(frac(w)) times, its windows drawn from the density,
  from the same seed (the resume salt included). `get_action_robodojo_sft_dataset` takes `critical_phase` and
  `task_balance`. Test: `action/critical_phase_test.py`.

## Throughput patches (from cosmos-framework-opt; re-apply after any re-sync with upstream)

Step-time patches ported from the cosmos-framework-opt repository (branch `opt/A2-tcmalloc`; each item's ID and
commit are in its commit message here). They are marked in code as "throughput patch <ID>". Result classes:
*bitwise* (same values), *same-math* (the same computation, floating-point accumulation order or kernel choice may
differ; accepted in the source repository after a numerical check), *allocator / placement only*. Every switch below
is read per step or at start-up; a switch that is a config key is set by the RoboDojo experiment
(`action_expert_robodojo_nano.py`) and off by default elsewhere. Tests named below run on CPU unless marked.
This list is the per-patch record for re-applying them; the overview (the patches by area, their effect on speed and
memory, every switch with its default and off value, and the measurements) is
[`docs/vwam/throughput.md`](./docs/vwam/throughput.md).

- **G3b** host reads before the VAE encode: `utils/host_values.py` (new) reads `image_size`, `conditioning_fps(_action)`,
  `raw_action_dim` and `text_token_ids` with one sync at the start of `training_step`; `omni_mot_model.py` (shift
  lookup, latent crop, FPS casts, all-conditioning checks), `diffusion/rectified_flow.py` (training timesteps drawn
  and shifted on the host), `sequence_packing/packers.py`, `sequence.py` (masks by `fill_`, pinned index copies,
  `to_cuda` through pinned memory), `callbacks/compile_tokenizer.py` + the Wan2.2 VAE (AOT packages loaded
  `run_single_threaded`). Bitwise. Tests: `utils/host_values_test.py`, `omni_mot_model_host_reads_test.py`.
- **G2** batched VAE encode: `model/generator/utils/batched_encode.py` (new), `omni_mot_model._encode_vision_x0_tokens`
  (training only), the Wan2.2 VAE's AOT dispatch keyed by batch and `compile_encode(batch_sizes=...)` (built after the
  batch-1 packages under `fork_rng`, so the global RNG the training noise is drawn from is unchanged). Switch
  `model.config.vae_encode_batch_size` (1 = per clip; RoboDojo 16). Same-math. Tests: `batched_encode_test.py`,
  `wan2pt2_vae_batched_aot_test.py`.
- **K1** VAE AOT package cache across runs (`wan2pt2_vae_4x16x16._aot_cache_dir`): opt-in `COSMOS_VAE_AOT_CACHE_DIR`;
  the key includes torch/CUDA, GPU capability and name, the host CPU ISA and this module's source. A hit draws the same
  probe RNG as a compile. Bitwise.
- **K3** `compile_tokenizer.py`: `compile_encode` runs under `cudnn.flags(benchmark=False)` (build-time calls only).
- **F1** `algorithm/loss/flow_matching.py`: same-shape items' loss in one batched computation. Same-math.
  Test: `flow_matching_test.py`.
- **N1** `omni_mot_model._batched_noising`: same-shape items noised in one batch (epsilon drawn per item). Bitwise.
  Test: `omni_mot_model_batched_noising_test.py`.
- **D4** `utils/generator/fused_adam.py` (via `dtensor_helper.local_shard`): DTensor local shards without `to_local()`.
  Bitwise.
  Test (GPU): `fused_adam_test.py`.
- **A2** `examples/_sft_launcher_common.sh`: `TCMALLOC=1` preloads `TCMALLOC_LIB` (default Ubuntu's
  `libtcmalloc_minimal.so.4`) into the ranks and their loader workers; `_vwam_robodojo.sh` defaults it to 1.
  Allocator only.
- **C32** `scripts/train.py`: `CUDA_DEVICE_MAX_CONNECTIONS=32` unless set. Same-math (hardware queue assignment).
- **C2** `checkpoint/dcp.py`: cached pinned host memory released after a synchronous save. Bitwise.
- **FC** `callbacks/grad_clip.py`: norm and clip on the FSDP local shards; `COSMOS_LOCAL_GRAD_CLIP=0` keeps the
  DTensor ops. Same-math (global norm within 1 fp32 ulp).
- **IS** `callbacks/iter_speed.py`: the window's loss reaches the host without a sync and its log line prints one
  window later; no EveryN barrier. Logging only.
- **E1** `utils/generator/dtensor_helper.py`: the EMA copies frozen parameters once and skips them afterwards
  (`skip_frozen`; off when FRED's self-distillation reads `net_ema`). Bitwise for training; the EMA's frozen part
  equals the frozen weights instead of drifting by ulps. Test: `dtensor_helper_test.py`.
- **EO** `omni_mot_model.on_before_zero_grad`: the EMA update on a side CUDA stream, waited for in `on_after_backward`,
  `state_dict`, `load_state_dict` and `ema_scope`; `COSMOS_EMA_SIDE_STREAM=0` keeps it on the current stream (always
  so with FRED's self-distillation). Bitwise.
- **W1** `mot/cosmos3_vfm_network.py`: the und (text) stream is detached when the und tower is frozen and the forward
  is plain or its memory only observes (`MemoryValue` / `MemoryState.observes_only` in `utils/memory.py`; the action
  expert's K/V capture in `action_expert/kv_capture.py` returns True). Same-math.
- **Y1** und K/V cache for a frozen und tower: `mot/und_kv_cache.py` (new), `unified_mot.py`
  (`PackedAttentionMoT._forward_cached_und_kv`, the decoder layer's `capture_und_kv` / `cached_und_kv`,
  `_impl_forward`), `mot/attention.py` (causal pass skipped on cached forwards), `cosmos3_vfm_network._begin_und_kv_cache`,
  `PackedSequence.und_token_ids`. Switch `model.config.cache_frozen_und_kv` (RoboDojo on),
  `cache_frozen_und_kv_max_gb` (2.0); `COSMOS_UND_KV_PROBE=<n>` captures and compares only. Every capture forward
  compares rows of prompts already stored and a mismatch raises at the next report. Same-math. Tests:
  `und_kv_cache_test.py`, `und_kv_cache_layer_test.py`.
- **UG** `mot/und_all_gather.py`: a training forward cached on every rank all-gathers the gen tower only (only the
  step's first forward with grad); `COSMOS_SKIP_UND_ALL_GATHER=0` gathers both towers. Reaches into FSDP2's param
  group: re-check after a torch upgrade (checked against 2.10.0). Bitwise. The ranks agree on it through a gloo
  all-reduce that only forwards observing the und K/V join; `coupling='joint'` hands ranks with and without action
  rows different memories, so `set_up_model` rejects it with the cache or `COSMOS_UND_KV_PROBE`.
- **SG** `mot/modeling_utils.embed_timestep_runs`, `sequence_packing/modality.py` (runs built in `to_cuda`),
  `cosmos3_vfm_network._scaled_timestep_runs`: each run of equal timesteps embedded once (>= 640 noisy tokens);
  `COSMOS_TIMESTEP_RUNS=0` embeds every token. Same-math. Test: `timestep_runs_test.py`.
- **SV** `mot/batched_glue.py` (switch), `cosmos3_vfm_network.py` (timestep scatter index built on the host,
  unpatchify and unpack_action on a batch view), `omni_mot_model._normalize_uint8_videos_batched`;
  `COSMOS_BATCHED_GLUE=0` restores the loops. Bitwise. Test: `batched_glue_test.py`.
- **RP** `omni_mot_model.training_step`: the root FSDP unit's all-gather issued before the VAE encode;
  `COSMOS_PREFETCH_ROOT_ALL_GATHER=0` leaves it to the pre-forward. Bitwise.
- **HS** per-step host syncs: text tokens in the prefetch, `callbacks/skip_nan_step.py` (flag on the device),
  `callbacks/wandb_log.py` (non-finite loss logged one step later; P4 untouched), `callbacks/sigma_loss_analysis.py`
  (cache on the device), zero losses without a host copy. Bitwise.
- **V2** `action_expert_robodojo_nano.py`: `trainer.cudnn.benchmark=False`, so cuDNN picks conv plans by heuristic and
  a clip's VAE latents are the same in every process. Changes which (equally valid) cuDNN plan runs.

- **HM** `trainer/__init__.py` + `host_values.mirror`: the device tensors under `OmniMoTModel.HOST_PREFETCH_KEYS` are
  registered with their CPU sources' values before the step, so the G3b prefetch (and the deferred colour jitter's
  factors / tiles / sizes, `color_jitter.apply_deferred_color_jitter`) read no device value. Bitwise.
- **JG** `data/generator/action/color_jitter.py`: the jitter's gray weights cached per device (no host-to-device copy
  per canvas tile). Bitwise.
- **TF** `mot/modeling_utils.TimestepEmbedder.timestep_embedding`: sinusoid frequencies cached per device after the
  same CPU computation. Bitwise. (SG's backward also passes `unsafe=True` to `segment_reduce`: no validation sync.)
- **AE1** `action_expert/packing.py`: the stripped backbone pack and the expert batch planned on the host from the
  CPU indexes `to_cuda` keeps (`ModalityData.host_sequence_indexes`, `PackedSequence.host_text_indexes`) and the
  registered noisy-frame values; `sequence_packing/runtime.py` builds the pack metadata on the host and checks the
  und indexes from their registered values. Bitwise. Test: `action_expert_test.test_strip_action_tokens_plans_from_host_indexes`.
- **AE2** `action_expert/network._forward_interleaved` (+ `KVCaptureMemoryState(on_layer=...)`,
  `ActionDiT.seq_meta` / `layer_kv`): each expert block runs right after its backbone layer. One_way training forward
  only (train_backbone, no capture_sigma_future, dropout 0, non-decreasing layer mapping); `COSMOS_AE_INTERLEAVE=0`
  runs the expert after the backbone. Bitwise.
- **AE5** `action_expert/attention.action_joint_attention`: GQA as MHA over the KV heads (query heads as rows).
  Same-math (forward bit-identical). Test (GPU): `test_joint_attention_kv_head_rows_match_per_head_attention`.
- **AE7** `action_expert/cuda_graphs.py` (new): in the AE2 forward with grad, the expert blocks replay as CUDA graphs on
  K/V zero-padded to grown capacities, checked once against the plain compile at the first step;
  `COSMOS_AE_CUDA_GRAPHS=0` turns them off. Same-math: the padded K/V raise `max_seqlen`, which can change FA3's
  split heuristics once the capacities grow past the first step's check. Test (GPU): `test_cuda_graph_blocks_match_compiled_blocks`.
- **U1** `utils/generator/parallelism.fsdp_mesh` (from the source's upstream): `fully_shard` gets the 1-D `dp_shard`
  mesh for pure FSDP (decoder blocks and root) instead of the 2-D `dp_mesh` with its singleton replicate axis, which
  put every unit on FSDP2's HSDP path (a one-rank all-reduce per unit per step) and made the grads 2-D DTensors, so
  FC's local-shard grad clip never engaged. `COSMOS_FSDP_1D_MESH=0` keeps the 2-D mesh (read at wrap time). Bitwise
  by itself (FC then applies: same-math); the grad-norm log key becomes `clip_grad_norm/<modality>/dp_shard`.
  Test: `parallelism_test.py`.
- **NF** `callbacks/grad_clip.py` (from the source's upstream): with `force_finite`, the global norm is measured first
  and the grads are sanitized (and re-measured) only when it is non-finite, instead of one `nan_to_num` per gradient
  every step. One scalar read after SkipNaNStep's. Bitwise. Test: `grad_clip_test.py`.
- **PS** `utils/generator/param_slots.py` (new): each parameter's owner and attribute found once; the grad clip, the
  EMA update (`dtensor_helper`), `cosmos3_vfm_network._und_tower_frozen` and the AE7 graph runner read
  `owner._parameters[name]` instead of walking the module tree every step. Bitwise. Test: `param_slots_test.py`.
- **TJ** `data/generator/action/color_jitter._jitter_tiles_batched`: the deferred (GPU) jitter runs each element-wise op
  once per group of equal-shape tiles with the same active ops, the clip factors as float32 operands; each tile's
  contrast mean is still reduced on its own, and `pow` keeps the scalar form for the exponents `pow_` special-cases.
  `COSMOS_BATCHED_TILE_JITTER=0` jitters tile by tile. Same-math: the loop's tile is a permuted (non-contiguous) view
  and the batch a contiguous stack, so a tile's contrast mean can differ by 1 ulp (CPU, a 17 x 3 x 160 x 320 top tile);
  no uint8 output pixel differed over 83.5M random pixels, though one on a rounding boundary can move a level.
  Test: `color_jitter_test.test_batched_tiles_equal_tile_by_tile`.
- **HB** `utils/host_values.to_device_many`, `PackedSequence.to_cuda` / `ModalityData.to_cuda`: the packed sequence's
  host tensors (with its modalities') go in one pinned copy, each a view at a 64-byte aligned offset of the device
  buffer; `COSMOS_BATCHED_H2D=0` copies one by one. Bitwise. Tests: `host_values_test.py`,
  `sequence_packing/to_cuda_batched_test.py`.
- **U4** `tokenizers/wan2pt2_vae_4x16x16.py` (upstream's `enable_channels_last_encoder`): the Wan2.2 VAE encoder's conv
  weights, causal caches and attention output channels-last, chunk inputs and caches normalized to that layout at
  dispatch (`WanVAE_.encode_memory_format`), AOT packages exported with channels-last inputs; the K1 cache key hashes
  parameter strides and the layout. The decoder is unchanged. `COSMOS_VAE_CHANNELS_LAST=0` keeps the standard layout
  (read when the VAE is built). Same-math: latents may differ in low bits. Test: `wan2pt2_vae_channels_last_test.py`
  (the GPU case reports the difference).
- **L2** `data/generator/action/datasets/video_decode.py` (new, from the source) and `RoboDojoLeRobotDataset`
  (`_decode_canvas_views`, `_decode_views_uint8`, `_fit_tile`): the views are decoded as uint8 (lerobot's torchcodec
  logic; PyAV's float frames converted back exactly) and resized one frame at a time, so no native-resolution float32
  clip (~63 MB per camera, a fresh mmap each) is allocated in the workers. `_decode_views` still returns float frames
  and a replaced one is used as before. `COSMOS_UINT8_VIDEO_DECODE=0` decodes float. Bitwise. Tests:
  `video_decode_test.py`, `robodojo_lerobot_dataset_test.test_uint8_decode_builds_the_same_canvas` (real mp4s).
- **SS** `data/generator/joint_dataloader.RankPartitionedDataLoader` (opt-in, for measurement):
  `COSMOS_LOADER_SHARING_STRATEGY=file_system` sets torch's multiprocessing sharing strategy before the workers
  start, so the pin-memory thread rebuilds each worker tensor from a named shared-memory file instead of a file
  descriptor fetched over a socket with an HMAC handshake (the source's S1 found no gain on its own workload). Unset
  keeps the default. Transport only, bitwise.
- **H1** `utils/distributed.py` (`_isolate_rank_cpus_h1`, the source's rank placement), opt-in instead of local patch
  P9: `COSMOS_RANK_CPU_CORES=N` (N > 0) pins each whole rank process at init (all its threads) to N physical cores
  of the allocation (GPU-local first, in local-rank order, disjoint) and its forked children (loader workers) via
  `os.register_at_fork` to the cores no rank took; `COSMOS_WORKER_CPUS=per_rank` splits those into equal disjoint
  per-rank shares filled from each rank's GPU NUMA node first. Unset: P9 as before. Every rank logs one
  `CPU placement (...)` line (GPU NUMA node, rank CPUs, worker CPUs) in either mode. Placement only.
  Test: `utils/rank_cpu_placement_test.py`. (Without NVML's CPU affinity, as in Modal's sandbox, a GPU's local CPUs
  come from its sysfs NUMA node.)
- **AP** `action_expert/packing.py` (local, not from the source): `build_action_expert_batch` / `strip_action_tokens`
  plan the expert pack on the host in numpy instead of torch CPU ops (row masks, keep/new-position maps,
  `_tokens_per_range`), the same int64 values. On Modal H100x4 those few-hundred-element torch CPU ops took ~30 ms
  each (~130 ms per step between the VAE launch and the first all-gather); after AP the host reaches the first
  decoder layer ~38 ms into the step, before the VAE encode ends. Bitwise. Test: `packing_host_plan_test.py`.
- **NW** (withdrawn; the recipe is back at 20 workers) RoboDojo experiment (`action_expert_robodojo_nano.py`, local):
  8 loader workers per rank instead of 20 ran 0.79 -> 0.68 s/it in the same SKT job, but it changes the samples, not
  only their timing. `ActionIterableShuffleDataset` gives each worker one episode stream, and the loader takes a
  rank's 16 clips per step round-robin over its workers: with 8 workers each step holds two adjacent windows of 8
  episodes instead of one window of 16. The 60k run with 8 workers (SKT 14701) scored put_bottles 54 % and RD_MINI
  Avg.-3 3.27 / 10.23 (SR / score, seed 0); with 20 workers (SKT 15318) 76 % and 5.54 / 13.93 (mean of two eval
  runs), against 4.70 / 14.49 for the reference checkpoint. Keep the worker count at or above the per-rank batch.
- **NS** (opt-in, off by default) `action_sft_dataset.ActionIterableShuffleDataset(episode_streams=S)`, a keyword of
  `get_action_robodojo_sft_dataset` / `get_action_robotwin_sft_dataset` (local): the rank's episodes are sharded over
  S streams exactly as S workers would shard them, and the loader's round-robin over its workers yields the
  round-robin over the streams: position i of a rank's sample sequence is the `i // S`-th window of stream `i % S`,
  and worker w yields the positions `i % num_workers == w`, skipping the other workers' windows by index only. Unset
  (`None`, the recipes' value), each worker is one stream, as before. On with
  `dataloader_train.dataloader.num_workers=8` and `dataloader_train.dataloader.datasets.robodojo.dataset.episode_streams=20`
  (`.robotwin.` for RoboTwin): the samples of 20 workers in the same order, 0.72 -> 0.675 s/it over a full 60k run
  (SKT 15318 vs 15316, same node for most of it). Not the same values as 20 workers: each sample meets another
  worker's RNG, so the augmentation and caption-dropout draws differ (40 steps with `in_order=True`: samples 100 %
  equal, loss within 0.2 - 2 %). RD_MINI (seed 0, two eval runs each, one training run each): Avg.-3 4.67 / 13.08
  (SR / score) against 5.54 / 13.93 with 20 workers and 4.70 / 14.49 for the reference checkpoint; put_bottles 68 / 74 %
  against 76 / 74 %. The score is ~0.85 lower in both eval runs, which one training run per arm cannot settle, so the
  recipes keep 20 workers. 15316 was preempted once and resumed from its 15k checkpoint, after which a resume streams a
  fresh order (VWAM_RESUME_ITER). Test: `action_episode_streams_test.py`.
- **ET** `omni_mot_model.py` (local): the encode time logged every 100 steps is timed with CUDA events and read one
  logging step later (`_log_finished_enc_time`), only when a wandb run logs, instead of a `Timer` that synchronised
  the device on the logging step (~100 ms on SKT 4 x H100). Logging only. Test: `omni_mot_model_enc_time_test.py`.
- **P1** (the source's ID; not local patch P1 above) `mot/parallelize_unified_mot.set_block_prefetch`, called from
  `omni_mot_model.set_up_model`: `COSMOS_FSDP_FORWARD_PREFETCH=N` / `COSMOS_FSDP_BACKWARD_PREFETCH=N` make each
  decoder block of the trained net prefetch the next / previous N blocks' all-gathers. Unset or 0 keeps FSDP2's
  default for that pass. Each depth holds one more unsharded block. Issue timing only (all-gather values,
  reduce-scatter inputs and order unchanged), bitwise. UG's tower switch runs before layer 0 while every block is
  sharded, so prefetched gathers follow the step's choice. Test: `mot/block_prefetch_test.py`.
- **FG** `mot/parallelize_unified_mot.apply_fsdp`: `COSMOS_FSDP_BLOCKS_PER_UNIT=N` (read when the model is wrapped;
  unset or 1 wraps each block alone) `fully_shard`s each run of N consecutive decoder blocks as one FSDP2 unit: one
  all-gather before the first block's forward, one reshard after the last block's, one reduce-scatter after the
  first block's backward -- fewer, larger collectives and less per-unit post-backward host work, for one more
  block's unsharded weights at a time. The same per-parameter shards; the source checked that the reduce-scatter of
  a 2-block unit gives the same bits as two 1-block ones (Nano block shapes), bitwise. UG switches each unit's param
  group once (its second block finds it switched); P1's depths count units. A block's `reasoner_forward` (AR text
  generation, not training) gathers and reshards its whole unit per call. The source's `ddp_sync_grad` change is
  not needed: this repository's leaves FSDP's all-reduce flags alone. The source's GC1 fix (AE7 capture cycle) is
  already here as 964131e. Test: `mot/block_prefetch_test.py` (unit grouping, unit prefetch lists, and bitwise
  gradients of 2 blocks per unit against 1). On by default at 2 (`scripts/train.py` sets it unless the environment
  does; `COSMOS_FSDP_BLOCKS_PER_UNIT=1` turns it off): Modal 4 x H100 RoboDojo recipe, same-container ABBA of 3
  pairs, -2.5 % s/it (every pair faster), +2 GB reserved (peak 75.4 GB nvidia-smi).
- **ES** `scripts/train.py`: sets `PYTORCH_ALLOC_CONF=expandable_segments:True` unless the environment already sets
  `PYTORCH_ALLOC_CONF` or `PYTORCH_CUDA_ALLOC_CONF`. The und K/V cache (Y1) grows over training (to ~7.5 GB at the
  RoboDojo recipe's 308 prompts) and FG holds larger units; with the default allocator the RoboDojo recipe on SKT
  4 x H100 (c3rd knobs, FG on) went out of memory in backward at iter ~3,425 with 65 GB allocated and 12 GB reserved
  but unallocated. With expandable segments the same run trained 60k iterations (checkpoints at 15k / 30k / 45k /
  60k) at 0.695 s/it mean, about 63 GB allocated and 76 GB reserved. Allocator only: the values are the same. `examples/_sft_launcher_common.sh` exports the same default before Python starts: set only in
  `train.py`, it can be read too late (RoboTwin 2.0 on Modal went out of memory at iter ~110 with 12 GB reserved but
  unallocated, the fragmentation pattern of the default allocator).

Not ported: **J1** (in-place colour jitter of the
upstream torchvision-style loader jitter) -- the RoboDojo loader's InternW0 jitter is this repository's own and the
recipe runs it on the GPU (`image_color_jitter_on_gpu`); **E2** (frozen und tower stored in bf16) -- `net` is already
stored in bf16 here; the source's RoboDojo launcher and TOML -- this repository has its own; the source's ActionDiT
port and its fixes (AE0) -- this repository has its own expert (only the observe-only capture hook, under W1, is
taken); the InternW0 jitter / hue on the GPU -- this repository has `image_color_jitter_on_gpu` /
`image_aug_hue_on_gpu`.

## Upstream behaviour worth knowing

- `cosmos_framework/data/generator/action/datasets/droid_lerobot_dataset.py` keeps upstream's own cluster paths as
  defaults, exactly as in the public upstream repository. DROID is not used here, so they are left unchanged.

- Resuming a run does not restore the data stream: every dataloader worker restarts from the first permutation of
  the shuffle blocks (`cosmos_framework/data/generator/action/datasets/action_sft_dataset.py`), with the same
  augmentation draws, so a resumed run sees the start of its stream again. Under the Video-WAM launchers
  (`examples/_vwam_robocasa.sh`, `examples/_vwam_robodojo.sh`) a resumed launch gets another permutation and other
  augmentation draws instead (`VWAM_RESUME_ITER`, see Additions); other routes keep the upstream behaviour.

## Additions

- FRED self-distillation, `cosmos_framework/model/generator/action_expert/`:
  - `fred_selfdistill.py` (+ `_test.py`): student heads (parameters), fp32 teacher heads (buffers), center,
    head EMA, grad-accumulation aware.
  - `config.py`: `fred_sd_*` knobs and their validation. `network.py`: the student's sigma=1 taps, the net_ema
    teacher forward (`_fred_plain_forward` escape, bf16 autocast inside the P2 scope, FSDP reshard sweep), the SD
    loss. `model.py`: per-step context staging (x0; the SD pair's eps, drawn apart from the flow-matching noise by a
    generator of its own, as in FRED; net_ema), the fresh-start net → net_ema copy,
    `gamma * L_sd` in the total.
  - `configs/base/experiment/action/posttrain_config/action_expert_robocasa_gr00t_nano.py`: the `fred_sd_*` and
    `dropout` keys at their defaults (off), so hydra overrides compose; `fred_sd_student` in `lr_multipliers`
    (x5, like the action head).
- FRED's training augmentation, `cosmos_framework/data/generator/action/`:
  - `image_aug.py` (+ `_test.py`): FRED's clip-level augmentation (parameter draw, train and serving transforms).
  - `datasets/robocasa_gr00t_lerobot_dataset.py` (+ `_test.py`): the `image_aug` option. It is off by default, and
    the default path is unchanged (same frames, same RNG draws).
  - `datasets/action_sft_dataset.py`: the option passed through.
  - `action_expert_robocasa_gr00t_nano.py`: the key at its default, so the override composes.
  - `vwam/eval/serve_fred_policy.py`: an augmented run's checkpoints are served with the centred crop.
  - Hue on the GPU (`image_aug_hue_on_gpu`; off in code, on in both recipes): torchvision's tensor `adjust_hue` takes about 17 times the
    time of each other photometric step, and it is half of a sample's CPU in the loader (272 ms per sample with it,
    129 ms without, one thread on a 4 x H200 node's CPU). With the switch on, the dataset stops before the hue step
    and passes the clip's factor, and `ActionExpertMoTModel` applies it on the GPU to the composed, resized frames
    before encoding (`image_aug.apply_deferred_hue`). One switch (`model.config.action_expert.image_aug_hue_on_gpu`)
    sets both sides; a training batch whose factors are missing, or present with the switch off, fails.
- RoboCasa video decoding, `cosmos_framework/data/generator/action/datasets/`: on the streaming path
  (`iterable_shuffle=True`, which every RoboCasa recipe uses) `robocasa_gr00t_lerobot_dataset.py` decodes each
  episode's three videos once and cuts the windows from memory (`decode_episode_once`, set by `action_sft_dataset.py`).
  The fork seeked per window, and these mp4s have one keyframe per episode, so every window decoded from the first
  frame: 351 frames for the 27 it uses. Same decoder and frame selection, so the frames are bit-identical (the
  `_test.py` checks it against LeRobot's seek on real mp4s). Each worker holds one episode, 162 MiB on average. The
  map-style path is unchanged.
- `examples/_sft_launcher_common.sh`: its error messages point to the README's download section instead of the
  left-out docs.
- Resume salt (`VWAM_RESUME_ITER`): `examples/_vwam_robocasa.sh` and `examples/_vwam_robodojo.sh` (RoboDojo and
  RoboTwin 2.0) export the iteration of the checkpoint a launch resumes from (0 on a fresh start), and
  `ActionIterableShuffleDataset` salts its episode permutation with it and reseeds its loader workers' RNG (the
  augmentation draws). 0 or unset streams exactly as before (+ `action_iterable_resume_test.py`).
- Latent-path fixes, none on the recipes' path (RoboCasa batches always carry actions, the recipes use
  `action_io='domain_aware'` and no dit4dit): the `capture_sigma_future` forward runs on every rank, also one without
  action rows, so FSDP collectives stay in step (`network.py`); `action_io='shared_linear'` initializes its two
  linears (`action_dit.py`); the dit4dit loss mask indexes `raw_action_dim` by action sample (`network.py`); the
  `timestep_range == 1` assert covers `capture_sigma_future` and FRED as well as dit4dit (`model.py`).
- `cosmos_framework/scripts/train.py`: with FRED on, `fred_sd_grad_accum` must equal `trainer.grad_accum_iter`;
  `optimizer.keys_to_select` lists `fred_sd_student` by default (nothing matches with FRED off).
- `action_expert/action_dit.py`: `ActionExpertConfig.dropout` in the MoT action expert blocks. Default 0 builds
  no dropout module, so the upstream path runs unchanged.
- `action_expert/wam_action_head.py` (dit4dit coupling only): the `logitnormal` train-time schedule for the
  Cosmos3 action head, and its UniPC sampler on the MoT serving grid (+ `wam_head_unipc_test.py`).
- `action_expert/config.py` + `network.py`: `capture_grad` (off by default). With `capture_sigma_future`, the sigma = 1
  extraction forward runs with grad and its capture stays in the graph, so the action loss also reaches the backbone
  through that K/V; off, it runs under no_grad and is detached as before. The RoboCasa, GR1 and LIBERO action-expert
  experiment configs list the key at its default so the override composes (+ `one_way_capture_sigma_test.py`).
- `scripts/action_policy_server_libero.py`: the sampler grids follow the checkpoint's training shift (the video's
  waver shift of its resolution bucket; the action-only loops, the action's own) instead of a fixed 5.0; `--shift`
  pins every grid as before, `--action-shift` the action-only ones.
- `scripts/action_policy_server_libero.py`: `--action-after-video-steps` (video V steps on the joint sampler, then
  the action alone on the last video forward's K/V; no ActionDiT during the video steps) and `--action-solver
  {euler,unipc}` for the action-only loop. For decoupled-schedule checkpoints only.
- RoboDojo and RoboTwin 2.0 training data, `cosmos_framework/data/generator/action/` (ported from the earlier Cosmos3
  RoboDojo and RoboTwin runs, without their later sampling and future-video options):
  - `datasets/robodojo_lerobot_dataset.py` (+ `_test.py`): the RoboDojo LeRobot v3.0 loader: 14-D joint actions (or
    the 16-D end-effector export), the `t320` T stack of the three views, the joint-state prefix, a task subset,
    InternW0-Delta's colour jitter (`image_color_jitter`, `image_color_jitter_on_gpu`), and FRED's augmentation
    (`image_aug`, `image_aug_hue_on_gpu`) as in the RoboCasa loader. The loader refuses the two augmentations together.
    It clamps every frame query to its video file's last frame: the public exports have episodes whose video is one
    or two frames short, and LeRobot's decode fails on the rows past a file's end; those rows repeat the last frame,
    every other row decodes as before.
  - `datasets/robotwin_lerobot_dataset.py`: the RoboDojo loader with RoboTwin's domain (`aloha_agilex`) and stats.
  - `normalizer_stats/robodojo_lerobot_{,state_}stats.json`, `robodojo_ee_lerobot_{,state_}stats.json`,
    `robotwin_lerobot_{,state_}stats.json`: the `action` and `observation.state` blocks of each export's
    `meta/stats.json`.
  - `domain_utils.py`: the `robodojo` embodiment (domain 22, 14-D actions); the `aloha_agilex` comment names the
    RoboTwin loader.
  - `datasets/action_sft_dataset.py`: `get_action_robodojo_sft_dataset`, `get_action_robotwin_sft_dataset` and their
    `_wrap_action_sft`.
  - `color_jitter.py` (+ `_test.py`): InternW0-Delta's colour jitter and its deferred form, applied by the model per
    tile of the composed canvas. `robotwin_layout_test.py`: the `t320` canvas is a bucket; domains; stats shapes.
- The deferred colour jitter, `cosmos_framework/model/generator/action_expert/`: `config.py`
  `ActionExpertConfig.image_color_jitter_on_gpu` (off in the dataclass; the RoboDojo and RoboTwin experiments turn it on
  with the colour jitter, see below); `model.py` `_normalize_video_databatch_inplace` runs
  `apply_deferred_color_jitter` after the deferred hue. Each step reads its own switch and batch keys, so either runs
  alone, and with both switches off the path is unchanged.
- RoboDojo and RoboTwin experiments, `cosmos_framework/configs/base/`: `action_expert_robodojo_nano.py` and
  `action_expert_robotwin_nano.py` (a copy with RoboTwin's dataset) in `experiment/action/posttrain_config/`,
  registered in `config.py`. The model block of `action_expert_robocasa_gr00t_nano.py` with the ActionDiT from scratch
  and no FRED self-distillation keys; the dataset driven by `ROBODOJO_*` / `ROBOTWIN_*` variables, `*_IMAGE_AUG`
  picking the augmentation. Each experiment turns on the GPU switch of the augmentation it picks (`image_aug_on_gpu`):
  `moderate_allview`'s hue step on any canvas, the colour jitter on the recipe canvas only (`stretch`, `t320` at 256,
  which reaches the model unscaled and unpadded as the per-tile jitter needs), so a run of the TOML without the
  launcher trains as the launcher's arm does; `=False` keeps the step in the loader workers. On 4 x A100 with 12 vCPUs
  per GPU and without P9, the RoboDojo recipe with the colour jitter trained at 2.95 s/it with the jitter on the GPU
  against 5.42 in the workers (150 iterations, same loss).
- Video-WAM: `examples/_vwam_robocasa.sh` (the Base WAM (MoT) and Base WAM + FRED arms and their knobs, as override
  sets on the Base WAM (MoT) TOML), run by `examples/launch_vwam_robocasa.sh`; `examples/_vwam_robodojo.sh` (the
  Base WAM (MoT) arm on RoboDojo) and `examples/_vwam_robotwin.sh` (RoboTwin's data facts on that body), run by
  `examples/launch_vwam_robodojo.sh` / `launch_vwam_robotwin.sh`, with their TOMLs
  `action_expert_robodojo_h32_latent2_sharedsched_4gpu_b64_60k.toml` and
  `action_expert_robotwin_h48_latent2_sharedsched_4gpu_b64_60k.toml`; `vwam/train.sh` + `vwam/configs/` (one config
  file per recipe; `recipe.benchmark` picks the launcher and the dataset root);
  `vwam/eval/` (EMA eval-minimal export, the FRED-eval policy server, the all-task and
  per-task eval scripts, the task list); `docs/vwam/`; `README.md`, which replaces upstream's; `uv-safe.sh`.
- RoboDojo and RoboTwin 2.0 eval, `vwam/eval/`:
  - `xpl/Cosmos3/`: the XPolicyLab adapter, an XPolicyLab policy directory linked into the benchmark checkout.
    `model.py` is an HTTP client of `scripts/action_policy_server_libero.py`, for one environment or several
    (RoboDojo's batched calls, one `/predict` per env or one `/predict_batch`; RoboTwin's workers, each client's
    observation kept apart; `model_batch_test.py`); `cosmos3_io.py` (+ `_test.py`) builds the `t320` canvas and the
    serving crop in numpy; `deploy.py` is XPolicyLab's `demo_policy` episode loop, unchanged (Apache-2.0); `eval.sh`, its
    two setup scripts and `deploy.yml` follow that policy's.
  - `eval_robodojo.sh`, `eval_robodojo_task.sh`, `eval_robotwin.sh`, `eval_robotwin_task.sh` and their shared
    `_xpl_task_common.sh`: the all-task and per-task scripts (one policy server per task, the provenance record,
    several environments per GPU: RoboDojo's `NUM_ENVS`, RoboTwin's `WORKERS`, and the out-of-memory, CUDA-error and
    stall watchdogs).
  - `tasks_robodojo_compact.txt` (28 tasks), `tasks_robodojo_full.txt` (the 42 tasks and 12 `_random` variants),
    `tasks_robotwin.txt` (50 tasks).
  - `summarize_results.py` (+ `_test.py`): RoboDojo's own summarizer over the output dir, and the RoboTwin success
    rates.
- Options on the RoboDojo arm (`docs/vwam/recipes.md`, "Options on the RoboDojo arm"): knobs of
  `examples/_vwam_robodojo.sh` and `recipe` keys of `vwam/train.sh`, each off by default; with every option off the
  launchers print the same runs (`vwam/train_test.py`).
  - Longer future video: `robodojo_lerobot_dataset.py` `video_chunk_length` and `clip_frame_indices`;
    `action_expert_robodojo_nano.py` reads `ROBODOJO_VIDEO_CHUNK_LENGTH`; knob `VWAM_VIDEO_CHUNK_LENGTH` (RoboDojo
    only); local patch P14.
  - Action visibility window: `visible_video_latents` listed at None in `action_expert_robodojo_nano.py`; knob
    `VWAM_ACTION_VISIBLE_LATENTS` (RoboDojo and RoboTwin 2.0); local patch P15.
  - Shallower ActionDiT: knob `VWAM_ACTION_LAYERS` (RoboDojo and RoboTwin 2.0); local patch P16.
  - Critical-phase and task-balanced sampling: `data/generator/action/critical_phase.py` (+ `_test.py`): the gripper
    transition detector, the window density, the task weights and the per-epoch index stream;
    `RoboDojoLeRobotDataset` `critical_phase` / `task_balance` (`_init_sampling_weights`, `get_window_density`,
    `get_block_weights`; + `datasets/robodojo_lerobot_options_test.py`); `action_expert_robodojo_nano.py` reads
    `ROBODOJO_CRITICAL_PHASE` / `ROBODOJO_TASK_BALANCE`; knobs `VWAM_CRITICAL_PHASE_SAMPLING`, `VWAM_TASK_BALANCE`
    (RoboDojo only); local patch P17.
  - The training seed: knob `VWAM_SEED` (`trainer.seed` and the dataset's `episode_shuffle_seed`, set only when they
    differ from 42).
  - `vwam/configs/release_2026_11_robodojo.yaml`: the RoboDojo Base WAM (MoT) with every option above,
    `VWAM_ACTION_SCHEDULE=independent` and `VWAM_DETACH_KV=1`.
  - `vwam/configs/release_2026_11_no_long_video_robodojo.yaml` (this branch's recipe): the same without the longer
    future video and its visibility window, so the clip is the reference's 9 frames, read whole.

## venv

`pyproject.toml` / `uv.lock`: Python 3.13, torch 2.10.0+cu128, NCCL 2.27.5. Build it with

    C3_UV_ALLOW_MUTATE=1 ./uv-safe.sh sync --all-extras --group=cu128-train

and use `./uv-safe.sh` instead of bare `uv` here. Upstream's setup instructions say `--group=cu130-train`; on a
CUDA 12 driver stack that replaces the
CUDA backend: imports still work, and every GPU job dies on NCCL 2.28.9.
