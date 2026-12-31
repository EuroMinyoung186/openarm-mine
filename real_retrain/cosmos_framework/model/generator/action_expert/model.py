# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""OmniMoT model variant that trains an external ActionDiT over a frozen
cosmos3 backbone (option B).

Differences from ``OmniMoTModel``:
- ``build_net`` constructs an ``ActionExpertVFMNetwork`` (backbone network
  config gets ``action_gen=False`` so the inline action pathway never exists)
  with an ``ActionDiT`` configured from ``model.config.action_expert``; every
  non-expert parameter is frozen.
- ``load_pretrained_model_if_needed`` additionally applies the
  ``interp_from_gen`` warm start to the ActionDiT after the backbone weights
  are in place (fresh init / warm start only, never on resume).

Everything else — packing, noising, ``denoise``, losses — is inherited: the
network's forward internally strips the action tokens from the backbone pack
and returns expert ``preds_action`` in the standard format.
"""

import torch

from cosmos_framework.data.generator.action.color_jitter import apply_deferred_color_jitter
from cosmos_framework.data.generator.action.image_aug import apply_deferred_hue
from cosmos_framework.model.generator.action_expert.config import make_action_expert_config
from cosmos_framework.model.generator.action_expert.fred_selfdistill import independent_noise_like
from cosmos_framework.model.generator.action_expert.interp_init import init_action_dit_from_gen_tower
from cosmos_framework.model.generator.action_expert.network import ActionExpertVFMNetwork
from cosmos_framework.model.generator.mot.cosmos3_vfm_network import Cosmos3VFMNetworkConfig
from cosmos_framework.model.generator.mot.parallelize_vfm_network import parallelize_vfm_network
from cosmos_framework.model.generator.omni_mot_model import OmniMoTModel
from cosmos_framework.utils import log, misc
from cosmos_framework.utils.flags import DEVICE, Device
from cosmos_framework.utils.lazy_config import instantiate as lazy_instantiate

# Seed of the self-distillation noise generator, offset by the rank.
_FRED_SD_NOISE_SEED = 0x5D5EED


class ActionExpertMoTModel(OmniMoTModel):
    def build_net(self, dtype: torch.dtype, *, lora_enabled: bool | None = None) -> torch.nn.Module:
        config = self.config
        # rj14 12-15: LoRA (rj_lora.inject_rj_lora, scoped targets) for the partial fine-tune on own rollouts
        lora_enabled = config.lora_enabled if lora_enabled is None else lora_enabled
        assert config.action_expert is not None, "model.config.action_expert must be set (dict of config kwargs)"
        assert config.action_gen, "model-level action_gen must stay True (drives action noising + loss)"
        assert config.parallelism.context_parallel_shard_degree == 1, "KV capture does not support CP"
        assert not config.video_temporal_causal, "temporal-causal supertokens are not supported (option B)"

        with torch.device("meta"):
            assert self.vlm_config.model_instance is not None, "Model instance should be specified"
            language_model = lazy_instantiate(self.vlm_config.model_instance)

            num_train_timesteps = config.rectified_flow_inference_config.num_train_timesteps
            timestep_scale = 1.0 / float(num_train_timesteps) * config.diffusion_expert_config.timestep_range
            network_config = Cosmos3VFMNetworkConfig(
                vlm_config=language_model.config,
                latent_patch_size=config.diffusion_expert_config.patch_spatial,
                latent_downsample_factor=config.latent_downsample_factor,
                latent_channel_size=config.state_ch,
                max_latent_h=config.diffusion_expert_config.max_vae_latent_side_after_patchify,
                max_latent_w=config.diffusion_expert_config.max_vae_latent_side_after_patchify,
                max_latent_t=config.state_t,
                enable_fps_modulation=config.diffusion_expert_config.enable_fps_modulation,
                base_fps=config.diffusion_expert_config.base_fps,
                vision_gen=config.vision_gen,
                # The backbone must not own an inline action pathway; the ActionDiT
                # replaces it (model-level action_gen stays True for the loss path).
                action_gen=False,
                sound_gen=config.sound_gen,
                joint_attn_implementation=config.joint_attn_implementation,
                timestep_scale=timestep_scale,
                action_dim=config.max_action_dim,
                num_embodiment_domains=config.num_embodiment_domains,
                temporal_compression_factor_vision=self.tokenizer_vision_gen.temporal_compression_factor,
                natten_parameter_list=config.natten_parameter_list,
                video_temporal_causal=config.video_temporal_causal,
                sound_dim=config.sound_dim,
                sound_latent_fps=config.sound_latent_fps,
            )
            network_config._attn_implementation_internal = "eager"

            expert_overrides = dict(config.action_expert)
            preset = expert_overrides.pop("preset", None)
            text_config = language_model.model.config
            # Backbone-coupled fields always win: attention geometry must match
            # the captured K/V, timestep scaling must match the scheduler, and
            # the action I/O must match the data pipeline.
            forced = dict(
                num_attention_heads=text_config.num_attention_heads,
                num_key_value_heads=text_config.num_key_value_heads,
                head_dim=text_config.head_dim,
                action_dim=config.max_action_dim,
                num_embodiment_domains=config.num_embodiment_domains,
                timestep_scale=timestep_scale,
            )
            expert_config = make_action_expert_config(preset, **{**expert_overrides, **forced})
            # dit4dit, the capture_sigma_future forward and the FRED sigma-1 / teacher forwards stamp their
            # timesteps as sigma / timestep_scale, which matches the packer convention (sigma *
            # num_train_timesteps) ONLY while timestep_range == 1; a non-unit range would condition the
            # backbone on a timestep embedding it never saw in video training.
            if (
                expert_config.coupling == "dit4dit"
                or expert_config.capture_sigma_future is not None
                or expert_config.fred_sd_layers is not None
            ):
                assert config.diffusion_expert_config.timestep_range == 1.0, (
                    "dit4dit, capture_sigma_future and FRED need diffusion_expert_config.timestep_range == 1.0: "
                    "the extraction forward stamps sigma/timestep_scale = sigma*N/timestep_range "
                    f"while the packer writes sigma*N — got timestep_range="
                    f"{config.diffusion_expert_config.timestep_range}"
                )
            # coupling='joint' composes with torch.compile / CUDA graphs: the
            # expert co-step (read_for_layer/write_for_layer) runs eagerly
            # outside the per-block graphs, and the joint dispatch branch
            # traces fullgraph — action K/V enter each block as plain graph
            # inputs (verified by test_joint_forward_under_torch_compile).

            net = ActionExpertVFMNetwork(language_model, network_config, expert_config)
            net.pad_for_cuda_graphs = config.compile.use_cuda_graphs
            if lora_enabled:
                from cosmos_framework.model.generator.action_expert.rj_lora import inject_rj_lora

                inject_rj_lora(net, config.lora_rank, config.lora_alpha, config.lora_target_modules)

        self.install_attention_dispatch(net)

        net = parallelize_vfm_network(
            net,
            parallel_dims=self.parallel_dims,
            compile_config=config.compile,
            ac_config=config.activation_checkpointing,
            attention_io_layout=config.parallelism.attention_io_layout,
        )

        with misc.timer("meta to cuda and broadcast model states"):
            net = net.to(dtype=dtype)
            net.to_empty(device=DEVICE)
            if DEVICE == Device.CUDA:
                net.init_weights(buffer_device=DEVICE)
                if lora_enabled:   # rj14: lora_A kaiming, lora_B zero (the warm start skips "lora_")
                    from cosmos_framework.utils.generator.lora import init_lora_weights_post_materialization

                    init_lora_weights_post_materialization(net)

        # KV-capture dispatch shim goes in last so it sees the final dispatch fn
        # (asserts the base dispatch_attention — CP/AR wrappers are unsupported).
        net.install_kv_capture()

        # train_backbone=True (default): leave requires_grad alone — the
        # optimizer's keys_to_select decides what trains (gen tower + VFM heads
        # + action_dit; the und tower stays frozen by not being selected).
        # Freezing here would exclude selected params from the optimizer, which
        # filters on requires_grad first.
        if not expert_config.train_backbone:
            # Frozen-backbone ablation: only the expert may train.
            for name, param in net.named_parameters():
                param.requires_grad = "action_dit" in name

        return net

    def _compute_losses(
        self,
        out_net: dict,
        data_batch_packed,
        gen_data_noised,
        timesteps: torch.Tensor,
        is_image_batch: bool,
        timesteps_action: torch.Tensor | None = None,
        timesteps_sound: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Additive: fold in the dit4dit action loss when the network produced one.

        Under coupling='dit4dit' the pack's action rows are all-conditioning, so the
        inherited action FM loss is structurally the 0.0*sum(preds) dummy; the real
        action loss comes from the WAM head (its own flow-matching t) and is weighted
        by the SAME rf action_loss_weight the other couplings apply to their action
        loss — keeping the video:action weighting a non-axis in the A/B.
        """
        total_loss, losses_dict = super()._compute_losses(
            out_net,
            data_batch_packed,
            gen_data_noised,
            timesteps,
            is_image_batch,
            timesteps_action=timesteps_action,
            timesteps_sound=timesteps_sound,
        )
        loss_d4d = out_net.get("loss_action_dit4dit")
        if loss_d4d is not None:
            weight = self.config.rectified_flow_training_config.action_loss_weight
            total_loss = total_loss + loss_d4d * weight
            losses_dict["flow_matching_loss_action_dit4dit"] = loss_d4d
        da = out_net.get("rj_da")
        # the head exists -> its loss must be here (12-30 smoke: denoise() dropped it and DA was silently off)
        assert da is not None or self.net.rj_da_head is None or not torch.is_grad_enabled(), "rj_da loss missing"
        if da is not None:
            total_loss = total_loss + da["loss"] * self.net.action_expert_config.da_weight
            losses_dict["rj_da_loss"] = da["loss"].detach()
            self._rj_da_log(da)
        loss_sd = out_net.get("loss_fred_sd")
        if loss_sd is not None:
            # FRED self-distillation: gamma on the layer-mean SD loss (fred_selfdistill.py).
            total_loss = total_loss + loss_sd * self.net.action_expert_config.fred_sd_gamma
            losses_dict["fred_sd_loss"] = loss_sd
            losses_dict["fred_sd_teacher_entropy"] = out_net["fred_sd_teacher_entropy"]
        if out_net.get("video_forward_skipped"):
            # Frozen-backbone dit4dit ran no video forward: preds_vision was a zero
            # placeholder, so the vision term super() just computed is ||0 - target||,
            # not a model quality signal. Back it out of the total (it carries no
            # gradient — every backbone param is frozen — so this is exact) and report
            # the metric as NaN. Leaving the number in place would put a plausible
            # ~constant on the video-loss curve and quietly shift total_loss.
            rf_cfg = self.config.rectified_flow_training_config
            loss_scale = (
                rf_cfg.image_loss_scale if is_image_batch and rf_cfg.image_loss_scale is not None else rf_cfg.loss_scale
            )
            fake_vision = losses_dict.get("flow_matching_loss_vision")
            if fake_vision is not None:
                assert not fake_vision.requires_grad, (
                    "video_forward_skipped but the vision loss carries grad — the backbone is not "
                    "actually frozen, so the skipped forward WAS needed."
                )
                total_loss = total_loss - fake_vision * loss_scale
                losses_dict["flow_matching_loss_vision"] = torch.full_like(fake_vision, float("nan"))
            per_instance = losses_dict.get("flow_matching_loss_vision_per_instance")
            if per_instance is not None:
                losses_dict["flow_matching_loss_vision_per_instance"] = torch.full_like(per_instance, float("nan"))
        return total_loss, losses_dict

    def get_data_and_condition(self, data_batch, iteration: int = 1, vision_condition_indexes=None):
        merged = self._rj_merge_render(data_batch)
        if not merged or data_batch.get("image_size") is None:
            return super().get_data_and_condition(data_batch, iteration, vision_condition_indexes)
        # the latent padding crop reads image_size per vision ITEM; training_step's shift lookup reads it per
        # SAMPLE afterwards, so it is per item only during the encode
        per_sample = data_batch["image_size"]
        data_batch["image_size"] = [s for s in per_sample for _ in range(2)]
        try:
            return super().get_data_and_condition(data_batch, iteration, vision_condition_indexes)
        finally:
            data_batch["image_size"] = per_sample

    def _rj_merge_render(self, data_batch: dict) -> bool:
        """rj: a batch with ``render_video`` becomes a two-item vision batch [rgb, render] per sample, normalized
        to [-1, 1] here (the multi-item path expects preprocessed clips), with plans that share the rgb grid and,
        for rgb_future='predict', denoise both items. Idempotent (the key is popped)."""
        render = data_batch.pop("render_video", None)
        cfg = self.net.action_expert_config
        if render is None:
            assert not getattr(cfg, "block_action_rgb", False), "block_action_rgb needs render_video in the batch"
            return False
        key = self.input_video_key
        videos = data_batch[key]
        assert len(videos) == len(render), (len(videos), len(render))

        def norm(x):
            # PackingDataLoader keeps 'video' as one-element lists per sample (list[list[Tensor]])
            while isinstance(x, (list, tuple)):
                assert len(x) == 1, f"expected one clip per sample, got {len(x)}"
                x = x[0]
            x = x if x.dim() == 4 else x.squeeze(0)  # [C,T,H,W]
            assert x.dtype == torch.uint8, x.dtype
            return x.to(**self.tensor_kwargs_fp32) / 127.5 - 1.0

        # rj rgb_future='current' (11-22): rgb enters as its conditioning frame only (a one-frame item, fully clean as
        # every non-last item), no rgb future and no rgb loss; the render future is denoised (F3A ~/flux3a_rgbcur)
        current = getattr(cfg, "rgb_future", "predict") == "current"
        data_batch[key] = [[norm(v)[:, :1] if current else norm(v), norm(r)] for v, r in zip(videos, render, strict=True)]
        predict = getattr(cfg, "rgb_future", "predict") == "predict"
        # in place: OmniMoTModel.training_step reads the plan list BEFORE get_data_and_condition, so new plan objects
        # would never reach the packer (seen in the 11-20 smoke: Ours packed like rgb gt, 640 loss tokens not 1280)
        for p in data_batch["sequence_plan"]:
            p.share_vision_temporal_positions = True
            p.generate_all_vision_items = predict
        return True

    def _rj_da_log(self, da: dict) -> None:
        """Running discriminator accuracy over all ranks, printed every 100 micro-steps (0.5 = cannot tell)."""
        import torch.distributed as dist

        v = torch.stack([da["right"], da["n"], da["n_real"], da["loss"].detach() * da["n"].clamp(min=1)]).float()
        acc = getattr(self, "_rj_da_acc", None)
        self._rj_da_acc = v if acc is None else acc + v
        self._rj_da_k = getattr(self, "_rj_da_k", 0) + 1
        every = int(__import__("os").environ.get("RJ_DA_LOG", "100"))
        if self._rj_da_k % every == 0:
            t = self._rj_da_acc.clone()
            if dist.is_initialized():
                dist.all_reduce(t)
            r, n, nr, _ = t.tolist()
            log.info(f"[rj-da] step {self._rj_da_k} acc {r / max(n, 1):.3f} over {int(n)} labelled samples "
                     f"({int(nr)} real) lambda {self.net.action_expert_config.da_lambda * self.net._rj_da_ramp:.4f}")
            self._rj_da_acc = None

    def training_step(self, data_batch: dict, iteration: int):
        if self.net.rj_da_head is not None:
            self.net._rj_da_labels = data_batch.get("rj_domain")
            total = max(1, int(__import__("os").environ.get("MAX_ITER", "1000")))
            self.net._rj_da_ramp = min(1.0, iteration / (0.2 * total))
        self._in_training_step = True
        try:
            return super().training_step(data_batch, iteration)
        finally:
            self._in_training_step = False
            # The FRED context lives for one step; a stale x0/eps must never reach the next one.
            self.net._fred_ctx = None

    def _normalize_video_databatch_inplace(self, data_batch: dict, input_key: str | None = None) -> None:
        """In a training step, first the hue step the dataset left to the model (image_aug_hue_on_gpu), on the uint8
        frames, and the colour jitter (image_color_jitter_on_gpu), per canvas tile; then the inherited uint8 -> [-1, 1]
        normalization. Each step reads its own switch and batch keys. Serving never sends the factors and is
        untouched."""
        if getattr(self, "_in_training_step", False) and input_key in (None, self.input_video_key):
            changed = apply_deferred_hue(
                data_batch, self.input_video_key, self.net.action_expert_config.image_aug_hue_on_gpu
            )
            if changed and not getattr(self, "_gpu_hue_logged", False):
                log.info(f"[IMAGE-AUG] hue step on the GPU: applied to {changed} clips of the first batch")
                self._gpu_hue_logged = True
            changed = apply_deferred_color_jitter(
                data_batch, self.input_video_key, self.net.action_expert_config.image_color_jitter_on_gpu
            )
            if changed and not getattr(self, "_gpu_color_jitter_logged", False):
                log.info(f"[COLOR-JITTER] on the GPU: applied to {changed} clips of the first batch")
                self._gpu_color_jitter_logged = True
        super()._normalize_video_databatch_inplace(data_batch, input_key)

    def _add_noise_to_input(
        self,
        gen_data_clean,
        packed_sequence,
        sigmas,
        sigmas_action=None,
        sigmas_sound=None,
        iteration=None,
    ):
        """Stage the FRED context after the inherited noising: the clean latents, the eps that the student's
        sigma=1 input and the teacher's mix share, and the teacher net. As in FRED, that eps is drawn apart from
        the flow-matching noise; it comes from a generator of its own, so the noising RNG stream is the same with
        FRED on or off."""
        gen_data_noised = super()._add_noise_to_input(
            gen_data_clean,
            packed_sequence,
            sigmas,
            sigmas_action=sigmas_action,
            sigmas_sound=sigmas_sound,
            iteration=iteration,
        )
        if self.net.action_expert_config.fred_sd_layers is not None and self.net.training and iteration is not None:
            assert self.config.ema.enabled, "FRED self-distillation uses net_ema as its teacher; enable model.config.ema"
            eps_like = gen_data_noised.epsilon_vision  # shapes only: the SD pair does not reuse this noise
            self.net._fred_ctx = dict(
                x0=gen_data_clean.x0_tokens_vision,
                eps=independent_noise_like(eps_like, self._fred_sd_generator(eps_like[0].device)),
                teacher_net=self.net_ema,
            )
        return gen_data_noised

    def _fred_sd_generator(self, device: torch.device) -> torch.Generator:
        """The self-distillation noise generator: one per rank, seeded once and advanced by every draw. Like the
        data stream, it is not checkpointed, so a resumed run restarts its sequence."""
        gen = getattr(self, "_fred_sd_gen", None)
        if gen is None:
            rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
            gen = torch.Generator(device=device)
            gen.manual_seed(_FRED_SD_NOISE_SEED + rank)
            self._fred_sd_gen = gen
        return gen

    def load_pretrained_model_if_needed(
        self,
        *,
        has_resumable_checkpoint: bool,
        has_load_path: bool,
    ) -> None:
        super().load_pretrained_model_if_needed(
            has_resumable_checkpoint=has_resumable_checkpoint,
            has_load_path=has_load_path,
        )
        # Interp warm start needs the gen tower populated (from load_path or the
        # HF seed). On resume the expert weights come from the checkpoint.
        if has_resumable_checkpoint:
            return
        if self.net.action_expert_config.fred_sd_layers is not None:
            # The FRED teacher is net_ema, and the experiment skips net_ema.* at load: without this
            # copy the first steps would distil towards the EMA net's random init.
            assert self.config.ema.enabled, "FRED self-distillation uses net_ema as its teacher; enable model.config.ema"
            self.net_ema_worker.copy_to(src_model=self.net, tgt_model=self.net_ema)
            log.info("FRED-SD: fresh start, net -> net_ema copied (teacher = the loaded weights).")
        if self.net.action_expert_config.init != "interp_from_gen":
            return
        log.info("Action expert: applying interp_from_gen warm start from the gen tower.")
        init_action_dit_from_gen_tower(self.net.action_dit, self.net.language_model.model)
        if self.config.ema.enabled:
            init_action_dit_from_gen_tower(self.net_ema.action_dit, self.net_ema.language_model.model)
        log.info("Action expert: interp_from_gen warm start done.")
