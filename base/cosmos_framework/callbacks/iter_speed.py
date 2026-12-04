# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import time

import torch
import wandb
from torch import Tensor

from cosmos_framework.callbacks.every_n import EveryN
from cosmos_framework.model._base import ImaginaireModel
from cosmos_framework.trainer import ImaginaireTrainer
from cosmos_framework.utils import log
from cosmos_framework.utils.distributed import rank0_only
from cosmos_framework.utils.easy_io import easy_io


class IterSpeed(EveryN):
    """
    Args:
        hit_thres (int): Number of iterations to wait before logging.
        save_s3 (bool): Whether to save to S3.
        save_s3_every_log_n (int): Save to S3 every n log iterations, which means save_s3_every_log_n n * every_n global iterations.
    """

    def __init__(self, *args, hit_thres: int = 5, save_s3: bool = True, save_s3_every_log_n: int = 10, **kwargs):
        # Throughput patch IS (UPSTREAM.md): no barrier after each window. The window's loss is copied to the host
        # without a sync (see ``every_n_impl``), so a barrier would be the step's only remaining sync.
        kwargs.setdefault("barrier_after_run", False)
        super().__init__(*args, **kwargs)
        self.time = None
        self.hit_counter = 0
        self.hit_thres = hit_thres
        self.save_s3 = save_s3
        self.save_s3_every_log_n = save_s3_every_log_n
        self.name = self.__class__.__name__
        self.last_hit_time = time.time()
        # The last window's log line: its loss, copied to pinned host memory behind an event, is printed at the next
        # window (or at train end), when the copy has long finished.
        self._pending: tuple[int, float, torch.Tensor, torch.cuda.Event | None] | None = None

    def _log_pending(self) -> None:
        """Print the window ``every_n_impl`` recorded last, with its own iteration label."""
        pending, self._pending = self._pending, None
        if pending is None:
            return
        iteration, iter_speed, loss_host, event = pending
        if event is not None:
            event.synchronize()
        log.info(
            f"{iteration} : iter_speed {iter_speed:.2f} seconds per iteration | Loss: {loss_host.item():.4f}",
            rank0_only=False,
        )

    def on_train_end(self, model: ImaginaireModel, iteration: int = 0) -> None:
        self._log_pending()

    def on_training_step_end(
        self,
        model: ImaginaireModel,
        data_batch: dict[str, torch.Tensor],
        output_batch: dict[str, torch.Tensor],
        loss: torch.Tensor,
        iteration: int = 0,
    ) -> None:
        if self.hit_counter < self.hit_thres:
            log.info(
                f"Iteration {iteration}: "
                f"Hit counter: {self.hit_counter + 1}/{self.hit_thres} | "
                f"Loss: {loss.detach().item():.4f} | "
                f"Time: {time.time() - self.last_hit_time:.2f}s",
                rank0_only=False,
            )
            self.hit_counter += 1
            self.last_hit_time = time.time()
            #! useful for large scale training and avoid oom crash in the first two iterations!!!
            torch.cuda.synchronize()
            return
        super().on_training_step_end(model, data_batch, output_batch, loss, iteration)

    @rank0_only
    def every_n_impl(
        self,
        trainer: ImaginaireTrainer,
        model: ImaginaireModel,
        data_batch: dict[str, Tensor],
        output_batch: dict[str, Tensor],
        loss: Tensor,
        iteration: int,
    ) -> None:
        if self.time is None:
            self.time = time.time()
            return
        cur_time = time.time()
        iter_speed = (cur_time - self.time) / self.every_n / self.step_size

        # Throughput patch IS: the loss reaches the host without a sync (`.item()` here drained the GPU queue at every
        # window); this window's line is printed at the next window, the previous one's now. Everything logged to
        # wandb below is host-side and logged at this window, as before.
        self._log_pending()
        loss = loss.detach()
        if loss.is_cuda:
            loss_host = torch.empty(loss.shape, dtype=loss.dtype, pin_memory=True)
            loss_host.copy_(loss, non_blocking=True)
            event = torch.cuda.Event()
            event.record()
        else:
            loss_host, event = loss.clone(), None
        self._pending = (iteration, iter_speed, loss_host, event)

        per_sample_batch_counter = dict()
        # for VFM
        if hasattr(model, "is_image_batch") and hasattr(model, "input_image_key") and hasattr(model, "input_video_key"):
            is_image_batch = model.is_image_batch(data_batch)
            if is_image_batch:
                image_batch_size = len(data_batch[model.input_image_key])
                per_sample_batch_counter["image_batch_size"] = image_batch_size
            else:
                video_batch_size = len(data_batch[model.input_video_key])
                per_sample_batch_counter["video_batch_size"] = video_batch_size
        # for LLM training only
        elif "input_ids" in data_batch:
            mbs = data_batch["input_ids"].shape[0]
            dp_size = torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1
            grad_accum_iter = int(trainer.config.trainer.grad_accum_iter)
            per_sample_batch_counter["token_batch_size"] = mbs
            per_sample_batch_counter["token_global_batch_size"] = mbs * dp_size * grad_accum_iter
            # Cumulative token count (LLM analog of sample_counter). Set by
            # ``LLMPretrainModel.training_step`` into a persistent buffer on
            # ``model.net``, so this value survives checkpoint resume.
            if hasattr(model, "token_counter"):
                per_sample_batch_counter["token_counter"] = model.token_counter

        if wandb.run:
            sample_counter = getattr(trainer, "sample_counter", iteration)
            wandb.log(
                {
                    "timer/iter_speed": iter_speed,
                    "sample_counter": sample_counter,
                }
                | per_sample_batch_counter,
                step=iteration,
            )
        self.time = cur_time
        if self.save_s3:
            if iteration % (self.save_s3_every_log_n * self.every_n) == 0:
                easy_io.dump(
                    {
                        "iter_speed": iter_speed,
                        "iteration": iteration,
                    },
                    f"s3://rundir/{self.name}/iter_{iteration:09d}.yaml",
                )
