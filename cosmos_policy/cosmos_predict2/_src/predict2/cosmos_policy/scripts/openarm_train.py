# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.
"""
Cosmos Policy training launcher for OpenArm (2026-12-23) = cosmos_policy/scripts/train.py plus:
  * a consolidated ``.pt`` in ``checkpoint.load_path`` (the released HF policy checkpoints) is loaded before FSDP
    (``create_model_from_consolidated_checkpoint_with_fsdp``) -- the stock script only instantiates the model and the
    DCP checkpointer skips ``.pt`` paths, so the released weights were never loaded.
  * ``--profile N``: torch.profiler over N active steps (wait 1, warmup 3) -> tensorboard trace under the job dir.

torchrun --nproc_per_node=<G> -m cosmos_predict2._src.predict2.cosmos_policy.scripts.openarm_train \
    --config=cosmos_predict2/_src/predict2/cosmos_policy/config/config.py -- experiment=cosmos_policy_openarm [k=v ...]
"""

import argparse
import os

from loguru import logger as logging
from megatron.core import parallel_state
from torch.utils.data import DataLoader, DistributedSampler

from cosmos_predict2._src.imaginaire.config import Config, load_config
from cosmos_predict2._src.imaginaire.lazy_config import instantiate
from cosmos_predict2._src.imaginaire.utils import distributed
from cosmos_predict2._src.imaginaire.utils.context_managers import data_loader_init, distributed_init, model_init
from cosmos_predict2._src.imaginaire.utils.launch import log_reproducible_setup


@logging.catch(reraise=True)
def launch(config: Config, args: argparse.Namespace) -> None:
    with distributed_init():
        distributed.init()
    config.validate()
    config.freeze()  # type: ignore
    trainer = config.trainer.type(config)
    log_reproducible_setup(config, args)

    with model_init():
        load_path = str(config.checkpoint.load_path or "")
        latest = os.path.join(config.job.path_local, "checkpoints", "latest_checkpoint.txt")
        if load_path.endswith(".pt") and not os.path.exists(latest):
            from cosmos_predict2._src.predict2.utils.model_loader import (
                create_model_from_consolidated_checkpoint_with_fsdp,
            )

            logging.info(f"[openarm-cp] loading consolidated weights {load_path}")
            model = create_model_from_consolidated_checkpoint_with_fsdp(config)
        else:
            model = instantiate(config.model)

    with data_loader_init():
        dataset = instantiate(config.dataloader_train.dataset)
        sampler = DistributedSampler(
            dataset=dataset,
            num_replicas=parallel_state.get_data_parallel_world_size(),
            rank=parallel_state.get_data_parallel_rank(),
            shuffle=True,
            seed=0,
        )
        nw = config.dataloader_train.num_workers
        dataloader_train = DataLoader(
            dataset=dataset,
            sampler=sampler,
            batch_size=config.dataloader_train.batch_size,
            drop_last=config.dataloader_train.drop_last,
            num_workers=nw,
            persistent_workers=config.dataloader_train.persistent_workers and nw > 0,
            pin_memory=config.dataloader_train.pin_memory,
            prefetch_factor=int(os.environ.get("CP_PREFETCH", "4")) if nw > 0 else None,
        )

    if args.profile > 0:
        _profile(trainer, model, dataloader_train, config, args.profile)
        return
    trainer.train(model, dataloader_train, None)


def _profile(trainer, model, dataloader, config, n_active: int) -> None:
    """Short torch.profiler run through the trainer (wait 1, warmup 3, active n)."""
    import torch

    out = os.path.join(config.job.path_local, "profile")
    os.makedirs(out, exist_ok=True)
    sched = torch.profiler.schedule(wait=1, warmup=3, active=n_active, repeat=1)
    prof = torch.profiler.profile(
        schedule=sched,
        record_shapes=True,
        on_trace_ready=torch.profiler.tensorboard_trace_handler(out),
    )

    class _Step:  # trainer callback hook: step the profiler after every iteration
        def on_training_step_end(self, *a, **k):
            prof.step()

    trainer.callbacks._callbacks.append(_Step()) if hasattr(trainer.callbacks, "_callbacks") else None
    config.trainer.max_iter = 1 + 3 + n_active + 1
    with prof:
        trainer.train(model, dataloader, None)
    logging.info(f"[openarm-cp] profiler trace -> {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cosmos Policy OpenArm training")
    parser.add_argument("--config", required=True)
    parser.add_argument("--profile", type=int, default=0, help="profile N active steps instead of training")
    parser.add_argument("opts", default=None, nargs=argparse.REMAINDER)
    args = parser.parse_args()
    config = load_config(args.config, args.opts, enable_one_logger=True)
    launch(config, args)
