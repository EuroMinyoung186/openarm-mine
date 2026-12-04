# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""``action_expert_robotwin_nano`` — the RoboDojo action-expert recipe on RoboTwin 2.0
(Aloha-AgileX, 50 tasks, the ``RoboTwin_lerobot_v30`` export).

A copy of ``action_expert_robodojo_nano`` (import + deepcopy), so the model, optimizer,
scheduler, trainer, EMA and checkpoint blocks are that recipe's by construction, the
ActionDiT init included. What changes:

* the dataset: ``get_action_robotwin_sft_dataset`` (RoboDojo's loader with RoboTwin's
  domain ``aloha_agilex`` = 18 and stats; fps 15; ``t320`` T stack), driven by
  ``ROBOTWIN_*`` env vars instead of ``ROBODOJO_*``. Its temporal layout defaults to the
  recipe's chunk 48 / ratio 6 (a 9-frame clip, 3 latents, as on RoboDojo);
* the job name;
* the und K/V cache (throughput patch Y1), off: RoboTwin's prompts are per episode, so it is rarely hit;
* the model's augmentation GPU switches, which follow ``ROBOTWIN_IMAGE_AUG`` and
  RoboTwin's canvas (:func:`image_aug_on_gpu`).

The launcher (``examples/_vwam_robotwin.sh``) injects the shared schedule
(``independent_action_schedule=False``), ``enable_fps_modulation=True`` and
``encode_exact_durations=[chunk / ratio + 1]``.
"""

import copy
import os

from hydra.core.config_store import ConfigStore

from cosmos_framework.configs.base.experiment.action.posttrain_config.action_expert_robodojo_nano import (
    action_expert_robodojo_nano,
    image_aug_kwargs,
    image_aug_on_gpu,
)
from cosmos_framework.data.generator.action.datasets.action_sft_dataset import (
    get_action_robotwin_sft_dataset,
)
from cosmos_framework.utils.lazy_config import LazyCall as L

cs = ConfigStore.instance()

# Same knobs as action_expert_robodojo_nano, ROBOTWIN_ prefix. chunk 48 / ratio 6 => 9-frame clip => 3 latents.
_CHUNK_LENGTH = int(os.environ.get("ROBOTWIN_CHUNK_LENGTH", "48"))
_ACTION_VIDEO_FREQ_RATIO = int(os.environ.get("ROBOTWIN_ACTION_VIDEO_FREQ_RATIO", "6"))
_RESOLUTION = os.environ.get("ROBOTWIN_RESOLUTION", "256")
_CANVAS = os.environ.get("ROBOTWIN_CANVAS", "stretch")
_CANVAS_LAYOUT = os.environ.get("ROBOTWIN_CANVAS_LAYOUT", "t320")
_VIDEO_BACKEND = os.environ.get("ROBOTWIN_VIDEO_BACKEND", "torchcodec")  # AV1, like RoboDojo
_STATE_PREFIX = bool(int(os.environ.get("ROBOTWIN_STATE_PREFIX", "1")))

action_expert_robotwin_nano = copy.deepcopy(action_expert_robodojo_nano)
action_expert_robotwin_nano.job.name = "action_expert_robotwin_nano"
# Y1 off: RoboTwin's instruction is per episode (2,411 distinct prompts), so an 8 GB und K/V cache holds ~300 of them
# per rank and is rarely hit; without it the step is slightly faster (0.73 vs 0.75 s/it, Modal H100 x 4).
# model.config.cache_frozen_und_kv=True turns it back on.
action_expert_robotwin_nano.model.config.cache_frozen_und_kv = False
action_expert_robotwin_nano.model.config.action_expert.update(
    image_aug_on_gpu("ROBOTWIN_IMAGE_AUG", _CANVAS, _CANVAS_LAYOUT, _RESOLUTION)
)
action_expert_robotwin_nano.trainer.callbacks.compile_tokenizer.warmup_resolutions = [_RESOLUTION]
action_expert_robotwin_nano.dataloader_train.dataset_name = "action_robotwin"
action_expert_robotwin_nano.dataloader_train.dataloader.datasets = {
    "robotwin": dict(
        ratio=1,
        dataset=L(get_action_robotwin_sft_dataset)(
            root="${oc.env:ROBOTWIN_ROOT}",
            fps=15.0,
            chunk_length=_CHUNK_LENGTH,
            action_video_freq_ratio=_ACTION_VIDEO_FREQ_RATIO,
            mode="policy",
            viewpoint="concat_view",
            canvas=_CANVAS,
            canvas_layout=_CANVAS_LAYOUT,
            video_backend=_VIDEO_BACKEND,
            **image_aug_kwargs("ROBOTWIN_IMAGE_AUG"),
            # The GPU switches are the model's keys, so dataset and model cannot disagree.
            image_aug_hue_on_gpu="${model.config.action_expert.image_aug_hue_on_gpu}",
            image_color_jitter_on_gpu="${model.config.action_expert.image_color_jitter_on_gpu}",
            action_normalization="meanstd",
            state_prefix=_STATE_PREFIX,
            split="train",
            val_ratio=0.01,
            seed=0,
            resolution=_RESOLUTION,
            max_action_dim="${model.config.max_action_dim}",
            cfg_dropout_rate=0.1,
            format_prompt_as_json=True,
            iterable_shuffle=True,
            episode_shuffle_seed=42,
            episode_streams=None,  # opt-in NS; see action_expert_robodojo_nano
            tokenizer_config="${model.config.vlm_config.tokenizer}",
        ),
    )
}

cs.store(group="experiment", package="_global_", name="action_expert_robotwin_nano", node=action_expert_robotwin_nano)
