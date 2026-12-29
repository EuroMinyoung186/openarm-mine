# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""RoboTwin 2.0 **50-task bimanual** LeRobot v3.0 action dataset (``aloha_agilex``).

The ``RoboTwin_lerobot_v30`` export of the RoboTwin 2.0 data (Hugging Face dataset
``TianxingChen/RoboTwin2.0``): AgileX Aloha, 50 tasks x 50 ``demo_clean`` episodes, one
aggregated v3.0 corpus.

===================  ==============================================
codebase_version     v3.0  (aggregated ``file-*.parquet`` / ``file-*.mp4``)
scale                2,500 episodes / 548,893 frames / 50 tasks
                     (2,411 distinct instruction strings in ``tasks.parquet``)
fps                  15
camera keys          ``observation.images.{cam_high,cam_left_wrist,cam_right_wrist}``
native view size     320x240 (W x H), AV1, yuv420p
action               14D absolute joint position (see below)
state                14D absolute joint position, same names as the action
normalization        meanstd
domain id            18 (``aloha_agilex``)
===================  ==============================================

This is the RoboDojo contract with different numbers, so the class is a thin
subclass of :class:`RoboDojoLeRobotDataset`: same camera keys, same 14D
``[left_arm(6), left_gripper(1), right_arm(6), right_gripper(1)]`` layout (names
``left_joint_0..6`` / ``right_joint_0..6``; joint 6 is the gripper, the only dims in
``[0, 1]``), same v3.0 aggregated reader, same ``t320`` T-stack, same augmentations
(``image_aug`` / ``image_color_jitter``), same state prefix. What differs:

* **domain** ``aloha_agilex`` (18), this robot's slot in ``domain_utils``, instead of
  ``robodojo`` (22);
* **stats** ``robotwin_lerobot_{stats,state_stats}.json`` instead of RoboDojo's;
* **fps** 15 instead of 25. The recipe's chunk 48 at 15 Hz spans 3.2 s (RoboDojo's 32 at
  25 Hz: 1.28 s); ratio 6 keeps every 6th frame, so its 9-frame clip samples the scene
  every 0.4 s.

Canvas: the head view is 4:3, so ``t320`` applies unchanged -- head 320x240 ->
256x192 (an exact 0.8x, unsquashed), wrists 320x240 -> 128x128, canvas 320h x 256w,
which is the tier-256 ``3,4`` bucket at scale 1.0 (80 vision tokens per latent, no
padding).

Stats were copied from ``meta/stats.json`` (the ``action`` and ``observation.state``
blocks, keys ``mean std min max q01 q99``), exactly how the RoboDojo files were made::

    python3 -c 'import json,sys; s=json.load(open(sys.argv[1]))[sys.argv[2]]; json.dump({k: s[k] for k in ("mean","std","min","max","q01","q99")}, open(sys.argv[3],"w"), indent=2)' \\
        $ROBOTWIN_ROOT/meta/stats.json action robotwin_lerobot_stats.json   # observation.state -> *_state_stats.json

Smallest action std 0.250 (left_joint_4), largest 1.017; state vs action max |mean
diff| 5.7e-3 (achieved vs commanded joint position).
"""

from __future__ import annotations

from pathlib import Path

from cosmos_framework.data.generator.action.datasets.robodojo_lerobot_dataset import (
    _NORMALIZERS_DIR,
    RoboDojoLeRobotDataset,
)
from cosmos_framework.data.generator.action.domain_utils import get_domain_id

_DOMAIN = "aloha_agilex"
_STATS_FILENAME = "robotwin_lerobot_stats.json"
_STATE_STATS_FILENAME = "robotwin_lerobot_state_stats.json"


class RoboTwinLeRobotDataset(RoboDojoLeRobotDataset):
    """RoboTwin 2.0 LeRobot v3.0 dataset: RoboDojo's loader with RoboTwin's domain and stats.

    Takes every :class:`RoboDojoLeRobotDataset` argument except ``action_space``
    (RoboTwin ships only the 14D joint space).
    """

    def __init__(self, root: str, fps: float = 15.0, **kwargs) -> None:
        super().__init__(root=root, fps=fps, action_space="joint14", **kwargs)
        self._domain_name = _DOMAIN
        self._domain_id = get_domain_id(_DOMAIN)
        # Read lazily by load_action_stats() / _state_stats_path(), never before here.
        self._stats_filename = _STATS_FILENAME
        self._state_stats_filename = _STATE_STATS_FILENAME

    @classmethod
    def _stats_path(cls) -> Path:
        return _NORMALIZERS_DIR / _STATS_FILENAME
