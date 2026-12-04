# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Domain ID helpers for cross-embodiment action datasets."""

EMBODIMENT_TO_DOMAIN_ID: dict[str, int] = {
    "no_action": 0,
    "av": 1,
    "camera_pose": 2,
    "hand_pose": 3,
    "pusht": 4,
    "libero": 5,
    "umi": 6,
    "bridge_orig_lerobot": 7,
    "droid_lerobot": 8,
    "robomind-franka": 8,  # Both Droid and RoboMIND-Franka are using robotiq and franka
    "embodiment_b": 9,
    "robomind-franka-dual": 12,
    "robomind-ur": 13,
    "agibotworld": 15,
    "embodiment_c_gripper": 15,
    "embodiment_c_gripper_ext": 15,
    "xdof_yam": 16,
    "molmoact2_yam": 16,  # MolmoAct2 uses the same YAM 20D FK action contract
    # --- RLWRLD embodiments (slots chosen to avoid collisions with upstream) ---
    # RoboCasa GR00T-LeRobot v2.0 (robocasa_mg_gr00t_300): Panda + Omron mobile base,
    # 12D delta action. Distinct from "robocasa" (RoboCasa-50, 7D) in action layout,
    # normalization and camera set, so it gets its own slot.
    "robocasa_gr00t": 10,
    "gr1": 17,  # GR1 humanoid tabletop (29D absolute joint position)
    # RoboTwin 2.0 aloha-agilex (14D absolute dual-arm joint), read by RoboTwinLeRobotDataset (the
    # RoboTwin_lerobot_v30 export).
    "aloha_agilex": 18,
    # RoboCasa-50 (Franka Panda, 7D delta EEF). Was 16 on our pre-rebase fork, but
    # upstream now owns 16 for xdof_yam/molmoact2_yam -> re-slotted to 19. Old
    # domain-16 RoboCasa-50 checkpoints must be evaluated on the pre-rebase branch;
    # their domain embedding does not line up with this table.
    "robocasa": 19,
    "fractal": 20,
    # DexJoCo 11-task bimanual (Panda x2 + Allegro x2), 44D absolute action. The
    # shipped LeRobot conversion pads its 6 single-arm tasks into the bimanual
    # layout, so one embodiment slot covers all 11.
    "dexjoco": 21,
    # RoboDojo 35-task bimanual (ARX X5 dual-arm), 14D absolute joint position.
    # Same 14D [arm(6)+gripper(1)] x2 shape as aloha_agilex (18) but a different
    # robot and a different corpus, so it takes its own slot.
    "robodojo": 22,
    # rj (2026-11-22): OpenArm + Inspire RH56F1 (openarm_rh56f1), teleop v3 real + openarm-sim export, 28-D joints
    "openarm": 23,
}


EMBODIMENT_TO_RAW_ACTION_DIM: dict[str, int] = {
    "av": 9,
    "camera_pose": 9,
    "pusht": 2,
    "umi": 10,
    "bridge_orig_lerobot": 10,
    "droid_lerobot": 10,
    "robomind-franka": 10,
    "robomind-franka-dual": 20,
    "robomind-ur": 10,
    "embodiment_b": 30,
    "agibotworld": 29,
    "embodiment_c_gripper": 29,
    "embodiment_c_gripper_ext": 29,
    "xdof_yam": 20,
    "molmoact2_yam": 20,
    "fractal": 10,
    # --- RLWRLD embodiments ---
    # [base_motion(4), control_mode(1), ee_pos_delta(3), ee_rot_delta(3), gripper(1)];
    # the leading 5 channels are constant zero in the shipped GR00T split.
    "robocasa_gr00t": 12,
    "gr1": 29,  # [left_arm(7), right_arm(7), left_hand(6), right_hand(6), waist(3)]
    "aloha_agilex": 14,  # [left_arm(6), left_gripper(1), right_arm(6), right_gripper(1)]
    "robocasa": 7,  # [pos_delta(3), euler_delta(3), gripper(1)] — native RoboCasa delta EEF
    # RIGHT arm first, then LEFT; each arm [pos(3), rotvec(3), Allegro hand(16)].
    # Absolute targets, not deltas. Layout per DexJoCo's own eleven-task spec.
    "dexjoco": 44,
    # LEFT arm first: [left_arm(6), left_gripper(1), right_arm(6), right_gripper(1)].
    # Absolute joint targets. Dims 6 and 13 are the grippers (the only dims in [0,1]).
    "robodojo": 14,
    # [neck(2), left_arm(7), right_arm(7), left_hand(6), right_hand(6)] absolute joint commands (rj 2026-11-22)
    "openarm": 28,
    # NOTE: ``libero`` (7/10/13 depending on ``rotation_space``) and ``hand_pose``
    # (variable with ``keypoint_option`` and ``rotation_format``) are absent
    # because their raw width is set per-dataset at construction time. Inference
    # in inverse_dynamics/policy modes is not supported for these domains until
    # canonical widths are added here.
}


def get_domain_id(embodiment_type: str) -> int:
    """Get the domain ID for a given embodiment type."""
    key = embodiment_type.lower().strip()
    if key not in EMBODIMENT_TO_DOMAIN_ID:
        raise KeyError(
            f"Unknown embodiment type: {embodiment_type!r}. "
            f"Available embodiments: {sorted(EMBODIMENT_TO_DOMAIN_ID.keys())}"
        )
    return EMBODIMENT_TO_DOMAIN_ID[key]


def get_action_dim(embodiment_type: str) -> int:
    """Get the raw action dimension for a given embodiment type."""
    key = embodiment_type.lower().strip()
    if key not in EMBODIMENT_TO_RAW_ACTION_DIM:
        raise KeyError(
            f"Unknown embodiment type: {embodiment_type!r}. "
            f"Available embodiments: {sorted(EMBODIMENT_TO_RAW_ACTION_DIM.keys())}"
        )
    return EMBODIMENT_TO_RAW_ACTION_DIM[key]


def is_valid_domain_name(embodiment_type: str) -> bool:
    """Check if the given embodiment type is recognized."""
    key = embodiment_type.lower().strip()
    return key in EMBODIMENT_TO_RAW_ACTION_DIM
