#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

# Body of the Video-WAM RoboTwin 2.0 launcher, launch_vwam_robotwin.sh (sourced, not run directly). The RoboTwin recipe
# is the RoboDojo one on RoboTwin's data, so this file sets RoboTwin's data facts and sources _vwam_robodojo.sh, which
# holds the arm, the knobs, the plate and the guards:
#   base_wam        Base WAM (MoT) on RoboTwin_lerobot_v30 (50 tasks, AgileX Aloha, 15 fps): 48 actions against every
#                   6th frame (a 9-frame clip, as on RoboDojo), the three 320x240 views on the t320 canvas, the joint
#                   state prefix
# The arm trains on toml/sft_config/action_expert_robotwin_h48_latent2_sharedsched_4gpu_b64_60k.toml;
# docs/vwam/recipes.md defines it and every knob.
#
# Required env: ROBOTWIN_ROOT (RoboTwin_lerobot_v30 LeRobot v3.0 dir: meta/, data/, videos/).
# Knobs, plate and optional env: _vwam_robodojo.sh, with ROBOTWIN_ in place of ROBODOJO_ (no task subset here), and the
# default run name vwam_robotwin_<arm>_<init>_b<GBS>_<k>k (or _<n>it).

_VWAM_BENCH=robotwin
_VWAM_ENV=ROBOTWIN
_VWAM_TITLE="RoboTwin 2.0"
_VWAM_DATA=RoboTwin_lerobot_v30
_VWAM_TOML=examples/toml/sft_config/action_expert_robotwin_h48_latent2_sharedsched_4gpu_b64_60k.toml
# 48 actions at 15 Hz (3.2 s) against every 6th frame: 48 / 6 + 1 = 9 frames.
_VWAM_CHUNK=48
_VWAM_RATIO=6
source "$(dirname "${BASH_SOURCE[0]}")/_vwam_robodojo.sh"
