#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

# Video-WAM RoboTwin 2.0 (50 bimanual tasks): the base_wam arm of examples/_vwam_robotwin.sh, optionally changed knob by
# knob; vwam/train.sh runs a config file through it.
#
# Usage (repository root):
#   VWAM_ARM=base_wam VWAM_IMAGE_AUG=moderate_allview RUN_NAME=<name> ROBOTWIN_ROOT=<RoboTwin_lerobot_v30> \
#       bash examples/launch_vwam_robotwin.sh
#   VWAM_DRY_RUN=1 VWAM_ARM=base_wam ROBOTWIN_ROOT=<...> bash examples/launch_vwam_robotwin.sh   # overrides only
# Arm, knobs and plates: examples/_vwam_robotwin.sh, examples/_vwam_robodojo.sh, docs/vwam/recipes.md.

: "${VWAM_ARM:?VWAM_ARM must name an arm (examples/_vwam_robotwin.sh lists it)}"
source "$(dirname "${BASH_SOURCE[0]}")/_vwam_robotwin.sh"
