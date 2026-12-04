#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

# Video-WAM RoboDojo (35 bimanual tasks): the base_wam arm of examples/_vwam_robodojo.sh, optionally changed knob by knob;
# vwam/train.sh runs a config file through it.
#
# Usage (repository root):
#   VWAM_ARM=base_wam VWAM_IMAGE_AUG=moderate_allview RUN_NAME=<name> ROBODOJO_ROOT=<RoboDojo_lerobot_v30_video> \
#       bash examples/launch_vwam_robodojo.sh
#   VWAM_DRY_RUN=1 VWAM_ARM=base_wam ROBODOJO_ROOT=<...> bash examples/launch_vwam_robodojo.sh   # overrides only
# Arm, knobs and plates: examples/_vwam_robodojo.sh, docs/vwam/recipes.md.

: "${VWAM_ARM:?VWAM_ARM must name an arm (examples/_vwam_robodojo.sh lists it)}"
source "$(dirname "${BASH_SOURCE[0]}")/_vwam_robodojo.sh"
