#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

# Video-WAM RoboCasa GR00T-300: an arm of examples/_vwam_robocasa.sh (base_wam or base_wam_fred), optionally changed knob by knob;
# vwam/train.sh runs a config file through it.
#
# Usage (repository root):
#   VWAM_ARM=base_wam VWAM_ACTION_SCHEDULE=independent RUN_NAME=<name> ROBOCASA_GR00T_ROOT=<robocasa_mg_gr00t_300> \
#       bash examples/launch_vwam_robocasa.sh
#   VWAM_DRY_RUN=1 VWAM_ARM=<arm> ROBOCASA_GR00T_ROOT=<...> bash examples/launch_vwam_robocasa.sh   # overrides only
# Arms, knobs and plates: examples/_vwam_robocasa.sh, docs/vwam/recipes.md.

: "${VWAM_ARM:?VWAM_ARM must name an arm (examples/_vwam_robocasa.sh lists them)}"
source "$(dirname "${BASH_SOURCE[0]}")/_vwam_robocasa.sh"
