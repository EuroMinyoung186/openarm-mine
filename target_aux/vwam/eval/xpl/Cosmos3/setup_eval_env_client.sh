#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

# Environment side of eval.sh: the benchmark's simulator client (RoboDojo: Isaac Sim, RoboTwin 2.0: SAPIEN) through
# XPolicyLab's utils/setup_env_client.sh, as in XPolicyLab's demo_policy. XPL_ROOT as in setup_eval_policy_server.sh;
# the client runs in <XPL_ROOT>/.., where the benchmark writes its cwd-relative eval_result/.
#   args: bench task ckpt_name env_cfg_type action_type seed env_gpu_id <eval conda env> additional_info port [host]
set -euo pipefail
bench_name=${1}; task_name=${2}; ckpt_name=${3}; env_cfg_type=${4}; action_type=${5}; seed=${6}; env_gpu_id=${7}
eval_env_conda_env=${8}; additional_info=${9}; policy_server_port=${10}; policy_server_ip=${11:-localhost}
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="${XPL_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"; BENCH_ROOT="$(cd "${XPL_ROOT}/.." && pwd)"
policy_name="$(basename "${SCRIPT_DIR}")"
bash "${XPL_ROOT}/utils/setup_env_client.sh" "${XPL_ROOT}/utils" "${SCRIPT_DIR}/deploy.yml" "${eval_env_conda_env}" \
  "${policy_server_port}" "${bench_name}" "${task_name}" "${env_cfg_type}" "${policy_name}" "${additional_info}" \
  "${BENCH_ROOT}" "${seed}" "${env_gpu_id}" "${policy_server_ip}"
