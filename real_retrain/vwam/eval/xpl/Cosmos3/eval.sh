#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

# One task on one machine, XPolicyLab's eval.sh convention (as in its demo_policy): this adapter's policy server
# (setup_eval_policy_server.sh, on a free port) and the benchmark's simulator client (setup_eval_env_client.sh).
#   bash eval.sh <bench> <task> <ckpt_name> <env_cfg_type> <action_type> <seed> <policy_gpu_id> <env_gpu_id> \
#     <policy python> <eval conda env>
# The Video-WAM policy server must already be up (COSMOS3_URL and the other COSMOS3_* variables, model.py); the
# vwam/eval/eval_robodojo_task.sh and eval_robotwin_task.sh scripts start it and call this one.
set -euo pipefail
bench_name=${1}; task_name=${2}; ckpt_name=${3}; env_cfg_type=${4}; action_type=${5}; seed=${6}; policy_gpu_id=${7}
env_gpu_id=${8}; policy_env=${9}; eval_env_conda_env=${10}
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="${XPL_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"; UTILS_DIR="${XPL_ROOT}/utils"
policy_server_port=$(bash "${UTILS_DIR}/get_free_port.sh"); policy_server_ip="localhost"
additional_info="ckpt_name=${ckpt_name},action_type=${action_type}"
cleanup() { [[ -n "${SERVER_PID:-}" ]] && { pkill -P "${SERVER_PID}" 2>/dev/null || true; kill "${SERVER_PID}" 2>/dev/null || true; }; }
trap cleanup EXIT
echo "[MAIN] start the adapter's policy server, port=${policy_server_port}"
bash "${SCRIPT_DIR}/setup_eval_policy_server.sh" "${bench_name}" "${task_name}" "${ckpt_name}" "${env_cfg_type}" \
  "${action_type}" "${seed}" "${policy_gpu_id}" "${policy_env}" "${policy_server_port}" &
SERVER_PID=$!
bash "${UTILS_DIR}/wait_for_policy_server.sh" "${policy_server_ip}" "${policy_server_port}" "${SERVER_PID}" "Policy server" 600
# Some XPolicyLab revisions (RoboDojo's) read deploy.yml with the shell's `python` before their client script
# activates the eval env, so the env is activated here first. conda's activation scripts read unset variables.
set +u
if source "$(conda info --base 2>/dev/null)/etc/profile.d/conda.sh" 2>/dev/null && conda activate "${eval_env_conda_env}" 2>/dev/null; then
  echo "[MAIN] client shell: conda env ${eval_env_conda_env} ($(command -v python))"
else
  echo "[MAIN] could not activate conda env ${eval_env_conda_env}; the client scripts use $(command -v python)"
fi
set -u
echo "[MAIN] start the simulator client, server=${policy_server_ip}:${policy_server_port}"
bash "${SCRIPT_DIR}/setup_eval_env_client.sh" "${bench_name}" "${task_name}" "${ckpt_name}" "${env_cfg_type}" \
  "${action_type}" "${seed}" "${env_gpu_id}" "${eval_env_conda_env}" "${additional_info}" "${policy_server_port}" \
  "${policy_server_ip}"
echo "[MAIN] eval finished"
