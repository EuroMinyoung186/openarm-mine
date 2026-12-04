#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

# Policy side of eval.sh: XPolicyLab's setup_policy_server.py with this adapter (model.py, an HTTP client of the
# Video-WAM policy server named in COSMOS3_URL), as XPolicyLab's demo_policy starts its server.
#   args: bench task ckpt_name env_cfg_type action_type seed policy_gpu_id <policy python> port [host]
# <policy python>: a python executable, or a venv dir (<dir>/bin/python), with XPolicyLab's dependencies (numpy, pyyaml,
# websockets, msgpack-numpy, pydantic, opencv, h5py). XPL_ROOT overrides the XPolicyLab tree derived from this script's
# path (a per-task workspace whose XPolicyLab is the benchmark's).
set -euo pipefail
bench_name=${1}; task_name=${2}; ckpt_name=${3}; env_cfg_type=${4}; action_type=${5}; seed=${6}; policy_gpu_id=${7}
policy_env=${8}; policy_server_port=${9}; policy_server_host=${10:-localhost}
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="${XPL_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"; BENCH_ROOT="$(cd "${XPL_ROOT}/.." && pwd)"
policy_name="$(basename "${SCRIPT_DIR}")"
if [[ -x "${policy_env}" && ! -d "${policy_env}" ]]; then PY="${policy_env}"
elif [[ -x "${policy_env}/bin/python" ]]; then PY="${policy_env}/bin/python"
else echo "[SERVER][ERROR] policy env '${policy_env}' is neither a python executable nor a venv dir" >&2; exit 1; fi
export PYTHONPATH="${BENCH_ROOT}:${XPL_ROOT}"
echo "[SERVER] policy=${policy_name} task=${task_name} port=${policy_server_port} python=${PY} ckpt=${ckpt_name}"
# A missing dependency fails here, in one line, instead of after the simulator has started.
"${PY}" -c "import XPolicyLab.policy.${policy_name}.model, client_server.ws.model_server" \
  || { echo "[SERVER][ERROR] cannot import the adapter or XPolicyLab's ws server with ${PY}" >&2; exit 1; }
exec env PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore::UserWarning CUDA_VISIBLE_DEVICES="${policy_gpu_id}" \
  "${PY}" "${XPL_ROOT}/setup_policy_server.py" --config_path "${SCRIPT_DIR}/deploy.yml" \
  --overrides port="${policy_server_port}" host="${policy_server_host}" bench_name="${bench_name}" task_name="${task_name}" \
              ckpt_name="${ckpt_name}" env_cfg_type="${env_cfg_type}" seed="${seed}" policy_name="${policy_name}" \
              action_type="${action_type}"
