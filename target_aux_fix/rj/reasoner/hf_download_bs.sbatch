#!/bin/bash
# rj 11-30 (user approved "전체 17.5GB (v3 박스까지)"): Qwen/Qwen3-VL-8B-Instruct from huggingface.co (Apache-2.0) --
# 4 safetensors shards (17,534,339,512 bytes) + index + configs -- into the VWAM HF cache (env.sh HF_HOME). The reasoner
# loads its model.visual.* (shard 4); rj/reasoner/boxes_real.py runs the whole model for the teleop v3 boxes. CPU job.
set -uo pipefail
mkdir -p -- "${CODE_OUTPUT_DIR:-/tmp}"
V=/rlwrld-unified-checkpoints/minyoung/vwam
source $V/env.sh
echo "hf download $(hostname) $(date -Is) HF_HOME=$HF_HOME"
$V/vwam_rj3/.venv/bin/python - <<'PY'
from huggingface_hub import snapshot_download
p = snapshot_download("Qwen/Qwen3-VL-8B-Instruct", allow_patterns=["*.json", "*.safetensors", "*.txt"], max_workers=4)
import os
print("HF_DOWNLOAD_DONE", p, sorted((f, os.path.getsize(os.path.join(p, f))) for f in os.listdir(p) if f.endswith(".safetensors")))
PY
