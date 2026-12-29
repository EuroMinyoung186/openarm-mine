#!/bin/bash
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --exclude=worker-node100,worker-node1000
# rj13 12-15 (user "학습 다 돌아간거 huggingface 올려줘"): upload finished retrain runs (60k model weights) to
# Eurong2/rldx2-openarm-retrain1213. GPU partitions reject GPU-less jobs, hence --gpus=1 (unused).
#   rj/hf_r1213_upload_bs.sbatch [run ...]
set -uo pipefail
mkdir -p -- "${CODE_OUTPUT_DIR:-/tmp}"
cd /rlwrld-unified-checkpoints/minyoung/vwam/vwam_rj13
nice -n 19 .venv/bin/python -u rj/hf_r1213_upload.py "$@"
