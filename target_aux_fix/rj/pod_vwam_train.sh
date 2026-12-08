#!/bin/bash
# 2026-11-23 user "mlxp에서 최대한 돌리게끔": one RLDX-2 OpenArm run (rj/train_openarm.sh, 4 x H200) inside an MLXP pod.
# The Slurm paths are recreated as links: /sjw_alinlab/home/minyoung -> the F3A mirror (data, the VWAM venv and the conda
# base it points to), /rlwrld-unified-checkpoints/minyoung -> /data/rlwrld-unified-checkpoints/minyoung (vwam: code,
# checkpoints, hf, indexes). Synced by rj/mlxp_vwam_sync_bs.sbatch. Runs go to vwam/rj_runs_mlxp (Slurm: rj_runs).
# env: RJ_VARIANT, OA_INDEX_NAME (oa_sim | oa_sim_v3)
set -uo pipefail
M=/data/minyoung/f3a_mirror
mkdir -p /sjw_alinlab/home /rlwrld-unified-checkpoints
ln -sfn $M/sjw_home /sjw_alinlab/home/minyoung
ln -sfn /data/rlwrld-unified-checkpoints/minyoung /rlwrld-unified-checkpoints/minyoung
V=/rlwrld-unified-checkpoints/minyoung/vwam
[ -f $V/openarm_index/MLXP_VWAM_SYNC_DONE ] || { echo "FATAL: vwam not synced"; exit 1; }
export HOME=/tmp/vwam_home; mkdir -p $HOME
export RJ_VARIANT=${RJ_VARIANT:?} OA_INDEX=$V/openarm_index/${OA_INDEX_NAME:?}.json OUTPUT_ROOT=$V/rj_runs_mlxp
export TCMALLOC=0   # no system libtcmalloc in this image
cd $V/${VWAM_TREE:-vwam_rj}   # 11-27: vwam_rj2 = the release-2026-11 recipe (OA_RECIPE=rel2611, OA_TASK_BALANCE from the Job)
echo "[pod] $(date -Is) $HOSTNAME tree $PWD variant $RJ_VARIANT index $OA_INDEX task_balance ${OA_TASK_BALANCE:-off}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
# 11-23: groot:v1 has no libav* shared libs -> torchcodec dlopen died in every DataLoader worker (all six runs, 3 x each).
# Same fix as the other RLDX-2 jobs on this image (suhyeok dev1120): apt ffmpeg (22.04 -> libavutil.so.56 -> core4).
rm -f /etc/apt/sources.list.d/cuda*.list /etc/apt/sources.list.d/*nvidia*.list 2>/dev/null || true
APT_OK=0
for i in 1 2 3; do apt-get update -qq && apt-get install -y -qq ffmpeg > /dev/null && { APT_OK=1; break; }; echo "apt retry $i"; sleep 15; done
[ "$APT_OK" = 1 ] || { echo "FATAL apt/ffmpeg"; exit 1; }
$PWD/.venv/bin/python -c "from torchcodec.decoders import VideoDecoder; print('[pod] torchcodec ok')" || { echo "FATAL torchcodec"; exit 1; }
if [ "$RJ_VARIANT" != norender ]; then $PWD/.venv/bin/python rj/check_openarm_render.py $OA_INDEX || exit 1; fi
# rj 11-30 23:00 (user "GPU 2개로", then 23:10 "그럼 32로" -> GBS 32 in the Job env): 2 x H200 (NPROC_PER_NODE=2) ->
# 16 samples per GPU (32 with GBS 64). The 4-GPU runs peaked at 59 GB (16 per GPU) of 141 GB, so 32 should fit; OOM_FALLBACK: if the first
# try dies on CUDA OOM, the same run (same RUN_NAME, GBS 64, resumes from its latest checkpoint) goes on with GRAD_ACCUM=2.
bash rj/train_openarm.sh 2>&1 | tee /tmp/train_try1.log; rc=${PIPESTATUS[0]}
if [ $rc != 0 ] && [ -z "${GRAD_ACCUM:-}" ] && grep -qiE "CUDA out of memory|OutOfMemoryError" /tmp/train_try1.log; then
  echo "[pod] OOM at 32 per GPU -> GRAD_ACCUM=2 (16 per GPU x 2 GPUs x 2 = 64) $(date -Is)"
  pkill -9 -f cosmos_framework.scripts.train 2>/dev/null; sleep 20
  GRAD_ACCUM=2 bash rj/train_openarm.sh; rc=$?
fi
exit $rc
