#!/bin/bash
#SBATCH --gpus=1
#SBATCH --exclude=worker-node100,worker-node1000
# rj 12-01: 377876 box tasks hung 6 h with 0 episodes (kit shut down ~4 min after start, python stayed alive; the real
# error was hidden by the grep | tail filter of boxes_sim_bs.sbatch). Same environment, 4 envs, one set, NO filter,
# faulthandler on, hard timeout -> shows the traceback. Output to a scratch boxes root (not the real one).
set -uo pipefail
umask 022
D=${1:-/sjw_alinlab/home/minyoung/openarm_sim_data/s2l_carry/shard_00/ball}
OBJ=$(basename $D); OUT=$(dirname $D); BR=/sjw_alinlab/home/minyoung/openarm_sim_data/boxes_debug_1201
mkdir -p -- "${CODE_OUTPUT_DIR:-/tmp}" $BR
S=/sjw_alinlab/home/minyoung/sim2real-dpp
T=/rlwrld-unified-checkpoints/minyoung/vwam/vwam_rj3
export CONDA_ROOT=/sjw_alinlab/home/minyoung/miniforge3; export CONDA_EXE=$CONDA_ROOT/bin/conda ISAACLAB=/sjw_alinlab/home/minyoung/IsaacLab
export OPENARM_ASSETS=$S/openarm-sim/external
export OPENARM_CONTAINER_RAND=0,0,0,0
export TMPDIR=/tmp/minyoung_isaac_dbg_${SLURM_JOB_ID:-x}; mkdir -p $TMPDIR
export PYTHONPATH="${PYTHONPATH:-}" PYTHONFAULTHANDLER=1 PYTHONUNBUFFERED=1
set +u; source $S/openarm-sim/activate.sh; set -u
cd $S
echo "boxes-sim DEBUG $D host=$(hostname) $(date -Is)"
# 12-01 12:10: first debug run (381334) printed nothing: the pipe into tail only flushes at exit and SIGINT did not
# stop the hung process -> write straight to a file, KILL after 15 min (+30 s).
LOG=$BR/debug_${SLURM_JOB_ID:-x}.log
timeout -k 30 900 $ISAACLAB/isaaclab.sh -p $T/rj/reasoner/boxes_sim.py --object $OBJ --out_root $OUT --boxes_root $BR --stride 1 \
  --num_envs 4 --headless --enable_cameras > $LOG 2>&1
RC=$?
grep -avE "Replicator:|deregister|\[Info\]" $LOG | tail -n 150
echo "rc=$RC $(date -Is)"
ls $BR/*/ 2>/dev/null | head