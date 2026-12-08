#!/bin/bash
#SBATCH --gpus=1
#SBATCH --requeue
# rj 11-30 (user: reasoner on rgb current + target aux loss): rj/reasoner/boxes_sim.py over a list of sim sets
# (one line = <openarm_sim_data>/<set>/shard_XX/<object>, array task i = line i): exact object boxes on the
# (jittered) rgb camera for the reasoner text + _target_meta.json (target 3D box, robot root, base-frame check).
# Needs no LeRobot conversion (replays raw/episodes/*_success.h5 in the converter's order). Resumes per episode.
#   ./rj/reasoner/boxes_sim_bs.sbatch <set list> [boxes_root=~/openarm_sim_data/boxes] [stride=1]
set -uo pipefail
umask 022
LIST=${1:?set list}; BR=${2:-/sjw_alinlab/home/minyoung/openarm_sim_data/boxes}; STRIDE=${3:-1}
i=${SLURM_ARRAY_TASK_ID:-0}
D=$(sed -n "$((i + 1))p" $LIST); [ -n "$D" ] || { echo "no line $i in $LIST"; exit 2; }
OBJ=$(basename $D); OUT=$(dirname $D)
mkdir -p -- "${CODE_OUTPUT_DIR:-/tmp}" $BR
S=/sjw_alinlab/home/minyoung/sim2real-dpp
T=/rlwrld-unified-checkpoints/minyoung/vwam/vwam_rj3
export CONDA_ROOT=/sjw_alinlab/home/minyoung/miniforge3; export CONDA_EXE=$CONDA_ROOT/bin/conda ISAACLAB=/sjw_alinlab/home/minyoung/IsaacLab
export OPENARM_ASSETS=$S/openarm-sim/external
export OPENARM_CONTAINER_RAND=0,0,0,0   # bin pieces kinematic; each episode's recorded offset / yaw is written per slot
export TMPDIR=/tmp/minyoung_isaac_${SLURM_JOB_ID:-x}_$i; mkdir -p $TMPDIR
export PYTHONPATH="${PYTHONPATH:-}"
set +u; source $S/openarm-sim/activate.sh; set -u
cd $S
echo "boxes-sim $D eps=$(ls $D/raw/episodes/*_success.h5 | wc -l) host=$(hostname) $(date -Is)"
$ISAACLAB/isaaclab.sh -p $T/rj/reasoner/boxes_sim.py --object $OBJ --out_root $OUT --boxes_root $BR --stride $STRIDE \
  --num_envs 64 --headless --enable_cameras 2>&1 | grep -E "^\[boxes-sim\]|Error|error|Traceback" | grep -v "^$" | tail -40
K=$BR/$(realpath -m $D/lerobot | sed 's#^/##; s#/#__#g')
n=$(ls $D/raw/episodes/*_success.h5 | wc -l); m=$(ls $K/episode_*.json 2>/dev/null | wc -l)
[ $m -ge $n ] && [ -f $K/_target_meta.json ] || { echo "BOXES_SIM_INCOMPLETE $D $m/$n"; exit 1; }
echo "BOXES_SIM_DONE $D $m $(date -Is)" | tee "${MODEL_OUTPUT_DIR:-/tmp}/done_$i.txt"
