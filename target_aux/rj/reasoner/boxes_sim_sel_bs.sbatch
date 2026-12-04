#!/bin/bash
#SBATCH --gpus=1
#SBATCH --requeue
#SBATCH --exclude=worker-node100,worker-node1000
# rj 12-01 (user "박스 학습에 쓰는 편만 하게 바꿔"): boxes_sim_bs.sbatch, but only the episodes of a selection tsv
# (default lists/type3k1201.tsv, 26,108 of the 53,028 success episodes in its 79 sets). Done = every selected episode of
# the set has its episode_XXXXXX.json and the set has _target_meta.json. Full log in <boxes_root>/_logs/.
#   ./rj/reasoner/boxes_sim_sel_bs.sbatch <set list> [tsv] [boxes_root=~/openarm_sim_data/boxes] [stride=1]
# rj 12-02 (user "78개 장난하냐"): ONE job walks the sets of the list one after another (finished sets are skipped, so a
# requeue resumes). Submitted as --array 0-7 (user "shard는 8개만") each task takes 1/8 of the list (~10 sets);
# BOX_SETS_PER_TASK=N forces N sets per task.
set -uo pipefail
# rj 12-02: BOX_FIRST_ONLY=1 (default below) = boxes of frame 0 only (first-frame reasoner); BOX_NUM_ENVS (default 256)
export BOX_FIRST_ONLY=${BOX_FIRST_ONLY-1}
umask 022
LIST=${1:?set list}; SEL=${2:-/sjw_alinlab/home/minyoung/openarm_sim_data/lists/type3k1201.tsv}
BR=${3:-/sjw_alinlab/home/minyoung/openarm_sim_data/boxes}; STRIDE=${4:-1}
NL=$(grep -c . $LIST); PER=${BOX_SETS_PER_TASK:-0}   # 0 = split the list evenly over the array tasks (no array = all)
if [ "$PER" -le 0 ]; then C=${SLURM_ARRAY_TASK_COUNT:-1}; PER=$(( (NL + C - 1) / C )); fi
A=${SLURM_ARRAY_TASK_ID:-0}; L0=$((A * PER + 1)); L1=$(((A + 1) * PER)); [ $L1 -le $NL ] || L1=$NL
mkdir -p -- "${CODE_OUTPUT_DIR:-/tmp}" $BR/_logs
S=/sjw_alinlab/home/minyoung/sim2real-dpp
T=/rlwrld-unified-checkpoints/minyoung/vwam/vwam_rj3
export CONDA_ROOT=/sjw_alinlab/home/minyoung/miniforge3; export CONDA_EXE=$CONDA_ROOT/bin/conda ISAACLAB=/sjw_alinlab/home/minyoung/IsaacLab
export OPENARM_ASSETS=$S/openarm-sim/external
export OPENARM_CONTAINER_RAND=0,0,0,0   # bin pieces kinematic; each episode's recorded offset / yaw is written per slot
export PYTHONPATH="${PYTHONPATH:-}"
set +u; source $S/openarm-sim/activate.sh; set -u
need() {   # selected episode indices of this set without a box file -> count
  python3 - "$SEL" "$(realpath -m $D/lerobot)" "$K" <<'EOF'
import csv, os, sys
sel, lr, k = sys.argv[1:4]
idx = [int(r["episode_index"]) for r in csv.DictReader(open(sel), delimiter="\t") if os.path.realpath(r["lerobot"]) == lr]
miss = [e for e in idx if not os.path.isfile(f"{k}/episode_{e:06d}.json")]
print(len(miss), len(idx))
EOF
}
echo "boxes-sim-sel sets $L0-$L1 of $NL host=$(hostname) $(date -Is)"
BAD=0
for n in $(seq $L0 $L1); do
  i=$((n - 1))
  D=$(sed -n "${n}p" $LIST); [ -n "$D" ] || continue
  OBJ=$(basename $D); OUT=$(dirname $D)
  K=$BR/$(realpath -m $D/lerobot | sed 's#^/##; s#/#__#g')
  read MISS NSEL < <(need)
  echo "[$n/$NL] $D selected=$NSEL missing=$MISS $(date -Is)"
  if [ "$MISS" -gt 0 ] || [ ! -f $K/_target_meta.json ]; then
    export TMPDIR=/tmp/minyoung_isaac_${SLURM_JOB_ID:-x}_$i; mkdir -p $TMPDIR
    LOGF=$BR/_logs/$(basename $K)_${SLURM_JOB_ID:-x}_$i.log
    (cd $S && $ISAACLAB/isaaclab.sh -p $T/rj/reasoner/boxes_sim.py --object $OBJ --out_root $OUT --boxes_root $BR \
      --stride $STRIDE --only_tsv $SEL --num_envs ${BOX_NUM_ENVS:-256} ${BOX_FIRST_ONLY:+--first_only} \
      --headless --enable_cameras > $LOGF 2>&1)
    grep -aE "^\[boxes-sim\]|Error|Traceback" $LOGF | tail -8
    read MISS NSEL < <(need)
  fi
  if [ "$MISS" -eq 0 ] && [ -f $K/_target_meta.json ]; then
    echo "BOXES_SIM_DONE $D $NSEL $(date -Is)" | tee -a "${MODEL_OUTPUT_DIR:-/tmp}/done.txt"
  else
    echo "BOXES_SIM_INCOMPLETE $D missing $MISS of $NSEL"; BAD=$((BAD + 1))
  fi
done
echo "boxes-sim-sel finished sets $L0-$L1, incomplete=$BAD $(date -Is)"
[ $BAD -eq 0 ]
