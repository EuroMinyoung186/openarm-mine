#!/bin/bash
# rj 11-30 (target aux runs): target box corner labels for the 20k mix sets (rj/target_aux/project_targets.py): the
# base-frame check + overlay PNG on two sets, then every set -> <out>/<lerobot key>/targets.npz. CPU job.
#   ./rj/target_aux/targets_bs.sbatch [set list] [out root]
set -uo pipefail
mkdir -p -- "${CODE_OUTPUT_DIR:-/tmp}"
H=/sjw_alinlab/home/minyoung
L=${1:-$H/openarm_sim_data/lists/boxes_mix20k_sets.txt}; OUTR=${2:-$H/openarm_sim_data/target_aux}
PY=/sjw_alinlab3/home/suhyeok/miniconda3/envs/robocasa_gr1/bin/python
cd /rlwrld-unified-checkpoints/minyoung/vwam/vwam_rj3
echo "targets $(hostname) $(date -Is) cpus=$(nproc)"
C1=$(grep -m1 -E "s2l_v2lv_r/shard_[0-9]+/box" $L); C2=$(grep -m1 s2l_v2lv_l $L); C3=$(grep -m1 s2l_carry $L)
$PY rj/target_aux/project_targets.py check $C1 $C2 $C3 2>&1 | grep -E "^\[check\]|Error|Traceback" | tail -12
WORKERS=$(( $(nproc) > 16 ? 16 : $(nproc) )) $PY rj/target_aux/project_targets.py run $L $OUTR 2>&1 | tail -110
n=$(ls $OUTR/*/targets.npz 2>/dev/null | wc -l); m=$(wc -l < $L)
echo "TARGETS_SETS $n / $m"
[ $n -ge $m ]
