#!/bin/bash
# rj 12-01 19:25 (user "mlxp 지금걸로 학습 올려서 ... slurm에서 안돌린애가 우선"): the four runs not running on Slurm -> MLXP
cd /rlwrld-unified-checkpoints/minyoung/vwam/vwam_rj2
VWAM_TREE=vwam_rj2 nice -n 10 bash rj/mlxp_vwam_sync_bs.sbatch \
  "oa_type3k1201b:norender oa_type3k1201b_v3:oursie oa_type3k1201b:rgbcurie oa_type3k1201b_v3:rgbcurie" \
  /rlwrld-unified-checkpoints/minyoung/vwam/openarm_index/oa_type3k1201b_sets.txt && echo MLXP4_DONE
