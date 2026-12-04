#!/bin/bash
# rj 12-02 18:05 "Disk quota exceeded" killed DPP 385427 / boxes 385848 / target 382563 / wide collection 385187-385189
# (home quota, df shows nothing). Measure the home by directory (depth 3) -> vwam/logs/home_du_<date>.txt. Read only.
set -uo pipefail
mkdir -p -- "${CODE_OUTPUT_DIR:-/tmp}"
O=/rlwrld-unified-checkpoints/minyoung/vwam/logs/home_du_$(date +%m%d_%H%M).txt
du -x --max-depth=3 /sjw_alinlab/home/minyoung 2>/dev/null | sort -n | tail -80 | awk "{printf \"%.1fG\t%s\n\", \$1/1048576, \$2}" > $O
echo "HOME_DU_DONE $O"
