#!/bin/bash
# rj 12-02 user "quota 너도 지워야 하긴 하니깐 10월 이후로 수정 안 된 애는 지워": READ-ONLY scan of the home.
# One find pass; per depth-1 and depth-2 entry: total size and the newest mtime inside. Entries whose newest mtime is
# before 2026-10-01 are deletion candidates -- the list goes to the user first, nothing is deleted here.
set -uo pipefail
mkdir -p -- "${CODE_OUTPUT_DIR:-/tmp}"
H=/sjw_alinlab/home/minyoung; O=/rlwrld-unified-checkpoints/minyoung/vwam/logs/home_scan_1202; mkdir -p $O
CUT=$(date -d 2026-10-01 +%s)
find $H -xdev -mindepth 1 -printf "%T@ %s %P\n" 2>/dev/null | awk -v cut=$CUT -v o=$O "
{ t=\$1; s=\$2; p=\$0; sub(/^[^ ]+ [^ ]+ /, \"\", p); n=split(p, a, \"/\");
  k1=a[1]; S1[k1]+=s; if (t>M1[k1]) M1[k1]=t;
  if (n>=2) { k2=a[1] \"/\" a[2]; S2[k2]+=s; if (t>M2[k2]) M2[k2]=t } }
END { for (k in S1) printf \"%.2f\t%s\t%s\t%s\n\", S1[k]/1e9, strftime(\"%Y-%m-%d\", M1[k]), (M1[k]<cut?\"OLD\":\"new\"), k > o \"/depth1.tsv\";
      for (k in S2) printf \"%.2f\t%s\t%s\t%s\n\", S2[k]/1e9, strftime(\"%Y-%m-%d\", M2[k]), (M2[k]<cut?\"OLD\":\"new\"), k > o \"/depth2.tsv\" }"
sort -rn -o $O/depth1.tsv $O/depth1.tsv; sort -rn -o $O/depth2.tsv $O/depth2.tsv
echo "HOME_SCAN_DONE $(date -Is)"; head -40 $O/depth1.tsv
