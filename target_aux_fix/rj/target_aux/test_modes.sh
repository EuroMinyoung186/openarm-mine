#!/bin/bash
# rj 12-03: test of the target label modes (corners / centre / mask) on one aug set + one type3k1201b set:
# project_targets run -> labels; loss of each mode on random heads; overlay PNG (render_an_grey frame + mask + centre).
set -uo pipefail
V3=/rlwrld-unified-checkpoints/minyoung/vwam/vwam_rj3; H=/sjw_alinlab/home/minyoung
RG=/sjw_alinlab3/home/suhyeok/miniconda3/envs/robocasa_gr1/bin/python
T=$H/openarm_sim_data/target_aux_test1203; mkdir -p $T
A=$(head -1 /rlwrld-unified-checkpoints/minyoung/vwam/openarm_index/oa_augonly1203_sets.txt)
B=$H/openarm_sim_data/s2l_carry/shard_00/bottle
printf "%s\n%s\n" $A $B > $T/sets.txt
cd $V3
WORKERS=2 $RG rj/target_aux/project_targets.py run $T/sets.txt $T 2>&1 | tail -3
for m in corners centre mask; do
OA_TARGET_MODE=$m $V3/.venv/bin/python - <<EOF
import sys, os, glob, json, numpy as np, torch
sys.path.insert(0, "rj/target_aux"); import rj_target_aux as R
for d in open("$T/sets.txt").read().split():
    kp, vis = R.target_labels("$T", d + "/lerobot", 0, list(range(0, 61, 4)))
    heats = [torch.randn(16, R.K, 48, 64)]
    l, px, n = R.target_loss(heats, [kp], [vis])
    print("$m", d.split("openarm_sim_data/")[1], "labels", tuple(kp.shape), "valid", int(vis.sum()),
          "loss %.3f metric %.3f n %d" % (float(l), float(px), n), "mask frac %.3f" % float(kp.mean()) if "$m" == "mask" else "")
EOF
done
# overlay: render_an_grey frames of episode 0 with the mask outline (green) and the centre (red)
$RG - <<EOF
import numpy as np, cv2, glob, os
T = "$T"
rows = []
for d in open(T + "/sets.txt").read().split():
    key = os.path.realpath(d + "/lerobot").strip("/").replace("/", "__")
    z = np.load(f"{T}/{key}/targets.npz")
    vids = sorted(glob.glob(d + "/render_an_grey/videos/**/episode_000000.mp4", recursive=True)) or \
           sorted(glob.glob(d + "/render_an/videos/**/episode_000000.mp4", recursive=True))
    cap = cv2.VideoCapture(vids[0]) if vids else None
    L = len(z["ep0_hn"]); row = []
    for t in (0, L // 3, 2 * L // 3, L - 1):
        img = np.full((320, 512, 3), 40, np.uint8)
        if cap is not None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, t); ok, fr = cap.read()
            if ok: img = cv2.resize(fr, (512, 320))
        lb = np.zeros((192, 256, 3), np.uint8); lb[16:176] = cv2.resize(img, (256, 160), interpolation=cv2.INTER_AREA)
        k = int(z["ep0_hn"][t])
        if k >= 3:
            ov = lb.copy(); cv2.fillConvexPoly(ov, np.round(z["ep0_hull"][t, :k].astype(np.float32)).astype(np.int32), (0, 200, 0))
            lb = cv2.addWeighted(lb, 0.55, ov, 0.45, 0)
        c = z["ep0_ctr"][t, 0].astype(float); cv2.circle(lb, (int(round(c[0])), int(round(c[1]))), 3, (0, 0, 255), -1)
        for p in z["ep0_kp"][t].astype(float): cv2.circle(lb, (int(round(p[0])), int(round(p[1]))), 2, (255, 160, 0), -1)
        row.append(cv2.resize(lb, (512, 384), interpolation=cv2.INTER_NEAREST))
    rows.append(np.concatenate(row, 1))
cv2.imwrite(T + "/overlay.png", np.concatenate(rows, 0)); print("overlay", T + "/overlay.png")
EOF
echo TEST_MODES_DONE
