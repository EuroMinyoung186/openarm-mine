"""rj 12-06: the rgb-target labels after the train rgb crop, drawn on the cropped rgb exactly as the dataset makes them
(sample_cosmos_aug_params + apply_cosmos_image_aug_train on the frames, rj_target_aux.target_labels(crop=prm)).
    OA_TARGET_ITEM=rgb OA_TARGET_ROOT=<rgb labels> OA_TARGET_MODE=<corners|mask> python check_rgb_crop_labels.py <index json> <out png> [n=6]"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from cosmos_framework.data.generator.action.image_aug import apply_cosmos_image_aug_train, sample_cosmos_aug_params
from cosmos_framework.model.generator import rj_target_aux as rta
from lerobot.datasets.video_utils import decode_video_frames

idx, out_png = sys.argv[1], sys.argv[2]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 6
d = json.load(open(idx))
eps = [e for e in d["episodes"] if "teleop_v3" not in d["roots"][e["root"]]["data"] and e["split"] == "train"]
rng = np.random.default_rng(0)
rows = []
for e in [eps[int(k)] for k in rng.choice(len(eps), N, replace=False)]:
    r = d["roots"][e["root"]]["data"]
    i = int(e["episode_index"])
    vid = sorted(Path(r).glob(f"videos/chunk-*/{d['rgb_key']}/episode_{i:06d}.mp4"))[0]
    t0 = int(e.get("start", 0)) + 10
    frames = [t0, t0 + 16, t0 + 32]
    fr = decode_video_frames(str(vid), [f / 20.0 for f in frames], 0.05)          # [F,C,H,W] 0..1
    torch.manual_seed(int(rng.integers(1 << 30)))
    prm = sample_cosmos_aug_params(fr.shape[-2], fr.shape[-1], stronger=False, moderate=False)
    fr = (fr * 255).clamp(0, 255).to(torch.uint8)                                 # the dataset augments uint8
    cr = apply_cosmos_image_aug_train(fr, prm, do_crop=True, do_rotate=False, do_hue=False)
    root = __import__("os").environ["OA_TARGET_ROOT"]
    kp0, vis0 = rta.target_labels(root, r, i, frames)
    kp1, vis1 = rta.target_labels(root, r, i, frames, crop=prm)
    row = []
    for k in range(len(frames)):
        for img_t, kp, vis, tag in ((fr[k], kp0, vis0, "raw"), (cr[k], kp1, vis1, f"crop i{prm['i']} j{prm['j']} {prm['h']}x{prm['w']}")):
            x = img_t.float()
            x = x / 255.0 if x.max() > 1.5 else x
            img = cv2.cvtColor((x.clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            img = np.ascontiguousarray(img)
            if rta.MODE == "mask":
                m = cv2.resize(kp[k].numpy().astype(np.uint8), (256, 192), interpolation=cv2.INTER_NEAREST)
                cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(img, cnts, -1, (0, 255, 0), 1)
            else:
                for (x, y), v in zip(kp[k].numpy(), vis[k].numpy()):
                    if v:
                        cv2.circle(img, (int(x), int(y)), 2, (0, 0, 255), -1)
            cv2.putText(img, tag, (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (255, 255, 255), 1)
            row.append(img)
    rows.append(np.concatenate(row, 1))
cv2.imwrite(out_png, np.concatenate(rows, 0))
print("CROP_LABELS_OK", out_png, flush=True)
