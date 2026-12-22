"""rj 11-27 (user "rgb 위 물체 박스 텍스트" -- code only, not run yet): object boxes on real OpenArm episodes with a local
Qwen3-VL-8B-Instruct (its native grounding: bbox_2d on a 0-1000 grid). Local weights, no external API.

  <VWAM venv python> boxes_real.py <lerobot root> <boxes root> [--stride 10] [--part i --nparts n]
Out: <boxes root>/<realpath(root) with / -> __>/episode_XXXXXX.json = {"stride": s, "frames": [[{label, bbox_2d}], ...]}
(the format rj_reasoner_image.boxes_for reads). Frames are every `stride`-th video frame; the dataset takes the nearest
earlier one for a window's current frame.
Labels asked for: the task object of the episode's caption, the container / basket / plate it goes to, and any other
graspable object on the table. Needs the full HF weights (~17 GB) in HF_HOME.
"""
import argparse
import glob
import json
import os
import re
import time
from pathlib import Path

import av
import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("root", type=Path)
ap.add_argument("out", type=Path)
ap.add_argument("--cam", default="observation.images.camera_ego_left")
ap.add_argument("--stride", type=int, default=10)
ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
ap.add_argument("--part", type=int, default=0)
ap.add_argument("--nparts", type=int, default=1)
args = ap.parse_args()

from transformers import AutoProcessor, Qwen3VLForConditionalGeneration  # noqa: E402

proc = AutoProcessor.from_pretrained(args.model)
model = Qwen3VLForConditionalGeneration.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map="cuda").eval()
key = os.path.realpath(args.root).strip("/").replace("/", "__")
outd = args.out / key
outd.mkdir(parents=True, exist_ok=True)

tasks = {}
for f in sorted(glob.glob(str(args.root / "meta" / "episodes*.jsonl"))):          # LeRobot v2.1 episode -> task string
    for line in open(f):
        e = json.loads(line)
        tasks[int(e["episode_index"])] = (e.get("tasks") or [""])[0]
PROMPT = ("The robot's task is: \"{task}\". Locate the object the task is about, the container it goes to (box, "
          "basket, plate or bin), and every other graspable object on the table. Do not include the robot arms or "
          "hands. Answer only with a JSON list like [{{\"bbox_2d\": [x1, y1, x2, y2], \"label\": \"name\"}}].")


def ask(img, task):
    msgs = [{"role": "user", "content": [{"type": "image", "image": img},
                                         {"type": "text", "text": PROMPT.format(task=task or "pick up the object")}]}]
    inp = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True,
                                   return_tensors="pt").to(model.device)
    with torch.inference_mode():
        out = model.generate(**inp, max_new_tokens=256, do_sample=False)
    txt = proc.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]
    m = re.search(r"\[.*\]", txt, re.S)
    try:
        objs = json.loads(m.group(0)) if m else []
    except json.JSONDecodeError:
        objs = []
    keep = []
    for o in objs:
        b = o.get("bbox_2d")
        if isinstance(b, list) and len(b) == 4 and all(isinstance(v, (int, float)) for v in b):
            keep.append({"label": str(o.get("label", "object"))[:40],
                         "bbox_2d": [int(np.clip(v, 0, 1000)) for v in b]})
    return keep


vids = sorted(glob.glob(str(args.root / "videos" / "chunk-*" / args.cam / "episode_*.mp4")))[args.part::args.nparts]
t0 = time.time()
for n, v in enumerate(vids):
    ep = int(Path(v).stem.split("_")[-1])
    dst = outd / f"episode_{ep:06d}.json"
    if dst.exists():
        continue
    c = av.open(v)
    frames = [f.to_image() for i, f in enumerate(c.decode(video=0)) if i % args.stride == 0]
    c.close()
    res = [ask(im, tasks.get(ep, "")) for im in frames]
    json.dump({"stride": args.stride, "source": "qwen3-vl-8b grounding", "task": tasks.get(ep, ""), "frames": res},
              open(dst, "w"))
    print(f"[boxes-real] {n + 1}/{len(vids)} ep {ep} {len(frames)} frames {time.time() - t0:.0f}s", flush=True)
print("BOXES_REAL_DONE", flush=True)
