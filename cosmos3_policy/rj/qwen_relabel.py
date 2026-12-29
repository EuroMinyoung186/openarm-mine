"""rj13 12-13 (user: 3rd way = the failed rollouts' instruction does not match what the robot did -> make it match with
Qwen, then train with the actions): Qwen3-VL-8B-Instruct (local, no API) looks at 8 frames of each rollout episode
(ego left, time order) and writes one imperative instruction for what the robot actually did.
    python qwen_relabel.py <model dir> <out.json>
Out: {"<root name>/<episode_index>": caption, ...} + <out>.raw.json (frames used, recorded caption, raw text).
"""
import json
import re
import sys

import cv2
import numpy as np
import torch
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

MODEL, OUT = sys.argv[1], sys.argv[2]
B = "/sjw_alinlab/home/minyoung/openarm_real_data/rollouts_20261213/openarm_rollouts_20261213/index"
ROLL = [f"{B}/oa_roll20261213_{m}.json" for m in ("oa_v5sq20_norender", "oa_v5sq20_oursie", "oa_v5sq20nk_oursie")]
NF = 8
PROMPT = (
    "These {n} images are frames, in time order, from the head camera of a two-armed robot during one attempt at a "
    "tabletop task. The robot was told: \"{cap}\". The attempt did NOT succeed.\n"
    "Write ONE short imperative instruction (at most 12 words) that correctly describes what the robot actually did "
    "in this clip, so that the instruction and the motion match. Name the objects as they appear (for example tennis "
    "ball, bottle, snack box, container). Say only what really happened, e.g. 'Reach toward the tennis ball', "
    "'Touch the bottle and push it to the left', 'Pick up the snack box and drop it on the table', "
    "'Move the right hand above the container'. Answer with the instruction only.")


def frames(path):
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idx = np.linspace(0, max(n - 1, 0), NF).round().astype(int)
    out = []
    for i in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, f = cap.read()
        if ok:
            out.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    return out, idx.tolist(), n


proc = AutoProcessor.from_pretrained(MODEL)
model = Qwen3VLForConditionalGeneration.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map="cuda").eval()
res, raw = {}, {}
for f in ROLL:
    r = json.load(open(f))
    for e in r["episodes"]:
        root = r["roots"][e["root"]]
        vid = f"{root['data']}/videos/chunk-000/{r['rgb_key']}/episode_{int(e['episode_index']):06d}.mp4"
        imgs, idx, n = frames(vid)
        from PIL import Image
        content = [{"type": "image", "image": Image.fromarray(im)} for im in imgs]
        content.append({"type": "text", "text": PROMPT.format(n=len(imgs), cap=e["caption"])})
        msgs = [{"role": "user", "content": content}]
        inp = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True,
                                       return_tensors="pt").to(model.device)
        with torch.inference_mode():
            o = model.generate(**inp, max_new_tokens=40, do_sample=False)
        txt = proc.batch_decode(o[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()
        cap = re.sub(r"\s+", " ", txt.split("\n")[0]).strip().strip("\"'").rstrip(".")
        key = f"{root['name']}/{e['episode_index']}"
        res[key] = cap
        raw[key] = dict(recorded=e["caption"], text=txt, frames=idx, n_frames=n, video=vid)
        print(f"[qwen] {key} | {e['caption']} -> {cap}", flush=True)
json.dump(res, open(OUT, "w"), indent=1)
json.dump(raw, open(OUT + ".raw.json", "w"), indent=1)
print(f"QWEN_RELABEL_DONE {len(res)} -> {OUT}", flush=True)
