# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.
"""Reason1 (full_concat) text embeddings for the captions of an OpenArm index json -> {caption: [1,512,D]} pickle.

  python cp_reason1_embed.py <index.json> <out.pkl> <empty_string_embedding.pt> [hf_local_dir]

Uses the stock cosmos_policy path (reason1_embedding_utils.generate_reason1_embeddings -> TextEncoder,
embedding_concat_strategy="full_concat"), with the checkpoint that the registry maps the internal s3 URI to:
HF nvidia/Cosmos-Reason1-7B @ 3210bec0495fdc7a8d3dbb8d58da5711eab4b423.

Checks before saving:
  1. model state_dict keys vs the HF safetensors index (TextEncoder loads with strict=False, so a key-name
     mismatch would silently leave random weights).
  2. the empty string computed here vs the released robot/action-cond/cr1_empty_string_text_embeddings.pt.
"""

import json
import os
import pickle
import sys
import time

import torch

REPO = "nvidia/Cosmos-Reason1-7B"
REV = "3210bec0495fdc7a8d3dbb8d58da5711eab4b423"

index_p, out_p, empty_p = sys.argv[1], sys.argv[2], sys.argv[3]
hf_dir = sys.argv[4] if len(sys.argv) > 4 else "/rlwrld-unified-checkpoints/minyoung/cosmos_policy/hf/Cosmos-Reason1-7B"

# ---- captions
with open(index_p) as f:
    idx = json.load(f)
caps = sorted({ep["caption"] for ep in idx["episodes"]})
print(f"[embed] {len(caps)} captions in {index_p}: {caps}", flush=True)

# ---- download (resumable)
from huggingface_hub import snapshot_download

t = time.time()
snapshot_download(REPO, revision=REV, local_dir=hf_dir, allow_patterns=["*.json", "*.safetensors"])
print(f"[embed] downloaded {REPO}@{REV[:7]} -> {hf_dir} in {time.time() - t:.0f}s", flush=True)

# ---- tokenizer: reason1/tokenizer/processor.py hard-codes the internal s3 copy of the Qwen2.5-VL-7B-Instruct
# processor and nothing in the public code maps it to HF -> point it at a local processor dir
# (default: the Cosmos-Reason1-7B snapshot, which ships tokenizer.json / chat_template.json / preprocessor_config.json).
tok_dir = os.environ.get("CP_QWEN_PROCESSOR_DIR", hf_dir)
from cosmos_predict2._src.imaginaire.utils import checkpoint_db as _cdb

_orig_gcp = _cdb.get_checkpoint_path


def _gcp(uri, *a, **k):
    if "Qwen_tokenizer/" in str(uri):
        print(f"[embed] processor {uri} -> {tok_dir}", flush=True)
        return tok_dir
    return _orig_gcp(uri, *a, **k)


_cdb.get_checkpoint_path = _gcp

# ---- encoder
from cosmos_predict2._src.predict2.cosmos_policy.datasets import reason1_embedding_utils as reu

enc = reu.get_reason1_encoder(ckpt_path=hf_dir, embedding_concat_strategy="full_concat")

with open(os.path.join(hf_dir, "model.safetensors.index.json")) as f:
    hk = set(json.load(f)["weight_map"])
mk = {k for k in enc.model.state_dict() if not k.endswith("_extra_state")}
missing, unexpected = sorted(mk - hk), sorted(hk - mk)
print(f"[embed] keys: model {len(mk)} | hf {len(hk)} | missing {len(missing)} | unexpected {len(unexpected)}", flush=True)
print(f"[embed]   missing[:8] {missing[:8]}", flush=True)
print(f"[embed]   unexpected[:8] {unexpected[:8]}", flush=True)
if len(missing) > 0:
    sys.exit(f"[embed] ABORT: {len(missing)} model params have no weight in the HF checkpoint")

# ---- embeddings (stock function; encoder is cached in the module)
t = time.time()
embs = reu.generate_reason1_embeddings(["", *caps], batch_size=4, ckpt_path=hf_dir, embedding_concat_strategy="full_concat")
print(f"[embed] computed {len(embs)} in {time.time() - t:.1f}s", flush=True)

# ---- check vs the released empty-string embedding (float64; content tokens and pad tokens apart, per layer)
SYS = "You are a helpful assistant who will provide prompts to an image generator."  # text_encoder.py
tk = enc.model.tokenizer


def _ids(text):
    conv = [{"role": "system", "content": [{"type": "text", "text": SYS}]},
            {"role": "user", "content": [{"type": "text", "text": text}]}]
    return tk.apply_chat_template(conv, tokenize=True, add_generation_prompt=False, add_vision_id=False)["input_ids"].tolist()


ptok = getattr(getattr(tk, "processor", None), "tokenizer", None)
ids0 = _ids("")
print(f"[embed] tokens('') {len(ids0)} pad_id {tk.pad_id} pad_token {getattr(ptok, 'pad_token', None)!r}", flush=True)
if ptok is not None:
    print(f"[embed] text('') = {ptok.decode(ids0)!r}", flush=True)
L = 28


def _cmp(a, b, n_content, tag):
    a = a.reshape(512, L, -1).double()
    b = b.reshape(512, L, -1).double()
    out = []
    for region, sl in (("content", slice(0, n_content)), ("pad", slice(n_content, 512))):
        da, db = a[sl], b[sl]
        rel = ((da - db).norm() / db.norm()).item()
        per = [((da[:, l] - db[:, l]).norm() / db[:, l].norm()).item() for l in range(L)]
        out.append(f"{region}[{sl.stop - sl.start}] rel {rel:.4f} (layer min {min(per):.4f} med {sorted(per)[L // 2]:.4f} "
                   f"max {max(per):.4f} @L{per.index(max(per)) + 1})")
    cos = ((a * b).sum() / (a.norm() * b.norm())).item()
    print(f"[embed] {tag}: cos64 {cos:.6f} | " + " | ".join(out), flush=True)


ref = torch.load(empty_p, map_location="cpu").reshape(512, -1)
mine = embs[""].reshape(512, -1)
_cmp(mine, ref, len(ids0), "empty computed vs released")
# calibration: how far apart two real captions are, at the same split
for a, b in ((caps[0], caps[1]), (caps[1], caps[2])):
    n = min(len(_ids(a)), len(_ids(b)))
    _cmp(embs[a].reshape(512, -1), embs[b].reshape(512, -1), n, f"'{a}' vs '{b}'")
for c in caps:
    print(f"[embed] '{c}': tokens {len(_ids(c))} nan {torch.isnan(embs[c]).any().item()}", flush=True)
torch.save(embs[""], out_p.replace(".pkl", "_empty_computed.pt"))

with open(out_p, "wb") as f:
    pickle.dump({c: embs[c] for c in caps}, f)
print(f"[embed] saved {out_p}", flush=True)
print("EMBED_DONE", flush=True)
