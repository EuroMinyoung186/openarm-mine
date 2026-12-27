# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.
"""Build the Cosmos Policy text table {"captions": [...], "emb": [N, 512, D] bf16}; row 0 = the empty string.

  python cp_text_table.py <out.pt> <empty_string_embedding.pt> [reason1_embeddings.pkl]

The empty-string row is the released ``robot/action-cond/cr1_empty_string_text_embeddings.pt`` ([1,512,100352]).
Captions come from a {caption: [1,512,D]} pickle (Reason1 full_concat, save_*_reason1_text_embeddings.py) when given.
"""

import pickle
import sys

import torch

out, empty_p = sys.argv[1], sys.argv[2]
caps, embs = [""], [torch.load(empty_p, map_location="cpu").reshape(1, 512, -1).to(torch.bfloat16)]
if len(sys.argv) > 3:
    with open(sys.argv[3], "rb") as f:
        d = pickle.load(f)
    for c in sorted(d):
        caps.append(c)
        embs.append(torch.as_tensor(d[c]).reshape(1, 512, -1).to(torch.bfloat16))
emb = torch.cat(embs, 0)
torch.save({"captions": caps, "emb": emb}, out)
print(out, caps, tuple(emb.shape), emb.dtype)
