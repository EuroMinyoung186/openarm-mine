"""Send the three stored requests to a running openarm_server and compare the answer. No robot is involved.

python openarm_example/check_server.py [http://127.0.0.1:8100]
"""

import json
import os
import sys
import time
import urllib.request

import numpy as np

url = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8100").rstrip("/") + "/act"
ex = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "example.json")))
body = json.dumps({"items": ex["items"]}).encode()
for k in range(2):  # the first call includes torch.compile
    t = time.time()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    got = np.asarray(json.load(urllib.request.urlopen(req, timeout=900))["actions"])
    print(f"call {k}: {time.time() - t:.2f} s for {len(got)} requests, actions {got.shape}")
stored, rec = np.asarray(ex["server_actions"]), np.asarray(ex["recorded_actions"])
state = np.asarray([x["state"] for x in ex["items"]])[:, None]
for i, x in enumerate(ex["items"]):
    print(f"{x['caption']}: vs stored output {np.abs(got[i] - stored[i]).mean():.4f} rad | "
          f"vs recorded action {np.abs(got[i] - rec[i]).mean():.4f} rad | "
          f"(holding still would give {np.abs(state[i] - rec[i]).mean():.4f} rad)")
