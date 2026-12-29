"""Send the three stored requests to a running policy_server_c3policy.py and compare the answer. No robot is involved.

python openarm_example/check_server.py [http://127.0.0.1:8100]
"""

import json
import os
import sys
import time
import urllib.request

import numpy as np

url = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8100").rstrip("/")
ex = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "example.json")))
info = json.load(urllib.request.urlopen(url, timeout=30))
stored = ex["server_actions"].get(info["run"])
print(f"{info['run']} step {info['iter']}, weights {info['weights']}, the action reads {info['action_reads']}")
ok = True
for i, x in enumerate(ex["items"]):
    t = time.time()
    body = json.dumps({"items": [dict(x, seed=0)]}).encode()
    req = urllib.request.Request(url + "/act", data=body, headers={"Content-Type": "application/json"})
    got = np.asarray(json.load(urllib.request.urlopen(req, timeout=900))["actions"][0])
    dt, rec = time.time() - t, np.asarray(ex["recorded_actions"][i])
    mv = np.r_[9:16, 22:28]  # right arm and hand, the joints that move in the training data
    line = f"{x['caption']}: {dt:.2f} s | vs recorded action {np.abs(got - rec)[:, mv].mean():.3f} rad"
    line += f" (holding still: {np.abs(np.asarray(x['state']) - rec)[:, mv].mean():.3f})"
    if stored is not None:
        d = np.abs(got - np.asarray(stored[i]))[:, mv].mean()
        ok &= bool(d < 0.03)
        line += f" | vs stored output {d:.4f} rad"
    print(line)
print("no stored output for this run" if stored is None else "OK" if ok else "DIFFERENT from the stored output: check weights, --index and options")
