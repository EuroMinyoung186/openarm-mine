"""Sends real rollout frames to a running policy_server_c3policy.py and checks the answer. usage: test_c3ft_server.py <port> <rollout model folder> <render 0|1>"""
import base64, glob, json, os, sys, time, urllib.request
import cv2, numpy as np, pandas as pd
port, root, ren = sys.argv[1], sys.argv[2], sys.argv[3] == "1"
b64 = lambda x: base64.b64encode(cv2.imencode(".png", x)[1].tobytes()).decode()
def frame(p, k):
    v = cv2.VideoCapture(p); v.set(1, k); ok, x = v.read(); assert ok, p; return x
its, gt, st = [], [], []
for s in sorted(glob.glob(root + "/lerobot/*")):
    pq = sorted(glob.glob(s + "/data/*/episode_000000.parquet"))[0]; d = pd.read_parquet(pq); c = [x for x in d.columns if "state" in x or "joint_position" in x][0]
    v = sorted(p for p in glob.glob(s + "/videos/**/episode_000000.mp4", recursive=True)); n = len(d)
    r = sorted(glob.glob(root + "/render_an_grey/" + os.path.basename(s) + "/**/*000000*.mp4", recursive=True))
    cap = json.loads(open(s + "/meta/episodes.jsonl").readline())["tasks"][0]
    for k in (0, n // 3):
        q = dict(rgb=b64(frame(v[-1], k)), state=np.asarray(d[c][k], float).tolist(), caption=cap, seed=0)
        if ren: q["render"] = b64(frame(r[0], k))
        its.append(q); st.append(np.asarray(d[c][k], float)); a = np.stack(d["action"][k:k + 32]); gt.append(a)
if not its: sys.exit("no test frames")
print("columns", c, "video", v[-1][-90:], "render", (r[0][-70:] if ren else None))
t = time.time(); q = urllib.request.Request(f"http://127.0.0.1:{port}/act", json.dumps({"items": its}).encode(), {"Content-Type": "application/json"})
A = np.array(json.loads(urllib.request.urlopen(q, timeout=300).read())["actions"], float); st = np.array(st)
assert A.shape == (len(its), 32, 28) and np.isfinite(A).all(), A.shape
e = [np.abs(a[:len(g), 9:16] - g[:32, 9:16]).mean() for a, g in zip(A, gt)]
print(f"SERVER_OK shape {A.shape} {time.time()-t:.1f}s | first step vs current joints, right arm max {np.abs(A[:,0,9:16]-st[:,9:16]).max():.3f} rad | range {A.min():.2f}..{A.max():.2f} | right arm vs executed action {np.mean(e):.3f} rad")
