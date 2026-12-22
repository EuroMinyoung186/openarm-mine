"""rj 11-23 closed loop of the render RLDX-2 runs (user "렌더 판도 같이 붙여서 돌려 줘"): HTTP robot-render server.
The training render clips came from openarm_render_an.render_states (Renderer(pose)(s28) -> 512x320, mp4 crf 18); this
serves the same Renderer on live 28-D states (STATE28 = sim2lerobot CANONICAL_28 order), so the policy sees its training
render of the current pose. robocasa_gr1 python, MUJOCO_GL=egl, run from ~/sim_dex/gr1_openarm.
  POST /render {"states": [[28], ...]} -> {"pngs": [<b64 png 512x320 RGB>, ...]}
  GET  /info
    python render_an_server.py <pose.json> <port>
"""
import base64
import json
import sys
import time
import traceback
from http.server import BaseHTTPRequestHandler, HTTPServer

import cv2
import numpy as np

sys.path.insert(0, "/sjw_alinlab/home/minyoung/sim_dex/gr1_openarm")
from openarm_render_an import Renderer  # noqa: E402

pose, port = json.load(open(sys.argv[1])), int(sys.argv[2])
R = Renderer(pose)


class H(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        self._send(200, {"size": [512, 320], "pose": sys.argv[1]})

    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length", 0))
            states = json.loads(self.rfile.read(n))["states"]
            t0, out = time.time(), []
            for s in states:
                rgb = R(np.asarray(s, np.float64))
                ok, png = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                out.append(base64.b64encode(png.tobytes()).decode())
            print(f"[render-server] {len(states)} frames {time.time() - t0:.2f}s", flush=True)
            self._send(200, {"pngs": out})
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            self._send(500, {"error": repr(e)})

    def log_message(self, *a):
        pass


print(f"[render-server] ready on port {port}", flush=True)
HTTPServer(("127.0.0.1", port), H).serve_forever()
