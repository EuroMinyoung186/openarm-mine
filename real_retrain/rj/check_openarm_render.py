"""Exit 0 iff every episode of an OpenArm index has its robot render mp4 (2026-11-23). The index is built before the sim
render exists (OA_REQUIRE_RENDER=0) so the six runs share one episode set; the render runs call this before training.
    python rj/check_openarm_render.py <index.json>
"""
import json
import sys
from pathlib import Path

idx = json.loads(Path(sys.argv[1]).read_text())
key = idx.get("render_key", "observation.images.render_an")
missing = {}
for e in idx["episodes"]:
    r = idx["roots"][e["root"]]
    k = int(e["episode_index"])
    p = Path(r["render"]) / "videos" / f"chunk-{k // 1000:03d}" / key / f"episode_{k:06d}.mp4"
    if not p.exists():
        missing.setdefault(r["name"], []).append(k)
n = len(idx["episodes"])
print(f"{sys.argv[1]}: {n - sum(map(len, missing.values()))} / {n} episodes have the render")
for name, ks in missing.items():
    print(f"  missing {name}: {len(ks)} (e.g. {ks[:5]})")
sys.exit(1 if missing else 0)
