"""rj 12-01 19:25 (user "돌려"): open every robot render mp4 of oa_type3k1201b[_v3] with torchcodec (the training decoder)
and check frames >= episode length; rgb was already scanned (only the 14 dropped episodes were bad)."""
import json
import sys
from multiprocessing import Pool

I = "/rlwrld-unified-checkpoints/minyoung/vwam/openarm_index"


def chk(job):
    p, n = job
    from torchcodec.decoders import VideoDecoder
    try:
        m = VideoDecoder(p).metadata
        nf = m.num_frames if m.num_frames is not None else m.num_frames_from_header
        return None if (nf is not None and nf >= n) else (f"frames {nf} < {n}", p)
    except Exception as e:  # noqa: BLE001
        return (f"open failed {str(e)[:80]}", p)


seen, jobs = set(), []
for name in ("oa_type3k1201b", "oa_type3k1201b_v3"):
    d = json.load(open(f"{I}/{name}.json"))
    for e in d["episodes"]:
        r, k = d["roots"][e["root"]], int(e["episode_index"])
        if not r.get("render"):
            continue
        p = f"{r['render']}/videos/chunk-{k // 1000:03d}/{d['render_key']}/episode_{k:06d}.mp4"
        if p not in seen:
            seen.add(p)
            jobs.append((p, int(e["length"])))
print("render files", len(jobs), flush=True)
with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as pool:
    bad = [b for b in pool.imap_unordered(chk, jobs, chunksize=64) if b]
print("RENDER_SCAN_DONE bad", len(bad), flush=True)
for b in bad[:30]:
    print("  ", b, flush=True)
