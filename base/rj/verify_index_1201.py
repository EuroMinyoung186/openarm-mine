"""rj 12-01 19:20 (user "똑바로 봐 ... index 문제 생기면"): check oa_type3k1201b[_v3] with the training code itself.
  1. OpenArmRenderDataset(train/test, critical_phase, task_balance uniform, use_render) builds (hand npz lookup + asserts)
  2. every episode: parquet exists; rgb and render mp4 open with torchcodec (the training decoder) and have >= length frames
  3. 400 random train windows per index through __getitem__ (decode + aug), no exception
    venv python verify_index.py [workers=6]
"""
import json
import os
import random
import sys
from multiprocessing import Pool

sys.path.insert(0, "/rlwrld-unified-checkpoints/minyoung/vwam/vwam_rj2")
I = "/rlwrld-unified-checkpoints/minyoung/vwam/openarm_index"
W = int(sys.argv[1]) if len(sys.argv) > 1 else 6


def chk(job):
    rgb, ren, pq, n = job
    from torchcodec.decoders import VideoDecoder
    bad = []
    if not os.path.isfile(pq):
        bad.append(("parquet missing", pq))
    for kind, p in (("rgb", rgb), ("render", ren)):
        if p is None:
            continue
        try:
            m = VideoDecoder(p).metadata
            nf = m.num_frames if m.num_frames is not None else m.num_frames_from_header
            if nf is None or nf < n:
                bad.append((f"{kind} frames {nf} < length {n}", p))
        except Exception as e:  # noqa: BLE001
            bad.append((f"{kind} open failed: {str(e)[:80]}", p))
    return bad


def main():
    from cosmos_framework.data.generator.action.datasets.openarm_render_dataset import OpenArmRenderDataset
    total_bad = 0
    for name in ("oa_type3k1201b", "oa_type3k1201b_v3"):
        idx = f"{I}/{name}.json"
        for split in ("train", "test"):
            ds = OpenArmRenderDataset(idx, split=split, use_render=True, rgb_aug="crop_weak" if split == "train" else None,
                                      critical_phase=True, task_balance="uniform")
            print(f"[{name}/{split}] dataset ok: {len(ds._episodes)} episodes, {len(ds)} windows", flush=True)
        d = json.load(open(idx))
        jobs = []
        for e in d["episodes"]:
            r, k = d["roots"][e["root"]], int(e["episode_index"])
            ch = f"chunk-{k // 1000:03d}"
            rgb = f"{r['data']}/videos/{ch}/{d['rgb_key']}/episode_{k:06d}.mp4"
            ren = f"{r['render']}/videos/{ch}/{d['render_key']}/episode_{k:06d}.mp4" if r.get("render") else None
            jobs.append((rgb, ren, f"{r['data']}/data/{ch}/episode_{k:06d}.parquet", int(e["length"])))
        with Pool(W) as pool:
            res = [b for bs in pool.imap_unordered(chk, jobs, chunksize=32) for b in bs]
        no_render = sum(j[1] is None for j in jobs)
        print(f"[{name}] files checked: {len(jobs)} episodes (rgb + parquet, render for {len(jobs) - no_render}) -> problems {len(res)}", flush=True)
        for b in res[:20]:
            print("   ", b)
        total_bad += len(res)
        ds = OpenArmRenderDataset(idx, split="train", use_render=True, rgb_aug="crop_weak", critical_phase=True, task_balance="uniform")
        random.seed(0)
        n_ok = 0
        for i in random.sample(range(len(ds)), 400):
            s = ds[i]
            n_ok += 1
        print(f"[{name}] __getitem__ on 400 random train windows: {n_ok} ok, keys {sorted(s.keys())[:8]}", flush=True)
    print("VERIFY_DONE problems", total_bad)


if __name__ == "__main__":
    main()
