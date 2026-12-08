"""Index for OpenArmRenderDataset (2026-11-22, RLDX-2 runs on sim / sim + teleop v3).

    python rj/prep_openarm_index.py <out.json> <name>=<lerobot dir>:<render dir> [...]

Per root: meta/episodes.jsonl (episode_index, length, tasks[0] = caption). An episode is used only if its parquet, rgb
mp4 and render mp4 exist. Split: every 20th episode of each root (episode_index % 20 == 19) is "test", the rest "train".
Crop (sim roots, user-approved 11-22 "crop v2b", rj/openarm_crop.py): when <lerobot dir>/../raw/episodes holds the raw
h5 (sim2lerobot layout; LeRobot episode i = i-th success h5 in sorted-stem order, lengths checked), each episode gets
"start" = the frame its final approach begins; the dataset draws windows only from [start, end]. Real v3 roots have no
raw dir -> start 0 (whole episode).
Stats: q01 / q99 of observation.state and of action over the kept frames of all train episodes in THIS index (sim-only
and sim + v3 indexes therefore normalize differently -- each run uses its own). Run with the VWAM venv (pyarrow, h5py).
"""
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from openarm_crop import crop_start  # noqa: E402

RGB = "observation.images.camera_ego_left"
# 11-23 (user "1시까지 나온 애들로 학습"): OA_REQUIRE_RENDER=0 builds the index before the sim robot render exists (the
# rgb-only runs never read it; the render runs check the files before they start, rj/check_openarm_render.py), so all six
# runs share ONE index = the same episodes and the same normalization. OA_WORKERS: processes for the crop pass.
REQUIRE_RENDER = os.environ.get("OA_REQUIRE_RENDER", "1") != "0"
WORKERS = int(os.environ.get("OA_WORKERS", "16"))
RENDER = "observation.images.render_an"


def main(out, specs):
    roots, episodes, S, A = [], [], [], []
    for spec in specs:
        name, dirs = spec.split("=", 1)
        data, render = (Path(p) for p in dirs.split(":"))
        ri = len(roots)
        raw_dir = data.parent / "raw" / "episodes"
        raws = sorted(glob.glob(str(raw_dir / "*_success.h5"))) if raw_dir.is_dir() else []
        roots.append(dict(name=name, data=str(data), render=str(render), cropped=bool(raws)))
        n_ok = n_skip = 0
        kept = total = 0
        crops = {}
        if raws:  # crop pass in parallel (one raw h5 per episode)
            from multiprocessing import Pool
            ks = [int(json.loads(l)["episode_index"]) for l in (data / "meta" / "episodes.jsonl").read_text().splitlines()]
            with Pool(WORKERS) as pool:
                crops = dict(zip(ks, pool.map(crop_start, [raws[k] for k in ks], chunksize=8)))
        for line in (data / "meta" / "episodes.jsonl").read_text().splitlines():
            e = json.loads(line)
            k = int(e["episode_index"])
            ch = f"chunk-{k // 1000:03d}"
            pqf = data / "data" / ch / f"episode_{k:06d}.parquet"
            rgb = data / "videos" / ch / RGB / f"episode_{k:06d}.mp4"
            ren = render / "videos" / ch / RENDER / f"episode_{k:06d}.mp4"
            if not (pqf.exists() and rgb.exists() and (ren.exists() or not REQUIRE_RENDER)):
                n_skip += 1
                continue
            t = pq.read_table(pqf, columns=["observation.state", "action"])
            n = t.num_rows
            start = 0
            if raws:
                c = crops[k]
                assert c["T"] == n, f"{name} ep {k}: raw {raws[k]} has {c['T']} frames, lerobot {n}"
                start = int(c["start"])
            split = "test" if k % 20 == 19 else "train"
            episodes.append(dict(root=ri, episode_index=k, length=int(n), start=start, caption=e["tasks"][0],
                                 split=split))
            kept += n - start
            total += n
            if split == "train":
                S.append(np.stack(t.column("observation.state").to_pylist()).astype(np.float32)[start:])
                A.append(np.stack(t.column("action").to_pylist()).astype(np.float32)[start:])
            n_ok += 1
        print(f"{name}: {n_ok} episodes ({n_skip} skipped: missing parquet / rgb / render), "
              f"{'cropped' if raws else 'whole'}: kept {kept} of {total} frames", flush=True)
    S, A = np.concatenate(S), np.concatenate(A)
    assert S.shape[1] == 28 and A.shape[1] == 28, (S.shape, A.shape)
    stats = {k: dict(q01=np.quantile(x, 0.01, 0).tolist(), q99=np.quantile(x, 0.99, 0).tolist(),
                     mean=x.mean(0).tolist(), std=x.std(0).tolist()) for k, x in (("state", S), ("action", A))}
    n_tr = sum(e["split"] == "train" for e in episodes)
    Path(out).write_text(json.dumps(dict(roots=roots, episodes=episodes, stats=stats, rgb_key=RGB, render_key=RENDER,
                                         train_frames=int(len(S)), n_train=n_tr, n_test=len(episodes) - n_tr), indent=1))
    print(f"-> {out}: {len(episodes)} episodes ({n_tr} train), {len(S)} train frames (kept part)", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
