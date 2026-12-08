"""rj 12-08 (user "few shot 해줘야해 ... openarm_teleop_v4_1 ... 이걸로 few shot 지금 학습된애들 1개 5개 few shot 올려줘",
"지금 학습된애들 = v5 로 학습한애들"): real teleop v4_1 prepared for few-shot fine-tuning of the v5-trained RLDX-2 runs.

    python rj/fs_v4_prep.py data  <out dir> [workers=16]      # 1) rgb crop + meta + states.npz + splits.json
    python rj/fs_v4_prep.py index <out dir> <index dir>       # 3) after the render: oa_v4fs1 / oa_v4fs5 / oa_v4test

1) rgb camera_ego_left is the full ZED 720p frame at 512x288. The v3 data and the sim camera use the fitted 4:3 window
   (openarm-v3 render fit: 747x560 at +10 / -20 px on 1280x720), here 298.8x224 at x0 110.6, y0 24 -> crop 299x224+111+24,
   resized to 256x192 (= v3 / sim rgb), libx264 crf 18 g 2. data/ is linked, meta/ copied (info.json rgb shape patched).
   Episode length = the observation length (source_episodes obs_len): the builder appends up to 15 action-only rows past
   a segment ("never as an observation"), which have no video frame.
   states.npz: ep<i> -> observation.state [obs_len, 28] for the grey ActionNet-camera robot render (render_states).
2) (job) render: sim_dex/gr1_openarm/openarm_render_an.py render_states, OA_RENDER_BG=128 -> <out>/render_an_grey.
3) index: rj/prep_openarm_index.py over all episodes, then per task (4 tasks with episodes) a seed-0 permutation:
   first 10 = test (40 held-out episodes), the rest = pool; k-shot = the first k of the pool per task (k=5 contains k=1).
   Every index carries the v5 index's normalization stats (oa_v5sq20_v3.json): the fine-tune keeps the source model's
   action / state scale.
"""
import json
import os
import shutil
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

SRC = Path("/rlwrld-foundry-artifacts/.storage1/sjw_dataset/dataset/openarm_teleop_v4_1")
RGB = "observation.images.camera_ego_left"
CROP = "crop=299:224:111:24,scale=256:192:flags=bicubic"
N_TEST, SEED, SHOTS = 10, 0, (1, 5)
MIN_BLOCKS = 96   # >= 2 ranks x 20 workers x 2
V5_INDEX = "/rlwrld-unified-checkpoints/minyoung/vwam/openarm_index/oa_v5sq20_v3.json"


def _video(args):
    ep, n, out = args
    src = SRC / f"videos/chunk-000/{RGB}/episode_{ep:06d}.mp4"
    dst = out / f"lerobot/videos/chunk-000/{RGB}/episode_{ep:06d}.mp4"
    if dst.exists() and dst.stat().st_size > 0:
        return ep, -1
    tmp = dst.with_suffix(".tmp.mp4")
    subprocess.run(["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-i", str(src), "-vf", CROP, "-frames:v", str(n),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-g", "2", "-r", "20", str(tmp)], check=True)
    tmp.rename(dst)
    nf = int(subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries",
                             "stream=nb_read_frames", "-of", "csv=p=0", str(dst)], capture_output=True, text=True).stdout.strip())
    return ep, nf


def data(out, workers=16):
    import pyarrow.parquet as pq
    out = Path(out)
    (out / f"lerobot/videos/chunk-000/{RGB}").mkdir(parents=True, exist_ok=True)
    if not (out / "lerobot/data").exists():
        os.symlink(SRC / "data", out / "lerobot/data")
    meta = out / "lerobot/meta"
    meta.mkdir(exist_ok=True)
    for f in (SRC / "meta").iterdir():
        shutil.copy(f, meta / f.name)
    src_eps = {json.loads(l)["episode_index"]: json.loads(l) for l in open(SRC / "meta/source_episodes.jsonl")}
    eps = [json.loads(l) for l in open(SRC / "meta/episodes.jsonl")]
    states, lens, n_tail = {}, {}, 0
    for e in eps:
        i = e["episode_index"]
        s = np.stack(pq.read_table(SRC / f"data/chunk-000/episode_{i:06d}.parquet", columns=["observation.state"])
                     .column(0).to_pylist()).astype(np.float32)
        n = int(src_eps[i].get("obs_len", len(s)))
        n_tail += int(len(s) > n)
        states[f"ep{i}"], lens[i] = s[:n], n
        e["length"] = n
    with open(meta / "episodes.jsonl", "w") as f:
        for e in eps:
            f.write(json.dumps(e) + "\n")
    info = json.loads((SRC / "meta/info.json").read_text())
    info["features"][RGB]["shape"] = [192, 256, 3]
    info["features"][RGB].setdefault("info", {}).update({"video.height": 192, "video.width": 256})
    info["fs_v4_note"] = "rj 12-08: rgb cropped to the v3 / sim 4:3 fit window and resized to 256x192 (rj/fs_v4_prep.py)"
    (meta / "info.json").write_text(json.dumps(info, indent=1))
    np.savez(out / "states.npz", **states)
    print(f"[fs-v4] states {len(states)} episodes, {sum(lens.values())} frames, {n_tail} with action-only tail rows", flush=True)
    with Pool(int(workers)) as p:
        bad = [(ep, n, nf) for ep, nf in p.imap_unordered(_video, [(i, lens[i], out) for i in sorted(lens)])
               for n in [lens[ep]] if nf >= 0 and nf != n]
    print(f"[fs-v4] videos done, frame-count mismatches {len(bad)} {bad[:5]}", flush=True)
    by_task = {}
    for e in eps:
        by_task.setdefault(e["tasks"][0], []).append(e["episode_index"])
    rng = np.random.default_rng(SEED)
    split = {}
    for t in sorted(by_task):
        perm = [int(x) for x in rng.permutation(sorted(by_task[t]))]
        split[t] = {"test": perm[:N_TEST], "pool": perm[N_TEST:], **{f"k{k}": perm[N_TEST:N_TEST + k] for k in SHOTS}}
        print(f"[fs-v4] {t}: {len(perm)} eps, test {N_TEST}, k1 {split[t]['k1']} k5 {split[t]['k5']}", flush=True)
    (out / "splits.json").write_text(json.dumps(split, indent=1))


def index(out, idx_dir):
    out, idx_dir = Path(out), Path(idx_dir)
    allx = json.loads((idx_dir / "oa_v4all.json").read_text())
    split = json.loads((out / "splits.json").read_text())
    stats = json.loads(Path(V5_INDEX).read_text())["stats"]
    test = {i for s in split.values() for i in s["test"]}
    # rj 12-08 fix 2: prep_openarm_index.py takes the PARQUET length, which for 88 episodes includes 10-15 action-only
    # tail rows that have no video frame -> the last windows asked for frame index = video length (IndexError
    # "Invalid frame index=165 ... must be less than 165", 397958-399028). Length = obs_len (meta/episodes.jsonl
    # was rewritten to it in data()), so every window's frames t..t+32 exist in the rgb and render videos.
    obs = {json.loads(l)["episode_index"]: json.loads(l)["length"] for l in open(out / "lerobot/meta/episodes.jsonl")}
    n_cut = sum(int(e["length"] > obs[e["episode_index"]]) for e in allx["episodes"])
    allx = dict(allx, episodes=[dict(e, length=min(e["length"], obs[e["episode_index"]])) for e in allx["episodes"]])
    (idx_dir / "oa_v4all.json").write_text(json.dumps(allx))
    print(f"[fs-v4] lengths clamped to obs_len: {n_cut} episodes", flush=True)
    for name, keep in [("oa_v4test", set())] + [(f"oa_v4fs{k}", {i for s in split.values() for i in s[f"k{k}"]}) for k in SHOTS]:
        ix = dict(allx)
        ix["episodes"] = []
        # rj 12-08 fix: the loader shards episode blocks over ranks x workers (2 x 20 = 40 shards, order[shard::40]);
        # with 4 / 20 train episodes every shard of rank 1 was empty -> its first batch never came -> NCCL timeout
        # (397950-397956). Each train episode is listed REP times so there are >= MIN_BLOCKS blocks (same windows,
        # same weights per episode; the few-shot set is unchanged).
        rep = max(1, -(-MIN_BLOCKS // max(1, len(keep))))
        for e in allx["episodes"]:
            i = e["episode_index"]
            if i in keep:
                ix["episodes"] += [dict(e, split="train")] * rep
            elif i in test:
                ix["episodes"].append(dict(e, split="test"))
        tr = [e for e in ix["episodes"] if e["split"] == "train"]
        ix.update(stats=stats, n_train=len(tr), train_repeat=rep, n_test=len(ix["episodes"]) - len(tr),
                  train_frames=int(sum(e["length"] - e.get("start", 0) for e in tr)),
                  fs_v4_note="rj 12-08 few-shot: train = k episodes per task, test = 10 held-out per task, stats = v5 index")
        (idx_dir / f"{name}.json").write_text(json.dumps(ix))
        print(f"[fs-v4] {name}: train {ix['n_train']} entries (x{rep}) / {ix['train_frames']} frames, test {ix['n_test']}", flush=True)


if __name__ == "__main__":
    {"data": data, "index": index}[sys.argv[1]](*sys.argv[2:])
