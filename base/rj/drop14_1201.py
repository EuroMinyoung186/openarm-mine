"""rj 12-01 19:15 (user "index 저걸 빼 쟤네를 학습에 없애면 되잖아"): oa_type3k1201b[_v3] = oa_type3k1201[_v3] minus the 14
episodes of s2l_v2lv_r/shard_21/bottle whose rgb mp4 is truncated. Same entries otherwise (stats kept: 14 of 26,108);
the critical-phase hand npz is cut the same way (per-episode slices of trace, offsets rebuilt)."""
import json
import shutil

import numpy as np

I = "/rlwrld-unified-checkpoints/minyoung/vwam/openarm_index"
BAD = {685, 770, 782, 959, 986, 990, 996, 1006, 1028, 1032, 1035, 1112, 1145, 1189}
for src, dst in (("oa_type3k1201", "oa_type3k1201b"), ("oa_type3k1201_v3", "oa_type3k1201b_v3")):
    d = json.load(open(f"{I}/{src}.json"))
    roots = [i for i, r in enumerate(d["roots"]) if "s2l_v2lv_r/shard_21/bottle/" in r["data"] + "/"]
    drop = [i for i, e in enumerate(d["episodes"]) if e["root"] in roots and e["episode_index"] in BAD]
    assert len(drop) == 14, (src, len(drop))
    ds = set(drop)
    gone = [d["episodes"][i] for i in drop]
    d["episodes"] = [e for i, e in enumerate(d["episodes"]) if i not in ds]
    d["n_train"] -= sum(e["split"] == "train" for e in gone)
    d["n_test"] -= sum(e["split"] == "test" for e in gone)
    d["train_frames"] -= sum(e["length"] - e.get("start", 0) for e in gone if e["split"] == "train")
    d["episode_list"] = "/sjw_alinlab/home/minyoung/openarm_sim_data/lists/type3k1201b.tsv"
    d["dropped_truncated_rgb"] = [f"s2l_v2lv_r/shard_21/bottle ep {e['episode_index']}" for e in gone]
    z = np.load(f"{I}/{src}_hand.npz", allow_pickle=True)
    keys, off, tr = z["keys"], z["offsets"], z["trace"]
    assert len(keys) == len(off) - 1 == len(d["episodes"]) + 14, (len(keys), len(off))
    kept = [i for i in range(len(keys)) if i not in ds]
    parts = [tr[off[i]:off[i + 1]] for i in kept]
    noff = np.concatenate([[0], np.cumsum([len(p) for p in parts])]).astype(off.dtype)
    np.savez(f"{I}/{dst}_hand.npz", keys=keys[kept], offsets=noff, trace=np.concatenate(parts).astype(tr.dtype))
    json.dump(d, open(f"{I}/{dst}.json", "w"))
    print(dst, "episodes", len(d["episodes"]), "train", d["n_train"], "test", d["n_test"], "hand", len(kept))
shutil.copy(f"{I}/oa_type3k1201_sets.txt", f"{I}/oa_type3k1201b_sets.txt")
print("DROP14_DONE")
