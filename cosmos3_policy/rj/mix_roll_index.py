"""rj13 12-13 (user: real rollouts of the sim-only runs, all failures -> retrain from 0 mixed with sim; 3 ways:
 a = rollouts with their own actions (caption as recorded/mapped), v = rollouts video only (mode image2video, no action
 loss), q = rollouts with Qwen-relabelled captions + actions). Sim part = oa_v5sq20 (fixed head, 7,412 episodes).
The 12-13 bundle's single "success" is an operator mislabel (user) -> result fail.
    python mix_roll_index.py <a|v|q> <out.json> [captions_q.json]
"""
import json
import sys

V = "/rlwrld-unified-checkpoints/minyoung/vwam/openarm_index"
# 12-15 user ("이걸로 해봐"): ROLL_DAY picks the rollout bundle (20261213 default | 20261215: 45 rgb-only + 42 rgb+render, all timeout)
import os  # noqa: E402
DAY = os.environ.get("ROLL_DAY", "20261213")
B = f"/sjw_alinlab/home/minyoung/openarm_real_data/rollouts_{DAY}/openarm_rollouts_{DAY}/index"
# 12-15 user: each input variant gets only the rollouts of its OWN sim-only policy ("rgb만은 rgb 학습에만, 우리꺼는 우리꺼에만") -> ROLL_SRC=rgb (oa_v5sq20_norender, 61) | ours (oa_v5sq20_oursie, 61); unset = all three (12-13 runs).
_SRC = {"rgb": ("oa_v5sq20_norender",), "ours": ("oa_v5sq20_oursie",),
        "c3rgb": ("cosmos3_rgb_only_60k",), "c3cur": ("cosmos3_render_current_rgb_60k",)}   # 12-29 Cosmos 3 policy (Edge)
import os  # noqa: E402
ROLL = [f"{B}/oa_roll{DAY}_{m}.json" for m in _SRC.get(os.environ.get("ROLL_SRC", ""), ("oa_v5sq20_norender", "oa_v5sq20_oursie", "oa_v5sq20nk_oursie"))]
kind, out = sys.argv[1], sys.argv[2]
qcap = json.load(open(sys.argv[3])) if kind == "q" else None
# rj15 12-16: kind w = video only like v, but mode stays "policy" and only the action loss is off (act_loss_off)
# rj16 12-16 (user: "instruction 안주는것도 먼저해보고"): kind e = like w (video only, action loss off) but the rollout
# caption is EMPTY: the backbone is one-way (never sees actions), so a failed rollout trained under its instruction teaches
# "this instruction -> a failing future". With an empty caption (the cfg_dropout_rate=0.1 unconditional slot) the failure
# goes to the unconditional branch, which CFG (guidance 3) pushes away from.
# rj17 12-16 (user: "gt action이랑 맞출 kv는 할 수 있겠지" -> "inverse dynamics 오히려 영상하고 action mapping을 배우는거구나"):
# kind i = empty caption + per-SAMPLE mix (dataset, p = rollout_mix): inverse_dynamics (whole rollout clip clean, GT action
# supervised -> the action DiT learns to read REAL video KV into the executed action; no video loss) or kind-e video only
# (policy mode, action loss off). The backbone plan never gets a failure under an instruction.
assert kind in ("a", "v", "q", "w", "e", "i")

d = json.load(open(f"{V}/oa_v5sq20.json"))
n_sim = len(d["episodes"])
n_add = 0
for f in ROLL:
    r = json.load(open(f))
    assert r["rgb_key"] == d["rgb_key"] and r["render_key"] == d["render_key"], f
    off = len(d["roots"])
    for root in r["roots"]:
        assert root["data"].startswith("/"), root   # abs_index.py was run
        d["roots"].append(root)
    for e in r["episodes"]:
        e = dict(e)
        e["root"] += off
        e["split"] = "train"
        e["result"] = "fail"                         # user 12-13: the one "success" was a mislabel
        if kind == "v":
            # 12-13 411575: "image2video" (no action stream for the sample) crashed the 4-GPU run at step 2 (illegal memory
            # access in the FSDP backward; the action expert packs act / gen streams assuming the same samples). Use
            # "forward_dynamics": every action step is clean conditioning -> no action loss for the sample, streams aligned,
            # and the backbone never reads the action tokens (one-way), so the video loss is that of a video-only sample.
            e["mode"] = "forward_dynamics"
        if kind in ("w", "e"):
            e["act_loss_off"] = True
        if kind in ("e", "i"):
            e["caption_recorded"] = e["caption"]
            e["caption"] = ""
        if kind == "i":
            e["rollout_mix"] = 0.5
        if kind == "q":
            key = f"{d['roots'][e['root']]['name']}/{e['episode_index']}"
            e["caption_recorded"] = e["caption"]
            e["caption"] = qcap[key]
        d["episodes"].append(e)
        n_add += 1
d["n_train"] = sum(e["split"] == "train" for e in d["episodes"])
d["n_test"] = sum(e["split"] == "test" for e in d["episodes"])
d.pop("train_frames", None)
d["note"] = (f"rj13 12-13: oa_v5sq20 ({n_sim} sim episodes, stats unchanged) + {n_add} real rollouts of {DAY} "
             f"from {[f.split(f'oa_roll{DAY}_')[1] for f in ROLL]} (kind {kind}: a = own actions, v = video only, w = video only (policy mode, action loss off), e = w with empty caption, i = empty caption, per sample inverse dynamics or e, q = Qwen captions + actions)")
json.dump(d, open(out, "w"))
print(f"{out}: {n_sim} sim + {n_add} rollouts, roots {len(d['roots'])}, kind {kind}")
