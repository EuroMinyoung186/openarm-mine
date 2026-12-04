# reasoner: rgb current image + object boxes (11-27, code only)

User: "reasoner 부분에 rgb 현재 장면 이미지, rgb 위 물체 박스 텍스트 — 코드만 미리". Nothing here has trained yet.

| file | what |
|---|---|
| `rj_reasoner_image.py` | helpers: Qwen-VL patchify (192x256 -> 48 image tokens), `<|image_pad|>` insertion after `<|im_start|>user\n`, ViT run + stash, scatter into `_encode_text`, boxes file reader / sentence, HF ViT weight loader |
| `apply_patch_reasoner.py <tree>` | anchors in 5 files (text tokenizer augmentor, network `_encode_text`, model text-token paths for training and inference, OpenArm dataset, experiment). Default tree vwam_rj2. Off unless env asks. Dry-run on copies passed (11-27): all anchors once, py_compile ok, token ids checked against the Qwen3-VL tokenizer. |
| `boxes_real.py` | real episodes: local Qwen3-VL-8B grounding every `--stride` frames -> boxes files (needs the full HF weights, ~17 GB) |
| `boxes_sim.py` | sim episodes: Isaac instance segmentation by kinematic replay -> exact boxes (no camera jitter handling: the mix15k sets have none) |

Env switches (training / open loop / policy server):
- `OA_REASONER_RGB=1` — dataset adds `reasoner_image` (frame 0 after the rgb aug); the tokenizer augmentor patchifies it and inserts the pads; the model loads `model.visual.*` of `Qwen/Qwen3-VL-8B-Instruct` into the (new, frozen) ViT on first use and scatters its features into the pad rows. Experiment: `include_visual=True`, `visual.` skipped when loading the checkpoint.
- `OA_BOXES_ROOT=<dir>` — appends "Objects in the current image (x1, y1, x2, y2 on a 0-1000 grid): bottle [..]; container [..]." to the caption.

Simplifications against stock Qwen3-VL (decide before training):
1. image tokens keep the text position ids (Cosmos unified 3D mRoPE gives und tokens t = h = w = index), not Qwen's (t, h, w) grid ids;
2. the ViT's deepstack features (layers 8 / 16 / 24) are not added into the LM layers;
3. CFG uncond prompt carries no image.

Still to do before a run: the closed-loop policy server (`rj/policy_server_openarm.py`) builds its items by hand and must also send `reasoner_image`; MLXP Job env needs the two variables; one smoke (4 iterations) per variant.
