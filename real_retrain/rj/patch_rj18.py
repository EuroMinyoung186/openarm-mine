# rj18 12-19 patch (run from the vwam_rj18 root). Exact-string edits; every anchor must occur the stated number of times.
import pathlib, sys

def edit(path, old, new, count=1):
    p = pathlib.Path(path); s = p.read_text(encoding="utf-8")
    n = s.count(old)
    assert n == count, f"{path}: anchor found {n}x (want {count}):\n{old[:200]}"
    p.write_text(s.replace(old, new), encoding="utf-8")
    print("ok", path)

# ---------------------------------------------------------------- 1. new module mot/rj_lora_mask.py (no package cycles)
pathlib.Path("cosmos_framework/model/generator/mot/rj_lora_mask.py").write_text('''# rj18 12-19 (user: "2번" = LoRA that adapts the rgb to the real scene without touching the render path).
# With the preset rj_gen_attn_dit_rgb (or RJ_LORA_TOKENS=rgb) the gen-tower q/k/v/o LoRA delta is applied on the rgb
# item's tokens only; render tokens, action tokens and padding run the frozen sim weights. The preset name lives in
# config.yaml, so inference (openloop, policy server) turns the mask on by itself.
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from cosmos_framework.utils import log

STATE = {"rgb_only": os.environ.get("RJ_LORA_TOKENS", "") == "rgb", "logged": 0}


def gen_proj(mod: nn.Module, x: torch.Tensor, pack) -> torch.Tensor:
    """mod(x) for a gen-tower projection; with the pack's rgb mask, the LoRA delta only on the rgb rows."""
    m = pack.get("rj_lora_mask") if isinstance(pack, dict) else None
    if m is None or not hasattr(mod, "lora_A"):
        return mod(x)
    return F.linear(x, mod.weight, mod.bias) + mod._lora_scale * mod.lora_B(mod.lora_A(x)) * m


def gen_token_mask(packed_seq, input_pack: dict, n_total: int, cp_world_size: int) -> torch.Tensor:
    """[N_gen_padded, 1]: 1 on the gen rows of vision item 0 (rgb), in get_gen_seq order (full splits, then padding)."""
    assert cp_world_size == 1 and not input_pack.get("is_sharded", False), "rgb-only LoRA: no context parallel"
    full = input_pack["full_only_seq"]
    idx = list(getattr(packed_seq, "rj_rgb_token_indexes", None) or [])
    m = torch.zeros(n_total, 1, dtype=full.dtype)
    if idx:
        m[torch.tensor(idx, dtype=torch.long)] = 1
    g = m.to(full.device, non_blocking=True).index_select(0, input_pack["_full_indices"].long())
    if g.shape[0] < full.shape[0]:
        g = torch.cat([g, g.new_zeros(full.shape[0] - g.shape[0], 1)])
    if STATE["logged"] < 3:
        STATE["logged"] += 1
        log.info(f"[rj-lora-rgb] gen rows {full.shape[0]}  rgb rows {len(idx)}  mask sum {float(g.sum()):.0f}")
    return g
''', encoding="utf-8")
print("ok rj_lora_mask.py")

P = "cosmos_framework/model/generator/action_expert/rj_lora.py"
edit(P, """    # gen-tower attention only
    "rj_gen_attn": ["q_proj_moe_gen", "k_proj_moe_gen", "v_proj_moe_gen", "o_proj_moe_gen"],
}
""", """    # gen-tower attention only
    "rj_gen_attn": ["q_proj_moe_gen", "k_proj_moe_gen", "v_proj_moe_gen", "o_proj_moe_gen"],
}
# rj18 12-19: same modules as rj_gen_attn_dit, gen-tower LoRA on the rgb tokens only (mot/rj_lora_mask.py)
PRESETS["rj_gen_attn_dit_rgb"] = list(PRESETS["rj_gen_attn_dit"])
""")
edit(P, """def inject_rj_lora(net: nn.Module, rank: int, alpha: int, targets: str) -> nn.Module:
""", """def inject_rj_lora(net: nn.Module, rank: int, alpha: int, targets: str) -> nn.Module:
    if targets.strip().endswith("_rgb"):
        from cosmos_framework.model.generator.mot.rj_lora_mask import STATE as _rjs
        _rjs["rgb_only"] = True
""")

# ---------------------------------------------------------------- 2. network: put the mask in the pack
P = "cosmos_framework/model/generator/mot/cosmos3_vfm_network.py"
edit(P, """            pad_for_cuda_graphs=self.pad_for_cuda_graphs,
        )

        und_detached = (""", """            pad_for_cuda_graphs=self.pad_for_cuda_graphs,
        )
        # rj18 12-19: rgb-only LoRA (preset rj_gen_attn_dit_rgb / RJ_LORA_TOKENS=rgb) -- the mask rides in the pack
        # (a graph input of the compiled layers, copied by from_mode_splits) and gates the gen q/k/v/o LoRA delta.
        from cosmos_framework.model.generator.mot import rj_lora_mask as _rjm
        if _rjm.STATE["rgb_only"]:
            input_pack["rj_lora_mask"] = _rjm.gen_token_mask(
                packed_seq, input_pack, int(packed_sequence.shape[0]), sequence_shard_world_size
            )

        und_detached = (""")

# ---------------------------------------------------------------- 3. attention: gen projections through gen_proj
P = "cosmos_framework/model/generator/mot/unified_mot.py"
for w in ("q", "k", "v"):
    edit(P, f"self.{w}_proj_moe_gen(get_gen_seq(pack))", f"_rj_gen_proj(self.{w}_proj_moe_gen, get_gen_seq(pack), pack)", 2)
edit(P, "self.o_proj_moe_gen(get_gen_seq(packed_attn_output))",
     "_rj_gen_proj(self.o_proj_moe_gen, get_gen_seq(packed_attn_output), pack)", 2)
edit(P, "from cosmos_framework.model.generator.utils.memory import KVToStore, MemoryState, MemoryValue\n",
     "from cosmos_framework.model.generator.utils.memory import KVToStore, MemoryState, MemoryValue\n"
     "from cosmos_framework.model.generator.mot.rj_lora_mask import gen_proj as _rj_gen_proj  # rj18 rgb-only LoRA\n")

# ---------------------------------------------------------------- 4. sequence: carry the rgb item's packed indexes
P = "cosmos_framework/data/generator/sequence_packing/sequence.py"
edit(P, "    vision_item_split_lens: list[list[int]] = field(default_factory=list)\n",
     "    vision_item_split_lens: list[list[int]] = field(default_factory=list)\n"
     "    # rj18 12-19: packed-sequence indexes of every sample's vision item 0 (rgb) -> rgb-only LoRA mask\n"
     "    rj_rgb_token_indexes: list[int] = field(default_factory=list)\n", 2)
edit(P, "            vision_item_split_lens=list(self.vision_item_split_lens),\n",
     "            vision_item_split_lens=list(self.vision_item_split_lens),\n"
     "            rj_rgb_token_indexes=list(self.rj_rgb_token_indexes),\n")

# ---------------------------------------------------------------- 5. packer: rgb indexes + rgb latents given clean
P = "cosmos_framework/data/generator/sequence_packing/packers.py"
edit(P, """                    item_split_len = seq_builder.pack_vision_tokens(
                        input_vision_tokens=input_vision_tokens,""", """                    _rj_n0 = len(seq_builder.vision.sequence_indexes) if seq_builder.vision is not None else 0
                    item_split_len = seq_builder.pack_vision_tokens(
                        input_vision_tokens=input_vision_tokens,""")
edit(P, """                    vision_split_len += item_split_len
""", """                    vision_split_len += item_split_len
                    if num_vis > 1 and item_idx == 0:   # rj18: the rgb item's packed indexes (rgb-only LoRA mask)
                        seq_builder.rj_rgb_token_indexes.extend(seq_builder.vision.sequence_indexes[_rj_n0:])
""")
edit(P, """                    if shared_grid:
                        item_latent_t = input_vision_tokens.shape[2]""", """                    _rj_rl = getattr(sequence_plan, "rj_rgb_clean_latents", None)
                    if _rj_rl and num_vis > 1 and item_idx == 0:
                        # rj18 12-19 (user "interpolation 이나 dropout"): these rgb future latents are given clean (GT)
                        _lt = input_vision_tokens.shape[2]
                        item_condition_frames = sorted(set(item_condition_frames) | {int(i) for i in _rj_rl if int(i) < _lt})
                    if shared_grid:
                        item_latent_t = input_vision_tokens.shape[2]""")

# ---------------------------------------------------------------- 6. transform: plan attribute
P = "cosmos_framework/data/generator/action/transforms.py"
edit(P, """        if _rj_ci:
            sequence_plan.rj_clean_items = tuple(int(i) for i in _rj_ci)
""", """        if _rj_ci:
            sequence_plan.rj_clean_items = tuple(int(i) for i in _rj_ci)
        _rj_rl = data_dict.pop("rj_rgb_clean_latents", None)   # rj18 12-19: rgb future latents given clean (rgbdrop)
        if _rj_rl:
            sequence_plan.rj_rgb_clean_latents = tuple(int(i) for i in _rj_rl)
""")

# ---------------------------------------------------------------- 7. dataset: rgbdrop roll mode + eval override
P = "cosmos_framework/data/generator/action/datasets/openarm_render_dataset.py"
edit(P, 'assert all(k in ("idm", "render_gt", "rgb_gt", "video") for k, _ in _kv), _modes',
        'assert all(k in ("idm", "render_gt", "rgb_gt", "video", "rgbdrop") for k, _ in _kv), _modes')
edit(P, 'if _pick in ("render_gt", "rgb_gt") and not self._use_render:',
        'if _pick in ("render_gt", "rgb_gt", "rgbdrop") and not self._use_render:')
edit(P, """                    sample["rj_clean_items"] = (1,) if _pick == "render_gt" else (0,)   # items: [rgb, render]
""", """                    sample["rj_clean_items"] = (1,) if _pick == "render_gt" else (0,)   # items: [rgb, render]
                if _pick == "rgbdrop":
                    # rj18 12-19 (user "interpolation 이나 dropout" + "2번"): the render fully clean (the rollouts teach no
                    # plan), action supervised, the rgb future denoised with 0 or 1 of its 2 future latents given clean:
                    # a = latent 1 (~t+0.8 s) clean -> predict latent 2, b = latent 2 clean -> latent 1, c = neither.
                    _dw = [(k.strip(), float(w)) for k, w in
                           (x.split("=") for x in os.environ.get("RJ_RGBDROP", "a=1,b=1,c=1").split(","))]
                    _d = _random.choices([k for k, _ in _dw], weights=[w for _, w in _dw])[0]
                    sample["rj_clean_items"] = (1,)
                    if _d in ("a", "b"):
                        sample["rj_rgb_clean_latents"] = (1,) if _d == "a" else (2,)
""")
edit(P, """        if self._use_render:
            render = letterbox(""", """        # rj18 12-19 (user: diagnostic "미래 rgb 를 GT 로 주면 action 이 얼마나 달라지나"): OA_EVAL_CLEAN=rgb|render|both
        # (eval only) -> every window in policy mode with that vision item fully clean (ground truth).
        _ec = os.environ.get("OA_EVAL_CLEAN", "")
        if _ec:
            assert self._use_render, "OA_EVAL_CLEAN needs the render item"
            sample["mode"] = "policy"
            sample["rj_act_loss_off"] = torch.tensor(0, dtype=torch.long)
            sample["rj_clean_items"] = {"rgb": (0,), "render": (1,), "both": (0, 1)}[_ec]
            sample.pop("rj_rgb_clean_latents", None)
        if self._use_render:
            render = letterbox(""")

# ---------------------------------------------------------------- 8. openloop: record the condition
P = "rj/openloop_openarm.py"
edit(P, 'res = {"run": run_dir.name, "iter": it, "num_steps": STEPS, "guidance": GUID}\n',
        'res = {"run": run_dir.name, "iter": it, "num_steps": STEPS, "guidance": GUID,\n'
        '       "eval_clean": os.environ.get("OA_EVAL_CLEAN", "")}   # rj18: which vision item was given as ground truth\n')
print("PATCH_DONE")
