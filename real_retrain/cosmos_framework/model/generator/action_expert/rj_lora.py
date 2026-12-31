# rj14 12-15 (user: "자기껄로하는데 LoRA나 IP-Adapter 같은거나 RoboTTT같은걸로 해서 전부 말고 일부만 10k 학습"):
# LoRA for the action-expert model. The stock injector (utils/generator/lora.py) matches child names over the WHOLE
# network, and the action DiT's q_proj/k_proj/v_proj/o_proj/gate_proj/up_proj/down_proj names also exist in the frozen
# und tower (Qwen). So targets are "<name>" (global; only the gen tower owns the *_moe_gen names) or
# "<submodule path>:<name>" (only inside that submodule, e.g. "action_dit:q_proj").
# A preset name keeps commas out of the CLI override.
from __future__ import annotations

import torch.nn as nn

from cosmos_framework.utils import log
from cosmos_framework.utils.generator.lora import _inject_lora_inplace

_DIT = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
PRESETS = {
    # gen-tower attention (the video backbone) + the action DiT's attention and MLP
    "rj_gen_attn_dit": ["q_proj_moe_gen", "k_proj_moe_gen", "v_proj_moe_gen", "o_proj_moe_gen"]
    + [f"action_dit:{n}" for n in _DIT],
    # action DiT only
    "rj_dit": [f"action_dit:{n}" for n in _DIT],
    # gen-tower attention only
    "rj_gen_attn": ["q_proj_moe_gen", "k_proj_moe_gen", "v_proj_moe_gen", "o_proj_moe_gen"],
}
# rj18 12-19: same modules as rj_gen_attn_dit, gen-tower LoRA on the rgb tokens only (mot/rj_lora_mask.py)
PRESETS["rj_gen_attn_dit_rgb"] = list(PRESETS["rj_gen_attn_dit"])


# rj21 12-29: gen-tower attention LoRA + the WHOLE action DiT trainable (idm: full DiT, so that the render tokens can adapt too)
PRESETS["rj_gen_attn_ditfull"] = list(PRESETS["rj_gen_attn"])


def inject_rj_lora(net: nn.Module, rank: int, alpha: int, targets: str) -> nn.Module:
    if targets.strip().endswith("_rgb"):
        from cosmos_framework.model.generator.mot.rj_lora_mask import STATE as _rjs
        _rjs["rgb_only"] = True
    names = PRESETS.get(targets.strip()) or [t.strip() for t in targets.replace("+", ",").split(",") if t.strip()]
    glob = [n for n in names if ":" not in n]
    scoped: dict[str, list[str]] = {}
    for n in names:
        if ":" in n:
            p, c = n.split(":", 1)
            scoped.setdefault(p, []).append(c)
    counts = {}
    if glob:
        counts["<global>"] = _inject_lora_inplace(net, glob, rank, alpha)
    for p, cs in scoped.items():
        counts[p] = _inject_lora_inplace(net.get_submodule(p), cs, rank, alpha)
    assert sum(counts.values()) > 0, f"rj LoRA replaced nothing for {targets!r}"
    n_l = n_f = 0
    for name, prm in net.named_parameters():
        if "lora_" in name or name.startswith("rj_da_head") or (
            targets.strip().endswith("_ditfull") and name.startswith("action_dit.")
        ):
            prm.requires_grad_(True)
            n_l += prm.numel()
        else:
            prm.requires_grad_(False)
            n_f += prm.numel()
    log.info(
        f"[rj-lora] targets={targets} rank={rank} alpha={alpha} wrapped={counts} "
        f"trainable={n_l:,} frozen={n_f:,} ({100 * n_l / max(1, n_l + n_f):.3f}%)"
    )
    return net
