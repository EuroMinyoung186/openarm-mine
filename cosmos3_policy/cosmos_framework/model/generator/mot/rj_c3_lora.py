"""c3pr 12-29 (user: "train 파일은 cosmos를 idm dit랑 rgb dropout 2개의 학습 방식처럼"): the two RLDX-2 fine-tunes for the
Cosmos 3 policy, whose action tokens run through the gen tower itself (there is no action DiT to train alone).
  c3_action      = "action DiT only": LoRA on the gen q/k/v/o and MLP, applied on the ACTION tokens only, + the action heads
                   (action2llm, llm2action, action_modality_embed) trained in full. rgb and render tokens keep the frozen weights.
  c3_rgb_action  = "LoRA on rgb tokens": gen q/k/v/o LoRA on the rgb + action tokens, MLP LoRA on the action tokens; render
                   tokens keep the frozen weights, the action heads are frozen.
The preset name is lora_target_modules in config.yaml, so inference turns the same masks on (mot/rj_lora_mask.py). The LoRA
cannot be merged into the weights: it acts on some tokens only.
"""
import torch.nn as nn

from cosmos_framework.model.generator.mot.rj_lora_mask import STATE
from cosmos_framework.utils import log
from cosmos_framework.utils.generator.lora import _inject_lora_inplace

PRESETS = {"c3_action": ("action",), "c3_rgb_action": ("rgb", "action")}
HEADS = ("action2llm", "llm2action", "action_modality_embed")


def inject_c3_lora(net: nn.Module, rank: int, alpha: int, preset: str) -> nn.Module:
    n_attn = _inject_lora_inplace(net, ["q_proj_moe_gen", "k_proj_moe_gen", "v_proj_moe_gen", "o_proj_moe_gen"], rank, alpha)
    mlps = [m for n, m in net.named_modules() if n.endswith("mlp_moe_gen")]
    n_mlp = sum(_inject_lora_inplace(m, ["up_proj", "down_proj"], rank, alpha) for m in mlps)
    assert n_attn == 4 * len(mlps) and n_mlp == 2 * len(mlps) and mlps, (n_attn, n_mlp, len(mlps))
    STATE["tokens"] = PRESETS[preset]
    n = {True: 0, False: 0}
    heads = set()
    for name, p in net.named_parameters():
        head = next((h for h in HEADS if h in name), None) if preset == "c3_action" else None
        p.requires_grad_("lora_" in name or head is not None)
        n[p.requires_grad] += p.numel()
        heads.add(head)
    assert preset != "c3_action" or set(HEADS) <= heads, heads
    log.info(f"[c3-lora] {preset} rank {rank} alpha {alpha}: {n_attn} attention + {n_mlp} mlp layers, "
             f"trainable {n[True]:,} frozen {n[False]:,}")
    return net
