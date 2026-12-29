"""rj15 12-16 (user: "영상으로만 world model을 고치는 데 씁니다(VLAW). 이걸로도 해볼래?"): rollouts as video-only samples
WITHOUT a different compute path. The 12-13 "forward_dynamics" video-only run stalled twice on 4 GPUs (412691, NCCL
timeout); here every sample stays mode "policy" (same noising, same network path on every rank) and only the action
loss of the flagged samples (index "act_loss_off": true -> batch "rj_act_loss_off") is zeroed by marking their action
tokens as conditioning in the LOSS mask only. The loss is renormalised over the remaining samples so the sim samples keep
their usual action-loss scale; the zeroed samples stay in the graph (x 0), so FSDP sees the same parameters on every rank.
"""
import torch


def mask_action_loss(condition_mask: list, off) -> tuple[list, int]:
    """condition_mask: per action-bearing sample [T,1] (1 = clean). off: [B] flags or None. -> (mask for the loss, n_off)."""
    if off is None:
        return condition_mask, 0
    flags = [bool(x) for x in (off.reshape(-1).tolist() if torch.is_tensor(off) else list(off))]
    assert len(flags) == len(condition_mask), f"rj_act_loss_off {len(flags)} vs action samples {len(condition_mask)}"
    return [torch.ones_like(c) if f else c for c, f in zip(condition_mask, flags)], sum(flags)
