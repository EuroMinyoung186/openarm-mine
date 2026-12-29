"""rj OpenArm additions for RLDX-2-VWAM (2026-11-22), on top of rj/apply_patch.py + rj/apply_patch_data.py.

  1. embodiment "openarm" (openarm_rh56f1, 28-D absolute joints) -> domain slot 23 (free), raw action dim 28
  2. factory get_action_openarm_render_sft_dataset (OpenArmRenderDataset through ActionTransformPipeline)
  3. rgb_future = "current" (user 11-22 runs 5/6, F3A ~/flux3a_rgbcur): the rgb item is cut to its conditioning frame
     (one clean frame, no rgb future, no rgb loss); the render future and the action are denoised. With
     block_action_rgb the action cannot read that frame either (as F3A's x_video_cond block).
  4. registers the experiment action_expert_openarm_rj_nano
Every edit asserts its anchor; already-applied edits are skipped. Usage: python rj/apply_patch_openarm.py (clone root)
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CF = ROOT / "cosmos_framework"


def edit(rel: str, old: str, new: str, count: int = 1) -> None:
    p = CF / rel
    s = p.read_text()
    if new in s:
        print(f"[skip] {rel}: already applied")
        return
    n = s.count(old)
    assert n == count, f"{rel}: anchor found {n} times (want {count}):\n{old}"
    p.write_text(s.replace(old, new))
    print(f"[ok]   {rel}")


# ---- 1. embodiment -------------------------------------------------------------------------------------------
edit("data/generator/action/domain_utils.py",
     '    "robodojo": 22,\n}\n',
     '    "robodojo": 22,\n'
     '    # rj (2026-11-22): OpenArm + Inspire RH56F1 (openarm_rh56f1), teleop v3 real + openarm-sim export, 28-D joints\n'
     '    "openarm": 23,\n}\n')
edit("data/generator/action/domain_utils.py",
     '    "robodojo": 14,\n',
     '    "robodojo": 14,\n'
     '    # [neck(2), left_arm(7), right_arm(7), left_hand(6), right_hand(6)] absolute joint commands (rj 2026-11-22)\n'
     '    "openarm": 28,\n')

# ---- 2. factory ----------------------------------------------------------------------------------------------
FACTORY = '''

# ---- rj (2026-11-22): OpenArm LeRobot v2.1 (teleop v3 / openarm-sim export) with the ActionNet-camera render ----
def get_action_openarm_render_sft_dataset(
    *,
    index_path: str,
    split: str = "train",
    chunk_length: int = 32,
    action_video_freq_ratio: int = 4,
    fps: float = 20.0,
    mode: str = "policy",
    state_prefix: bool = True,
    use_render: bool = True,
    resolution: str | int | None = "256",
    max_action_dim: int = 64,
    tokenizer_config: dict | None = None,
    cfg_dropout_rate: float = 0.1,
    format_prompt_as_json: bool = True,
    iterable_shuffle: bool = True,
    episode_shuffle_seed: int = 42,
) -> Dataset:
    """``OpenArmRenderDataset`` through ``ActionTransformPipeline``, as ``get_action_an24_render_sft_dataset``."""
    from cosmos_framework.data.generator.action.datasets.openarm_render_dataset import OpenArmRenderDataset

    dataset = OpenArmRenderDataset(
        index_path=index_path,
        split=split,
        chunk_length=chunk_length,
        action_video_freq_ratio=action_video_freq_ratio,
        fps=fps,
        mode=mode,
        state_prefix=state_prefix,
        use_render=use_render,
    )
    transform = ActionTransformPipeline(
        tokenizer_config=tokenizer_config,
        cfg_dropout_rate=cfg_dropout_rate,
        max_action_dim=max_action_dim,
        format_prompt_as_json=format_prompt_as_json,
    )
    sft = ActionSFTDataset(dataset, transform, resolution)
    if iterable_shuffle:
        return ActionIterableShuffleDataset(sft, seed=episode_shuffle_seed)
    return sft
'''
P = CF / "data/generator/action/datasets/action_sft_dataset.py"
s = P.read_text()
if "def get_action_openarm_render_sft_dataset(" in s:
    print("[skip] factory already there")
else:
    P.write_text(s.rstrip("\n") + "\n" + FACTORY)
    print("[ok]   factory appended")

# ---- 3. rgb_future = "current" -------------------------------------------------------------------------------
edit("model/generator/action_expert/model.py",
     "        data_batch[key] = [[norm(v), norm(r)] for v, r in zip(videos, render, strict=True)]\n",
     "        # rj rgb_future='current' (11-22): rgb enters as its conditioning frame only (a one-frame item, fully clean as\n"
     "        # every non-last item), no rgb future and no rgb loss; the render future is denoised (F3A ~/flux3a_rgbcur)\n"
     '        current = getattr(cfg, "rgb_future", "predict") == "current"\n'
     "        data_batch[key] = [[norm(v)[:, :1] if current else norm(v), norm(r)] for v, r in zip(videos, render, strict=True)]\n")

# both experiment files are imported by config.py, and the an24 one asserts RJ_VARIANT at import: give it rgbcur too
# (11-22 smoke: RJ_VARIANT=rgbcur died there, in the an24 module, before the OpenArm experiment was read)
edit("configs/base/experiment/action/posttrain_config/action_expert_an24_rj_nano.py",
     '    "norender": (False, False, "predict"),\n}\n',
     '    "norender": (False, False, "predict"),\n'
     '    "rgbcur": (True, True, "current"),  # rj 11-22: rgb current frame only + render (rgb_future="current")\n}\n')

# rgbcur packs [rgb 1 latent, render 3 latents] on one temporal grid: a one-latent item shares t0 (11-22 smoke died on
# "share_vision_temporal_positions requires equal latent_t across items"). Explicit positions compare on the common prefix.
edit("data/generator/sequence_packing/packers.py",
     "                            assert item_latent_t == shared_latent_t, (\n",
     "                            # rj rgb_future='current': a one-latent item (the rgb conditioning frame) shares t0 only\n"
     "                            assert item_latent_t == shared_latent_t or min(item_latent_t, shared_latent_t) == 1, (\n")
edit("data/generator/sequence_packing/packers.py",
     "                                assert torch.allclose(comparison_temporal_positions, shared_temporal_positions), (\n",
     "                                _n = min(comparison_temporal_positions.numel(), shared_temporal_positions.numel())  # rj\n"
     "                                assert torch.allclose(comparison_temporal_positions[:_n], shared_temporal_positions[:_n]), (\n")

# ---- 4. experiment registration --------------------------------------------------------------------------------
edit("configs/base/config.py",
     "    import cosmos_framework.configs.base.experiment.action.posttrain_config.action_expert_an24_rj_nano  # noqa: F401\n",
     "    import cosmos_framework.configs.base.experiment.action.posttrain_config.action_expert_an24_rj_nano  # noqa: F401\n"
     "    import cosmos_framework.configs.base.experiment.action.posttrain_config.action_expert_openarm_rj_nano  # noqa: F401\n")
print("done")
