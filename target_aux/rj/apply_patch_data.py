"""rj (2026-11-20): register the an24 render dataset factory (appended to action_sft_dataset.py). Idempotent."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
P = ROOT / "cosmos_framework/data/generator/action/datasets/action_sft_dataset.py"

FACTORY = '''

# ---- rj (render-joint, 2026-11-20): an24 GR1 sim with the robot render clip --------------------------------
def get_action_an24_render_sft_dataset(
    *,
    index_path: str,
    data_root: str,
    render_root: str,
    split: str = "train",
    chunk_length: int = 32,
    action_video_freq_ratio: int = 4,
    fps: float = 20.0,
    mode: str = "policy",
    state_prefix: bool = True,
    use_render: bool = True,
    tasks: list[str] | None = None,
    resolution: str | int | None = "an320",
    max_action_dim: int = 64,
    tokenizer_config: dict | None = None,
    cfg_dropout_rate: float = 0.1,
    format_prompt_as_json: bool = True,
    iterable_shuffle: bool = True,
    episode_shuffle_seed: int = 42,
) -> Dataset:
    """an24 (``An24RenderDataset``) through ``ActionTransformPipeline``, as ``get_action_gr1_sft_dataset`` does.
    ``resolution="an320"`` = the 512x320 tier the rj patch adds (no resize, no padding)."""
    from cosmos_framework.data.generator.action.datasets.an24_render_dataset import An24RenderDataset

    dataset = An24RenderDataset(
        index_path=index_path,
        data_root=data_root,
        render_root=render_root,
        split=split,
        chunk_length=chunk_length,
        action_video_freq_ratio=action_video_freq_ratio,
        fps=fps,
        mode=mode,
        state_prefix=state_prefix,
        use_render=use_render,
        tasks=tasks,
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

s = P.read_text()
if "def get_action_an24_render_sft_dataset(" in s:
    print("[skip] factory already there")
else:
    P.write_text(s.rstrip("\n") + "\n" + FACTORY)
    print("[ok] factory appended")
