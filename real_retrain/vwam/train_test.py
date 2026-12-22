# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""``vwam/train.sh`` dry runs (``VWAM_DRY_RUN=1``) of the RoboDojo and RoboTwin 2.0 recipes with the options on top of
their arm: what each option sets, that a recipe without options sets none of it, the refusals, and the 2026-11 release
recipe's whole run. No GPU, no data: the dataset root is an empty LeRobot tree."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]

# Every override and variable an option sets; a recipe without options prints none of them.
OPTION_MARKERS = (
    "_VIDEO_CHUNK_LENGTH=",
    "visible_video_latents=",
    "action_expert.num_layers=",
    "_CRITICAL_PHASE=",
    "_TASK_BALANCE=",
    "trainer.seed=",
    "episode_shuffle_seed=",
)


def dry_run(tmp_path: Path, benchmark: str, recipe: dict | None = None, env: dict | None = None, config: str = ""):
    """Run ``vwam/train.sh`` on ``config`` (default ``base_wam_<benchmark>.yaml``) with ``recipe`` keys replaced;
    (returncode, output)."""
    cfg = yaml.safe_load((ROOT / "vwam" / "configs" / (config or f"base_wam_{benchmark}.yaml")).read_text())
    cfg["recipe"].update(recipe or {})
    if recipe:
        cfg["run"]["name"] = "option_check"
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg))
    data = tmp_path / "data"
    (data / "meta").mkdir(parents=True, exist_ok=True)
    (data / "meta" / "info.json").write_text("{}")
    inherited = ("VWAM_", "ROBODOJO_", "ROBOTWIN_", "ROBOCASA_GR00T_", "RUN_NAME")
    clean = {k: v for k, v in os.environ.items() if not k.startswith(inherited)}
    root_var = {"robocasa": "ROBOCASA_GR00T_ROOT"}.get(benchmark, f"{benchmark.upper()}_ROOT")
    clean.update(
        PYTHON=sys.executable,
        VWAM_DRY_RUN="1",
        VWAM_WANDB="disabled",
        OUTPUT_ROOT=str(tmp_path / "out"),
        **{root_var: str(data)},
        **(env or {}),
    )
    r = subprocess.run(["bash", str(ROOT / "vwam" / "train.sh"), str(path)], env=clean, capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def overrides(out: str) -> list[str]:
    return [line.removeprefix("[vwam] override: ") for line in out.splitlines() if line.startswith("[vwam] override: ")]


@pytest.mark.parametrize("benchmark", ["robodojo", "robotwin"])
def test_a_recipe_without_options_sets_none_of_them(tmp_path, benchmark):
    rc, out = dry_run(tmp_path, benchmark)
    assert rc == 0, out
    assert not [m for m in OPTION_MARKERS if m in out]
    assert "[vwam] changed from the arm: none" in out


def test_future_video(tmp_path):
    rc, out = dry_run(tmp_path, "robodojo", dict(video_chunk_length=64))
    assert rc == 0, out
    assert "ROBODOJO_VIDEO_CHUNK_LENGTH=64" in out and "chunk 32, clip 17 frames" in out
    assert " video_chunk_length=64" in out and "VWAM_VIDEO_CHUNK_LENGTH=64" in out
    assert "model.config.tokenizer.encode_exact_durations=[17]" in overrides(out)
    rc, out = dry_run(tmp_path, "robodojo", dict(video_chunk_length=32))  # the action chunk: the plain clip
    assert rc == 0 and "_VIDEO_CHUNK_LENGTH=" not in out and "clip 9 frames" in out, out


def test_visibility_window(tmp_path):
    rc, out = dry_run(tmp_path, "robodojo", dict(video_chunk_length=64, action_visible_latents=3))
    assert rc == 0, out
    assert "model.config.action_expert.visible_video_latents=3" in overrides(out) and " action_visible_latents=3" in out
    # shared code: the RoboTwin 2.0 arm reads the model key too (its 9-frame clip has 3 latents)
    rc, out = dry_run(tmp_path, "robotwin", dict(action_visible_latents=2))
    assert rc == 0 and "model.config.action_expert.visible_video_latents=2" in overrides(out), out
    rc, out = dry_run(tmp_path, "robodojo", dict(action_visible_latents="all"))
    assert rc == 0 and "visible_video_latents=" not in out, out


def test_action_layers(tmp_path):
    for benchmark in ("robodojo", "robotwin"):  # shared code: the model key of both arms
        rc, out = dry_run(tmp_path, benchmark, dict(action_layers=30))
        assert rc == 0 and "model.config.action_expert.num_layers=30" in overrides(out), out
        assert " action_layers=30" in out
    rc, out = dry_run(tmp_path, "robodojo", dict(action_layers=36))  # the arm's depth: nothing set
    assert rc == 0 and "action_expert.num_layers=" not in out, out


def test_stream_options(tmp_path):
    rc, out = dry_run(tmp_path, "robodojo", dict(critical_phase_sampling=1, task_balance="uniform"))
    assert rc == 0, out
    assert "ROBODOJO_CRITICAL_PHASE=1" in out and "ROBODOJO_TASK_BALANCE=uniform" in out
    assert " critical_phase_sampling=1 task_balance=uniform" in out
    assert not [o for o in overrides(out) if "critical" in o or "balance" in o]  # the experiment reads the variables
    rc, out = dry_run(tmp_path, "robodojo", dict(critical_phase_sampling=0, task_balance="off"))
    assert rc == 0 and "_CRITICAL_PHASE=" not in out and "_TASK_BALANCE=" not in out, out


# The 2026-11 release recipe: the overrides and the experiment's variables of the run it trains.
RELEASE_OVERRIDES = [
    "model.config.diffusion_expert_config.enable_fps_modulation=True",
    "model.config.tokenizer.encode_exact_durations=[17]",
    "dataloader_train.max_samples_per_batch=16",
    "trainer.grad_accum_iter=1",
    "trainer.max_iter=60000",
    "scheduler.cycle_lengths=[60000]",
    "checkpoint.save_iter=15000",
    "job.name=vwam_robodojo_release_2026_11_scratch_b64_60k",
    "model.config.action_expert.init=scratch",
    "model.config.rectified_flow_training_config.independent_action_schedule=True",
    "model.config.action_expert.dropout=0.0",
    "model.config.action_expert.detach_backbone_kv=True",
    "model.config.action_expert.num_layers=30",
    "model.config.action_expert.visible_video_latents=3",
    "model.config.action_expert.image_aug_hue_on_gpu=False",
    "model.config.action_expert.image_color_jitter_on_gpu=True",
]
RELEASE_ENV = ("ROBODOJO_VIDEO_CHUNK_LENGTH=64", "ROBODOJO_CRITICAL_PHASE=1", "ROBODOJO_TASK_BALANCE=uniform")


def test_release_recipe(tmp_path):
    rc, out = dry_run(tmp_path, "robodojo", config="release_2026_11_robodojo.yaml")
    assert rc == 0, out
    assert overrides(out) == RELEASE_OVERRIDES
    env = next(line for line in out.splitlines() if line.startswith("[vwam] env: ")).split()
    assert all(v in env for v in RELEASE_ENV) and "ROBODOJO_ACTION_SPACE=joint14" in env
    assert "chunk 32, clip 17 frames" in out


# The release recipe without the longer future video: the release's overrides with the reference's 9-frame clip and
# no visibility window, under its own run name.
NO_LONG_VIDEO_OVERRIDES = [
    o.replace("encode_exact_durations=[17]", "encode_exact_durations=[9]").replace(
        "release_2026_11_scratch", "release_2026_11_no_long_video_scratch"
    )
    for o in RELEASE_OVERRIDES
    if "visible_video_latents" not in o
]


def test_release_recipe_without_the_longer_future_video(tmp_path):
    rc, out = dry_run(tmp_path, "robodojo", config="release_2026_11_no_long_video_robodojo.yaml")
    assert rc == 0, out
    assert overrides(out) == NO_LONG_VIDEO_OVERRIDES
    env = next(line for line in out.splitlines() if line.startswith("[vwam] env: ")).split()
    assert "ROBODOJO_CRITICAL_PHASE=1" in env and "ROBODOJO_TASK_BALANCE=uniform" in env
    assert not [v for v in env if v.startswith("ROBODOJO_VIDEO_CHUNK_LENGTH=")]
    assert "chunk 32, clip 9 frames" in out
    # the clip the reference trains on
    rc, out = dry_run(tmp_path, "robodojo")
    assert rc == 0 and "model.config.tokenizer.encode_exact_durations=[9]" in overrides(out), out


@pytest.mark.parametrize("benchmark,seed", [("robodojo", 2), ("robotwin", 0)])
def test_seed(tmp_path, benchmark, seed):
    rc, out = dry_run(tmp_path, benchmark, dict(seed=seed))
    assert rc == 0, out
    assert f"trainer.seed={seed}" in overrides(out) and f" seed={seed}" in out
    assert f"dataloader_train.dataloader.datasets.{benchmark}.dataset.episode_shuffle_seed={seed}" in overrides(out)
    rc, out = dry_run(tmp_path, benchmark, dict(seed=42))  # the experiment's seed: nothing set
    assert rc == 0 and "trainer.seed=" not in out and "episode_shuffle_seed=" not in out, out


@pytest.mark.parametrize(
    "benchmark,recipe,env,message",
    [
        ("robodojo", dict(video_chunk_length=30), {}, "must be >= the 32-action chunk"),
        ("robodojo", dict(video_chunk_length=50), {}, "divisible by the video stride 4"),
        ("robodojo", dict(video_chunk_length=40), {}, "off the causal VAE's 4n+1 boundary"),
        ("robodojo", dict(video_chunk_length="x"), {}, "must be a positive integer"),
        ("robotwin", dict(video_chunk_length=96), {}, "is RoboDojo only"),
        ("robodojo", dict(action_visible_latents=3), {}, "hides nothing: the clip has 3 latents"),
        ("robodojo", dict(video_chunk_length=64, action_visible_latents=5), {}, "hides nothing: the clip has 5 latents"),
        ("robodojo", dict(action_visible_latents=0), {}, "must be a positive integer"),
        ("robodojo", dict(action_layers=37), {}, "the backbone has 36"),
        ("robodojo", dict(action_layers=0), {}, "must be a positive integer"),
        ("robodojo", dict(critical_phase_sampling=2), {}, "must be 0 or 1"),
        ("robodojo", dict(task_balance="sqrt"), {}, "must be off or uniform"),
        ("robotwin", dict(critical_phase_sampling=1), {}, "are RoboDojo only"),
        ("robotwin", dict(task_balance="uniform"), {}, "are RoboDojo only"),
        ("robodojo", dict(seed=-1), {}, "VWAM_SEED must be a non-negative integer"),
        ("robodojo", dict(seed=2.5), {}, "VWAM_SEED must be a non-negative integer"),
        ("robodojo", dict(seed=1000000000), {}, "VWAM_SEED must be a non-negative integer"),
        ("robocasa", dict(seed=2), {}, "are RoboDojo / RoboTwin knobs, not RoboCasa ones"),
        ("robodojo", None, {"ROBODOJO_CRITICAL_PHASE": "1"}, "ROBODOJO_CRITICAL_PHASE=1 is set"),
        ("robodojo", None, {"ROBODOJO_TASK_BALANCE": "uniform"}, "ROBODOJO_TASK_BALANCE=uniform is set"),
        ("robodojo", None, {"ROBODOJO_VIDEO_CHUNK_LENGTH": "64"}, "ROBODOJO_VIDEO_CHUNK_LENGTH=64 is set"),
        ("robocasa", dict(video_chunk_length=64), {}, "are RoboDojo / RoboTwin knobs, not RoboCasa ones"),
    ],
)
def test_refusals(tmp_path, benchmark, recipe, env, message):
    rc, out = dry_run(tmp_path, benchmark, recipe, env)
    assert rc != 0 and message in out, out
