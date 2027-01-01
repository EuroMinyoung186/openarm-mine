"""Joints that never moved in training: feed the policy their training value instead of the live one (2027-01-01).

In the simulation-only sets the neck, left arm and left hand stand still, so their q01..q99 range is (almost) zero. The real
robot holds them slightly elsewhere (left hand about 0.1 rad off), and dividing by that range turns the small offset into an
input at the clipping limit (+-6, training is -1..1). The first predicted command then jumps away from the current arm pose.

plan() picks the joints whose training range is below 0.1 rad and gives them REST_POSE, the pose that 92-97 % of the
simulation frames have. The middle of the range is not a substitute: a few episodes stand elsewhere, so the middle is a pose
that was hardly ever seen, and it made the predictions on simulation frames worse. Modes (OA_STILL_JOINTS, or --still-joints where available):
  auto  hold them when every episode source in the index is simulation; leave them live when the run also saw real rollouts,
        teleoperation, simulated twins of real rollouts or converted GR1 data, because real values were in its training set
  hold  always hold      live  never hold (the behaviour before this file)
Only the policy INPUT changes. The render must still be drawn from the live joint state.
"""
import json
import os
import re
from pathlib import Path

import torch

NAMES = ([f"neck{i}" for i in range(2)] + [f"left_arm{i}" for i in range(7)] + [f"right_arm{i}" for i in range(7)]
         + [f"left_hand{i}" for i in range(6)] + [f"right_hand{i}" for i in range(6)])
STILL_RANGE = 0.1   # rad
# most common neck / left arm / left hand pose of the simulation sets; the right side always moves and is never held
REST_POSE = ([1.1257, 0.0] + [0.085, -0.141, 0.152, 1.526, -0.218, 0.092, -0.281] + [None] * 7 + [0.0] * 6 + [None] * 6)
_REAL = re.compile(r"rollout|teleop|r2s|gr1", re.I)


def simulation_only(index_path) -> bool:
    """True when every source of the index is a simulation set. An index without readable sources counts as not."""
    index = json.loads(Path(index_path).read_text())
    roots = index.get("roots") or []
    paths = [str(r.get("data", "")) for r in roots if isinstance(r, dict)]
    return bool(paths) and len(paths) == len(roots) and all("sim" in p.lower() and not _REAL.search(p) for p in paths)


def plan(index_path, q01: torch.Tensor, q99: torch.Tensor, mode: str | None = None):
    """-> (mask [28] bool, values [28], description). An all-False mask means the live state is used as it is."""
    mode = mode or os.environ.get("OA_STILL_JOINTS", "auto")
    if mode not in ("auto", "hold", "live"):
        raise ValueError(f"still joints mode {mode!r}; expected auto, hold or live")
    known = torch.tensor([v is not None for v in REST_POSE])
    rest = torch.tensor([0.0 if v is None else v for v in REST_POSE], dtype=q01.dtype)
    still = ((q99 - q01) < STILL_RANGE) & known
    value = torch.minimum(torch.maximum(rest, q01), q99)   # inside this run's own training range
    hold = mode == "hold" or (mode == "auto" and simulation_only(index_path))
    mask = still if hold else torch.zeros_like(still)
    names = [n for n, m in zip(NAMES, mask.tolist()) if m]
    return mask, value, {"mode": mode, "held_at_training_value": names}


def apply(state: torch.Tensor, mask: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    return torch.where(mask, value.to(state.dtype), state)
