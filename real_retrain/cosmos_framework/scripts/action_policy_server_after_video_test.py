# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""``--action-after-video-steps`` on CPU (UPSTREAM.md P13): the video V steps on a fake joint sampler, then the action A
steps alone on the capture of the last video step. The fake sampler behaves as throughput patch AE2 does when it is
on (the expert's blocks run between the backbone layers and ``action_dit.forward`` is never called), so the recorder
sees its calls only because the server turns AE2 off for the sampler call. As in
``action_policy_server_predict_batch_test.py``, the code under test is compiled straight out of the server's source,
since the module pulls in tyro and the model stack (triton)."""

import ast
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

torch = pytest.importorskip("torch")

_TREE = ast.parse(Path(__file__).with_name("action_policy_server_libero.py").read_text())
_SERVICE = next(n for n in _TREE.body if isinstance(n, ast.ClassDef) and n.name == "ActionModelService")
_METHODS = ("_integrate_action", "_predict_actions_after_video")
_NODES = [
    n
    for n in _TREE.body + _SERVICE.body
    if isinstance(n, ast.FunctionDef) and n.name in ("_seed_rows_noise", *_METHODS)
]
_NS = {"Any": Any, "os": os, "torch": torch}
exec(compile(ast.Module(body=_NODES, type_ignores=[]), "action_policy_server_libero.py", "exec"), _NS)
ActionModelService = type("ActionModelService", (), {name: _NS[name] for name in _METHODS})

N_ACT, DIM, RAW = 6, 4, 3


class _Expert(torch.nn.Module):
    """Velocity = the capture's value on every dim: (step + 1) for a cond capture, -(step + 1) for an uncond one."""

    def forward(self, action_tokens, capture, timesteps, noisy_token_mask, cu_seqlens_act):
        return torch.full_like(action_tokens, float(capture))


class _Model:
    def __init__(self):
        self.net = SimpleNamespace(action_dit=_Expert(), action_expert_config=SimpleNamespace(timestep_scale=1.0))
        self.sampler_steps = None

    def generate_samples_from_batch(self, batch, guidance, seed, num_steps, shift, has_negative_prompt):
        self.sampler_steps = num_steps
        self.interleave = os.environ.get("COSMOS_AE_INTERLEAVE")
        n = len(seed)  # one item per seed, N_ACT rows each
        kw = dict(
            action_tokens=torch.zeros(n * N_ACT, DIM),
            timesteps=torch.ones(n * N_ACT),
            noisy_token_mask=torch.tensor(([False] + [True] * (N_ACT - 1)) * n),  # row 0: a clean state prefix
            cu_seqlens_act=torch.arange(n + 1) * N_ACT,
        )
        out = None
        for step in range(num_steps):  # cond then uncond within each step, as single-GPU CFG runs them
            if os.environ.get("COSMOS_AE_INTERLEAVE", "1") == "1":
                continue  # AE2: the expert runs block by block inside the backbone forward, forward is not called
            out = self.net.action_dit(capture=step + 1, **kw)
            if guidance != 1.0:
                self.net.action_dit(capture=-(step + 1), **kw)
        return {"vision": "video", "action": [out]}


def _service(video_steps, action_steps, guidance=1.0):
    svc = object.__new__(ActionModelService)
    svc.model = _Model()
    svc.raw_action_dim = RAW
    svc.cfg = SimpleNamespace(
        num_steps=video_steps,
        action_after_video_steps=action_steps,
        guidance=guidance,
        shift_video=3.0,
        shift_action=1.0,  # shift 1: the grid is uniform in sigma, 1/A per step
        action_solver="euler",
    )
    return svc


@pytest.mark.parametrize("video_steps,action_steps", [(2, 10), (4, 3)])
@pytest.mark.parametrize("guidance", [1.0, 2.0])
@pytest.mark.parametrize("caller_value", [None, "1"])
def test_the_action_reads_the_capture_of_the_last_video_step(video_steps, action_steps, guidance, caller_value, monkeypatch):
    if caller_value is None:
        monkeypatch.delenv("COSMOS_AE_INTERLEAVE", raising=False)
    else:
        monkeypatch.setenv("COSMOS_AE_INTERLEAVE", caller_value)
    svc = _service(video_steps, action_steps, guidance)
    pred, samples = svc._predict_actions_after_video({}, [3])
    assert samples["vision"] == "video" and svc.model.sampler_steps == video_steps
    assert svc.model.interleave == "0"  # AE2 off for the sampler call
    assert os.environ.get("COSMOS_AE_INTERLEAVE") == caller_value  # and the caller's value back after it
    assert pred.shape == (1, N_ACT, DIM)
    # the starting noise is the seeded draw; every noisy row then moves by -v over the uniform grid, v of the last step
    start = torch.zeros(N_ACT, DIM)
    start[1:] = torch.randn(N_ACT - 1, DIM, generator=torch.Generator().manual_seed(3))
    v_cond, v_uncond = float(video_steps), -float(video_steps)
    v = v_cond if guidance == 1.0 else v_uncond + guidance * (v_cond - v_uncond)
    torch.testing.assert_close(pred[0, 1:, :RAW] - start[1:, :RAW], torch.full((N_ACT - 1, RAW), -v))
    assert (pred[0, :, RAW:] == 0).all()  # padded dims held at 0
    assert (pred[0, 0] == start[0]).all()  # the clean row never moves


def test_batch_items_draw_their_own_noise():
    """/predict_batch (UPSTREAM.md P11): item j starts from the noise a /predict seeded seeds[j] draws."""
    pred, _ = _service(2, 10)._predict_actions_after_video({}, [3, 5, 3])
    assert pred.shape == (3, N_ACT, DIM)
    for j, s in enumerate((3, 5, 3)):
        torch.testing.assert_close(pred[j], _service(2, 10)._predict_actions_after_video({}, [s])[0][0], rtol=0, atol=0)
    assert not torch.equal(pred[0], pred[1])
