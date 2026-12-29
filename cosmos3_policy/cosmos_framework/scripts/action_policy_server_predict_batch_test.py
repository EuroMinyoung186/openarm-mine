# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""/predict_batch (UPSTREAM.md, P11): a batch of n requests is n serial /predict calls in distribution, CPU only.

The code under test is compiled straight out of the server's (and the network's) source, since the modules pull in
tyro and the model stack: the per-item seed draw, the per-item row noise, the per-item future-latent generators,
/info, and predict_policy_batch itself on a stub model.
"""

import ast
import copy
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

_SRC = Path(__file__).with_name("action_policy_server_libero.py").read_text()
_TREE = ast.parse(_SRC)
_SERVICE = next(n for n in _TREE.body if isinstance(n, ast.ClassDef) and n.name == "ActionModelService")
_NET = ast.parse(Path(__file__).parents[1].joinpath("model/generator/action_expert/network.py").read_text())


def _method(name: str) -> ast.FunctionDef:
    return next(n for n in _SERVICE.body if isinstance(n, ast.FunctionDef) and n.name == name)


def _compile(nodes: list, **ns) -> dict:
    ns = {"Any": Any, "torch": torch, **ns}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "action_policy_server_libero.py", "exec"), ns)
    return ns


_rows_noise = _compile([n for n in _TREE.body if isinstance(n, ast.FunctionDef) and n.name == "_seed_rows_noise"])[
    "_seed_rows_noise"
]
_stamp = _compile(
    [n for n in _NET.body if isinstance(n, ast.FunctionDef) and n.name == "_stamp_future_noise"],
    copy=copy,
    PackedSequence=Any,
)["_stamp_future_noise"]


def _gen(seed: int):
    return torch.Generator().manual_seed(seed)


def test_info_advertises_predict_batch():
    class Anything:  # every attribute get_info reads, falsy (no dit4dit, no stats paths)
        def __getattr__(self, _):
            return Anything()

        def __bool__(self):
            return False

    info = _compile([_method("get_info")])["get_info"](Anything())
    assert info["predict_batch"] is True


def test_one_item_row_noise_is_the_single_seeded_draw():
    """/predict numerics are unchanged: one item over every row = the single seeded draw of the action-only paths."""
    noisy = torch.tensor([False] + [True] * 8)  # a clean state-prefix row + 8 action rows
    old = torch.zeros(9, 6)
    old[0] = 7.0
    old[noisy] = torch.randn(old[noisy].shape, generator=_gen(1234), device=old.device, dtype=torch.float32)
    new = torch.zeros(9, 6)
    new[0] = 7.0
    _rows_noise(new, noisy, [(0, 9)], [1234])
    assert torch.equal(old, new)


def test_batch_row_noise_does_not_depend_on_the_batch():
    rows = 9
    noisy = torch.tensor(([False] + [True] * 8) * 3)
    seeds = [11, 22, 11]
    x = torch.zeros(3 * rows, 6)
    _rows_noise(x, noisy, [(j * rows, (j + 1) * rows) for j in range(3)], seeds)
    for j, s in enumerate(seeds):
        alone = torch.zeros(rows, 6)
        _rows_noise(alone, noisy[:rows], [(0, rows)], [s])
        assert torch.equal(x[j * rows : (j + 1) * rows], alone)
    assert (x[::rows] == 0).all()  # clean rows untouched
    assert torch.equal(x[:rows], x[2 * rows :]) and not torch.equal(x[:rows], x[rows : 2 * rows])
    with pytest.raises(AssertionError, match="row ranges"):
        _rows_noise(x, noisy, [(0, rows)], seeds)


def _seq(n: int):
    """A pack of n vision items [1, C, T, H, W] whose frames 1-2 (of 3) are the future (noisy) ones."""
    toks = [torch.full((1, 2, 3, 2, 2), float(i)) for i in range(n)]
    vision = SimpleNamespace(
        tokens=toks,
        noisy_frame_indexes=[torch.tensor([1, 2])] * n,
        token_shapes=[(3, 2, 2)] * n,
        timesteps=torch.zeros(n),
    )
    return SimpleNamespace(vision=vision)


def test_future_latent_noise_per_item():
    net = SimpleNamespace(timestep_scale=0.001)
    one = _stamp(net, _seq(1), 1.0, _gen(5)).vision.tokens[0]
    assert torch.equal(_stamp(net, _seq(1), 1.0, [_gen(5)]).vision.tokens[0], one)  # a list of one = the generator
    assert torch.equal(one[:, :, 0], torch.zeros(1, 2, 2, 2))  # the conditioning frame is kept
    batch = _stamp(net, _seq(3), 1.0, [_gen(5), _gen(6), _gen(5)]).vision.tokens
    alone = [_stamp(net, _seq(1), 1.0, [_gen(s)]).vision.tokens[0][:, :, 1:] for s in (5, 6, 5)]
    for b, a in zip(batch, alone):
        assert torch.equal(b[:, :, 1:], a)
    # one shared generator (training, a single request): items draw one after another, as before
    shared = _stamp(net, _seq(2), 1.0, _gen(5)).vision.tokens
    assert torch.equal(shared[0], one) and not torch.equal(shared[1][:, :, 1:], one[:, :, 1:])
    with pytest.raises(AssertionError, match="generators for"):
        _stamp(net, _seq(2), 1.0, [_gen(5)])


class _CpuTorch:
    """The real torch, except that predict_policy_batch's `.to(device="cuda")` is a no-op on a CPU box."""

    def __getattr__(self, k):
        return getattr(torch, k)

    @staticmethod
    def stack(xs):
        return SimpleNamespace(to=lambda **_: torch.stack(xs))


_BATCH = _compile(
    [_method("predict_policy_batch"), _method("_draw_seed")],
    torch=_CpuTorch(),
    time=__import__("time"),
    log=SimpleNamespace(info=lambda *_: None),
    make_batched_action_processing_fields=lambda *_, **__: {},
    ActionProcessingRecord=lambda **_: None,
    get_domain_id=lambda _: 0,
)
T, D = 4, 3
_ACTION_ONLY = {
    "_predict_actions_prefill": "prefill",
    "_predict_actions_after_video": "after_video",
    "_predict_actions_dit4dit": "dit4dit",
}


class StubService:
    predict_policy_batch = _BATCH["predict_policy_batch"]
    _draw_seed = _BATCH["_draw_seed"]
    _num_state_prefix_rows = 0
    raw_action_dim = D

    def __init__(self, path="joint", deterministic=False, seed=7, shift=3.0):
        self.cfg = SimpleNamespace(
            seed=seed,
            deterministic_seed=deterministic,
            shift_video=shift,
            guidance=1.0,
            num_steps=2,
            fps=25,
            action_video_freq_ratio=1,
            action_prefill_steps=4 if path == "prefill" else 0,
            action_after_video_steps=4 if path == "after_video" else 0,
        )
        self._dit4dit = path == "dit4dit"
        self._lock = threading.Lock()
        self._seed_rng = np.random.default_rng(seed)
        self.calls = []

        def generate(batch, **kw):
            self.calls.append(("joint", kw))
            return {"action": [torch.zeros(T, D) for _ in kw["seed"]]}

        self.model = SimpleNamespace(generate_samples_from_batch=generate)

    def __getattr__(self, k):  # the three action-only paths
        name = _ACTION_ONLY.get(k)
        if name is None:
            raise AttributeError(k)

        def run(batch, seeds):
            self.calls.append((name, {"seed": seeds}))
            out = torch.zeros(len(seeds), T, D)
            return (out, {}) if name == "after_video" else out

        return run

    def _prep_policy_item(self, req):
        return {
            "video_padded": torch.zeros(3, 2, 4, 4),
            "augmented_prompt": req["prompt"],
            "video_fps": 25,
            "video_freq_ratio": 1,
            "padded_image_size": torch.tensor([4, 4]),
            "domain_name": "robodojo",
            "sequence_plan": None,
        }

    def _input_video_key(self):
        return "video"

    def _build_action_input(self, prep):
        return torch.zeros(T, D)

    def _denormalize_action(self, a):
        return a


def _reqs(n):
    return [{"prompt": f"task {i}"} for i in range(n)]


@pytest.mark.parametrize("path", ["joint", "prefill", "after_video", "dit4dit"])
def test_batch_takes_the_seeds_of_serial_requests(path):
    svc = StubService(path)
    out = svc.predict_policy_batch(_reqs(3))
    assert len(out["actions"]) == 3 and np.asarray(out["actions"][0]).shape == (T, D)
    svc.predict_policy_batch(_reqs(2))
    serial = np.random.default_rng(7)  # what five /predict calls in a row would draw
    want = [int(serial.integers(0, 2**31 - 1)) for _ in range(5)]
    assert [c[0] for c in svc.calls] == [path, path]
    assert svc.calls[0][1]["seed"] + svc.calls[1][1]["seed"] == want
    assert len(set(want)) == 5


def test_joint_batch_runs_at_the_video_shift():
    svc = StubService("joint", shift=3.0)
    svc.predict_policy_batch(_reqs(2))
    assert svc.calls[0][1]["shift"] == 3.0 and svc.calls[0][1]["num_steps"] == 2


def test_deterministic_seed_reuses_seed_per_item():
    svc = StubService("joint", deterministic=True, seed=7)
    svc.predict_policy_batch(_reqs(3))
    assert svc.calls[0][1]["seed"] == [7, 7, 7]


def test_both_endpoints_draw_through_one_helper():
    """/predict and /predict_batch: one _draw_seed per request, no direct RNG / --seed use, the video shift on the joint
    sampler, and the per-request seeds handed to every action-only path."""
    for name in ("predict_policy", "predict_policy_batch"):
        src = ast.unparse(_method(name))
        assert src.count("self._draw_seed()") == 1, name
        assert "_seed_rng" not in src and "self.cfg.seed" not in src, name
        gen = next(
            n
            for n in ast.walk(_method(name))
            if isinstance(n, ast.Call) and ast.unparse(n.func).endswith("generate_samples_from_batch")
        )
        assert {k.arg: ast.unparse(k.value) for k in gen.keywords}["shift"] == "self.cfg.shift_video", name
        for helper in _ACTION_ONLY:
            calls = [n for n in ast.walk(_method(name)) if isinstance(n, ast.Call) and ast.unparse(n.func).endswith(helper)]
            assert len(calls) == 1 and ast.unparse(calls[0].args[1]) in ("seeds", "[seed]"), (name, helper)
