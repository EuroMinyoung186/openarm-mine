# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""The adapter with several environments: RoboDojo's batched calls (one ``/predict`` per env by default,
``/predict_batch`` when the server offers it, ``COSMOS3_PREDICT_BATCH=0`` back to one per env) and several clients
sharing one adapter (RoboTwin's workers). XPolicyLab is replaced by stand-in modules and the policy server by a
function that answers each request with a chunk filled with the request's first state value, so every returned chunk
names the env it was built from."""

from __future__ import annotations

import contextvars
import importlib.util
from pathlib import Path
import sys
import types

import numpy as np
import pytest

CHUNK, EXEC, DIM = 32, 10, 14
HERE = Path(__file__).resolve().parent


def _load(monkeypatch, info: dict, env: dict[str, str] | None = None):
    process_data = types.SimpleNamespace(
        get_robot_action_dim_info=lambda _cfg: {"arm_dim": [6, 6], "ee_dim": [1, 1]},
        pack_robot_state=lambda obs, *_a, **_k: np.asarray(obs["state"], dtype=np.float32),
        unpack_robot_state=lambda a, *_a, **_k: a,
    )
    stand_ins = {
        "XPolicyLab": types.ModuleType("XPolicyLab"),
        "XPolicyLab.model_template": types.SimpleNamespace(ModelTemplate=object),
        "XPolicyLab.utils": types.ModuleType("XPolicyLab.utils"),
        "XPolicyLab.utils.process_data": process_data,
    }
    for name, module in stand_ins.items():
        monkeypatch.setitem(sys.modules, name, module)
    for name, value in {"COSMOS3_URL": "http://server", "COSMOS3_DOMAIN": "robodojo", "COSMOS3_IMAGE_AUG": "none",
                        "COSMOS3_EXEC_STEPS": str(EXEC), **(env or {})}.items():
        monkeypatch.setenv(name, value)
    spec = importlib.util.spec_from_file_location("cosmos3_adapter_under_test", HERE / "model.py")
    adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)

    calls = []

    def http(url, payload=None, timeout=300.0):
        path = url.rsplit("/", 1)[1]
        calls.append((path, payload))
        chunk = lambda req: np.full((CHUNK, DIM), req["state"][0], dtype=np.float32).tolist()  # noqa: E731
        if path == "info":
            return {"action_chunk_size": CHUNK, "state_prefix": True, "state_dim": DIM, **info}
        if path == "predict":
            return {"action": chunk(payload)}
        return {"actions": [chunk(item) for item in payload["items"]]}

    adapter.http = http
    return adapter, adapter.Model({"env_cfg_type": "arx_x5"}), calls


def _obs(value: float, env_idx: int | None = None, instruction: str = "stack the bowls") -> dict:
    rng = np.random.default_rng(int(value))
    views = {n: {"color": rng.integers(0, 256, (480, 640, 3), dtype=np.uint8)}
             for n in ("cam_head", "cam_left_wrist", "cam_right_wrist")}
    obs = {"vision": views, "state": np.full(DIM, value), "instruction": instruction}
    if env_idx is not None:
        obs["env_idx"] = env_idx
    return obs


def _first_values(chunks) -> list[float]:
    assert all(np.asarray(c).shape == (EXEC, DIM) for c in chunks)
    return [float(np.asarray(c)[0, 0]) for c in chunks]


def test_one_predict_per_env_unless_the_server_offers_a_batch(monkeypatch):
    _, m, calls = _load(monkeypatch, info={})
    m.update_obs_batch([_obs(1.0, env_idx=0), _obs(4.0, env_idx=3)])
    assert _first_values(m.get_action_batch([3, 0])) == [4.0, 1.0]
    assert [p for p, _ in calls[1:]] == ["predict", "predict"]
    # each env's request is the one get_action builds for that observation alone
    _, one, one_calls = _load(monkeypatch, info={})
    one.update_obs(_obs(4.0))
    one.get_action()
    assert calls[1][1] == one_calls[1][1]


def test_predict_batch_when_offered_and_the_switch_back(monkeypatch):
    _, m, calls = _load(monkeypatch, info={"predict_batch": True})
    m.update_obs_batch([_obs(1.0, env_idx=0), _obs(2.0, env_idx=1), _obs(3.0, env_idx=2)])
    assert _first_values(m.get_action_batch([0, 2])) == [1.0, 3.0]
    assert [p for p, _ in calls[1:]] == ["predict_batch"] and len(calls[1][1]["items"]) == 2
    # an obs without an instruction keeps the env's last one; get_action_batch without ids takes the last batch's envs
    m.update_obs_batch([_obs(5.0, env_idx=2, instruction="")])
    assert _first_values(m.get_action_batch()) == [5.0]
    assert calls[-1][0] == "predict" and calls[-1][1]["prompt"] == "stack the bowls"

    _, m, calls = _load(monkeypatch, info={"predict_batch": True}, env={"COSMOS3_PREDICT_BATCH": "0"})
    m.update_obs_batch([_obs(1.0, env_idx=0), _obs(2.0, env_idx=1)])
    assert _first_values(m.get_action_batch([0, 1])) == [1.0, 2.0]
    assert [p for p, _ in calls[1:]] == ["predict", "predict"]


def test_reset_starts_every_env_again(monkeypatch):
    _, m, _ = _load(monkeypatch, info={})
    m.update_obs_batch([_obs(1.0, env_idx=0)])
    m.reset()
    with pytest.raises(RuntimeError, match="no observation of env 0"):
        m.get_action_batch([0])


def test_clients_keep_their_own_observations(monkeypatch):
    adapter, m, calls = _load(monkeypatch, info={})
    worker = {name: contextvars.copy_context() for name in ("worker0", "worker1")}
    for name, ctx in worker.items():
        ctx.run(adapter._CLIENT.set, name)
    worker["worker0"].run(m.update_obs, _obs(1.0))
    worker["worker1"].run(m.update_obs, _obs(2.0))
    worker["worker1"].run(m.reset)  # worker1's next episode leaves worker0's observation alone
    assert _first_values([worker["worker0"].run(m.get_action)]) == [1.0]
    with pytest.raises(RuntimeError, match="no observation"):
        worker["worker1"].run(m.get_action)
