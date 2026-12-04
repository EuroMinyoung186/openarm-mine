# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""Throughput patch ET: the encode-time log reads its CUDA events only once they completed, and only with a run that
logs."""

import types

from cosmos_framework.model.generator import omni_mot_model


class _Event:
    def __init__(self, done: bool, ms: float = 0.0):
        self.done, self.ms = done, ms

    def query(self) -> bool:
        return self.done

    def elapsed_time(self, end) -> float:
        return end.ms


def _wandb(run):
    logged = []
    return types.SimpleNamespace(run=run, log=lambda d, step: logged.append((step, d))), logged


def test_wandb_logs_only_with_a_logging_run():
    assert not omni_mot_model._wandb_logs(_wandb(None)[0])
    assert not omni_mot_model._wandb_logs(_wandb(types.SimpleNamespace(disabled=True))[0])
    disabled_mode = types.SimpleNamespace(settings=types.SimpleNamespace(mode="disabled"))
    assert not omni_mot_model._wandb_logs(_wandb(disabled_mode)[0])
    assert omni_mot_model._wandb_logs(_wandb(types.SimpleNamespace(settings=types.SimpleNamespace(mode="offline")))[0])


def test_pending_encode_time_waits_for_its_end_event():
    model = types.SimpleNamespace()
    wandb, logged = _wandb(types.SimpleNamespace())
    model._pending_enc_time = (_Event(True), _Event(False, 250.0), "256")
    omni_mot_model.OmniMoTModel._log_finished_enc_time(model, wandb, 101)
    assert logged == [] and model._pending_enc_time is not None
    model._pending_enc_time[1].done = True
    omni_mot_model.OmniMoTModel._log_finished_enc_time(model, wandb, 102)
    assert logged == [(102, {"timer/encoding_256p": 0.25, "timer/encoding": 0.25})] and model._pending_enc_time is None
