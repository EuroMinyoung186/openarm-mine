# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""CPU tests for ``_resolve_serving_shifts``: the sampler grids take each stream's training shift unless pinned."""

import pytest

from cosmos_framework.scripts.action_policy_server_libero import _resolve_serving_shifts

NANO = {"256": 3, "480": 5, "720": 10}


def _rf(**kw):
    cfg = {"shift": NANO, "use_dynamic_shift": False, "independent_action_schedule": False, "shift_action": None}
    cfg.update(kw)
    return cfg


def test_shared_schedule_takes_the_video_bucket_shift_for_both_grids():
    video, action, _ = _resolve_serving_shifts(_rf(), "256", None, None)
    assert (video, action) == (3.0, 3.0)


def test_independent_schedule_takes_shift_action_for_the_action_only_grids():
    video, action, _ = _resolve_serving_shifts(_rf(independent_action_schedule=True, shift_action=5), "256", None, None)
    assert (video, action) == (3.0, 5.0)


def test_int_training_shift_needs_no_bucket():
    assert _resolve_serving_shifts(_rf(shift=5), None, None, None)[:2] == (5.0, 5.0)
    assert _resolve_serving_shifts(_rf(shift=4, independent_action_schedule=True), None, None, None)[:2] == (4.0, 4.0)


def test_explicit_shift_pins_every_grid_as_before():
    assert _resolve_serving_shifts(_rf(independent_action_schedule=True, shift_action=5), "256", 5.0, None)[:2] == (
        5.0,
        5.0,
    )
    assert _resolve_serving_shifts(_rf(), "256", 5.0, 2.0)[:2] == (5.0, 2.0)
    assert _resolve_serving_shifts(_rf(), "256", None, 2.0)[:2] == (3.0, 2.0)


def test_unresolvable_training_shift_is_refused():
    with pytest.raises(ValueError, match="pass --shift"):
        _resolve_serving_shifts(_rf(), None, None, None)
    with pytest.raises(ValueError, match="pass --shift"):
        _resolve_serving_shifts(_rf(), "1080", None, None)
    with pytest.raises(ValueError, match="pass --shift"):
        _resolve_serving_shifts(_rf(use_dynamic_shift=True), "256", None, None)
    with pytest.raises(ValueError, match="pass --shift"):
        _resolve_serving_shifts(_rf(shift={"dynamic_shift_base_num_tokens_video": 4096}), "256", None, None)
    with pytest.raises(ValueError, match="pass --action-shift"):
        _resolve_serving_shifts(_rf(independent_action_schedule=True), "256", None, None)
