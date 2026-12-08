# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""The FRED grad-accumulation check of scripts/train.py."""

from types import SimpleNamespace

import pytest

from cosmos_framework.scripts.train import _check_fred_grad_accum


def _cfg(layers, fred_ga, trainer_ga):
    ae = {"fred_sd_layers": layers, "fred_sd_grad_accum": fred_ga}
    return SimpleNamespace(
        model=SimpleNamespace(config=SimpleNamespace(action_expert=ae)),
        trainer=SimpleNamespace(grad_accum_iter=trainer_ga),
    )


def test_fred_off_is_not_checked():
    _check_fred_grad_accum(_cfg(None, 1, 4))


def test_fred_on_with_matching_accumulation_passes():
    _check_fred_grad_accum(_cfg([21], 2, 2))


def test_fred_on_with_another_accumulation_is_refused():
    with pytest.raises(ValueError, match="fred_sd_grad_accum"):
        _check_fred_grad_accum(_cfg([21], 1, 2))
