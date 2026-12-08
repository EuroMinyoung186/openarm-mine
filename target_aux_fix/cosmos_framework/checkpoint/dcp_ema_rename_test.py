# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""Regression test for vendor patch P1 (UPSTREAM.md): the net. -> net_ema. rename is anchored.

An unanchored ``str.replace("net.", "net_ema.")`` also rewrites inner submodules named ``net``
(a diffusers FeedForward holds ``self.net``), producing keys the checkpoint does not have; the
strict EMA load then fails ("Missing key in checkpoint state_dict", which Python 3.13 hides as
"cannot pickle code objects"). On the c3-noState 60K checkpoint 64 of 1051 ``net.`` keys were hit.

The test calls the patched function itself, so a re-sync with upstream that reverts P1 fails here.
Run it from the repository root with the repository's venv:

    .venv/bin/python -m pytest cosmos_framework/checkpoint/dcp_ema_rename_test.py -q
"""

import pytest

dcp = pytest.importorskip("cosmos_framework.checkpoint.dcp")

NESTED = "net.action_dit.model.transformer_blocks.0.ff.net.0.proj.weight"
NESTED_BIAS = "net.action_dit.model.transformer_blocks.0.ff.net.0.proj.bias"
PLAIN = "net.action_dit.model.transformer_blocks.0.attn.to_q.weight"


def test_nested_net_submodule_is_not_mangled():
    out = dcp._replace_keys_with_ema_keys({NESTED: 1, NESTED_BIAS: 2})
    assert set(out) == {
        "net_ema.action_dit.model.transformer_blocks.0.ff.net.0.proj.weight",
        "net_ema.action_dit.model.transformer_blocks.0.ff.net.0.proj.bias",
    }
    assert all(k.count("net_ema.") == 1 for k in out)


def test_plain_key_only_gets_the_prefix():
    out = dcp._replace_keys_with_ema_keys({PLAIN: 1})
    assert list(out) == ["net_ema.action_dit.model.transformer_blocks.0.attn.to_q.weight"]


def test_values_are_carried_through():
    sentinel = object()
    assert next(iter(dcp._replace_keys_with_ema_keys({PLAIN: sentinel}).values())) is sentinel


def test_the_unanchored_version_would_fail():
    old = {k.replace("net.", "net_ema."): v for k, v in {NESTED: 1}.items()}
    new = dcp._replace_keys_with_ema_keys({NESTED: 1})
    assert old != new and "ff.net_ema.0" in next(iter(old)) and "ff.net.0" in next(iter(new))


def test_keys_must_start_with_net():
    with pytest.raises(ValueError):
        dcp._replace_keys_with_ema_keys({"action_dit.weight": 1})
