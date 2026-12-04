# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""Throughput patch E1: the EMA update copies frozen parameters once and skips them afterwards."""

import torch

from cosmos_framework.utils.generator.dtensor_helper import DTensorFastEmaModelUpdater


def test_update_average_skips_frozen_params():
    """Trained params get the EMA blend as before; frozen ones keep their copy bit for bit."""
    torch.manual_seed(0)
    net, ema = torch.nn.Linear(8, 4), torch.nn.Linear(8, 4)
    worker = DTensorFastEmaModelUpdater()
    worker.copy_to(src_model=net, tgt_model=ema)
    net.bias.requires_grad_(False)
    with torch.no_grad():
        net.weight.add_(1.0)
    want_weight = ema.weight.detach().clone().mul_(0.9).add_(net.weight.detach(), alpha=1.0 - 0.9)
    frozen_before = ema.bias.detach().clone()
    worker.update_average(net, ema, beta=0.9)
    assert torch.equal(ema.weight, want_weight)
    assert torch.equal(ema.bias, frozen_before)
    assert torch.equal(ema.bias, net.bias)


def test_update_average_copies_frozen_params_once():
    """A frozen EMA parameter that does not match the source (warm start: net loaded, net_ema not) takes the source
    value at the first update -- as the blend did with beta 0 at iteration 0 -- and is left alone afterwards."""
    torch.manual_seed(0)
    net, ema = torch.nn.Linear(8, 4), torch.nn.Linear(8, 4)
    net.bias.requires_grad_(False)
    worker = DTensorFastEmaModelUpdater()
    assert not torch.equal(ema.bias, net.bias)
    worker.update_average(net, ema, beta=0.0)
    assert torch.equal(ema.bias, net.bias)
    with torch.no_grad():
        ema.bias.add_(1.0)
    worker.update_average(net, ema, beta=0.5)
    assert torch.equal(ema.bias, net.bias + 1.0)


def test_update_average_without_skip_frozen_blends_every_param():
    """skip_frozen=False (the FRED teacher's EMA) is upstream's blend of every parameter."""
    torch.manual_seed(0)
    net, ema = torch.nn.Linear(8, 4), torch.nn.Linear(8, 4)
    net.bias.requires_grad_(False)
    want_bias = ema.bias.detach().clone().mul_(0.9).add_(net.bias.detach(), alpha=1.0 - 0.9)
    DTensorFastEmaModelUpdater(skip_frozen=False).update_average(net, ema, beta=0.9)
    assert torch.equal(ema.bias, want_bias)
