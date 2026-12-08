# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""ModalityData.to_cuda through one batched copy (throughput patch HB): every field comes back to its place."""

import torch

from cosmos_framework.data.generator.sequence_packing import modality
from cosmos_framework.utils import host_values


def _many_on_cpu(tensors, device):
    """``host_values.to_device_many`` with the device copy replaced by a host clone of the packed buffer."""
    staged = [i for i, t in enumerate(tensors) if host_values._stageable(t)]
    host, offsets = host_values._pack([tensors[i] for i in staged], pin=False)
    out = list(tensors)
    for i, v in zip(staged, host_values._unpack(host.clone(), [tensors[i] for i in staged], offsets)):
        out[i] = v
    return out


def test_to_cuda_puts_every_field_back(monkeypatch):
    monkeypatch.setattr(modality, "_to_device_many", _many_on_cpu)
    fields = dict(
        sequence_indexes=torch.arange(10),
        timesteps=torch.tensor([0.5] * 4 + [0.2] * 6),
        mse_loss_indexes=torch.arange(3),
        tokens=[torch.randn(2, 3), torch.randn(4, 3)],
        condition_mask=[torch.tensor([True, False])],
        noisy_frame_indexes=[torch.tensor([1])],
        domain_id=[torch.tensor([0]), torch.tensor([1])],
        raw_action_dim=[torch.tensor([7]), None],
    )
    data = modality.ModalityData(**fields)
    data.to_cuda()
    for name, want in fields.items():
        got = getattr(data, name)
        if isinstance(want, list):
            assert len(got) == len(want)
            assert all(a is b is None or torch.equal(a, b) for a, b in zip(want, got)), name
        else:
            assert torch.equal(got, want), name
    values, lengths = data.runs_of_timesteps()
    assert torch.equal(values, torch.tensor([0.5, 0.2])) and lengths.tolist() == [4, 6]
    assert data.host_sequence_indexes is fields["sequence_indexes"]
