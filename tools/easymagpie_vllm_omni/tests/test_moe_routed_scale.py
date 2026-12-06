# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the installed Nemotron-H forward and MoE runner's scaling contract."""
from types import SimpleNamespace as NS

import pytest
import torch
from easymagpie_vllm_omni.backbone_patches import patch_moe_routed_scale
from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
from vllm.model_executor.models.nemotron_h import NemotronHMoE


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize('shared', [True, False])
@pytest.mark.parametrize('scale', [2.5, 1.0])
def test_moe_output_matches_reference_scaling(dtype, shared, scale):
    # Keep the real Nemotron-H forward and upstream output-scaling method.
    # Replace expert kernels with known outputs to run without CUDA or weights.
    mixer = object.__new__(NemotronHMoE)
    torch.nn.Module.__init__(mixer)
    mixer.is_sequence_parallel = False
    mixer.routed_scaling_factor = scale
    mixer.shared_experts = torch.nn.Identity() if shared else None
    mixer.gate = Gate()
    mixer.experts = Experts(scale, shared)
    backbone = NS(layers=[NS(mixer=mixer), NS(mixer=torch.nn.Identity())])
    assert patch_moe_routed_scale(backbone) == int(shared and scale != 1.0)
    assert patch_moe_routed_scale(backbone) == 0  # Reinstalling must not scale twice.

    actual = mixer(torch.ones((2, 4), dtype=dtype))
    expected = torch.full_like(actual, 4 * scale + (10 if shared else 0))
    torch.testing.assert_close(actual, expected)


class Gate(torch.nn.Module):
    def forward(self, x):
        return torch.zeros_like(x), None


class Experts(torch.nn.Module):
    def __init__(self, scale, shared):
        super().__init__()
        self.routed_scaling_factor = scale
        self.has_shared = shared

    def forward(self, hidden_states, router_logits):
        routed = torch.full_like(hidden_states, 4)
        shared = torch.full_like(hidden_states, 10) if self.has_shared else None
        shared, routed = MoERunner._maybe_apply_routed_scale_to_output(self, shared, routed)
        return routed if shared is None else shared + routed
