# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check the checkpoint activation through the installed Nemotron-H constructor."""
from types import SimpleNamespace as NS

import pytest
import torch
from easymagpie_vllm_omni.backbone_patches import patch_moe_routed_scale, patch_shared_expert_activation
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.activation import ReLUSquaredActivation
from vllm.model_executor.models import nemotron_h


@pytest.fixture(autouse=True)
def runtime_config():
    with set_current_vllm_config(VllmConfig()):
        yield


class Linear(torch.nn.Module):
    def __init__(self, input_size, output_size, **kwargs):
        super().__init__()
        self.out_dtype = torch.float32
        self.weight = torch.nn.Parameter(torch.eye(output_size, input_size))

    def forward(self, x):
        return torch.nn.functional.linear(x, self.weight), None


class Experts(torch.nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.shared_experts = kwargs['shared_experts']
        self.options = kwargs


@pytest.mark.parametrize('activation,shared_count', [('silu', 1), ('relu2', 1), ('silu', 0)])
def test_real_moe_constructor_preserves_checkpoint_activation_and_scale(monkeypatch, activation, shared_count):
    # Keep the actual NemotronHMoE and NemotronHMLP constructors and forward.
    # Replace distributed/quantized linear setup and routed CUDA kernels only.
    monkeypatch.setattr(nemotron_h, 'get_tensor_model_parallel_world_size', lambda: 1)
    monkeypatch.setattr(nemotron_h, 'get_ep_group', lambda: NS(device_group=NS(size=lambda: 1)))
    for name in ('GateLinear', 'ColumnParallelLinear', 'RowParallelLinear'):
        monkeypatch.setattr(nemotron_h, name, Linear)
    monkeypatch.setattr(nemotron_h, 'FusedMoEFactory', Experts)
    monkeypatch.setattr(nemotron_h, 'maybe_fused_act_quant', lambda act, x, proj: act(x))
    config = NS(
        routed_scaling_factor=2.5,
        n_routed_experts=2,
        n_shared_experts=shared_count,
        hidden_size=4,
        moe_shared_expert_intermediate_size=4,
        num_experts_per_tok=1,
        moe_intermediate_size=4,
        norm_topk_prob=True,
        n_group=1,
        topk_group=1,
        mlp_hidden_act=activation,
    )
    parallel = NS(use_sequence_parallel_moe=False, enable_eplb=False, eplb_config=NS(num_redundant_experts=0))
    mixer = nemotron_h.NemotronHMoE(config, parallel_config=parallel)
    backbone = NS(config=config, layers=[NS(mixer=mixer)])
    if shared_count:
        # This is the actual upstream omission: hidden_act is not forwarded.
        assert isinstance(mixer.shared_experts.act_fn, ReLUSquaredActivation)
    assert patch_shared_expert_activation(backbone) == int(activation == 'silu' and shared_count > 0)
    assert patch_shared_expert_activation(backbone) == 0  # idempotent
    assert mixer.experts.options['routed_scaling_factor'] == 2.5
    assert mixer.experts.options['apply_routed_scale_to_output'] is True
    assert patch_moe_routed_scale(backbone) == int(shared_count > 0)
    assert patch_moe_routed_scale(backbone) == 0
    assert len(mixer._forward_hooks) == int(shared_count > 0)
    if shared_count:
        x = torch.tensor([[-2.0, -1.0, 1.0, 2.0]])
        expected = torch.nn.functional.silu(x) if activation == 'silu' else torch.relu(x).square()
        assert mixer.experts.shared_experts is mixer.shared_experts
        torch.testing.assert_close(mixer.shared_experts(x), expected)


def test_unexpected_activation_is_not_silently_replaced():
    mixer = object.__new__(nemotron_h.NemotronHMoE)
    torch.nn.Module.__init__(mixer)
    mixer.shared_experts = torch.nn.Module()
    mixer.shared_experts.act_fn = torch.nn.Tanh()
    backbone = NS(config=NS(mlp_hidden_act='silu'), layers=[NS(mixer=mixer)])
    with pytest.raises(RuntimeError, match='activation changed'):
        patch_shared_expert_activation(backbone)
