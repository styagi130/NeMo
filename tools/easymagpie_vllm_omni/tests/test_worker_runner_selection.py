# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise Omni's actual worker factory without initializing a GPU."""
from types import SimpleNamespace as NS

import pytest
import torch
from easymagpie_vllm_omni import optimized_workers, runner
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
from vllm_omni.data_entry_keys import flatten_payload
from vllm_omni.utils.mm_outputs import build_mm_cpu, partition_payload_list, snapshot_mm_payload
from vllm_omni.worker import gpu_ar_worker, gpu_generation_worker


@pytest.mark.parametrize(
    'worker_cls,runner_cls,upstream',
    [
        (runner.EasyMagpieGPUARWorker, runner.EasyMagpieGPUARModelRunner, gpu_ar_worker),
        (optimized_workers.H100OptimizedTalkerWorker, runner.EasyMagpieGPUARModelRunner, gpu_ar_worker),
        (optimized_workers.H100C256TalkerWorker, runner.EasyMagpieGPUARModelRunner, gpu_ar_worker),
        (
            runner.EasyMagpieCodecGPUGenerationWorker,
            runner.EasyMagpieCodecGPUGenerationModelRunner,
            gpu_generation_worker,
        ),
        (
            optimized_workers.H100OptimizedCodecWorker,
            runner.EasyMagpieCodecGPUGenerationModelRunner,
            gpu_generation_worker,
        ),
        (optimized_workers.H100C256CodecWorker, runner.EasyMagpieCodecGPUGenerationModelRunner, gpu_generation_worker),
    ],
)
def test_upstream_init_constructs_custom_runner(monkeypatch, worker_cls, runner_cls, upstream):
    # Stub hardware setup, leaving the installed Omni init_device selection path
    # and the production worker MRO intact. This fails for the old module swap.
    monkeypatch.setattr(optimized_workers.H100OptimizedStartup, '_set_precision', lambda self: None)
    monkeypatch.setattr(optimized_workers.sys, 'setswitchinterval', lambda value: None)
    monkeypatch.setattr(torch.accelerator, 'set_device_index', lambda device: None)
    monkeypatch.setattr(torch.accelerator, 'empty_cache', lambda: None)
    monkeypatch.setattr(
        upstream,
        'current_platform',
        NS(
            check_if_supports_dtype=lambda dtype: None,
            logical_device_id_to_visible_device_id=lambda rank: rank,
            dist_backend='unused',
        ),
    )
    monkeypatch.setattr(upstream, 'current_omni_platform', NS(get_torch_device=lambda rank: torch.device('cpu')))
    for name in ('init_worker_distributed_environment', 'init_workspace_manager', 'set_random_seed'):
        monkeypatch.setattr(upstream, name, lambda *args, **kwargs: None)
    monkeypatch.setattr(upstream, 'MemorySnapshot', lambda **kwargs: NS())
    monkeypatch.setattr(upstream, 'request_memory_tolerant', lambda *args: 0)
    monkeypatch.setattr(upstream, 'report_usage_stats', lambda config: None)

    def runner_init(self, config, device):
        self.vllm_config = config
        self.device = device

    monkeypatch.setattr(runner_cls, '__init__', runner_init)

    # If selection falls through to either default runner, fail before hardware
    # allocation rather than masking the missing EasyMagpie hooks.
    def unexpected_default(*args, **kwargs):
        raise AssertionError('Omni selected its default runner')

    monkeypatch.setattr(runner.GPUARModelRunner, '__init__', unexpected_default)
    monkeypatch.setattr(runner.GPUGenerationModelRunner, '__init__', unexpected_default)
    worker = object.__new__(worker_cls)
    worker.local_rank = 0
    worker.rank = 0
    worker.distributed_init_method = 'unused'
    worker.device_config = NS(device_type='cuda')
    worker.model_config = NS(dtype=torch.float16, seed=0, use_v2_model_runner=False)
    worker.cache_config = NS()
    worker.parallel_config = NS(
        distributed_executor_backend='external_launcher',
        data_parallel_backend='mp',
        nnodes_within_dp=1,
        assigned_physical_gpu_ids=[0],
        enable_dbo=False,
    )
    worker.vllm_config = NS(parallel_config=worker.parallel_config)
    worker.init_device()
    assert type(worker.model_runner) is runner_cls
    assert worker.model_runner.vllm_config is worker.vllm_config
    assert worker.model_runner.device == torch.device('cpu')
    assert not torch.cuda.is_initialized()


def test_rolling_context_retains_device_and_request_ownership():
    # Fake CUDA tensors exercise the real GPU residency branch on a CPU host.
    # A copy to CPU here reproduces the mixed-device rolling-tail failure.
    ar = object.__new__(runner.EasyMagpieGPUARModelRunner)
    ar.requests = {'first': NS(), 'second': NS()}
    ar.model_intermediate_buffer = {}
    ar.model = NS(gpu_resident_buffer_keys={'rolling_tail', ('conditioning', 'speaker')})
    mode = FakeTensorMode()
    tail = FakeTensor(mode, torch.empty((8, 16), dtype=torch.long, device='meta'), torch.device('cuda:0'))
    speaker = FakeTensor(mode, torch.empty((64, 128), device='meta'), torch.device('cuda:0'))
    with mode:
        ar._update_intermediate_buffer('first', {'rolling_tail': tail, 'conditioning': {'speaker': speaker}})
        ar._update_intermediate_buffer('second', {'rolling_tail': tail})
    first = ar.model_intermediate_buffer['first']
    second = ar.model_intermediate_buffer['second']
    assert first['rolling_tail'].device == tail.device
    assert first['conditioning']['speaker'].device == speaker.device
    assert first['rolling_tail'] is not tail
    assert first['rolling_tail'] is not second['rolling_tail']
    assert ar.requests['first'].additional_information_cpu is first
    assert ar.requests['second'].additional_information_cpu is second
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('rid,idx', [('first', 0), ('second', 1), ('without-context', 2)])
@pytest.mark.parametrize('snapshot', [build_mm_cpu, snapshot_mm_payload])
def test_upstream_pooler_routes_only_the_requests_rolling_context(rid, idx, snapshot):
    ar = object.__new__(runner.EasyMagpieGPUARModelRunner)
    contexts = {'first': torch.ones(4, 8), 'second': torch.full((4, 8), 2.0)}
    codes = [torch.full((8, 2), i, dtype=torch.long) for i in range(3)]
    mm = snapshot(flatten_payload({'codes': {'audio': codes}, 'rolling_contexts': contexts}))
    # Invoke the new upstream call site rather than the removed 0.26 hook.
    result = ar._build_omni_pooler_payload(
        rid=rid,
        idx=idx,
        start=idx,
        end=idx + 1,
        hidden_states_cpu=None,
        req_hidden_states_cpu=None,
        combined_hidden_states=None,
        combined_multimodal_outputs=None,
        mm_cpu=mm,
        audio_sparse_output=True,
        sparse_mm_index={'first': 0, 'second': 1, 'without-context': 2},
        hidden_seq_len=3,
        scheduled_seq_len=3,
    )
    assert torch.equal(result['codes.audio'], codes[idx])
    assert 'rolling_contexts' not in result
    if rid in contexts:
        assert torch.equal(result['model_outputs.rolling_context'], contexts[rid])
        assert result['model_outputs.rolling_context'].data_ptr() != contexts[rid].data_ptr()
    else:
        assert 'model_outputs.rolling_context' not in result
    assert set(mm['rolling_contexts']) == set(contexts)
    inter_stage, client = partition_payload_list([flatten_payload(result)])
    assert torch.equal(inter_stage[0]['codes.audio'], codes[idx])
    assert 'rolling_contexts' not in inter_stage[0]
    assert 'model_outputs.rolling_context' not in inter_stage[0]
    if rid in contexts:
        assert torch.equal(client[0]['model_outputs.rolling_context'], contexts[rid])
    else:
        assert client is None
