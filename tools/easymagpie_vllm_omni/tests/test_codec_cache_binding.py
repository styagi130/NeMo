# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise codec state binding through the actual vLLM 0.32 allocator."""
from types import SimpleNamespace as NS

import pytest
import torch
from easymagpie_vllm_omni.codec import packed
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroupSpec, KVCacheTensor
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.worker.utils import allocate_kv_cache, bind_kv_cache


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize('interleaved', [False, True])
@pytest.mark.parametrize('padding', [0, 128])
def test_codec_allocator_binding_preserves_capacity_storage_and_neighbors(monkeypatch, dtype, interleaved, padding):
    context = {}
    monkeypatch.setattr(
        packed, 'get_current_vllm_config', lambda: NS(compilation_config=NS(static_forward_context=context))
    )
    layers = [packed.CodecStateLayer(time_factor=1, dtype=dtype, prefix='unused') for _ in range(2)]
    blocks = 257  # C256 plus the allocator's null page.
    state_bytes = packed.CODEC_STATE_ELEMENTS * torch.empty((), dtype=dtype).element_size()
    page = state_bytes + padding
    config = NS(cache_config=NS(mamba_block_size=4104, mamba_page_size_padded=page, mamba_cache_mode='none'))
    spec = layers[0].get_kv_cache_spec(config)
    names = [layer.prefix for layer in layers]
    cache_config = KVCacheConfig(
        num_blocks=blocks,
        kv_cache_tensors=[
            KVCacheTensor(
                size=blocks * page * len(layers),
                layers=names,
                layer_stride=page if interleaved else page * blocks,
                block_stride=page * len(layers) if interleaved else page,
            )
        ],
        kv_cache_groups=[KVCacheGroupSpec(layer_names=names, kv_cache_spec=spec)],
    )
    layout = KVCacheLayout.BLNHC if interleaved else KVCacheLayout.LBNHC
    raw = allocate_kv_cache(cache_config, torch.device('cpu'), layout)
    runner_caches = []
    bind_kv_cache(raw, context, runner_caches, kv_cache_groups=cache_config.kv_cache_groups)
    assert len(runner_caches) == len(layers)
    for layer in layers:
        state = layer.kv_cache[0]
        assert state.shape == (blocks, packed.CODEC_STATE_ELEMENTS)
        assert state.dtype == dtype
        assert state.data_ptr() == raw[layer.prefix].data_ptr()
        assert state.stride(0) * state.element_size() == raw[layer.prefix].stride(0)
    layers[0].kv_cache[0][256].fill_(3)
    layers[1].kv_cache[0][1].fill_(7)
    assert torch.all(layers[0].kv_cache[0][256] == 3)
    assert torch.all(layers[1].kv_cache[0][1] == 7)
    assert torch.count_nonzero(layers[0].kv_cache[0][:256]) == 0
    assert torch.count_nonzero(layers[1].kv_cache[0][2:]) == 0
    assert torch.count_nonzero(layers[1].kv_cache[0][0]) == 0
    for pages in raw.values():
        assert torch.count_nonzero(pages[..., state_bytes:]) == 0
    # Verify writes through the allocator view are visible to the codec.
    raw[names[0]][256].zero_()
    assert torch.count_nonzero(layers[0].kv_cache[0][256]) == 0


@pytest.mark.parametrize(
    'shape,dtype', [((2, 4608), torch.float16), ((2, 2, 1, 9216), torch.int8), ((2, 1, 1, 9215), torch.int8)]
)
def test_codec_binding_rejects_invalid_pages(monkeypatch, shape, dtype):
    context = {}
    monkeypatch.setattr(
        packed, 'get_current_vllm_config', lambda: NS(compilation_config=NS(static_forward_context=context))
    )
    layer = packed.CodecStateLayer(time_factor=1, dtype=torch.float16, prefix='unused')
    with pytest.raises(ValueError, match='codec cache'):
        layer.bind_kv_cache(torch.zeros(shape, dtype=dtype))
