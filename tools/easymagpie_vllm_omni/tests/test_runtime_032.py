# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Regression gates for the 0.32 transfer and metadata contracts (CPU only)."""

from copy import copy
from types import SimpleNamespace as NS

import pytest
import torch
from easymagpie_vllm_omni.bulk_sender import BulkSender
from easymagpie_vllm_omni.mamba_prefill_islands import make_metadata
from easymagpie_vllm_omni.scheduler import _poll_native_codec_chunk
from test_pooled_publication_v11 import make_adapter, request
from test_scheduler import _codec_poll_state, registered_entry
from vllm.v1.request import RequestStatus


def setup_sender():
    adapter = make_adapter(0)
    failures, outputs = [], []
    adapter.record_send_failure = lambda rid, reason: failures.append((rid, reason))
    adapter.connector.put = lambda **kw: (outputs.append(kw) is None, 1, None)
    sender = BulkSender(adapter, capacity=8)
    req = request(NS(requests={}), 'stream')
    req.num_computed_tokens = 0
    req.num_output_placeholders = 0
    return sender, adapter, req, outputs, failures


def drain(sender, adapter):
    while adapter._pending_save_reqs:
        sender.send_envelope(adapter._pending_save_reqs.popleft())


def save(sender, req, value, **kwargs):
    sender.save_async({'codes.audio': torch.full((1, 16), value, dtype=torch.long)}, req, **kwargs)


def test_terminal_fence_drains_captured_prefix_and_tail_before_reuse():
    sender, adapter, req, outputs, failures = setup_sender()
    for value in (1, 2, 3):
        save(sender, req, value)
    sender.save_async(None, req, force_request_finished=True)
    token = adapter._sender_tokens['stream']
    adapter.cleanup_sender('stream')
    assert token.cancelled and token.terminal_pending
    replacement = copy(req)
    save(sender, replacement, 99)
    assert failures and len(adapter._pending_save_reqs) == 4
    drain(sender, adapter)
    assert [v['put_key'] for v in outputs] == ['stream_0_0', 'stream_0_1']
    assert outputs[0]['data'].codes.audio[:, 0].tolist() == [1, 2]
    assert outputs[1]['data'].codes.audio[:, 0].tolist() == [3] + [-1] * 7
    assert outputs[1]['data'].meta.finished.item()
    assert not sender.states and not adapter._sender_tokens
    save(sender, replacement, 99, force_request_finished=True)
    drain(sender, adapter)
    assert outputs[-1]['put_key'] == 'stream_0_0'
    assert outputs[-1]['data'].codes.audio[0, 0] == 99
    assert not sender.states and not adapter._sender_tokens


def test_abort_before_queued_frames_publish_does_not_revive_sender():
    sender, adapter, req, outputs, _ = setup_sender()
    save(sender, req, 1)
    save(sender, req, 2)
    req.status = RequestStatus.FINISHED_ABORTED
    adapter.cleanup_sender(req.external_req_id)
    drain(sender, adapter)
    assert not outputs and not sender.states and not adapter._sender_tokens


def test_delayed_publication_checks_sender_generation():
    sender, adapter, req, outputs, _ = setup_sender()
    delayed = []
    sender.publish_ready = delayed.extend
    save(sender, req, 1)
    save(sender, req, 2)
    drain(sender, adapter)
    assert len(delayed) == 1
    adapter.cleanup_sender(req.external_req_id)
    assert sender.publish_record(delayed[0]) is False
    assert not outputs and not sender.states and not adapter._sender_tokens


@pytest.mark.parametrize('raises', [False, True])
def test_failed_terminal_publication_releases_fence_and_owned_storage(raises):
    sender, adapter, req, outputs, _ = setup_sender()

    def fail(**kwargs):
        if raises:
            raise OSError('controlled connector failure')
        return False, 0, None

    adapter.connector.put = fail
    save(sender, req, 1, force_request_finished=True)
    adapter.cleanup_sender('stream')
    drain(sender, adapter)
    assert not outputs and not sender.states and not adapter._sender_tokens
    assert len(sender.free) == sender.backend.capacity


def test_admission_keeps_segment_generation_and_captured_metadata():
    sender, adapter, req, _, _ = setup_sender()
    req._omni_segment_generation = 3
    req.additional_information = {'text_prefill_num': 0, 'reset_codec_on_segment': False}
    tokens = [7, 8]
    save(sender, req, 1, new_token_ids=tokens, confirmed_num_computed_tokens=12, segment_generation=3)
    task = adapter._pending_save_reqs[0]['_easymagpie_bulk_tasks_v1'][0]
    tokens.append(9)
    req.additional_information['text_prefill_num'] = 17
    assert task['new_token_ids'] == (7, 8)
    assert task['codec_information']['text_prefill_num'] == 0
    assert adapter.requests_num_chunks_sent['stream'] == 12
    save(sender, req, 2, confirmed_num_computed_tokens=13, segment_generation=2)
    assert len(adapter._pending_save_reqs) == 1


def test_stale_load_entry_cannot_poll_or_recreate_replaced_receiver():
    adapter, req = _codec_poll_state([])
    entry = registered_entry(adapter, req)
    replacement = copy(req)
    adapter._registered_load_entries.pop(req.request_id)
    fresh = registered_entry(adapter, replacement)
    assert fresh is not entry
    adapter.connector.get = lambda *args, **kwargs: pytest.fail('stale entry performed I/O')
    before = req.num_computed_tokens
    assert _poll_native_codec_chunk(adapter, entry) is True
    assert req.num_computed_tokens == before
    assert adapter._registered_load_entries[req.request_id] is fresh


def test_mamba_cold_prefill_metadata_uses_upstream_032_contract():
    metadata = make_metadata(2, 128, [0, 1], torch.device('cpu'))
    assert metadata.num_prefills == 2
    assert metadata.state_indices_tensor_p.tolist() == [0, 1]
    assert metadata.query_start_loc_p[-1].item() == metadata.num_prefill_tokens
    assert metadata.last_chunk_indices_p.numel() == 2
    assert not torch.cuda.is_initialized()


def test_mamba_source_contract_checks_all_three_pinned_files(monkeypatch):
    from easymagpie_vllm_omni import mamba_prefill_islands as islands

    islands.validate_runtime_sources()
    for name in ('_MIXER_SHA', '_BACKEND_SHA', '_BASE_BACKEND_SHA'):
        with monkeypatch.context() as patch:
            patch.setattr(islands, name, '0' * 64)
            with pytest.raises(RuntimeError, match='Pinned .* implementation changed'):
                islands.validate_runtime_sources()
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('batch', range(1, 9))
def test_mamba_032_refresh_preserves_cold_prefill_stamp_and_uses_new_pages(batch, monkeypatch):
    from easymagpie_vllm_omni import mamba_prefill_islands as islands
    from vllm.v1.attention.backends.mamba2_attn import Mamba2AttentionMetadataBuilder

    cls = Mamba2AttentionMetadataBuilder
    # Restore upstream methods after the test, including when a check fails.
    monkeypatch.setattr(cls, 'build', cls.build)
    monkeypatch.setattr(cls, 'update_block_table', cls.update_block_table)
    islands.install_metadata_stamp()
    builder = object.__new__(cls)
    builder.vllm_config = NS(cache_config=NS(mamba_cache_mode='none'))
    builder.num_spec_tokens = 0
    builder.kv_cache_spec = None  # Upstream's cache-mode "none" uses the table directly.
    builder._update_metadata_for_cudagraph_capture = lambda metadata: metadata
    metadata = make_metadata(batch, 128, list(range(1, batch + 1)), torch.device('cpu'))
    common = NS(
        query_start_loc_cpu=metadata.query_start_loc_p,
        seq_lens_cpu_upper_bound=metadata.seq_lens,
        is_prefilling=torch.ones(batch, dtype=torch.bool),
    )
    islands.stamp_metadata(metadata, common)
    pages = torch.arange(31, 31 + batch, dtype=torch.int32).reshape(batch, 1)
    updated = builder.update_block_table(metadata, pages, torch.empty(0, dtype=torch.int64))
    assert getattr(updated, islands._STAMP_NAME) == getattr(metadata, islands._STAMP_NAME)
    assert getattr(updated, islands._STAMP_NAME) is not None
    assert updated.state_indices_tensor_p.tolist() == list(range(31, 31 + batch))
    assert metadata.state_indices_tensor_p.tolist() == list(range(1, batch + 1))
    assert updated.query_start_loc_p is metadata.query_start_loc_p
    assert islands.signature(updated) != islands.signature(metadata)  # CPU page values differ.
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('field', ['checkpoint_meta', 'checkpoint_chunk_idx'])
def test_mamba_checkpoint_metadata_cannot_enter_cold_prefill_capture(field):
    from easymagpie_vllm_omni import mamba_prefill_islands as islands

    metadata = make_metadata(1, 128, [1], torch.device('cpu'))
    common = NS(
        query_start_loc_cpu=metadata.query_start_loc_p,
        seq_lens_cpu_upper_bound=metadata.seq_lens,
        is_prefilling=torch.ones(1, dtype=torch.bool),
    )
    setattr(metadata, field, object())
    islands.stamp_metadata(metadata, common)
    assert getattr(metadata, islands._STAMP_NAME) is None


def test_codec_032_loader_maps_decoder_and_skips_generated_dequantizer():
    from easymagpie_vllm_omni.codec.model import EasyMagpieCodecForConditionalGeneration

    model = object.__new__(EasyMagpieCodecForConditionalGeneration)
    torch.nn.Module.__init__(model)
    model.codec = torch.nn.Module()
    model.codec.audio_decoder = torch.nn.Linear(2, 2)
    model.codec.dequantizer = torch.nn.Linear(2, 2, bias=False)
    before = model.codec.dequantizer.weight.clone()
    weight, bias = torch.full((2, 2), 7.0), torch.full((2,), 3.0)
    loaded = model.load_weights(
        iter(
            [
                ('audio_decoder.weight', weight),
                ('codec.audio_decoder.bias', bias),
                ('codec.dequantizer.weight', torch.full((2, 2), 99.0)),
            ]
        )
    )
    assert loaded == {'codec.audio_decoder.weight', 'codec.audio_decoder.bias'}
    torch.testing.assert_close(model.codec.audio_decoder.weight, weight)
    torch.testing.assert_close(model.codec.audio_decoder.bias, bias)
    torch.testing.assert_close(model.codec.dequantizer.weight, before)
    with pytest.raises(ValueError, match=r'codec\.audio_decoder\.unknown'):
        model.load_weights(iter([('audio_decoder.unknown', torch.zeros(2))]))
    assert not torch.cuda.is_initialized()


def test_discarded_old_terminal_cannot_cancel_reused_external_id():
    sender, adapter, req, outputs, _ = setup_sender()
    save(sender, req, 1, force_request_finished=True)
    old_task = adapter._pending_save_reqs[0]['_easymagpie_bulk_tasks_v1'][0]
    drain(sender, adapter)
    replacement = copy(req)
    save(sender, replacement, 2)
    new_token = adapter._sender_tokens['stream']
    sender.discard_send(old_task)
    assert adapter._sender_tokens['stream'] is new_token and not new_token.cancelled
    save(sender, replacement, 3, force_request_finished=True)
    drain(sender, adapter)
    assert outputs[-1]['data'].codes.audio[:2, 0].tolist() == [2, 3]


def test_speech_adapter_detects_stage_and_applies_request_limit_without_mutation():
    from easymagpie_vllm_omni.serving_adapter import _build_adapter_cls
    from vllm import SamplingParams
    from vllm_omni.entrypoints.openai.protocol.audio import OpenAICreateSpeechRequest

    cls = _build_adapter_cls()
    assert cls.matches('easymagpie', None)
    assert cls.matches(None, 'EasyMagpieTTSForConditionalGeneration')
    adapter = object.__new__(cls)
    original = [SamplingParams(max_tokens=4096), SamplingParams(max_tokens=8192)]
    result = adapter.apply_sampling_overrides(original, OpenAICreateSpeechRequest(input='hello', max_new_tokens=99))
    assert result[0].max_tokens == 99 and result[1].max_tokens == 8192
    assert original[0].max_tokens == 4096
