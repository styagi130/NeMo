## EasyMagpieTTS — vLLM-Omni two-stage inference

Streaming TTS for **NemotronTTS** (Nemotron-H backbone + per-codebook local
transformer over a 25 fps spectral codec) via [vLLM-Omni](https://github.com/vllm-project/vllm-omni).

EasyMagpieTTS decomposes into EasyMagpie LM and SpectralCodec-BWE-22kHz:

| Stage | Role |
|-------|------|
| **0 — EasyMagpie LM** | `EasyMagpie_LM_Backbone` (Nemotron-H) + `EasyMagpie_LM_LT` → stacked acoustic codes |
| **1 — SpectralCodec-BWE-22kHz** | Stateful native vLLM codec → 22.05 kHz waveform |

Model definition and pipeline registration live in
[`easymagpie_vllm_omni/`](easymagpie_vllm_omni/) and
[`vllm_plugin_easymagpie_omni/`](vllm_plugin_easymagpie_omni/).
Deployment knobs are in [`deploy/easymagpie.yaml`](deploy/easymagpie.yaml).

The two-stage configuration selects `EasyMagpieCodecGPUGenerationWorker` to pack
compatible waveform lists into one CPU transfer before upstream output handling.
It preserves request order and waveform shapes; unsupported payloads use upstream
handling unchanged. Stage capacities and streaming chunk sizes are unaffected.

Stage 0 predicts codebooks incrementally within each audio frame. Each transformer
layer caches that frame's keys and values and evaluates only the current position;
the cache does not carry state between frames or requests. Sampling still uses
fresh, pre-drawn Gumbel noise, and vLLM selects the CUDA graph mode. Changing the
projection shapes can change floating-point results and sampled codes. The codec
runs in FP32 in the default and C128 profiles; the opt-in C256 profile uses FP16.

Conversion preserves the checkpoint's `local_transformer_order`. RC5 frame-major
checkpoints predict every codebook for one frame before advancing to the next
frame in the stack. The sampled codes keep the same codebook-major layout used
by the backbone and codec. Checkpoints without this field retain the original
`codebook_major` order; reconvert RC5 checkpoints with the updated converter.

The EasyMagpie runner batches resident decode feedback and text metadata after
assigning request rows. Startup delays, phoneme EOS, streamed text offsets and
request-owned feedback retain their existing semantics. Partial or nonresident
feedback uses the individual-request path; prepared metadata is cleared after
each batch, including failures.

### Convert a NeMo checkpoint

This step converts the EasyMagpie LM, precomputes the text-embedding lookup,
and saves the tokenizer and optional named-speaker embedding. The Stage-1 codec
decoder is always bundled. By default, the codec encoder and reference-speaker
Transformer are not copied, so the resulting artifact accepts only known
`speaker_id` values.

Pass `--bundle-audio-encoders` only when you intend to package the codec encoder
and reference-speaker Transformer together. This one opt-in enables request-time
raw audio and therefore zero-shot voice cloning; it does not control the decoder.
Run conversion in the **NeMo environment** from the repository root. Prepending
the repository root to `PYTHONPATH` is important when the environment has an
editable NeMo install pointing at a different checkout:

```bash
PYTHONPATH="$PWD" python tools/easymagpie_vllm_omni/scripts/convert_to_vllm.py \
  --nemo_file /path/to/emptts.nemo \
  --codec_model_path /path/to/25fps_spectral_codec.nemo \
  --phoneme_tokenizer_path /path/to/bpe_ipa_tokenizer.json \
  --outdir tools/easymagpie_vllm_omni/converted_model \
  --context_audio /path/to/reference_voice.wav \
  --speaker_name eng
```

### Setup the serving environment

Serving needs a GPU, **vLLM 0.32.0 / vLLM-Omni 0.32.0 / PyTorch 2.13.0**, and this package.
It does not need NeMo after conversion:

```bash
cd tools/easymagpie_vllm_omni
conda create -n easymagpie-vllm python=3.12 -y
conda activate easymagpie-vllm
pip install -r requirements.txt
pip install -e ".[perth]"
# optionally for notebook
pip install ipykernel
python -m ipykernel install --user \
  --name easymagpie-vllm \
  --display-name "Python (easymagpie-vllm)"
```

The `perth` extra is required for default watermarking. `pip install -r requirements-perth.txt`
is equivalent if you install the package without extras. The standalone Docker image includes this dependency.

Mamba's selective-state-update kernel requires shape- and GPU-specific tuning, so an untuned cache can give
suboptimal performance. Reuse the same Triton/vLLM cache directories across launches so repeated runs accumulate
better kernels; for an explicit sweep, run `python scripts/tune_mamba_ssu.py --model converted_model` and restart.

### Perth watermarking

[Perth](https://github.com/resemble-ai/perth) watermarking is enabled by default,
including the H100 C256 profile. To disable it, add this config override to codec
stage 1 in your deployment YAML, preserving its other settings:

```yaml
stages:
  - stage_id: 1
    engine_extras:
      hf_overrides:
        watermark_enabled: false
```

Set the same value to `true` to enable it explicitly. Alternatively, set
`"watermark_enabled"` to a boolean in `codec_native/config.json`. Strings such as
`"false"` are rejected. The legacy `NEMOTRON_TTS_PERTH_WATERMARK` environment
variable has no effect.

Conversion bundles the pinned Perth assets and records their `watermark_checkpoint`
path relative to the codec directory. Perth processes audio after native codec
decoding and before float PCM leaves the codec stage. Initialization fails if
enabled watermarking cannot load its model.

### Optimized H100 profile

The opt-in [H100 profile](deploy/h100_optimized128.yaml) enables the measured
request scheduling, resident decode state, batched feedback, Mamba prefill graphs,
codec graphs and asynchronous PCM output. See [the complete optimization inventory](OPTIMIZATIONS.html)
for every applied change, retained behavior and benchmark limitations.

Install the pinned runtime hooks once, then launch from this directory:

```bash
python scripts/apply_runtime_patches.py --check
python scripts/apply_runtime_patches.py
bash scripts/run_optimized_server.sh /absolute/path/to/converted_model 8091
```

The installer requires vLLM **0.32.0** and vLLM-Omni **0.32.0** and verifies the
exact upstream file hashes before changing files. Reapplying a fully installed
patch is a no-op; incompatible or partially patched runtimes are rejected. The
optimized launcher verifies installation and does not modify the runtime at startup.
When upgrading from 0.26 or an older hook bundle, rebuild the serving image or
reinstall the pinned vLLM/vLLM-Omni packages before applying the current bundle.
It covers complete-batch preprocessing, scheduler admission, opt-in blocking
snapshot events and lazy video imports across four upstream files. The installer
deliberately rejects mixed patch states.
Install from the checkout when using these scripts; the runtime patch and deployment
files are repository assets, not Python wheel package data.

The 0.32 integration selects custom runners through Omni's `model_runner_cls`
factory, preserves rolling audio context in the pooler payload, binds codec state
to the raw byte-page allocator, and uses the current weight-mapping, Mamba metadata
and connector interfaces. Nemotron-H shared experts still need the checkpoint's
activation applied explicitly. FP16 MoE layers with shared experts also need
output scaling compensation: vLLM still defers that scaling to the decoder,
and Nemotron-H does not supply it. The integration restores this compensation
without changing BF16/FP32 or layers without shared experts. The runtime change
does not require re-exporting existing model artifacts: their recorded exporter
version remains provenance for the original conversion.

Both Dockerfiles pin the same base manifest containing `linux/amd64` and
`linux/arm64`. A Rust `nemotron-speech` frontend must separately support the 0.32
engine wire format; updating this Python package does not update that frontend.
Run the [CPU regressions](tests/README.md), then validate audio, incremental input
and performance on the target GPU before deploying an upgraded runtime. The
historical measurements below were collected before this runtime upgrade.

The profile sets both engine capacities to **128**, FP32 codec parameters and SSM
state, FP16 talker parameters with deliberate FP32 exceptions, and chunk sizes
**2, 6, then 8 frames**. It enables cuDNN TF32 and disables matmul TF32; unset
`NVIDIA_TF32_OVERRIDE`. Before accepting traffic, the workers warm 112 Mamba prefill
graphs (14 layers × batches 1–8 at 71 tokens) and 192 codec graphs (batches 1–64 ×
2/6/8 frames). Codec batches above 64 use the existing eager fallback, even though
the codec can retain 128 active streams. Unsupported prefill shapes also retain
their normal fallback.

The benchmark used a standalone H100 with MPS at 100% and separate server/client
CPU sets. This launcher does not configure host MPS, CPU affinity or model weights.
It exports the selected optimization flags with defaults of `1`; explicit environment
overrides and `EASYMAGPIE_DEPLOY_CONFIG` remain available for controlled comparisons.
Keep persistent compilation caches and run a representative workload before timing.

With watermarking disabled, the measured source reached a two-run C64 median of **329.22× RTFx** with zero
underruns across 8,192 requests. C128 after an additional 4,096-request warmup reached
**415.68×**, mean TTFA **221.11 ms**, P90 **281.47 ms**, P95 **310.44 ms**, and
2,563 affected responses out of 4,096 (62.57%) under immediate playback with no
buffer reserve. These are measurements of the retained benchmark deployment,
not a guarantee for other checkpoints, hosts or deployment layouts. Higher C128
throughput did not resolve latency or streaming underruns.

### C256 H100 profile

After installing the runtime hooks above, launch the opt-in
[C256 deployment](deploy/h100_optimized256.yaml):

```bash
bash scripts/run_c256_server.sh /absolute/path/to/converted_model 8091
```

One talker and one codec share the GPU, each with capacity 256. The profile uses
FP16 codec weights/history, FP32 SSM state, TF32 off, startup chunks 2/6/8, 112 Mamba
prefill graphs and 384 codec graphs (batches 1–128 × 2/6/8 frames). It adds bounded
deadline scheduling, prefill/allocation shortcuts, local KV prefix lists, native
bulk chunk assembly, leased/shared buffers, and earlier HTTP admission/output.
The served model name is `easymagpie`.

The native builder requires a C++17 compiler (`CXX`, default `c++`). The launcher
compiles it into `EASYMAGPIE_NATIVE_CACHE_DIR` or `$XDG_CACHE_HOME/easymagpie/native`
and creates a unique shared-publication namespace for each server.

Validation on 2026-10-21 with watermarking disabled: **212.82 ms P95 TTFA / 416.49× RTFx**, 4,096 measured
requests, zero failures, 20 responses with underruns. This single H100 run used
MPS at 100%, 16 server and six client physical CPU cores, and 512 rolling warmup
completions before measurement. RTFx counts all audio arriving in the measured
window. Host affinity/MPS remain external to the launcher.

For Docker, use `/opt/easymagpie/scripts/run_c256_server.sh` as the launcher.

### Standalone serving image

Build from the Speech repository root; the image installs this entire package on
the pinned upstream stack, without a nemotron-speech overlay:

```bash
docker build -f tools/easymagpie_vllm_omni/Dockerfile -t easymagpie-omni .
docker run --rm --gpus all --ipc=host -p 8091:8091 \
  -v /absolute/path/to/converted_model:/model:ro easymagpie-omni /model 8091
```

The image also installs the checked runtime hooks. To select the optimized profile:

```bash
docker run --rm --gpus all --ipc=host -p 8091:8091 \
  -v /absolute/path/to/converted_model:/model:ro --entrypoint bash \
  easymagpie-omni /opt/easymagpie/scripts/run_optimized_server.sh /model 8091
```

For an existing MPS setup, also pass its pipe directory and environment into the
container using the same user as the MPS server.

The image builds pinned Cairo bindings with builder-only native prerequisites and aligns `nixl-cu13` with
the base's NIXL 1.3.1 packages; the final install must pass `pip check`. This does not validate optional NIXL
GPU transfers. The inherited system PyGObject binding targets CPython 3.10 and cannot load in CPython 3.12;
it is not required by EasyMagpie's shared-memory pipeline.

The default profile has one LM and one FP32 codec, each with capacity 32. It is
not the tuned H100 BS128 profile. This source accepts converted `.pt` speaker
contexts; do not replace an existing speaker bundle without a separate migration.
The codec retains per-stream state between chunks, so streams waiting for their
next chunk still count toward its capacity. This prevents parked streams from
being re-admitted with already-decoded history as a new chunk.
Container caches and uploaded speaker samples default to writable `/tmp` paths.
Override the cache variables with writable persistent mounts when reusing compilation caches.
The launcher uses `exec` for signal forwarding. The C256 validation container exited
with code zero and released its GPU allocations, but the pinned upstream engine manager
force-reaped one remaining worker during shutdown. Fully graceful worker shutdown and
in-process engine reuse remain unqualified. Shared publication files must only be removed
after both stages have stopped.


### Quick start — offline synthesis

See the [`offline_demo.ipynb`](../../tutorials/tts/easymagpie_vllm_omni/offline_demo.ipynb) tutorial to check how
`AsyncOmni` is initialized and used.

### Request-time reference and user audio

Every source EasyMagpie NeMo checkpoint contains the codec encoder and
reference-speaker Transformer. They are omitted from converted artifacts by
default and bundled together only with `--bundle-audio-encoders`; the Stage-1
codec decoder is always bundled. Without this explicit opt-in, requests must
select a precomputed embedding by `speaker_id`.

`arch.audio_input_token_id` in `prompt_token_ids` is an audio marker. Each
marker is paired, in order, with one item from `multi_modal_data["audio"]`;
the processor rejects a marker/item count mismatch. A non-final first marker
selects reference conditioning, while a final marker selects user history.
Each item is encoded once into both representations, and its marker selects
which representation is inserted.

Pass each item as `(waveform, sample_rate)`. It must already be mono and match
`arch.codec_input_sample_rate`; the serving path deliberately does not downmix
or resample it.

Each raw audio item is limited to `arch.max_audio_seconds` (30 seconds by
default). Longer inputs are rejected rather than truncated or chunked; set
`--max-audio-seconds` during conversion to change the startup profiling limit.

For a first turn with raw reference audio and user speech, place the reference
marker before context rows and the user marker last:

```python
prompt = {
    "prompt_token_ids": (
        [0] * task_rows
        + [arch.audio_input_token_id]
        + [0] * len(context_token_ids)
        + [arch.audio_input_token_id]
    ),
    "multi_modal_data": {
        "audio": [
            (reference_waveform, reference_sample_rate),
            (user_waveform, user_sample_rate),
        ],
    },
    "additional_information": {
        "context_text": "[EN]",
        "text": response_text,
        "text_prefill_num": arch.text_prefill_num,
        "temperature": 0.7,
        "top_k": 80,
        "reset_codec_on_segment": True,
    },
}
```

A non-final marker is reference conditioning; a final marker is user history.
For reference-only synthesis, replace the final user marker with
`arch.text_prefill_num` zero rows and provide `prefill_text_tokens`. For a
known voice, set `speaker_id`; then a sole final marker is user history. On
later turns of the same Stage-0 request, submit only that final marker and the
new user waveform—the model retains the earlier raw reference conditioning.

User-history prefill additionally requires a checkpoint configured with
`use_multiturn_dataset`, `condition_on_user_speech`, and the user-speaking
tokens. Reference-only raw audio does not require those multiturn features.

Yielding turns as `StreamingInput` items from one async input generator keeps
the Stage-0 causal/Mamba state. A separate `omni.generate(...)` call starts a
new request and must provide `speaker_id` or raw reference conditioning again.
Set `reset_codec_on_segment=True` for each reply so Stage 1 flushes and resets
its response-local codec state.

The OpenAI-compatible speech endpoint accepts request-time reference audio for
zero-shot TTS. The incremental WebSocket endpoint currently accepts text input
with a known `voice` only; use the direct `AsyncOmni` path for multi-turn raw
user-audio history.

### Serve over HTTP and WebSocket

```bash
bash ./scripts/run_server.sh ./converted_model 8091
```

This starts `vllm serve` with the EasyMagpie plugin on port 8091. Two serving
APIs are available:

- `POST /v1/audio/speech` with a complete text input and either a known `voice`
  or one request-time `ref_audio`.
- `WS /v1/audio/speech/stream` with incremental text/token updates and
  asynchronous PCM audio output.

The upstream HTTP `max_new_tokens` field limits Stage 0 only; it does not change
the codec limit or shared sampling defaults. Raw PCM does not expose a backend
finish reason, so a successful response alone cannot prove natural EOS.
WebSocket `input.done` drains queued text and codec output before normal completion;
empty audio payloads are not sent as PCM frames. Intermediate segment boundaries
remain resumable and must not replay consumed audio.
WebSocket `max_new_tokens` is a session-wide Stage 0 budget across text updates
and the acoustic tail. At the limit, queued text is drained through `input.done`
without generating extra tokens; the final codec payload still completes normally.
Codec completion follows the connector's terminal message, even when no audio
remains to flush. A streaming session's final text-input marker does not submit
another codec placeholder, so late input bookkeeping cannot reopen the request.

HTTP `extra_params.context_text` conditions and sizes the same prefill context;
omitted, null or empty values retain `[EN]`. Other value types are rejected before
generation. The upstream WebSocket configuration does not expose this override
and ignores unknown configuration keys; WebSocket context remains `[EN]`.

Converted checkpoints with `enable_phoneme_text_input=true` accept inline IPA
spans such as `Turn <bop>lɛft<eop> here`. The markers are syntax only: ordinary
segments use the exported text tokenizer, while span contents use the bundled
IPA tokenizer and the checkpoint's reserved text-token range.

For delayed-stream checkpoints, the adapter folds the known text-led positions
into the causal prefill. The current `phoneme_delay=3`, `speech_delay=5` model
therefore prefills four target positions: text-only positions 0–2 and position
3 with the known phoneme BOS input. Whole-text HTTP requests satisfy this
automatically. Incremental WebSocket input buffers initial updates until at
least `phoneme_delay + 1` tokens are available. Marker strings and IPA spans may
cross `input.text` messages. An unclosed IPA span is rejected at `input.done`;
`input.tokens` remains an exact tokenization bypass and is accepted only when
there is no incomplete text marker or IPA span.

Query the HTTP endpoint from any OpenAI-compatible client:

```bash
curl -X POST http://localhost:8091/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"input":"This is a TTS service test.","voice":"eng","response_format":"wav","stream":true,"stream_format":"audio"}' \
  --output out.wav
```

See the [`server_request.ipynb`](../../tutorials/tts/easymagpie_vllm_omni/server_request.ipynb) tutorial for examples
of both serving APIs.

For zero-shot TTS, omit `voice` and send `ref_audio` as an HTTP(S) URL, a base64
data URL, or a `file://` URI. Local files must be under the server's
`--allowed-local-media-path`. EasyMagpie does not require `ref_text`. The audio
is downmixed to mono by the HTTP media loader, but it is not resampled: its
sample rate must equal `codec_input_sample_rate` in the converted model.
The model must have been converted with `--bundle-audio-encoders`.

```bash
curl -X POST http://localhost:8091/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{
    "input":"This voice is conditioned from request-time reference audio.",
    "ref_audio":"file:///absolute/path/to/reference.wav",
    "response_format":"wav",
    "stream":true,
    "stream_format":"audio"
  }' \
  --output out_zero_shot.wav
```

### Benchmarks

```bash
# Benchmark acoustic token prediction only (no codec).
python scripts/benchmark_model.py --model ./converted_model -n 128 -c 1 32 \
    [--streaming --tokens-per-chunk 5]

# Benchmark the service's HTTP API with a known speaker.
python scripts/benchmark_server.py --text-file vctk_subset.txt -n 128 -c 1 32 \
    --speaker-id eng --max-new-tokens 1024 --seed 9101

# Benchmark zero-shot synthesis with one request-time reference.
python scripts/benchmark_server.py --text-file vctk_subset.txt -n 128 -c 1 32 \
    --reference-audio /path/to/reference.wav

# Perturb the reference for every request to bypass audio caches.
python scripts/benchmark_server.py --text-file vctk_subset.txt -n 128 -c 1 32 \
    --reference-audio /path/to/reference.wav \
    --randomize-reference-audio

# Benchmark the service's incremental synthesis via its WebSocket API.
python scripts/benchmark_incremental_server.py --model ./converted_model \
    --text-file vctk_subset.txt --tokens-per-chunk 5 -n 128 -c 1 32
```

The HTTP benchmark uses the upstream vLLM-Omni speech API with `stream=true`,
`stream_format=audio`, and the requested `max_new_tokens`. Text manifests accept
`uttid<TAB>text` or `uttid|text`. `--seed` reproduces request selection, not acoustic
sampling. Warmup is one request per worker unless `--no-warmup` is set. Output
directories are created automatically; use unique utterance IDs and separate output
directories per run/concurrency when retaining waveforms for quality evaluation.

The report records the server's `/version` value (or `unknown`), assumed PCM sample
rate, requested cap, seed, warmup count, and measured request count. Raw PCM carries
no finish reason or effective generation limit, so HTTP success is reported as an
audio response with **unknown completion and cap-hit status**. RTFx measures received
audio seconds per wall second, not verified complete-utterance throughput. Correlate
server finish reasons/token counts to identify truncations before using these numbers
for quality or complete-utterance comparisons. Verify small/large caps at the backend
and first PCM arrival before generation completion; several network chunks alone do
not establish generation-time streaming. Client concurrency is not engine batch capacity.


## Rolling speaker context

The first request uses its complete saved context tensor unchanged. At acoustic
EOS, the existing model and runner return `model_outputs.rolling_context` for the
next fresh request. No speaker encoder runs for continuation, and generated PCM
is never re-encoded.

For audio-bearing originals, combine an unchanged saved-reference prefix with
direct embeddings of the preceding request's last valid codes: up to 125 raw
frames (five seconds at 25 fps), within a nominal ten-second budget. Short tails
use more reference rows, capped by the available saved payload; empty tails keep
the full saved tensor. Stacked reference rows round up to whole rows (40 ms extra
for a five-second prefix at factor two). Slicing encoded rows is not equivalent
to cropping the original waveform.

For text-only originals, continuations use `[task | generated audio | original
context text]`. Keep original style text and voice identity throughout. Exclude
generation EOS and later frames in every codebook; apply native context BOS/EOS
and stacking, omitting the duplicate generated BOS when joining reference rows.

Export schema-5 metadata from existing tensors and converted codec metadata:

```bash
python -m easymagpie_vllm_omni.export_rolling_context --contexts contexts.json \
  --output converted_model --context-audio-duration 10 --context-tail-tokens 125
```

Older schemas require rebuilding. Export needs no NeMo model, reference recording,
encoder weights or raw-code reserve. Original tensors load once at initialization.

Supply `context_tail_tokens`, `rolling_voice` and `rolling_request_key`; feed the
returned tensor as the next request's `speaker_embedding`, using its actual
prefill length. Only the immediately preceding request contributes generated
codes. Disable prefix caching. Dynamic tensors bypass the static prefill cache
and raw-audio encoder; rolling exports use per-request feedback collection while
retaining owned snapshots. Existing raw-reference and multiturn paths remain.

Audio temperature updates a stable GPU tensor before graph replay (default
`0.7`); batched requests must share it. Graph-captured `top_k` remains fixed.
Codec transfer uses captured completion flags to preserve asynchronous tails.
