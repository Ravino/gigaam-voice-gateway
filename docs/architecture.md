# Architecture

The gateway is a single Python process built on `aiohttp`. It loads one
speech model at startup and keeps it in memory. Every WebSocket connection
gets its own streaming state, so several clients can dictate at the same time
without reloading the model.

## File map

- `server.py` — HTTP and WebSocket server, model loading, backends, protocol.
- `ov_session.py` — OpenVINO session wrapper with an onnxruntime-like surface.
- `systemd/` — user and system service examples and an optional performance
  drop-in.
- `scripts/` — model download, ONNX export and int8 weight compression.
- `tools/bench/` — WebSocket client, WER scoring and reference transcripts.
- `docs/` — protocol, architecture, models, benchmarks and troubleshooting.

## Startup

`main()` creates the `aiohttp` application and registers one catch-all route.
`on_startup()` creates the concurrency semaphore and loads the selected
backend in a worker thread so the event loop stays responsive. If loading
fails, the process still starts, `/health` reports the error, and voice
connections receive `TranscriptError` followed by `TranscriptEndpoint`.

The model directories are resolved from `VOICE_MODEL_DIR` or from the
`models/` directory next to `server.py`. Individual paths can be overridden
with `VOICE_GIGAAM_*` variables. Model weights are not part of the git
repository; they are release assets.

## Backends

### `gigaam-rnnt` — default

A streaming GigaAM v4 RNNT transducer with the `e2e` head (punctuation and
case). There are three engines:

- `VOICE_RNNT_ENGINE=numpy`, or `auto` with an ONNX manifest present: hybrid
  engine without PyTorch. The mel spectrogram is computed with NumPy, the
  convolutional frontend runs in OpenVINO on CPU, the encoder runs in
  OpenVINO on the selected device, and the small decoder and joint heads run
  in onnxruntime on CPU. Device fallback order is the configured device,
  then `GPU.0`, then `CPU`. Encoder and decoder state are NumPy arrays, so
  the process does not import torch or torchaudio.
- `VOICE_RNNT_ENGINE=onnx`: the same hybrid engine built on GigaAM's ONNX
  streaming wrapper, with the mel spectrogram computed by the PyTorch
  frontend. It is kept for comparison and as the second fallback in `auto`.
- `VOICE_RNNT_ENGINE=torch`, or `auto` when the ONNX files are missing:
  the original PyTorch streaming model on CPU.

`OVSession` adapts an OpenVINO compiled model to the three methods that
GigaAM's ONNX streaming code expects: `get_inputs()`, `get_outputs()` and
`run(None, feeds)`. It also rewrites the `next_cache_valid` output, a fix
required by the Intel NPU driver for the encoder cache.

### `gigaam` — CTC fallback

A non-streaming GigaAM v4 CTC model exported to ONNX and executed by
onnxruntime. The server segments the incoming audio, recognizes segments,
and merges overlapping text. This path does not need OpenVINO or the NPU, but
its drafts are less frequent and less stable than the RNNT path. The CTC
weights are not included in the release.

### `whisper` — optional fallback

faster-whisper with a configurable model, device, compute type and thread
count. The model is downloaded by faster-whisper unless a download root is
configured. This backend is not part of the default installation.

## Streaming path

The RNNT path works as follows:

1. Binary WebSocket data is appended to a byte buffer.
2. The buffer is cut into packets of `VOICE_RNNT_PACKET_MS` (100 ms by
   default, 3200 bytes at 16 kHz mono 16-bit).
3. Each packet is fed to the streaming model, which returns only the new text
   since the previous step.
4. New text is appended to the cumulative transcript.
5. `voice_stable_text()` removes the last, possibly unfinished word. The
   draft is sent only when it changes.
6. If the last word has not changed for `VOICE_STT_INTERIM_HOLD` seconds, it
   is shown without waiting for a trailing space.
7. On `CloseStream` or `Finalize`, the remaining bytes and the model tail are
   processed. An empty interim clears the draft, the final text is sent if it
   differs from the draft, and `TranscriptEndpoint` is always sent.

The model uses 160 ms of future context by default. The encoder chunk is
`context_ms / 40` frames, so 160 ms means 4 encoder frames and 320 ms means
8. A 320 ms context makes fewer word-boundary errors on the tested Russian
controls but adds about 0.15-0.2 s to the time between a word's acoustic end
and its display. A 640 ms context adds more latency and produces fewer
drafts. The default favors dictation latency; set 320 ms when recognition
accuracy matters more.

## Concurrency

One model instance is shared. Each connection has an independent
`GigaAMStreaming`/`OnnxGigaAMStreaming` object with its own encoder and
decoder state. Inference calls are serialized per stream. The OpenVINO NPU
also serializes work through its own queue, so several connections share the
device rather than running concurrently on it.

`VOICE_STT_MAX_CONCURRENCY` limits simultaneous recognition work. It defaults
to 2.

## CPU behavior

OpenMP worker threads spin between parallel sections by default. With packets
arriving every 100 ms, that idle spinning can cost several times more CPU than
the recognition itself. `server.py` sets `OMP_WAIT_POLICY=passive` and
`GOMP_SPINCOUNT=0` before loading the model. Keep these settings unless you
have measured a different trade-off.

The OpenVINO frontend and encoder, the onnxruntime heads and the PyTorch
fallback all use small thread counts. `VOICE_STT_CPU_THREADS` defaults to 4
and applies to PyTorch and to the PyTorch-based ONNX engine; the torch-free
engine runs the two small heads with one thread. The service can
be given a lower nice value or a CPU affinity mask with the optional systemd
drop-in, but neither is required for correct operation.

## Security model

- The listener binds to `127.0.0.1` by default.
- There is no authentication or authorization.
- Audio is processed in memory and is not written to disk.
- Audio content is not logged. Logs contain only sizes, durations and timing.
- Model files are read-only inputs. The process does not need write access to
  the repository.
- The service units use `NoNewPrivileges`, `PrivateTmp`, `ProtectSystem=full`
  and a read-only home directory, with write access only to the cache.
