# GigaAM Voice Gateway

A local streaming speech recognition server for Russian. It runs GigaAM v4
RNNT with the `e2e` head, uses OpenVINO for the encoder and can run the
encoder on an Intel NPU. Clients connect over a WebSocket and receive
cumulative interim drafts followed by the final text.

The gateway is designed for dictation into another local application. It does
not accept audio from the network, does not write audio to disk and does not
log audio content. The listener binds to `127.0.0.1` by default.

## Features

- Streaming GigaAM v4 RNNT with punctuation and case.
- 100 ms packets and 160 ms future context by default.
- Word-stable interim text: the last unfinished word is withheld until a
  space or a short hold, so a screen reader does not repeat fragments.
- Final text produced from the complete utterance.
- Torch-free hybrid engine: NumPy log-mel, OpenVINO frontend and encoder,
  onnxruntime decoder and joint.
- Intel NPU, integrated GPU and CPU device fallback.
- PyTorch streaming fallback when ONNX or OpenVINO is unavailable.
- Optional GigaAM v4 CTC and faster-whisper backends.
- One loaded model shared by several WebSocket connections.
- systemd user and system units and an optional performance drop-in.

## Requirements

- Linux, x86-64.
- Python 3.10 to 3.13.
- About 600 MB of RAM for the int8 model; more with the PyTorch fallback.
- About 1 GB of disk for the runtime model files.
- An Intel NPU is optional. Without it, the encoder falls back to the
  integrated GPU or CPU. The PyTorch fallback also works on CPU.

## Quick start

```sh
git clone https://github.com/Ravino/gigaam-voice-gateway.git
cd gigaam-voice-gateway

python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -e '.[rnnt,openvino]'
```

For a CPU-only PyTorch install, install the CPU wheels first to avoid the
large CUDA packages:

```sh
.venv/bin/pip install torch torchaudio \
    --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -e '.[rnnt,openvino]'
```

Download the model release and verify its checksums:

```sh
scripts/download_models.sh
```

Create a local environment file and start the server:

```sh
cp .env.example .env
set -a
. ./.env
set +a
.venv/bin/python server.py
```

The server listens on `127.0.0.1:8788`. Check it from another terminal:

```sh
curl -s http://127.0.0.1:8788/health
```

Send a 16 kHz mono 16-bit WAV file through the voice WebSocket:

```sh
.venv/bin/python tools/bench/rnnt_ws_test.py sample.wav
```

The client prints interim updates and the final text. See
`docs/protocol.md` for the message format.

## Models

Model weights are release assets, not git files. `scripts/download_models.sh`
downloads the `models-v1` release into `models/` and verifies every file
against `SHA256SUMS`.

The release contains:

- the GigaAM v4 RNNT checkpoint and tokenizers for the PyTorch fallback;
- the streaming ONNX bundle: frontend, decoder, joint, tokenizer, manifest
  and configuration;
- the weight-only int8 OpenVINO encoder as `.xml` and `.bin`.

The full-precision encoder is not shipped because it is not needed at
runtime. See `docs/models.md` for the file list, sizes, export and
compression steps, and hardware notes.

## Configuration

Configuration is read from `VOICE_*` environment variables. A systemd unit
uses an environment file; a manual start can export the same file. The most
important variables:

| Variable | Default | Purpose |
| --- | --- | --- |
| `VOICE_GATEWAY_HOST` | `127.0.0.1` | Listener address |
| `VOICE_GATEWAY_PORT` | `8788` | Listener port |
| `VOICE_STT_BACKEND` | `gigaam-rnnt` | `gigaam-rnnt`, `gigaam` or `whisper` |
| `VOICE_STT_MODEL` | depends on backend | Whisper model name |
| `VOICE_STT_LANGUAGE` | `ru` | Default language for Whisper |
| `VOICE_STT_MAX_CONCURRENCY` | `2` | Simultaneous recognition limit |
| `VOICE_STT_CPU_THREADS` | `4` | Threads for PyTorch and onnxruntime |
| `VOICE_MODEL_DIR` | `./models` | Model root |
| `VOICE_GIGAAM_RNNT_DIR` | `<model root>/gigaam-v4-rnnt` | Checkpoint directory |
| `VOICE_GIGAAM_RNNT_ONNX_DIR` | `<model root>/gigaam-v4-rnnt-onnx` | ONNX bundle directory |
| `VOICE_RNNT_ONNX_PREFIX` | `v4_rnnt_dynamic` | ONNX file prefix |
| `VOICE_RNNT_ONNX_DEVICE` | `NPU` | OpenVINO device, then `GPU.0`, then `CPU` |
| `VOICE_RNNT_ONNX_STEP` | unset | Encoder path; set it to the int8 `.xml` |
| `VOICE_RNNT_ENGINE` | `auto` | `auto`, `numpy`, `onnx` or `torch` |
| `VOICE_RNNT_CONTEXT_MS` | `160` | 160, 320 or 640 ms of future context |
| `VOICE_RNNT_PACKET_MS` | `100` | Streaming packet size |
| `VOICE_STT_INTERIM_HOLD` | `0.3` | Seconds before showing the last word |

`OMP_WAIT_POLICY=passive` and `GOMP_SPINCOUNT=0` are set by the server before
the model loads. They keep OpenMP threads from spinning between packets and
are important for CPU use. `.env.example` lists the full set, including the
optional CTC and Whisper settings.

Relative paths are resolved against the working directory. Use absolute paths
when the service runs from another directory.

## Running as a user service

The example unit assumes the repository is at `~/gigaam-voice-gateway` and
the environment file is at `~/.config/gigaam-voice-gateway/env`:

```sh
mkdir -p ~/.config/systemd/user ~/.config/gigaam-voice-gateway
cp systemd/gigaam-voice-gateway.service ~/.config/systemd/user/
cp .env.example ~/.config/gigaam-voice-gateway/env
```

Edit the environment file, then:

```sh
systemctl --user daemon-reload
systemctl --user enable --now gigaam-voice-gateway
systemctl --user status gigaam-voice-gateway
```

To start the service at boot without an active login session:

```sh
loginctl enable-linger "$USER"
```

The optional drop-in adds a lower nice value, a higher CPU weight and CPU
affinity:

```sh
mkdir -p ~/.config/systemd/user/gigaam-voice-gateway.service.d
cp systemd/10-performance.conf.example \
    ~/.config/systemd/user/gigaam-voice-gateway.service.d/10-performance.conf
systemctl --user daemon-reload
systemctl --user restart gigaam-voice-gateway
```

Read the comments in the example first. Affinity is machine-specific, and
negative nice values require privilege.

## Running as a system service

Use the system unit when the gateway must start at boot and should not
depend on user lingering. It runs as the account that owns the checkout:

```sh
sudo install -m 0644 systemd/gigaam-voice-gateway.system.service \
    /etc/systemd/system/gigaam-voice-gateway.service
sudoedit /etc/systemd/system/gigaam-voice-gateway.service
```

Replace `myuser` in `User=`, `Group=`, `WorkingDirectory=`,
`EnvironmentFile=`, `ExecStart=` and `ReadWritePaths=` with the real account
and paths. The environment file is the same as for the user unit. Then:

```sh
sudo systemctl daemon-reload
sudo systemctl enable --now gigaam-voice-gateway
systemctl status gigaam-voice-gateway
sudo journalctl -u gigaam-voice-gateway -b --no-pager
```

The unit uses `WantedBy=multi-user.target`, so it starts at boot without a
login session. Do not enable the user unit at the same time: both bind port
8788. In a system unit `%h` resolves to `/root`, which is why every path is
written out explicitly.

The optional performance drop-in works for the system unit too. Install it
under `/etc/systemd/system/gigaam-voice-gateway.service.d/` and reload with
`sudo systemctl daemon-reload`. `Nice=-10` is applied by systemd before it
drops privileges; if the service still refuses to start, remove that line.

## WebSocket protocol

The voice endpoint is:

```text
ws://127.0.0.1:8788/api/ws/speech_to_text/voice_stream?language=ru
```

Send binary frames with raw PCM: 16 kHz, mono, signed 16-bit little-endian,
no WAV header. Send `{"type": "CloseStream"}` at the end. The server sends
cumulative `TranscriptInterim` drafts, an optional final `TranscriptText`,
and a mandatory `TranscriptEndpoint`. Full details are in
`docs/protocol.md`.

## Performance

On the tested Intel machine with the encoder on the NPU, the torch-free
engine transcribed 21.12 s of speech at 160 ms context in about 1.0 s of CPU
time in a dense run (RTF 0.14); the PyTorch-based engine used 1.33 s
(RTF 0.16) and produced the same text. After loading the int8 encoder the
process used about 480 MB resident memory (about 360 MB PSS), against
700 MB (531 MB PSS) for the PyTorch-based engine; the model loads in about
0.9 s. As a live systemd service after a reboot it used about 486 MB RSS and
473 MB PSS; its cgroup reported 1.09 GiB because about 930 MB was file page
cache for the model files, which the kernel reclaims under memory pressure.
A paced live WebSocket run produced 38 drafts and sent the endpoint
36 ms after the end of audio. At 160 ms the encoder runs twice as often as
at 320 ms; on the NPU this still stays within a few percent of one core.

Word error rate at 320 ms context was 0.00% on `fleurs-21`, 1.82% on
`fleurs-33`, 0.96% on `fleurs-cont-54` and 2.88% on `fleurs-repeat-60`. The
160 ms default makes a few more word-boundary errors on these controls
(5.56%, 5.45%, 3.85% and 5.77%). It is the default because it shows each
word about 0.15-0.2 s sooner. The 640 ms context fixed one remaining error
but adds latency and produces fewer drafts. See `docs/benchmarks.md` for
tables, the NPU confirmation and rejected experiments.

These numbers are machine-specific. The algorithm sets the main latency:
160 ms of future context plus a 160 ms chunk at the default.

## Security and privacy

- The server has no authentication. Keep it on loopback or put an
  authenticated proxy in front of it.
- Audio is processed in memory and is not written to disk.
- Audio content is not logged.
- The systemd units use `NoNewPrivileges`, `PrivateTmp`, `ProtectSystem=full`
  and a read-only home directory, with write access only to the cache.
- Model files are read-only inputs.

## Development

```sh
.venv/bin/pip install -e '.[dev]'
.venv/bin/ruff check .
.venv/bin/python -m unittest tests.test_server -v
```

The tests cover the request helpers and text stabilization without loading a
model. Continuous integration runs the same commands on Python 3.10 and 3.13.

## License

The gateway code is MIT-licensed; see `LICENSE`. The GigaAM v4 code and
weights are MIT-licensed by Giga. The FLEURS reference transcripts used by
the benchmark tools are CC BY 4.0. See `THIRD_PARTY_LICENSES.md` and
`tools/bench/README.md` for attribution.

## Acknowledgements

- GigaAM v4 by Giga and the GigaAM contributors.
- OpenVINO by Intel.
- onnxruntime by Microsoft.
- FLEURS by Google Research.
