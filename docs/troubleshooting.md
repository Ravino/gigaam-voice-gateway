# Troubleshooting

## The service starts but `/health` reports `ok: false`

`/health` returns the load error in `model_error`:

```sh
curl -s http://127.0.0.1:8788/health
```

The process intentionally stays up when the model cannot load, so the error is
also in the journal:

```sh
journalctl --user -u gigaam-voice-gateway -b --no-pager
```

For a system unit use `sudo journalctl -u gigaam-voice-gateway -b --no-pager`
instead.

Common causes:

- model files were not downloaded, or `VOICE_MODEL_DIR` points to the wrong
  directory;
- `VOICE_RNNT_ONNX_STEP` points to a missing `.xml` file, or its `.bin` file is
  missing from the same directory;
- the ONNX manifest `<prefix>.streaming.json` is missing while
  `VOICE_RNNT_ENGINE` is `numpy`, `onnx` or `openvino`;
- the Python environment does not have `gigaam` and `torch` for the PyTorch
  fallback, or `onnxruntime`, `openvino`, `omegaconf` and `sentencepiece` for
  the ONNX engines.

Start with `scripts/download_models.sh`, then check the paths in the
environment file. Relative paths are resolved against the process working
directory, which the systemd unit sets to the repository checkout. Absolute
paths are safer when the models live on another disk.

The ONNX engine tries the configured device, then `GPU.0`, then `CPU`. A
warning for each failed device is logged. If all fail, the load fails. With
`VOICE_RNNT_ENGINE=auto` the server first tries the torch-free engine, then
the ONNX engine with PyTorch, and finally the PyTorch checkpoint if it is
present. Set `VOICE_RNNT_ENGINE=numpy` to skip the PyTorch engines or
`VOICE_RNNT_ENGINE=torch` to force the checkpoint.

## The NPU is not used

Check that OpenVINO sees the device:

```sh
python -c 'import openvino as ov; print(ov.Core().available_devices)'
```

The Intel NPU normally appears as `NPU` and needs the `intel_vpu` kernel
driver. The device node is usually `/dev/accel/accel0`. Check the kernel log
if it is absent:

```sh
dmesg | grep -i -E 'intel_vpu|npu'
```

The service log reports the encoder device, for example `энкодер на NPU`.
If it says `CPU`, the NPU was unavailable or the graph could not compile for
it, and the fallback was used. A CPU fallback produces correct text but uses
much more CPU time. The PyTorch engine is another CPU-only fallback.

The int8 OpenVINO IR requires a recent OpenVINO runtime. If the IR was built
by a newer OpenVINO than the runtime, re-export it or install a matching
runtime.

## The service is slow or uses too much CPU

Confirm that the OpenMP settings are present in the service environment file.
Use `systemctl --user show` for the user unit and `sudo systemctl show` for
the system unit:

```sh
systemctl --user show gigaam-voice-gateway -p EnvironmentFiles
grep -E 'OMP_WAIT_POLICY|GOMP_SPINCOUNT' ~/.config/gigaam-voice-gateway/env
```

`OMP_WAIT_POLICY=passive` and `GOMP_SPINCOUNT=0` should be set. Without them,
libgomp worker threads spin between 100 ms packets and can multiply CPU use
by five or six. `server.py` sets both before importing the model, but an
environment file or unit override can replace them.

The first draft normally appears after about 1.1-1.3 s of speech. The future
context and the encoder chunk are the main contributors. A smaller
`VOICE_STT_INTERIM_HOLD` does not reduce first-draft latency; it only changes
when the last word is displayed.

If the service competes with other work, use the example drop-in to set a
lower nice value, a higher CPU weight or P-core affinity. Negative nice
values require privilege; if the unit fails to start after enabling the
example, remove `Nice=-10`. CPU affinity is machine-specific and must match
the actual core numbering (`lscpu -e`).

## The service does not start at boot

For the user unit, enable it and, if needed, lingering:

```sh
systemctl --user enable --now gigaam-voice-gateway
loginctl enable-linger "$USER"
```

Without lingering, a user service starts when the user logs in and stops
when the session ends. For the system unit, install it as described in the
README and check that it is enabled in `multi-user.target`:

```sh
sudo systemctl enable --now gigaam-voice-gateway
systemctl is-enabled gigaam-voice-gateway
systemctl show gigaam-voice-gateway -p WantedBy
```

Enable only one of the two units: both bind port 8788. Check the unit path
and `WorkingDirectory`; the provided units assume `~/gigaam-voice-gateway`
and an environment file at `~/.config/gigaam-voice-gateway/env`. Edit both
if the checkout or the configuration lives elsewhere. In a system unit `%h`
is `/root`, so all paths must be written out explicitly.

`ProtectHome=read-only` keeps the repository and the environment file
readable but not writable. The unit grants write access only to `~/.cache`.
If you move the OpenVINO cache or another writable path, add it to
`ReadWritePaths`.

## The WebSocket returns 426 or closes immediately

Use the `ws://` scheme for the voice endpoint:

```text
ws://127.0.0.1:8788/api/ws/speech_to_text/voice_stream?language=ru
```

A plain HTTP request to that path returns 426 because the endpoint requires a
WebSocket upgrade. The server keeps the connection open after finalization;
the client decides when to close it.

## No text appears, or the last word is missing

Send a `CloseStream` or `Finalize` message when the utterance ends. The server
then processes the remaining audio, sends the final text if it differs from
the last draft, and always sends `TranscriptEndpoint`.

Drafts deliberately withhold the last word until a space arrives or the word
has been stable for `VOICE_STT_INTERIM_HOLD` seconds. This is what prevents
partial words from being read by a screen reader. The final message contains
the complete text, including the last word.

Silence produces `TranscriptEndpoint` without text, which is normal.

## Audio is rejected or recognized incorrectly

The stream must be raw PCM, 16 kHz, mono, signed 16-bit little-endian, with no
WAV header. The benchmark client accepts a WAV file but asserts this format.
Convert another file with:

```sh
ffmpeg -i input.wav -ar 16000 -ac 1 -c:a pcm_s16le output.wav
```

GigaAM v4 RNNT is a Russian model. The `language` query value is used by the
Whisper fallback and logged; it does not translate other languages.

## Benchmark client fails

`tools/bench/rnnt_ws_test.py` needs `aiohttp` and a WAV file in the format
above. If the server is on another port, pass `--url`. `--fast` disables
real-time pacing; it is useful for measuring throughput but not for measuring
first-draft latency.

## The CTC or Whisper backend is unavailable

The release contains the RNNT checkpoint and the RNNT ONNX bundle only. The
CTC backend also needs `VOICE_GIGAAM_MODEL_FILE` and the matching vocabulary
file, which are not part of the release. The Whisper backend needs the
`whisper` extra and downloads its model on first use unless
`VOICE_STT_DOWNLOAD_ROOT` is set.

## Disk space

The int8 runtime bundle plus the checkpoint takes roughly 730 MB. The
full-precision encoder adds 948 MB and is only needed for export or
compression. The ONNX export also creates temporary files, so keep at least
a few gigabytes free when running `scripts/export_onnx.py`.

## Logs contain no audio

This is intentional. The gateway logs sizes, durations, timings and error
text, but not audio content. Audio is buffered in memory and is not written to
disk. Do not enable packet dumps on a shared machine.
