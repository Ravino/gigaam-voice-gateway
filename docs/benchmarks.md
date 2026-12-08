# Benchmarks

These measurements compare streaming Russian speech recognition models and
tune the GigaAM v4 RNNT path. They were taken in December 2026 on one Intel
machine with an NPU. Absolute numbers depend on the CPU, the NPU, the driver
and the OpenVINO version; use them for comparison, not as guarantees.

## Test material

Four control recordings from the Russian split of FLEURS, 16 kHz mono:

| Key | Duration |
| --- | --- |
| `fleurs-21` | 21.12 s |
| `fleurs-cont-54` | 54.72 s |
| `fleurs-repeat-60` | 58.72 s |
| `fleurs-33` | 32.94 s |

The 32.94 s recording is an artificial concatenation of two utterances, so
its word error rate is less representative. WER is computed by words after
lowercasing, replacing `ё` with `е` and removing punctuation. Reference
transcripts and the scoring script are in `tools/bench/`.

FLEURS is licensed under CC BY 4.0; see `tools/bench/README.md` for
attribution.

## Production configuration

- Backend `gigaam-rnnt`, model `gigaam-v4-rnnt`, `e2e` head.
- Torch-free hybrid engine: NumPy mel spectrogram on CPU, OpenVINO
  convolutional frontend on CPU, OpenVINO encoder on the Intel NPU,
  onnxruntime decoder and joint on CPU.
- Packet size 100 ms, future context 160 ms.
- One shared model, independent encoder and decoder state per connection.
- `OMP_WAIT_POLICY=passive` and `GOMP_SPINCOUNT=0` are set before the model
  loads.

In live dictation at 320 ms context, 21.12 s of audio consumed 1.00 s of CPU
time, about 0.05 of one core. Idle CPU is near zero. Without the OpenMP
settings, CPU time rose by a factor of five to six because libgomp worker
threads spun between packets. At 160 ms the encoder runs twice as often; on
the NPU this still stays within a few percent of one core.

The int8 weight-only encoder is the production artifact. The torch-free
engine reached about 480 MB resident memory and about 360 MB PSS after
loading, with about 690 MB peak resident during loading and a load time of
0.9 s. The PyTorch-based ONNX engine measured 700 MB resident and 531 MB PSS
in the same harness and loaded in 1.6 s. The earlier fp16 encoder path used
about 1.04 GiB resident at rest and about 2.15 GiB peak during loading.

The live systemd service, measured idle after a dictation on 8 December 2026
before the unit was moved from the user manager to the system manager, used
409 MiB current and 412 MiB peak in its cgroup, 485 MB RSS and 472 MB PSS,
with 16 threads and no restarts. The harness figures above come from a
standalone process that only loads the model; the service also runs aiohttp
and its worker threads.

After the move the service was run as a system unit and the machine was
rebooted. It started automatically 63 s after boot and loaded the model in
1.37 s from a cold cache. The process used 486 MB RSS and 473 MB PSS: 152 MB
anonymous and 256 MB `shmem`. Its cgroup reported 1.09 GiB because about
930 MB was page cache for the model files, including 708 MB of
`inactive_file`; the kernel reclaims that cache under memory pressure. Two
live dictations completed normally.

## Word error rate

GigaAM v4 RNNT with the `e2e` head, 160, 320 and 640 ms context:

| Recording | 160 ms | 320 ms | 640 ms |
| --- | --- | --- | --- |
| `fleurs-21` | 5.56% | 0.00% | 0.00% |
| `fleurs-33` (concatenated) | 5.45% | 1.82% | 1.82% |
| `fleurs-cont-54` | 3.85% | 0.96% | 0.00% |
| `fleurs-repeat-60` | 5.77% | 2.88% | 2.88% |

The 640 ms context fixes the remaining error on `fleurs-cont-54` but not the
other recordings, and it adds latency. The 160 ms context is clearly worse
in WER on these controls. It is still the default for live dictation: the
same tests show that it displays a completed word about 0.15-0.2 s sooner
than 320 ms. Set `VOICE_RNNT_CONTEXT_MS=320` when accuracy matters more than
latency.

The PyTorch, ONNX and NumPy engines produce the same text for the same
context. The errors above are properties of the model and context, not of the
packet size: 80 ms and 100 ms packets produced identical transcripts.

## Speed

PyTorch streaming model on CPU, four threads, 100 ms packets:

| Context | RTF | First text (audio time) | Processing time | Drafts on `fleurs-21` |
| --- | --- | --- | --- | --- |
| 160 ms | 0.254 | 1.2 s | 0.30 s | 77 |
| 320 ms | 0.143 | 1.3 s | 0.21 s | 47 |
| 640 ms | 0.082 | 1.3 s | 0.13 s | 27 |

Hybrid ONNX engine with the OpenVINO encoder on the NPU, dense loop:

| Context | RTF | Encoder time per chunk |
| --- | --- | --- |
| 320 ms | 0.091 | about 25 ms |
| 640 ms | 0.051 | 26-27 ms |

The integrated GPU at 640 ms is slightly faster in wall time (RTF 0.041) but
uses more CPU and memory.

The torch-free engine with the int8 encoder at 160 ms context ran a dense
loop on `fleurs-21` with RTF 0.136 and 1.01 s of CPU time for 21.12 s of
audio. The PyTorch-based ONNX engine used RTF 0.155 and 1.33 s of CPU time
on the same run, with identical deltas.

## Torch-free engine

`rnnt_stream.py` computes the log-mel spectrogram with NumPy, keeps the
encoder and decoder state in NumPy arrays, runs the convolutional frontend
and the encoder through `OVSession`, and runs the decoder and joint heads in
onnxruntime. After loading and running it, neither `torch` nor `torchaudio`
appears in `sys.modules`.

The mel filters and the periodic Hann window match torchaudio within 1.4e-4.
The engine produced exactly the same deltas as the PyTorch-based ONNX engine
on all four controls at 160 ms (213, 331, 549 and 589 deltas) and on
`fleurs-21` at 320 and 640 ms. The memory saving comes from removing torch:
importing it alone costs about 200 MB resident, while the mel computation is
only a few hundredths of a millisecond per 100 ms packet.

An OpenVINO mel graph was also measured. A Gather plus MatMul graph with
dynamic length took 0.040-0.053 ms per packet and matched NumPy within
1e-5; NumPy takes 0.023-0.038 ms, and the convolutional frontend that
follows takes 0.31 ms. Merging mel into the frontend graph saved only 3-5%.
Both OpenVINO variants add conversion code and a graph without removing the
PyTorch dependency on their own, so NumPy is used.

A paced live WebSocket run at 160 ms produced 38 non-empty drafts and sent
`TranscriptEndpoint` 36 ms after the end of audio. The final text matched
the dense run.

A live WebSocket run at 320 ms produced 249 characters and 35 non-empty
drafts, with `TranscriptEndpoint` 40 ms after the end of audio. The final
text matched the dense benchmark. Four simultaneous three-second streams
completed without errors; the NPU encoder serializes work through its queue.

## NPU confirmation

The `npu_busy_time_us` counter grows only while the encoder runs:

- Paced run over 21.12 s: +2.048 s, 9.6% of the time at 700 MHz, while the
  service used 1.00 s of CPU, 4.7% of one core.
- Fast run: +1.166 s over 2.20 s, 52.9%, with the frequency rising to
  1566 MHz.

If the encoder ran on the CPU, the NPU counter would not move and CPU use
would be at the PyTorch fallback level, 0.66-0.69 of one core. The counter
confirms that the encoder runs on the NPU.

`NPU_TURBO` is accepted by the driver but has no measurable effect:
19.3 ms per step in both cases. DVFS already raises the frequency under
load. A lower nice value, a higher CPU weight and P-core affinity do not
make an idle machine faster; they protect the service from CPU contention.

## Rejected experiments

- 80 ms packets: the transcripts were identical to 100 ms and latency did
  not improve. Production stays at 100 ms.
- `VOICE_STT_INTERIM_HOLD=0.2`: the first draft still appeared at 1.324 s,
  non-empty updates rose from 35 to 42, and fragments such as `уме` and
  `пере` and tail rewrites returned. The hold setting controls only the
  display of the last word, not first-draft latency. The default 0.3 is
  kept.
- Full ONNX execution on CPU: identical text, but RTF 0.637, first text
  after 0.708 s, session load 2.7 s, peak RSS 2.42 GB, export 1.84 GiB.
  PyTorch was faster and smaller on CPU, so the hybrid NPU path is used
  instead.
- Static int8 quantization of the encoder: correct on CPU but incorrect on
  the Intel NPU driver available at the time. Weight-only int8 is the
  supported path; see `docs/models.md`.

## Alternative models

| Model | WER on the controls | First partial | RTF | Notes |
| --- | --- | --- | --- | --- |
| PengChengStarling Zipformer | 11.11%, 7.69%, 5.77%, 12.73% (the last is the concatenated recording) | 1.125 s | 0.064-0.067 | Uppercase Cyrillic only; no punctuation, Latin or digits |
| sherpa-onnx T-one CTC | 11.11%, 9.62%, 9.62% | 1.54 s | 0.083-0.089 | Lowercase only; no punctuation |
| T-one 0.1.0 with KenLM | 11.11%, 7.69%, 7.69% | 7.27 s | — | Phrase output after 600 ms silence; KenLM is 5.46 GB |
| Vosk / sherpa-onnx Zipformer2 | 11.11%, 11.54%, 14.42% | 0.76 s | about 0.05 | Lowercase only; no punctuation |

The Vosk result uses the `alphacep/vosk-model-small-streaming-ru` ONNX
Zipformer2 model through sherpa-onnx. There is no ready streaming Kaldi Vosk
model for Russian; the ONNX model does not run through the Vosk API.

All alternatives were rejected because they lack punctuation and case, which
makes their drafts unsuitable for direct insertion into a text field. T-one
with KenLM additionally produces phrase-level output and needs a very large
language model.

## Conclusion

GigaAM v4 RNNT with the `e2e` head and the torch-free hybrid engine is the
best trade-off for this gateway:

- 160 ms context: default for live dictation; about 0.15-0.2 s lower display
  latency than 320 ms, but noticeably worse WER on the controls.
- 320 ms context: accuracy-oriented setting, close to 640 ms in WER,
  1.5-1.8 times fewer draft updates than 160 ms, about 0.05 of one core in
  live dictation.
- 640 ms context: lowest RTF and half the encoder load of 320 ms, but rarer
  drafts and more latency.
- PyTorch CPU remains the fallback when ONNX or the NPU is unavailable; it
  costs 0.66-0.69 of one core.

Latency is set by the algorithm, not by the hardware: at the default, 160 ms
of future context plus a 160 ms chunk. The encoder step takes about 20-31 ms
per chunk depending on the context. Priorities and P-core affinity do not
speed up an idle
machine; they only protect the service from contention.
