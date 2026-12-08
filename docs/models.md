# Model files

The gateway does not keep model weights in git. The `models-v1` release
contains the GigaAM v4 RNNT checkpoint and the ONNX/OpenVINO bundle that was
prepared for this gateway. The weights are MIT-licensed; see
`THIRD_PARTY_LICENSES.md`.

## Release layout

The download script places the assets in two directories:

```text
models/
├── SHA256SUMS
├── gigaam-v4-rnnt/
│   ├── v4_rnnt.ckpt
│   ├── v4_rnnt_e2e_tokenizer.model
│   └── v4_rnnt_raw_tokenizer.model
└── gigaam-v4-rnnt-onnx/
    ├── v4_rnnt_dynamic.streaming.json
    ├── v4_rnnt_dynamic.yaml
    ├── v4_rnnt_dynamic_e2e_decoder.onnx
    ├── v4_rnnt_dynamic_e2e_joint.onnx
    ├── v4_rnnt_dynamic_e2e_tokenizer.model
    ├── v4_rnnt_dynamic_stream_frontend.onnx
    ├── v4_rnnt_dynamic_stream_step_int8w.bin
    └── v4_rnnt_dynamic_stream_step_int8w.xml
```

`v4_rnnt.ckpt` is the PyTorch checkpoint used by the CPU fallback and by the
ONNX export. The ONNX directory holds the streaming bundle. The encoder in
that bundle is the weight-only int8 OpenVINO IR
`v4_rnnt_dynamic_stream_step_int8w.xml`; its `.bin` file contains the weights.
The frontend, decoder and joint graphs stay in ONNX and run in OpenVINO or
onnxruntime.

The full-precision `v4_rnnt_dynamic_stream_step.onnx` is not shipped because
it is 948 MB and is not needed at runtime. `scripts/export_onnx.py` recreates
it from the checkpoint, and `scripts/compress_encoder_int8.py` recreates the
int8 IR.

## Download and verification

```sh
scripts/download_models.sh
```

The script downloads the `models-v1` assets with `curl`, skips files that
already exist, and verifies every file against the release `SHA256SUMS`. Set
`GIGAAM_GATEWAY_REPO` to use a fork, and pass a different tag or destination
as the first and second arguments.

The gateway points at the int8 encoder through:

```sh
VOICE_RNNT_ONNX_STEP=./models/gigaam-v4-rnnt-onnx/v4_rnnt_dynamic_stream_step_int8w.xml
```

If the variable is unset, the server looks for
`<prefix>_stream_step.onnx` in the same directory. That is why the full
precision file is optional.

## Sizes and measured resources

- Checkpoint: 486,368,170 bytes, about 464 MiB, about 239.45 million
  parameters.
- Int8 encoder XML and BIN: 4,561,432 + 238,020,589 bytes.
- Frontend ONNX: 3,228,802 bytes.
- Decoder ONNX: 4,599,970 bytes.
- Joint ONNX: 2,712,938 bytes.
- Streaming manifest: 6,328 bytes.
- ONNX config: 1,809 bytes.
- ONNX tokenizer: 14,686 bytes.

With the int8 encoder, the production service measured about 906 MB peak
virtual memory and about 697 MB resident memory after loading. The earlier
fp16 encoder path peaked at about 2.15 GiB. Loading the int8 model is also
faster. These numbers depend on the OpenVINO version, the driver and the
device.

## Exporting from the checkpoint

The export needs `gigaam`, PyTorch and torchaudio:

```sh
python -m pip install 'gigaam>=1.0.0,<2' 'torch>=2.6,<3' 'torchaudio>=2.6,<3'
python scripts/export_onnx.py --model models/gigaam-v4-rnnt/v4_rnnt.ckpt
```

The default output is `models/gigaam-v4-rnnt-onnx/`, context 320 ms, dynamic
context. The script prints the generated prefix. For a local checkpoint the
loader reads the configuration stored in the checkpoint. The public
`gigaam` loader can also download the checkpoint and tokenizers into its own
cache if `--model v4_rnnt` is used without a path.

The exported encoder is fp32 ONNX. To reproduce the released IR:

```sh
python -m pip install 'nncf>=2.14,<3' 'openvino>=2025.0,<2027'
python scripts/compress_encoder_int8.py \
    --input models/gigaam-v4-rnnt-onnx/v4_rnnt_dynamic_stream_step.onnx
```

The script reshapes the encoder input to `[1, 8, 768]` for the default 320 ms
context, applies NNCF weight-only symmetric int8 compression and saves the
OpenVINO IR with `compress_to_fp16=False`. For another context, pass
`--context-ms` and, if needed, `--encoder-dim`. The released bundle uses
`INT8_SYM`; the script also accepts `INT8_ASYM`, `INT4_SYM` and `INT4_ASYM`.

## Hardware notes

The tested OpenVINO configuration is 2026.4.1 on an Intel NPU. The server
tries the configured device first, then `GPU.0`, then `CPU`. The encoder runs
on the NPU; the frontend is compiled for CPU; decoder and joint run in
onnxruntime CPU. If the NPU is unavailable, the same bundle works on the
integrated GPU or CPU, subject to the expected performance difference.

Static int8 quantization of the encoder was tested separately and produced
incorrect results on the Intel NPU driver available at the time. The
weight-only int8 path above is the supported one.
