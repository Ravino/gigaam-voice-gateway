#!/usr/bin/env python3
"""Weight-only compression of the streaming encoder with NNCF.

The released model already contains a compressed encoder. This script is for
reproducing it from the fp32 ONNX step or for trying another mode:

    pip install 'nncf>=2.14,<3' 'openvino>=2025.0,<2027'
    scripts/compress_encoder_int8.py \
        --input models/gigaam-v4-rnnt-onnx/v4_rnnt_dynamic_stream_step.onnx

The result is an OpenVINO IR pair, for example
v4_rnnt_dynamic_stream_step_int8w.xml and .bin. Point VOICE_RNNT_ONNX_STEP at
the XML file to load it.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(
            "models/gigaam-v4-rnnt-onnx/v4_rnnt_dynamic_stream_step.onnx"
        ),
        help="Input streaming step ONNX file",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output OpenVINO XML file (default: <input>_int8w.xml)",
    )
    parser.add_argument(
        "--mode",
        default="INT8_SYM",
        choices=("INT8_SYM", "INT8_ASYM", "INT4_SYM", "INT4_ASYM"),
        help="NNCF weight compression mode (default: INT8_SYM)",
    )
    parser.add_argument(
        "--group-size",
        type=int,
        default=0,
        help="Optional group size for grouped quantization",
    )
    parser.add_argument(
        "--context-ms",
        type=int,
        default=320,
        help="Future context used for the encoder frame count (default: 320)",
    )
    parser.add_argument(
        "--encoder-dim",
        type=int,
        default=768,
        help="Encoder feature dimension (default: 768)",
    )
    return parser.parse_args()


def main() -> None:
    import nncf
    import openvino as ov

    args = parse_args()
    if not args.input.is_file():
        raise SystemExit(f"input file not found: {args.input}")
    output = args.output or args.input.with_name(
        args.input.stem + "_int8w.xml"
    )

    mode = getattr(nncf.CompressWeightsMode, args.mode, None)
    if mode is None:
        raise SystemExit(f"unsupported NNCF mode: {args.mode}")

    started = time.time()
    model = ov.Core().read_model(str(args.input))
    input_names = {port.get_any_name() for port in model.inputs}
    if "features" in input_names:
        frames = max(1, args.context_ms // 40)
        model.reshape({"features": [1, frames, args.encoder_dim]})

    kwargs = {}
    if args.group_size:
        kwargs["group_size"] = args.group_size
    compressed = nncf.compress_weights(model, mode=mode, **kwargs)
    ov.save_model(compressed, str(output), compress_to_fp16=False)

    binary = output.with_suffix(".bin")
    total = sum(path.stat().st_size for path in (output, binary))
    print(f"wrote {output} and {binary} ({total / 1e6:.1f} MB)")
    print(f"elapsed: {time.time() - started:.1f} s")


if __name__ == "__main__":
    main()
