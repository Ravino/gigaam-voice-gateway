#!/usr/bin/env python3
"""Export the GigaAM v4 RNNT streaming ONNX bundle.

Install the export dependencies first:

    pip install 'gigaam>=1.0.0,<2' 'torch>=2.6,<3' 'torchaudio>=2.6,<3'

By default the script loads the public v4_rnnt checkpoint through gigaam and
writes the same file layout that the gateway expects:

    models/gigaam-v4-rnnt-onnx/
        v4_rnnt_dynamic.streaming.json
        v4_rnnt_dynamic.yaml
        v4_rnnt_dynamic_e2e_decoder.onnx
        v4_rnnt_dynamic_e2e_joint.onnx
        v4_rnnt_dynamic_e2e_tokenizer.model
        v4_rnnt_dynamic_stream_frontend.onnx
        v4_rnnt_dynamic_stream_step.onnx

The released int8w encoder is produced from v4_rnnt_dynamic_stream_step.onnx
with scripts/compress_encoder_int8.py.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import gigaam


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        default="v4_rnnt",
        help="Model name or path to a checkpoint (default: v4_rnnt)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("models/gigaam-v4-rnnt-onnx"),
        help="Output directory (default: models/gigaam-v4-rnnt-onnx)",
    )
    parser.add_argument(
        "--context-ms",
        type=int,
        default=320,
        choices=(160, 320, 640),
        help="Future context in milliseconds (default: 320)",
    )
    parser.add_argument(
        "--download-root",
        type=Path,
        default=None,
        help="Directory for downloaded checkpoints (default: gigaam cache)",
    )
    parser.add_argument(
        "--static-context",
        action="store_true",
        help="Export a fixed context instead of a dynamic-context graph",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    load_kwargs = {}
    if args.download_root is not None:
        load_kwargs["download_root"] = str(args.download_root)

    stream = gigaam.load_model(
        args.model,
        streaming=True,
        future_context_ms=args.context_ms,
        **load_kwargs,
    )
    prefix = stream.to_onnx(
        str(args.output),
        dynamic_context=not args.static_context,
    )
    print(f"exported {prefix} to {args.output}")
    print("next: scripts/compress_encoder_int8.py --input "
          f"{args.output}/{prefix}_stream_step.onnx")


if __name__ == "__main__":
    main()
