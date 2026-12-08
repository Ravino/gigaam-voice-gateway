# Third-party licenses

This repository contains the gateway code, benchmark tools and reference
transcripts. It does not contain model weights in git. The `models-v1`
release distributes model files prepared from GigaAM v4.

## GigaAM v4

The GigaAM v4 code, the RNNT checkpoint and the tokenizers are MIT-licensed:

- Copyright (c) 2026 Giga
- Source: https://github.com/salute-developers/GigaAM
- Weights: https://huggingface.co/ai-sage/GigaAM-v4
- License: MIT

The ONNX export, the weight-only int8 OpenVINO IR and the other files in the
`models-v1` release are derived from those weights and are distributed under
the same MIT license. The full MIT text is reproduced below.

```text
MIT License

Copyright (c) 2026 Giga

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## FLEURS reference transcripts

`tools/bench/reference.json` contains four Russian reference transcripts from
the FLEURS dataset:

- FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech,
  Conneau et al., 2022, Google Research.
- Dataset: https://huggingface.co/datasets/google/fleurs
- License: Creative Commons Attribution 4.0 International (CC BY 4.0),
  https://creativecommons.org/licenses/by/4.0/

The transcripts are included only as reference text for word error rate
scoring. They are not part of the model and are not covered by this
repository's MIT license.

## Direct runtime dependencies

The gateway imports or installs the following projects. Each project keeps
its own license; the list is informative and does not replace the license
files shipped with the packages.

| Project | License | Link |
| --- | --- | --- |
| aiohttp | Apache-2.0 AND MIT | https://github.com/aio-libs/aiohttp |
| NumPy | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | https://github.com/numpy/numpy |
| gigaam | MIT | https://github.com/salute-developers/GigaAM |
| onnxruntime | MIT | https://github.com/microsoft/onnxruntime |
| OpenVINO | Apache-2.0 | https://github.com/openvinotoolkit/openvino |
| PyTorch | BSD-3-Clause | https://github.com/pytorch/pytorch |
| torchaudio | BSD-2-Clause | https://github.com/pytorch/audio |
| SentencePiece | Apache-2.0 | https://github.com/google/sentencepiece |
| soundfile | BSD-3-Clause | https://github.com/bastibe/python-soundfile |
| NNCF | Apache-2.0 | https://github.com/openvinotoolkit/nncf |
| faster-whisper | MIT | https://github.com/SYSTRAN/faster-whisper |

Transitive dependencies installed by these projects are covered by their own
licenses. When redistributing a built environment or a container image,
include the license files of all installed packages.
