# Benchmark tools

`rnnt_ws_test.py` streams a 16 kHz, mono, 16-bit PCM WAV file to the gateway
over the voice WebSocket and prints every interim update and the final text.
By default it sends 20 ms frames at real-time pace. `--fast` sends the file as
fast as the server accepts it.

```sh
python tools/bench/rnnt_ws_test.py audio.wav --out hypothesis.txt
```

`score.py` computes word error rate after lowercasing, replacing `ё` with `е`,
and removing punctuation:

```sh
python tools/bench/score.py tools/bench/reference.json fleurs-21 hypothesis.txt
```

The keys in `reference.json` match the four control recordings described in
`docs/benchmarks.md`.

## FLEURS attribution

The reference transcripts in `reference.json` come from the Russian split of
the FLEURS dataset:

- FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech,
  Conneau et al., 2022.
- Dataset: https://huggingface.co/datasets/google/fleurs
- License: Creative Commons Attribution 4.0 International (CC BY 4.0),
  https://creativecommons.org/licenses/by/4.0/

The transcripts are included only as reference text for measuring word error
rate. They are not part of the model and are not covered by this repository's
MIT license.
