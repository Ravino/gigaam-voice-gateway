# Contributing

Issues and pull requests are welcome.

## Before opening a pull request

- Check that the change does not include model weights, credentials, tokens,
  audio recordings or personal paths.
- Keep the listener on loopback in examples.
- Run the checks below.
- Describe what changed and why. For a behavior change, include the command
  or protocol exchange used to test it.

## Development environment

```sh
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -e '.[dev]'
```

The tests do not load a model and do not need the model release:

```sh
.venv/bin/ruff check .
.venv/bin/python -m unittest tests.test_server -v
```

Continuous integration runs the same commands on Python 3.10 and 3.13.

For changes to the RNNT or OpenVINO path, also run the gateway with a model and
send at least one recording through `tools/bench/rnnt_ws_test.py`. State in
the pull request whether the test used the NPU, the GPU or the CPU.

## Code style

- Python 3.10 or newer.
- Keep the existing module layout: `server.py` and `ov_session.py` are
  installed as top-level modules.
- Prefer small, focused functions and explicit error messages.
- Add a test when changing request parsing, text stabilization or protocol
  behavior.
- Do not commit generated ONNX or OpenVINO files.

## Licensing

By submitting a contribution, you agree that it is licensed under the MIT
license of this repository. Do not submit code or model files that you cannot
redistribute under compatible terms. New third-party material must be added
to `THIRD_PARTY_LICENSES.md` with its license and attribution.

## Security

Do not report vulnerabilities in a public issue. Follow `SECURITY.md`.
