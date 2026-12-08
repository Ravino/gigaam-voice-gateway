"""Streaming GigaAM v4 RNNT without PyTorch.

The mel spectrogram is computed with NumPy, the convolutional frontend and
the encoder run in OpenVINO, and the small decoder and joint heads run in
onnxruntime. Encoder and decoder state are plain NumPy arrays, so importing
this module does not load torch or torchaudio.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from sentencepiece import SentencePieceProcessor

from ov_session import OVSession

SAMPLE_RATE = 16000
N_MELS = 64
N_FFT = 320
HOP = 160
CLAMP_MIN = 1e-9
CLAMP_MAX = 1e9
FRAME_SHIFT_MS = 40
SUBSAMPLING = 4
ENCODER_DIM = 768
PRED_HIDDEN = 320
MAX_SYMBOLS_PER_STEP = 10
JOINT_WINDOW = 8


def _linspace(start: float, stop: float, num: int) -> np.ndarray:
    """Match the float32 rounding of torch.linspace used for mel filters."""
    start, stop = float(np.float32(start)), float(np.float32(stop))
    if num <= 1:
        return np.linspace(start, stop, num, dtype=np.float32)
    step = float(np.float32((stop - start) / (num - 1)))
    indices = np.arange(num, dtype=np.float64)
    left = start + step * indices
    right = stop - step * (num - indices - 1)
    return np.where(indices < num // 2, left, right).astype(np.float32)


def _mel_filters() -> np.ndarray:
    """HTK mel filters with f_min=0 and f_max=8000, as in the GigaAM config."""
    n_freqs = N_FFT // 2 + 1
    all_freqs = _linspace(0, SAMPLE_RATE // 2, n_freqs)
    m_min = 2595 * np.log10(1.0 + 0.0 / 700.0)
    m_max = 2595 * np.log10(1.0 + 8000.0 / 700.0)
    m_pts = 700 * (
        np.pow(10.0, _linspace(float(m_min), float(m_max), N_MELS + 2) / 2595.0)
        - 1.0
    )
    up = (all_freqs[:, None] - m_pts[:-2]) / (m_pts[1:-1] - m_pts[:-2])
    down = (m_pts[2:] - all_freqs[:, None]) / (m_pts[2:] - m_pts[1:-1])
    return np.maximum(0.0, np.minimum(up, down)).astype(np.float32)


class LogMel:
    """The GigaAM v4 log-mel frontend on NumPy."""

    def __init__(self) -> None:
        self.fbanks = _mel_filters()
        self.window = np.hanning(N_FFT + 1)[:-1].astype(np.float32)

    def __call__(self, audio: np.ndarray) -> np.ndarray:
        if audio.size < N_FFT:
            audio = np.pad(audio, (0, N_FFT - audio.size))
        frames = np.lib.stride_tricks.sliding_window_view(
            audio[None, :], N_FFT, axis=1
        )[:, ::HOP]
        spectrum = (
            np.abs(np.fft.rfft(frames * self.window, N_FFT)).astype(np.float32)
            ** 2
        )
        mel = np.matmul(spectrum, self.fbanks)
        features = np.log(np.clip(mel, CLAMP_MIN, CLAMP_MAX))
        return features.transpose(0, 2, 1).astype(np.float32)


@dataclass
class EncoderState:
    pending: np.ndarray | None = None
    position: int = 0
    valid: int = 0
    caches: list[np.ndarray] = field(default_factory=list)
    frontend: list[np.ndarray] = field(default_factory=list)


@dataclass
class DecoderState:
    previous: int | None = None
    hidden: tuple[np.ndarray, np.ndarray] | None = None
    frame_offset: int = 0
    tokens: list[int] = field(default_factory=list)
    frames: list[int] = field(default_factory=list)
    published: str = ""
    prediction: np.ndarray | None = None
    prediction_hidden: tuple[np.ndarray, np.ndarray] | None = None


def _zeros(spec: list[dict[str, Any]]) -> list[np.ndarray]:
    return [
        np.zeros(tuple(item["shape"]), dtype=item["dtype"]) for item in spec
    ]


class RNNTEngine:
    """Shared OpenVINO and onnxruntime sessions for all streams."""

    def __init__(
        self,
        onnx_dir: Path,
        prefix: str,
        context_ms: int,
        device: str,
        threads: int = 1,
        step_path: Path | None = None,
    ) -> None:
        import omegaconf
        import onnxruntime as rt

        if context_ms not in (160, 320, 640):
            raise ValueError(
                "future context must be 160, 320 or 640 ms, "
                f"got {context_ms}"
            )
        manifest_path = onnx_dir / f"{prefix}.streaming.json"
        cfg_path = onnx_dir / f"{prefix}.yaml"
        for path in (manifest_path, cfg_path):
            if not path.is_file():
                raise FileNotFoundError(f"missing model file: {path}")

        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.cfg = omegaconf.OmegaConf.load(cfg_path)
        self.context_ms = context_ms
        self.chunk = context_ms // FRAME_SHIFT_MS
        self.size = SUBSAMPLING * self.chunk
        self.mel = LogMel()

        tokenizer_name = Path(
            str(self.cfg.decodings.e2e.model_path)
        ).name
        self.tokenizer = SentencePieceProcessor()
        self.tokenizer.load(str(onnx_dir / tokenizer_name))
        self.blank_id = self.tokenizer.get_piece_size()
        self.max_symbols = int(
            self.cfg.decodings.e2e.get(
                "max_symbols_per_step", MAX_SYMBOLS_PER_STEP
            )
        )

        self.frontend = OVSession(
            onnx_dir / f"{prefix}_stream_frontend.onnx",
            device="CPU",
            shapes={"features": [1, N_MELS, self.size]},
        )

        self.encoder = None
        self.device = ""
        candidates: list[str] = []
        for candidate in (device, "GPU.0", "CPU"):
            if candidate and candidate.upper() not in {
                item.upper() for item in candidates
            }:
                candidates.append(candidate)
        step_path = step_path or onnx_dir / f"{prefix}_stream_step.onnx"
        if not step_path.is_file():
            raise FileNotFoundError(f"missing model file: {step_path}")
        for candidate in candidates:
            try:
                self.encoder = OVSession(
                    step_path,
                    device=candidate,
                    shapes={"features": [1, self.chunk, ENCODER_DIM]},
                    fix_cache_valid=True,
                )
                self.device = candidate
                break
            except Exception:
                continue
        if self.encoder is None:
            raise RuntimeError("could not compile the OpenVINO encoder")

        options = rt.SessionOptions()
        options.intra_op_num_threads = max(1, threads)
        options.inter_op_num_threads = 1
        options.add_session_config_entry(
            "session.intra_op.allow_spinning", "0"
        )
        options.add_session_config_entry(
            "session.inter_op.allow_spinning", "0"
        )
        options.log_severity_level = 3

        def session(name: str) -> Any:
            return rt.InferenceSession(
                str(onnx_dir / f"{prefix}_{name}.onnx"),
                providers=["CPUExecutionProvider"],
                sess_options=options,
            )

        self.decoder = session("e2e_decoder")
        self.joint = session("e2e_joint")
        self.frontend_spec = self.manifest["frontend"]["states"]
        self.cache_spec = self.manifest["states"]

    def create_stream(self) -> RNNTStream:
        return RNNTStream(self)


class RNNTStream:
    """One independent encoder and decoder state."""

    def __init__(self, engine: RNNTEngine) -> None:
        self.engine = engine
        self.reset_state()

    def reset_state(self) -> None:
        self.encoder_state = EncoderState()
        self.decoder_state = DecoderState()
        self._wave = np.empty(0, dtype=np.float32)
        self._samples = 0
        self._finished = False

    @property
    def future_context_ms(self) -> int:
        return self.engine.context_ms

    def _packet_features(self, waveform: np.ndarray) -> np.ndarray:
        self._samples += int(waveform.size)
        self._wave = (
            waveform
            if self._wave.size == 0
            else np.concatenate((self._wave, waveform))
        )
        frames = max(0, (self._wave.size - N_FFT) // HOP + 1)
        if not frames:
            return np.empty((1, N_MELS, 0), dtype=np.float32)
        count = (frames - 1) * HOP + N_FFT
        features = self.engine.mel(self._wave[:count])
        self._wave = self._wave[frames * HOP :].copy()
        return features

    def _encode(self, features: np.ndarray, final: bool) -> np.ndarray:
        engine = self.engine
        state = self.encoder_state
        pending = (
            features
            if state.pending is None
            else np.concatenate((state.pending, features), axis=2)
        )
        total = pending.shape[2]
        count = total if final else (total // engine.size * engine.size)
        ready = pending[:, :, :count]
        state.pending = pending[:, :, count:].copy()
        if not count:
            return np.empty((1, ENCODER_DIM, 0), dtype=np.float32)

        physical = (count + engine.size - 1) // engine.size * engine.size
        mel = (
            ready
            if physical == count
            else np.pad(ready, ((0, 0), (0, 0), (0, physical - count)))
        )
        front = state.frontend or _zeros(engine.frontend_spec)
        feeds: dict[str, np.ndarray] = {
            "features": mel,
            "feature_lengths": np.array([count], dtype=np.int64),
        }
        for index, value in enumerate(front):
            feeds[f"front_{index}"] = value
        pre_encoded, valid, *next_front = engine.frontend.run(None, feeds)

        caches = state.caches or _zeros(engine.cache_spec)
        feeds = {
            "features": pre_encoded,
            "feature_lengths": valid,
            "context_frames": np.array([engine.chunk], dtype=np.int64),
            "position": np.array([state.position], dtype=np.int64),
            "cache_valid": np.array([state.valid], dtype=np.int64),
        }
        for index, value in enumerate(caches):
            feeds[f"cache_{index}"] = value
        encoded, encoded_len, position, cache_valid, *next_caches = (
            engine.encoder.run(None, feeds)
        )

        state.frontend = [value.copy() for value in next_front]
        state.caches = [
            value.astype(spec["dtype"], copy=True)
            for value, spec in zip(next_caches, engine.cache_spec, strict=False)
        ]
        state.position = int(position[0])
        state.valid = int(cache_valid[0])
        return np.ascontiguousarray(encoded[:, :, : int(encoded_len[0])])

    def _predict(
        self,
        label: np.ndarray,
        hidden: tuple[np.ndarray, np.ndarray] | None,
    ) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
        if hidden is None:
            hidden = (
                np.zeros((1, 1, PRED_HIDDEN), dtype=np.float32),
                np.zeros((1, 1, PRED_HIDDEN), dtype=np.float32),
            )
        decoded, h, c = self.engine.decoder.run(
            None, {"x": label, "hi": hidden[0], "ci": hidden[1]}
        )
        return decoded, (h, c)

    def _decode(self, encoded: np.ndarray) -> None:
        state = self.decoder_state
        x = encoded[0].T
        limit = int(x.shape[0])
        if limit <= 0:
            return

        positions = 0
        repeats = 0
        active = True

        while active and self.engine.max_symbols > 0:
            if state.prediction is None:
                if state.previous is None:
                    label = np.array(
                        [[self.engine.blank_id]], dtype=np.int64
                    )
                    hidden = None
                else:
                    label = np.array([[state.previous]], dtype=np.int64)
                    hidden = state.hidden
                prediction, prediction_hidden = self._predict(label, hidden)
                state.prediction = prediction
                state.prediction_hidden = prediction_hidden

            start = positions
            frames = np.minimum(
                start + np.arange(JOINT_WINDOW), limit - 1
            ).astype(np.int64)
            features = x[frames][None, :, :]
            joint = self.engine.joint.run(
                None,
                {
                    "enc": np.ascontiguousarray(features.transpose(0, 2, 1)),
                    "dec": np.ascontiguousarray(
                        state.prediction.transpose(0, 2, 1)
                    ),
                },
            )[0]
            labels = joint[0, :, 0, :].argmax(axis=-1)
            count = min(JOINT_WINDOW, limit - positions)
            delta = None
            for index in range(count):
                if int(labels[index]) != self.engine.blank_id:
                    delta = index
                    break
            if delta is None:
                positions += count
                repeats = 0
                active = positions < limit
                continue

            positions += delta
            repeats = 1 if delta == 0 else repeats + 1
            token = int(labels[delta])
            state.tokens.append(token)
            state.frames.append(state.frame_offset + positions)
            state.previous = token
            state.hidden = state.prediction_hidden
            state.prediction = None
            state.prediction_hidden = None
            if repeats >= self.engine.max_symbols:
                positions += 1
                repeats = 0
            active = positions < limit

        state.frame_offset += limit

    def _publish(self, final: bool) -> str:
        state = self.decoder_state
        text = self.engine.tokenizer.decode(state.tokens)
        if not final:
            text = text.rstrip("�")
        delta = text[len(state.published) :]
        state.published = text
        if final:
            self._finished = True
        return delta

    def transcribe_partial(
        self, waveform: np.ndarray, final: bool = False
    ) -> str:
        if self._finished:
            return ""
        features = self._packet_features(
            np.asarray(waveform, dtype=np.float32)
        )
        encoded = self._encode(features, final)
        if encoded.shape[2]:
            self._decode(encoded)
        return self._publish(final)

    def flush(self) -> str:
        return self.transcribe_partial(
            np.empty(0, dtype=np.float32), final=True
        )


class GigaAMRNNTNumpyModel:
    """Gateway model with a PyTorch-free streaming path."""

    SAMPLE_RATE = SAMPLE_RATE

    def __init__(
        self,
        onnx_dir: Path,
        prefix: str,
        context_ms: int,
        device: str,
        threads: int,
        packet_ms: int = 100,
        packet_bytes: int = 640,
        step_path: Path | None = None,
    ) -> None:
        self.engine = RNNTEngine(
            onnx_dir,
            prefix,
            context_ms,
            device,
            threads,
            step_path,
        )
        self.engine_name = (
            f":numpy-{self.engine.device.lower().replace('.', '')}"
        )
        self.device = self.engine.device
        packet_ms = max(20, packet_ms)
        self.packet_bytes = max(
            packet_bytes,
            int(self.SAMPLE_RATE * packet_ms / 1000) * 2,
        )
        self.packet_bytes -= self.packet_bytes % 2

    def create_stream(self, language: str | None = None) -> RNNTStream:
        return self.engine.create_stream()

    def feed(self, stream: RNNTStream, pcm: bytes) -> str:
        if len(pcm) % 2:
            pcm = pcm[:-1]
        if not pcm:
            return ""
        audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        return stream.transcribe_partial(audio)

    def flush(self, stream: RNNTStream) -> str:
        return stream.flush()

    def transcribe(self, pcm: bytes, language: str | None = None) -> str:
        stream = self.create_stream()
        parts: list[str] = []
        for offset in range(0, len(pcm), self.packet_bytes):
            parts.append(
                self.feed(stream, pcm[offset : offset + self.packet_bytes])
            )
        parts.append(self.flush(stream))
        return "".join(parts).strip()
