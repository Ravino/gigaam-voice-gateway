#!/usr/bin/env python3
"""Local streaming speech recognition gateway.

One process serves one loopback port (127.0.0.1:8788 by default):

  * WS    /api/ws/speech_to_text/voice_stream
          — streaming speech recognition. The default backend is GigaAM v4
          RNNT with the e2e head, using ONNX and OpenVINO; GigaAM v4 CTC and
          faster-whisper are available as fallbacks;
  * HTTP  /health
          — loaded model state.

Audio is not written to disk and is not logged. The server binds to
localhost only.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any

import aiohttp
from aiohttp import web

# libgomp по умолчанию крутит рабочие потоки OpenMP в ожидании следующей
# параллельной секции. При диктовке пакеты приходят раз в 100 мс, и это
# ожидание сжигает больше CPU, чем само распознавание. Пусть потоки спят.
os.environ.setdefault("OMP_WAIT_POLICY", "passive")
os.environ.setdefault("GOMP_SPINCOUNT", "0")

LOG = logging.getLogger("gigaam-voice-gateway")


def env(name: str, default: str | None = None) -> str | None:
    """Read VOICE_<name> from the environment."""
    value = os.environ.get("VOICE_" + name)
    if value is not None:
        return value
    return default


HOST = env("GATEWAY_HOST", "127.0.0.1")
PORT = int(env("GATEWAY_PORT", "8788"))

STT_BACKEND = env("STT_BACKEND", "gigaam-rnnt").strip().lower()
RNNT_BACKENDS = frozenset({"gigaam-rnnt", "rnnt", "gigaam_rnnt"})
STT_MODEL_NAME = env("STT_MODEL") or (
    "gigaam-v4-ctc"
    if STT_BACKEND == "gigaam"
    else "gigaam-v4-rnnt"
    if STT_BACKEND in RNNT_BACKENDS
    else "small"
)
STT_DEVICE = env("STT_DEVICE", "cpu")
STT_COMPUTE_TYPE = env("STT_COMPUTE_TYPE", "int8")
STT_CPU_THREADS = int(env("STT_CPU_THREADS", "4"))
STT_DEFAULT_LANGUAGE = env("STT_LANGUAGE", "ru")
STT_BEAM_SIZE = int(env("STT_BEAM_SIZE", "5"))
STT_TIMEOUT = float(env("STT_TIMEOUT", "4.5"))
STT_DOWNLOAD_ROOT = env("STT_DOWNLOAD_ROOT") or None
STT_MAX_CONCURRENCY = int(env("STT_MAX_CONCURRENCY", "2"))

# Промежуточное распознавание во время диктовки. GigaAM не умеет потоковое
# распознавание, поэтому накопленное аудио периодически распознаётся заново.
# Качество GigaAM заметно падает на записях длиннее примерно 16 секунд,
# поэтому буфер делится на сегменты: по паузе в речи или принудительно после
# STT_INTERIM_WINDOW секунд. Срез по паузе ставится в начало тишины, поэтому
# последнее слово не обрезается. Новый сегмент начинается с перекрытием
# STT_INTERIM_PREROLL секунд: модель получает левый контекст, а повтор уже
# зафиксированных слов убирает merge_voice_text. При принудительном срезе
# посреди речи перекрытие увеличивается до STT_INTERIM_FORCED_PREROLL секунд.
# Распознанные сегменты фиксируются, а черновик показывает их вместе с
# текущим сегментом.
STT_INTERIM_ENABLED = env("STT_INTERIM", "1").strip().lower() not in (
    "0",
    "false",
    "no",
    "off",
    "",
)
STT_INTERIM_INTERVAL = float(env("STT_INTERIM_INTERVAL", "0.5"))
STT_INTERIM_MIN_AUDIO = float(env("STT_INTERIM_MIN_AUDIO", "0.6"))
STT_INTERIM_TIMEOUT = float(env("STT_INTERIM_TIMEOUT", "2.0"))
STT_INTERIM_WINDOW = float(env("STT_INTERIM_WINDOW", "15.0"))
STT_INTERIM_MIN_SEGMENT = float(
    env("STT_INTERIM_MIN_SEGMENT", "4.0")
)
STT_INTERIM_PAUSE = float(env("STT_INTERIM_PAUSE", "0.8"))
STT_INTERIM_SPLIT_SEARCH = float(
    env("STT_INTERIM_SPLIT_SEARCH", "2.0")
)
STT_INTERIM_PREROLL = float(env("STT_INTERIM_PREROLL", "1.5"))
STT_INTERIM_FORCED_PREROLL = float(
    env("STT_INTERIM_FORCED_PREROLL", "2.0")
)
STT_INTERIM_TAIL = float(env("STT_INTERIM_TAIL", "0.3"))
# Сколько секунд последнее слово должно оставаться неизменным, прежде чем
# показать его без завершающего пробела. На паузе RNNT не выдаёт пробел, и
# без этого последнее слово фразы ждало бы возобновления речи.
STT_INTERIM_HOLD = float(env("STT_INTERIM_HOLD", "0.3"))
REPO_ROOT = Path(__file__).resolve().parent
MODEL_ROOT = Path(env("MODEL_DIR", str(REPO_ROOT / "models")))
GIGAAM_MODEL_DIR = Path(
    env("GIGAAM_MODEL_DIR", str(MODEL_ROOT / "gigaam-v4-ctc"))
)
GIGAAM_MODEL_FILE = env("GIGAAM_MODEL_FILE", "v4_ctc.int8.onnx")
GIGAAM_HEAD = env("GIGAAM_HEAD", "e2e").strip().lower()
GIGAAM_RNNT_DIR = Path(
    env("GIGAAM_RNNT_DIR", str(MODEL_ROOT / "gigaam-v4-rnnt"))
)
GIGAAM_RNNT_MODEL_FILE = env("GIGAAM_RNNT_MODEL_FILE", "v4_rnnt.ckpt")
STT_RNNT_CONTEXT_MS = int(env("RNNT_CONTEXT_MS", "160"))
STT_RNNT_PACKET_MS = int(env("RNNT_PACKET_MS", "100"))
STT_RNNT_LANGUAGE = env("RNNT_LANGUAGE") or None
# Движок RNNT: auto — сначала путь без PyTorch, затем OpenVINO-энкодер с
# PyTorch, если тот не поднялся, и в конце исходный PyTorch на CPU;
# numpy, onnx или torch — принудительный выбор.
STT_RNNT_ENGINE = env("RNNT_ENGINE", "auto").strip().lower()
GIGAAM_RNNT_ONNX_DIR = Path(
    env(
        "GIGAAM_RNNT_ONNX_DIR",
        str(MODEL_ROOT / "gigaam-v4-rnnt-onnx"),
    )
)
STT_RNNT_ONNX_PREFIX = env("RNNT_ONNX_PREFIX", "v4_rnnt_dynamic")
STT_RNNT_ONNX_DEVICE = env("RNNT_ONNX_DEVICE", "NPU")

VOICE_WS_PATH = "/api/ws/speech_to_text/voice_stream"

SUPPORTED_LANGUAGES = frozenset(
    "en es fr ja de pt it ko hi id ru pl tr nl uk el cs da sv no".split()
)
LANGUAGE_ALIASES = {
    "russian": "ru",
    "русский": "ru",
    "english": "en",
    "spanish": "es",
    "french": "fr",
    "german": "de",
    "japanese": "ja",
    "korean": "ko",
    "italian": "it",
    "portuguese": "pt",
    "polish": "pl",
    "ukrainian": "uk",
    "turkish": "tr",
    "dutch": "nl",
    "czech": "cs",
    "danish": "da",
    "swedish": "sv",
    "norwegian": "no",
}

_state: dict[str, Any] = {
    "model": None,
    "model_name": None,
    "model_error": None,
    "stt_sem": None,
}


class ConfigError(RuntimeError):
    """Ошибка конфигурации шлюза."""


class GigaAMModel:
    """GigaAM v4 CTC: лог-мел-спектрограмма на NumPy, инференс в onnxruntime."""

    SAMPLE_RATE = 16000
    N_MELS = 64
    N_FFT = 320
    HOP = 160
    CLAMP_MIN = 1e-9
    CLAMP_MAX = 1e9

    def __init__(
        self,
        model_path: Path,
        vocab_path: Path,
        head: str,
        threads: int,
    ) -> None:
        import numpy as np
        import onnxruntime as rt

        if head not in ("raw", "e2e"):
            raise ValueError(f"неизвестная голова GigaAM: {head!r}")

        self.head = head
        self._np = np
        self._fbanks = self._make_fbanks(np)
        self._window = np.hanning(self.N_FFT + 1)[:-1].astype(np.float32)
        self._vocab, self._blank = self._load_vocab(vocab_path)

        options = rt.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.graph_optimization_level = rt.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._session = rt.InferenceSession(
            str(model_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )

    @staticmethod
    def _linspace(np: Any, start: float, stop: float, num: int) -> Any:
        start, stop = float(np.float32(start)), float(np.float32(stop))
        if num <= 1:
            return np.linspace(start, stop, num, dtype=np.float32)
        step = float(np.float32((stop - start) / (num - 1)))
        indices = np.arange(num, dtype=np.float64)
        left = start + step * indices
        right = stop - step * (num - indices - 1)
        return np.where(indices < num // 2, left, right).astype(np.float32)

    @classmethod
    def _make_fbanks(cls, np: Any) -> Any:
        """Мел-фильтры GigaAM v4 (HTK, f_min=0, f_max=8000)."""
        n_freqs = cls.N_FFT // 2 + 1
        all_freqs = cls._linspace(np, 0, cls.SAMPLE_RATE // 2, n_freqs)
        m_min = 2595 * np.log10(1.0 + 0.0 / 700.0)
        m_max = 2595 * np.log10(1.0 + 8000.0 / 700.0)
        m_pts = 700 * (
            np.pow(10.0, cls._linspace(np, float(m_min), float(m_max), cls.N_MELS + 2) / 2595.0)
            - 1.0
        )
        up = (all_freqs[:, None] - m_pts[:-2]) / (m_pts[1:-1] - m_pts[:-2])
        down = (m_pts[2:] - all_freqs[:, None]) / (m_pts[2:] - m_pts[1:-1])
        return np.maximum(0.0, np.minimum(up, down)).astype(np.float32)

    @staticmethod
    def _load_vocab(path: Path) -> tuple[dict[int, str], int]:
        vocab: dict[int, str] = {}
        blank = 0
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                token, index = line.rstrip("\n").split(" ")
                vocab[int(index)] = token.replace("▁", " ")
                if token == "<blk>":
                    blank = int(index)
        return vocab, blank

    def _features(self, audio: Any) -> tuple[Any, Any]:
        np = self._np
        if audio.size < self.N_FFT:
            audio = np.pad(audio, (0, self.N_FFT - audio.size))
        frames = np.lib.stride_tricks.sliding_window_view(
            audio[None, :], self.N_FFT, axis=1
        )[:, :: self.HOP]
        spectrum = (
            np.abs(np.fft.rfft(frames * self._window, self.N_FFT)).astype(np.float32)
            ** 2
        )
        mel = np.matmul(spectrum, self._fbanks)
        features = np.log(np.clip(mel, self.CLAMP_MIN, self.CLAMP_MAX))
        features = features.transpose(0, 2, 1).astype(np.float32)
        lengths = np.array(
            [(audio.shape[0] - self.N_FFT) // self.HOP + 1], dtype=np.int64
        )
        return features, lengths

    def _decode(self, log_probs: Any, length: int) -> str:
        ids = log_probs[0, :length].argmax(axis=-1)
        pieces: list[str] = []
        previous = self._blank
        for token_id in ids:
            token_id = int(token_id)
            if token_id != self._blank and token_id != previous:
                pieces.append(self._vocab[token_id])
            previous = token_id
        return "".join(pieces).lstrip(" ")

    def transcribe(self, pcm: bytes, language: str) -> str:
        np = self._np
        if len(pcm) % 2:
            pcm = pcm[:-1]
        audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        features, lengths = self._features(audio)
        log_probs, encoded_lengths = self._session.run(
            [f"{self.head}_log_probs", "encoded_lengths"],
            {"features": features, "feature_lengths": lengths},
        )
        length = min(int(encoded_lengths[0]), int(log_probs.shape[1]))
        return self._decode(log_probs, length)


class GigaAMRNNTModel:
    """GigaAM v4 RNNT: потоковый трансдьюсер с головой e2e.

    Базовая модель загружается один раз. На каждое WebSocket-соединение
    создаётся отдельный GigaAMStreaming со своим состоянием энкодера и
    декодера; веса модели общие и только читаются.
    """

    SAMPLE_RATE = 16000

    def __init__(
        self,
        model_dir: Path,
        checkpoint_name: str,
        context_ms: int,
        threads: int,
    ) -> None:
        import gigaam
        import torch

        if context_ms not in (160, 320, 640):
            raise ConfigError(
                "VOICE_RNNT_CONTEXT_MS должен быть 160, 320 или 640, "
                f"получено {context_ms}"
            )
        checkpoint = model_dir / checkpoint_name
        if not checkpoint.is_file():
            raise ConfigError(f"нет файла модели: {checkpoint}")

        self._torch = torch
        self._gigaam = gigaam
        self._context_ms = context_ms
        self._language = STT_RNNT_LANGUAGE
        torch.set_num_threads(max(1, threads))
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass

        LOG.info(
            "Загружаю базовую GigaAM v4 RNNT из %s (context=%d мс)",
            checkpoint,
            context_ms,
        )
        self._base = gigaam.load_model(
            "v4_rnnt",
            streaming=False,
            download_root=str(model_dir),
            device="cpu",
        )
        packet_ms = max(20, STT_RNNT_PACKET_MS)
        self.packet_bytes = max(
            VOICE_FRAME_BYTES,
            int(self.SAMPLE_RATE * packet_ms / 1000) * 2,
        )
        self.packet_bytes -= self.packet_bytes % 2

    def create_stream(self, language: str | None = None):
        """Создаёт независимый поток для одного соединения."""
        selected = self._language if language is None else language
        stream = self._gigaam.GigaAMStreaming(
            self._base,
            future_context_ms=self._context_ms,
            language=selected,
        )
        stream.reset_state()
        return stream

    @staticmethod
    def _text(result: Any) -> str:
        if isinstance(result, dict):
            result = result.get("e2e") or result.get("")
        return getattr(result, "text", "") or ""

    def feed(self, stream: Any, pcm: bytes) -> str:
        """Отдаёт пакет PCM и возвращает только новую часть текста."""
        import numpy as np

        if len(pcm) % 2:
            pcm = pcm[:-1]
        if not pcm:
            return ""
        audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        tensor = self._torch.from_numpy(audio)
        return self._text(stream.transcribe_partial(tensor))

    def flush(self, stream: Any) -> str:
        """Завершает поток и возвращает последний хвост текста."""
        return self._text(stream.flush())

    def transcribe(self, pcm: bytes, language: str | None = None) -> str:
        """Однократное распознавание для совместимости с CTC-путём."""
        stream = self.create_stream()
        parts: list[str] = []
        for offset in range(0, len(pcm), self.packet_bytes):
            parts.append(
                self.feed(stream, pcm[offset : offset + self.packet_bytes])
            )
        parts.append(self.flush(stream))
        return "".join(parts).strip()


class GigaAMRNNTOnnxModel(GigaAMRNNTModel):
    """GigaAM v4 RNNT с энкодером OpenVINO на NPU.

    Mel-спектрограмма по-прежнему считается PyTorch, небольшой свёрточный
    frontend работает в OpenVINO на CPU, основной энкодер — на NPU (с
    откатом на iGPU и CPU), а маленькие головы decoder/joint — в
    onnxruntime. Наследуется от GigaAMRNNTModel, поэтому остальной код
    шлюза не различает движки.
    """

    def __init__(
        self,
        onnx_dir: Path,
        prefix: str,
        context_ms: int,
        device: str,
    ) -> None:
        import json as _json

        import omegaconf
        import onnxruntime as rt
        import torch
        from gigaam.onnx_utils import OnnxGigaAMStreaming

        from ov_session import OVSession

        if context_ms not in (160, 320, 640):
            raise ConfigError(
                "VOICE_RNNT_CONTEXT_MS должен быть 160, 320 или 640, "
                f"получено {context_ms}"
            )
        manifest_path = onnx_dir / f"{prefix}.streaming.json"
        cfg_path = onnx_dir / f"{prefix}.yaml"
        # Позволяет испытать альтернативный энкодер (например, int8 IR),
        # не меняя остальные файлы каталога модели.
        step_override = env("RNNT_ONNX_STEP")
        step_path = (
            Path(step_override)
            if step_override
            else onnx_dir / f"{prefix}_stream_step.onnx"
        )
        for path in (manifest_path, cfg_path, step_path):
            if not path.is_file():
                raise ConfigError(f"нет файла ONNX-модели: {path}")

        self._torch = torch
        self._context_ms = context_ms
        self._language = STT_RNNT_LANGUAGE
        torch.set_num_threads(max(1, STT_CPU_THREADS))
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass

        frames = context_ms // 40
        mel_frames = 4 * frames
        cfg = omegaconf.OmegaConf.load(cfg_path)
        del cfg.heads["raw"]
        del cfg.decodings["raw"]
        for config in cfg.decodings.values():
            if config.get("model_path"):
                config.model_path = str(
                    onnx_dir / Path(config.model_path).name
                )

        t0 = time.monotonic()
        frontend = OVSession(
            onnx_dir / f"{prefix}_stream_frontend.onnx",
            device="CPU",
            shapes={"features": [1, 64, mel_frames]},
        )
        LOG.info(
            "GigaAM ONNX: frontend на CPU готова за %.2f с",
            time.monotonic() - t0,
        )

        t0 = time.monotonic()
        encoder = None
        used_device = ""
        candidates: list[str] = []
        for candidate in (device, "GPU.0", "CPU"):
            if candidate and candidate.upper() not in {
                item.upper() for item in candidates
            }:
                candidates.append(candidate)
        for candidate in candidates:
            try:
                encoder = OVSession(
                    step_path,
                    device=candidate,
                    shapes={"features": [1, frames, 768]},
                    fix_cache_valid=True,
                )
                used_device = candidate
                break
            except Exception as exc:  # noqa: BLE001 — пробуем следующее устройство
                LOG.warning(
                    "GigaAM ONNX: устройство %s не подошло (%s: %s)",
                    candidate,
                    type(exc).__name__,
                    exc,
                )
        if encoder is None:
            raise ConfigError("не удалось скомпилировать энкодер OpenVINO")
        LOG.info(
            "GigaAM ONNX: энкодер на %s готова за %.2f с",
            used_device,
            time.monotonic() - t0,
        )

        options = rt.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        options.add_session_config_entry("session.inter_op.allow_spinning", "0")
        options.log_severity_level = 3

        def ort_session(name: str) -> rt.InferenceSession:
            return rt.InferenceSession(
                str(onnx_dir / f"{prefix}_{name}.onnx"),
                providers=["CPUExecutionProvider"],
                sess_options=options,
            )

        manifest = _json.loads(manifest_path.read_text(encoding="utf-8"))
        self._sessions = {
            "heads": {
                "e2e": [
                    ort_session("e2e_decoder"),
                    ort_session("e2e_joint"),
                ]
            },
            "encoder": encoder,
            "frontend": frontend,
            "manifest": manifest,
        }
        self._cfg = cfg
        self._model = OnnxGigaAMStreaming(
            cfg,
            self._sessions,
            future_context_ms=context_ms,
            language=self._language,
        ).model
        self.engine_name = f":onnx-{used_device.lower().replace('.', '')}"
        self.device = used_device

        packet_ms = max(20, STT_RNNT_PACKET_MS)
        self.packet_bytes = max(
            VOICE_FRAME_BYTES,
            int(self.SAMPLE_RATE * packet_ms / 1000) * 2,
        )
        self.packet_bytes -= self.packet_bytes % 2

    def create_stream(self, language: str | None = None):
        from gigaam.onnx_utils import OnnxGigaAMStreaming

        selected = self._language if language is None else language
        stream = OnnxGigaAMStreaming(
            self._cfg,
            self._sessions,
            language=selected,
            future_context_ms=self._context_ms,
            _model=self._model,
        )
        stream.reset_state()
        return stream


def load_model() -> Any:
    """Загружает локальную модель распознавания. Вызывается в отдельном потоке."""
    started = time.monotonic()

    if STT_BACKEND in RNNT_BACKENDS:
        onnx_manifest = (
            GIGAAM_RNNT_ONNX_DIR / f"{STT_RNNT_ONNX_PREFIX}.streaming.json"
        )
        if (
            STT_RNNT_ENGINE in ("auto", "numpy", "onnx", "openvino")
            and onnx_manifest.is_file()
        ):
            if STT_RNNT_ENGINE in ("auto", "numpy"):
                LOG.info(
                    "Загружаю GigaAM v4 RNNT без PyTorch (%s, context=%d мс, "
                    "устройство=%s) из %s",
                    STT_RNNT_ONNX_PREFIX,
                    STT_RNNT_CONTEXT_MS,
                    STT_RNNT_ONNX_DEVICE,
                    GIGAAM_RNNT_ONNX_DIR,
                )
                try:
                    from rnnt_stream import GigaAMRNNTNumpyModel

                    step_override = env("RNNT_ONNX_STEP")
                    model = GigaAMRNNTNumpyModel(
                        GIGAAM_RNNT_ONNX_DIR,
                        STT_RNNT_ONNX_PREFIX,
                        STT_RNNT_CONTEXT_MS,
                        STT_RNNT_ONNX_DEVICE,
                        threads=1,
                        packet_ms=STT_RNNT_PACKET_MS,
                        step_path=(
                            Path(step_override) if step_override else None
                        ),
                    )
                    LOG.info(
                        "GigaAM v4 RNNT без PyTorch готова за %.2f с",
                        time.monotonic() - started,
                    )
                    return model
                except Exception:
                    if STT_RNNT_ENGINE != "auto":
                        raise
                    LOG.exception(
                        "Не удалось поднять движок без PyTorch, "
                        "пробую ONNX с PyTorch"
                    )
            if STT_RNNT_ENGINE in ("auto", "onnx", "openvino"):
                LOG.info(
                    "Загружаю GigaAM v4 RNNT ONNX (%s, context=%d мс, "
                    "устройство=%s) из %s",
                    STT_RNNT_ONNX_PREFIX,
                    STT_RNNT_CONTEXT_MS,
                    STT_RNNT_ONNX_DEVICE,
                    GIGAAM_RNNT_ONNX_DIR,
                )
                try:
                    model = GigaAMRNNTOnnxModel(
                        GIGAAM_RNNT_ONNX_DIR,
                        STT_RNNT_ONNX_PREFIX,
                        STT_RNNT_CONTEXT_MS,
                        STT_RNNT_ONNX_DEVICE,
                    )
                    LOG.info(
                        "GigaAM v4 RNNT ONNX готова за %.2f с",
                        time.monotonic() - started,
                    )
                    return model
                except Exception:
                    if STT_RNNT_ENGINE != "auto":
                        raise
                    LOG.exception(
                        "Не удалось поднять ONNX-энкодер, "
                        "откатываюсь на PyTorch CPU"
                    )
        elif STT_RNNT_ENGINE in ("numpy", "onnx", "openvino"):
            raise ConfigError(f"нет файла ONNX-модели: {onnx_manifest}")

        checkpoint = GIGAAM_RNNT_DIR / GIGAAM_RNNT_MODEL_FILE
        if not checkpoint.is_file():
            raise ConfigError(f"нет файла модели: {checkpoint}")
        LOG.info(
            "Загружаю GigaAM v4 RNNT (%s, context=%d мс, cpu_threads=%d) из %s",
            checkpoint.name,
            STT_RNNT_CONTEXT_MS,
            STT_CPU_THREADS,
            checkpoint.parent,
        )
        model = GigaAMRNNTModel(
            GIGAAM_RNNT_DIR,
            GIGAAM_RNNT_MODEL_FILE,
            STT_RNNT_CONTEXT_MS,
            STT_CPU_THREADS,
        )
        LOG.info("GigaAM v4 RNNT готова за %.2f с", time.monotonic() - started)
        return model

    if STT_BACKEND == "gigaam":
        model_path = GIGAAM_MODEL_DIR / GIGAAM_MODEL_FILE
        vocab_name = (
            "v4_ctc_e2e_vocab.txt" if GIGAAM_HEAD == "e2e" else "v4_ctc_vocab.txt"
        )
        vocab_path = GIGAAM_MODEL_DIR / vocab_name
        for path in (model_path, vocab_path):
            if not path.is_file():
                raise ConfigError(f"нет файла модели: {path}")
        LOG.info(
            "Загружаю GigaAM v4 CTC (%s, head=%s, cpu_threads=%d) из %s",
            model_path.name,
            GIGAAM_HEAD,
            STT_CPU_THREADS,
            model_path.parent,
        )
        model = GigaAMModel(
            model_path,
            vocab_path,
            GIGAAM_HEAD,
            STT_CPU_THREADS,
        )
        LOG.info("GigaAM готова за %.2f с", time.monotonic() - started)
        return model

    if STT_BACKEND != "whisper":
        raise ConfigError(
            f"неизвестный VOICE_STT_BACKEND={STT_BACKEND!r}; "
            "допустимо gigaam, gigaam-rnnt или whisper"
        )

    from faster_whisper import WhisperModel

    LOG.info(
        "Загружаю модель распознавания %s (device=%s, compute_type=%s, cpu_threads=%d)",
        STT_MODEL_NAME,
        STT_DEVICE,
        STT_COMPUTE_TYPE,
        STT_CPU_THREADS,
    )
    model = WhisperModel(
        STT_MODEL_NAME,
        device=STT_DEVICE,
        compute_type=STT_COMPUTE_TYPE,
        cpu_threads=STT_CPU_THREADS,
        download_root=STT_DOWNLOAD_ROOT,
    )
    LOG.info("Модель распознавания готова за %.2f с", time.monotonic() - started)
    return model


def normalize_language(raw: str | None) -> str:
    """Приводит значение language из query к коду Whisper."""
    value = (raw or "").strip().lower()
    if value in SUPPORTED_LANGUAGES:
        return value
    if value in LANGUAGE_ALIASES:
        return LANGUAGE_ALIASES[value]
    return STT_DEFAULT_LANGUAGE


async def on_startup(app: web.Application) -> None:
    _state["stt_sem"] = asyncio.Semaphore(STT_MAX_CONCURRENCY)

    try:
        _state["model"] = await asyncio.to_thread(load_model)
        if STT_BACKEND == "gigaam":
            _state["model_name"] = f"gigaam-v4-ctc:{GIGAAM_HEAD}"
        elif STT_BACKEND in RNNT_BACKENDS:
            suffix = getattr(_state["model"], "engine_name", "")
            _state["model_name"] = (
                f"gigaam-v4-rnnt:e2e:ctx{STT_RNNT_CONTEXT_MS}{suffix}"
            )
        else:
            _state["model_name"] = STT_MODEL_NAME
    except Exception as exc:  # noqa: BLE001 — сервер должен подняться и без модели
        _state["model_error"] = f"{type(exc).__name__}: {exc}"
        LOG.exception(
            "Не удалось загрузить модель распознавания; голосовой ввод будет недоступен"
        )


async def safe_send(ws: web.WebSocketResponse, payload: dict[str, Any]) -> bool:
    try:
        await ws.send_json(payload)
        return True
    except (ConnectionError, RuntimeError, aiohttp.ClientError):
        return False


def transcribe_pcm(pcm: bytes, language: str) -> str:
    """Распознаёт PCM 16 кГц, mono, signed 16-bit little-endian."""
    import numpy as np

    model = _state["model"]
    if model is None:
        raise RuntimeError("модель распознавания не загружена")

    if isinstance(model, GigaAMModel):
        return model.transcribe(pcm, language)

    if hasattr(model, "create_stream"):
        return model.transcribe(pcm, language)

    if len(pcm) % 2:
        pcm = pcm[:-1]
    audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0

    segments, _info = model.transcribe(
        audio,
        language=language,
        task="transcribe",
        beam_size=STT_BEAM_SIZE,
        best_of=STT_BEAM_SIZE,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 300},
        condition_on_previous_text=False,
        without_timestamps=True,
    )

    parts: list[str] = []
    for segment in segments:
        text = (segment.text or "").strip()
        if text:
            parts.append(text)
    return " ".join(parts).strip()


VOICE_FRAME_BYTES = 640  # 20 мс: 16 кГц, mono, int16


def _voice_word_key(word: str) -> str:
    """Ключ для сравнения слов без регистра, пунктуации и разницы ё/е."""
    return "".join(
        char for char in word.lower().replace("ё", "е") if char.isalnum()
    )


def _voice_words_similar(left: str, right: str) -> bool:
    if not left or not right:
        return False
    if left == right:
        return True
    if len(left) < 4 or len(right) < 4:
        return False
    # Перекрытие может начаться в середине слова: «двигаться» и
    # «передвигаться». Допускаем также одну опечатку в длинном слове.
    if left.endswith(right) or right.endswith(left):
        return True
    if left.startswith(right) or right.startswith(left):
        return True
    if abs(len(left) - len(right)) > 1:
        return False
    if len(left) == len(right):
        return sum(a != b for a, b in zip(left, right, strict=True)) <= 1
    if len(left) > len(right):
        left, right = right, left
    index = 0
    while index < len(left) and left[index] == right[index]:
        index += 1
    return left[index:] == right[index + 1 :]


def _voice_words(text: str) -> list[str]:
    """Делит текст на слова, восстанавливая пробел после пунктуации.

    GigaAM иногда склеивает соседние предложения: «добычу.Они». Для
    сравнения перекрытия такие слова нужно разделить.
    """
    text = re.sub(r"([.!?…,;:])(?=[A-Za-zА-Яа-яЁё])", r"\1 ", text)
    return text.split()


# Служебные слова, которые GigaAM иногда ошибочно пишет с заглавной буквы
# в начале сегмента, хотя предложение продолжается. Имена собственные
# сюда не входят, поэтому нормализация их не затрагивает.
VOICE_LOWER_WORDS = frozenset(
    """
    а без бы в вам вас весь во вот все всё вы где да для до его ее её ей
    ему если есть еще ещё же за здесь и из или им их к как ко когда кто ли
    мне мной может мы на над нам нас не него нее неё нет ни но ну о об он
    она они оно от по под при про с со так там те тем то тогда того тоже
    только тут у уже чего чем через что чтобы это этот эта эти
    """.split()
)


def fix_voice_capitals(text: str) -> str:
    """Убирает заглавную букву у служебного слова в середине фразы.

    Сегменты распознаются независимо, и модель может принять начало
    сегмента за начало предложения. Если предыдущий текст не закончен
    точкой, вопросительным или восклицательным знаком, служебное слово
    должно быть строчным. Слова с заглавными внутри вроде «Wi-Fi», а также
    имена собственные не входят в список и остаются как есть.
    """
    words = text.split(" ")
    for index in range(1, len(words)):
        previous = words[index - 1]
        word = words[index]
        if not previous or not word:
            continue
        tail = previous.rstrip("\"'»)]")
        if tail and tail[-1] in ".!?…:;":
            continue
        core = word.strip("\"'«»()[].,!?…:;")
        if not core or not core[0].isupper():
            continue
        if core.lower() not in VOICE_LOWER_WORDS:
            continue
        position = word.find(core)
        if position < 0:
            continue
        words[index] = (
            word[:position]
            + core[0].lower()
            + core[1:]
            + word[position + len(core) :]
        )
    return " ".join(words)


def merge_voice_text(committed: str, segment: str) -> str:
    """Добавляет к уже зафиксированному тексту новый сегмент.

    Новый сегмент распознаётся с перекрытием, поэтому его начало может
    повторять конец уже зафиксированного текста. Находим самое длинное
    совпадение суффикса и префикса и заменяем повтор версией из нового
    сегмента: у неё был левый контекст, и она может содержать полное слово
    там, где зафиксированный текст оборвался на середине. Если модель
    выдумала одно-два слова на стыке, разрешаем их пропустить.
    """
    committed = (committed or "").strip()
    segment = (segment or "").strip()
    if not committed:
        return segment
    if not segment:
        return committed

    committed_words = _voice_words(committed)
    segment_words = _voice_words(segment)
    limit = min(len(committed_words), len(segment_words), 24)
    for count in range(limit, 0, -1):
        for skip in range(0, 3):
            if skip + count > len(segment_words):
                continue
            if skip and count < 2:
                continue
            matched = True
            for index in range(count):
                left = _voice_word_key(committed_words[-count + index])
                right = _voice_word_key(segment_words[skip + index])
                if not _voice_words_similar(left, right):
                    matched = False
                    break
            if matched:
                return fix_voice_capitals(
                    " ".join(
                        [*committed_words[:-count], *segment_words[skip:]]
                    ).strip()
                )
    return fix_voice_capitals(f"{committed} {segment}".strip())


def voice_context_start(pcm: bytes, cut: int) -> int:
    """Ищет начало перекрытия нового сегмента на границе слов.

    Возвращает позицию не раньше cut - STT_INTERIM_PREROLL, где начинается
    тишина длиной хотя бы 80 мс. Начинать перекрытие в середине слова нельзя:
    модель выдумывает обрезанное слово, и слияние текста даёт дубль. Если
    подходящей границы нет, возвращает cut — лучше остаться без левого
    контекста, чем разрезать слово.
    """
    import numpy as np

    cut = min(max(0, cut), len(pcm))
    cut -= cut % VOICE_FRAME_BYTES
    max_bytes = max(0, int(STT_INTERIM_PREROLL * 32000))
    start = max(0, cut - max_bytes)
    start -= start % VOICE_FRAME_BYTES
    frame_count = (cut - start) // VOICE_FRAME_BYTES
    if frame_count < 6:
        return cut

    samples = np.frombuffer(
        bytes(pcm[start : start + frame_count * VOICE_FRAME_BYTES]),
        dtype="<i2",
    ).astype(np.float32)
    frames = samples.reshape(-1, VOICE_FRAME_BYTES // 2)
    frame_rms = np.sqrt(np.mean(frames * frames, axis=1))
    speech_level = float(np.percentile(frame_rms, 90))
    threshold = max(150.0, 0.18 * speech_level)

    run = 0
    for index, value in enumerate(frame_rms):
        if value <= threshold:
            run += 1
            if run >= 4:
                boundary = index - 3
                return start + boundary * VOICE_FRAME_BYTES
        else:
            run = 0
    return cut


def voice_stable_text(text: str) -> str:
    """Возвращает черновик, заканчивающийся на границе слова.

    Последнее слово может быть ещё не дописано. Показывать его целиком
    рано: экранный диктор перечитывает строку при каждом изменении, а
    недописанное слово меняет уже показанный хвост. Ждём пробел после
    слова, чтобы каждое обновление только добавляло готовые слова.
    """
    stripped = text.strip()
    if not stripped:
        return ""
    cut = stripped.rfind(" ")
    if cut <= 0:
        return ""
    return stripped[:cut]


def voice_monotone_draft(text: str, display: str, previous: str) -> str:
    """Не сокращает уже показанный черновик, если текст его продолжает.

    Модель может дописать удержанное последнее слово, но пробел после
    него придёт только со следующей порцией. Без этой проверки черновик
    на миг откатывается к предыдущему слову, и экранный диктор
    перечитывает строку. Пока новый текст начинается с показанного,
    оставляем показанное; настоящие исправления модели проходят.
    """
    if previous and len(display) < len(previous) and text.startswith(previous):
        return previous
    return display


def pcm_voiced_frames(pcm: bytes) -> int:
    """Считает кадры по 20 мс с заметной энергией."""
    import numpy as np

    usable = len(pcm) - len(pcm) % VOICE_FRAME_BYTES
    if usable <= 0:
        return 0
    samples = np.frombuffer(pcm[:usable], dtype="<i2").astype(np.float32)
    frames = samples.reshape(-1, VOICE_FRAME_BYTES // 2)
    if frames.size == 0:
        return 0
    frame_rms = np.sqrt(np.mean(frames * frames, axis=1))
    return int(np.count_nonzero(frame_rms >= 150.0))


def pcm_has_speech(pcm: bytes, min_frames: int = 1) -> bool:
    """Есть ли в буфере достаточно кадров с заметной энергией.

    min_frames позволяет отличить настоящую новую речь от одиночного щелчка
    или хвоста фрикативного звука: один кадр длится 20 мс.
    """
    return pcm_voiced_frames(pcm) >= max(1, min_frames)


def trim_voice_silence(pcm: bytes) -> bytes:
    """Отрезает хвостовую тишину, оставляя STT_INTERIM_TAIL секунд запаса.

    GigaAM склонна выдумывать слова на длинной тишине в конце сегмента.
    """
    import numpy as np

    usable = len(pcm) - len(pcm) % VOICE_FRAME_BYTES
    if usable <= 0:
        return pcm
    samples = np.frombuffer(pcm[:usable], dtype="<i2").astype(np.float32)
    frames = samples.reshape(-1, VOICE_FRAME_BYTES // 2)
    if frames.size == 0:
        return pcm
    frame_rms = np.sqrt(np.mean(frames * frames, axis=1))
    speech_level = float(np.percentile(frame_rms, 99))
    threshold = max(150.0, 0.15 * speech_level)
    voiced = np.flatnonzero(frame_rms > threshold)
    if voiced.size == 0:
        return b""
    end = (int(voiced[-1]) + 1) * VOICE_FRAME_BYTES
    end = min(len(pcm), end + int(STT_INTERIM_TAIL * 32000))
    return pcm[:end]


def plan_voice_split(pcm: bytes) -> tuple[int, bool] | None:
    """Выбирает, где закончить текущий сегмент диктовки.

    Возвращает длину готовой части буфера и признак принудительного среза.
    Сегмент заканчивается на паузе в речи, а если паузы нет — в самом тихом
    месте последних секунд, чтобы не разрезать слово в середине громкого
    звука.
    """
    import numpy as np

    if len(pcm) < int(STT_INTERIM_MIN_SEGMENT * 32000):
        return None

    usable = len(pcm) - len(pcm) % VOICE_FRAME_BYTES
    if usable <= 0:
        return None
    samples = np.frombuffer(pcm[:usable], dtype="<i2").astype(np.float32)
    frames = samples.reshape(-1, VOICE_FRAME_BYTES // 2)
    frame_rms = np.sqrt(np.mean(frames * frames, axis=1))
    if frame_rms.size == 0:
        return None

    window_bytes = int(STT_INTERIM_WINDOW * 32000)
    peak = float(np.max(frame_rms))
    if peak < 150.0:
        # В сегменте нет речи. Длинную тишину всё равно ограничиваем, чтобы
        # финальное распознавание не получило буфер неограниченной длины.
        return (usable, False) if usable >= window_bytes else None

    speech_level = float(np.percentile(frame_rms, 99))
    pause_level = max(180.0, 0.22 * speech_level)
    pause_frames = max(1, int(STT_INTERIM_PAUSE * 50))
    tail = frame_rms[-pause_frames:]
    tail_rms = float(np.sqrt(np.mean(tail * tail)))
    quiet_frames = 0
    for value in frame_rms[::-1]:
        if value > pause_level:
            break
        quiet_frames += 1
    min_quiet_frames = max(1, int(0.3 * 50))

    # Пауза определяется по хвосту. Срез ставится в начало тихого участка,
    # а не в конец буфера: иначе только что начатое слово попало бы в
    # зафиксированный сегмент обрезанным.
    pause_detected = quiet_frames >= min_quiet_frames and (
        tail_rms <= pause_level
        or quiet_frames >= pause_frames
        or usable >= window_bytes
    )
    if pause_detected:
        cut = usable - quiet_frames * VOICE_FRAME_BYTES
        return max(VOICE_FRAME_BYTES, cut), False

    if usable < window_bytes:
        return None

    search_frames = max(1, int(STT_INTERIM_SPLIT_SEARCH * 50))
    start = max(0, frame_rms.size - search_frames)
    search = frame_rms[start:]
    if search.size >= 5:
        smooth = np.convolve(
            search, np.ones(5, dtype=np.float32) / 5.0, mode="valid"
        )
        split_frame = start + int(np.argmin(smooth)) + 5
    else:
        split_frame = start + int(np.argmin(search)) + 1
    split = min(split_frame * VOICE_FRAME_BYTES, usable)
    return max(VOICE_FRAME_BYTES, split), True


async def transcribe_limited(pcm: bytes, language: str) -> str:
    """Не даёт множеству голосовых сессий одновременно перегрузить CPU."""
    semaphore = _state.get("stt_sem")
    if semaphore is None:
        return await asyncio.to_thread(transcribe_pcm, pcm, language)
    async with semaphore:
        return await asyncio.to_thread(transcribe_pcm, pcm, language)


async def finalize_voice(
    ws: web.WebSocketResponse,
    language: str,
    committed_text: str,
    pending_pcm: bytes,
    total_bytes: int,
    last_interim_text: str = "",
    interim_count: int = 0,
    segment_count: int = 0,
) -> None:
    """Завершает распознавание после CloseStream.

    Сразу отправляем пустой TranscriptInterim: клиент по нему
    сбрасывает таймер отсутствия данных. Затем приходит TranscriptText
    и обязательный TranscriptEndpoint. Если финальный текст совпал с
    последним черновиком, TranscriptText не дублируем: клиент зафиксирует
    уже показанный черновик по TranscriptEndpoint.

    К этому моменту длинная диктовка уже разбита на сегменты, поэтому здесь
    распознаётся только последний сегмент, а не всё аудио целиком.
    """
    started = time.monotonic()

    if total_bytes <= 0:
        await safe_send(ws, {"type": "TranscriptEndpoint"})
        return

    if not await safe_send(ws, {"type": "TranscriptInterim", "data": ""}):
        return

    if _state["model"] is None:
        await safe_send(
            ws,
            {
                "type": "TranscriptError",
                "error_code": "model_unavailable",
                "description": _state["model_error"] or "модель не загружена",
            },
        )
        await safe_send(ws, {"type": "TranscriptEndpoint"})
        return

    tail_text = ""
    tail_pcm = trim_voice_silence(pending_pcm)
    if tail_pcm and pcm_has_speech(tail_pcm):
        try:
            tail_text = await asyncio.wait_for(
                transcribe_limited(tail_pcm, language),
                timeout=STT_TIMEOUT,
            )
        except asyncio.TimeoutError:
            LOG.warning(
                "Распознавание последнего сегмента не успело за %.1f с "
                "(аудио %.2f с)",
                STT_TIMEOUT,
                len(tail_pcm) / 32000,
            )
            if committed_text or last_interim_text:
                await safe_send(ws, {"type": "TranscriptEndpoint"})
                return
            await safe_send(
                ws,
                {
                    "type": "TranscriptError",
                    "error_code": "transcription_timeout",
                    "description": "локальное распознавание не успело",
                },
            )
            await safe_send(ws, {"type": "TranscriptEndpoint"})
            return
        except Exception as exc:  # noqa: BLE001 — клиенту нужен внятный ответ
            LOG.exception("Ошибка распознавания речи")
            if committed_text or last_interim_text:
                await safe_send(ws, {"type": "TranscriptEndpoint"})
                return
            await safe_send(
                ws,
                {
                    "type": "TranscriptError",
                    "error_code": "transcription_failed",
                    "description": type(exc).__name__,
                },
            )
            await safe_send(ws, {"type": "TranscriptEndpoint"})
            return

    final_text = merge_voice_text(committed_text, tail_text)
    if final_text and final_text != last_interim_text:
        await safe_send(ws, {"type": "TranscriptText", "data": final_text})
    await safe_send(ws, {"type": "TranscriptEndpoint"})

    LOG.info(
        "Голос: язык=%s, аудио=%.2f с, текст=%d символов, сегментов=%d, "
        "промежуточных=%d, всего=%.0f мс",
        language,
        total_bytes / 32000,
        len(final_text),
        segment_count,
        interim_count,
        (time.monotonic() - started) * 1000,
    )


async def _rnnt_feed_limited(
    model: GigaAMRNNTModel,
    stream: Any,
    pcm: bytes,
    timeout: float,
) -> str:
    """Отдаёт пакет RNNT, не позволяя сессиям перегрузить CPU."""
    semaphore = _state.get("stt_sem")
    if semaphore is None:
        return await asyncio.wait_for(
            asyncio.to_thread(model.feed, stream, pcm), timeout=timeout
        )
    async with semaphore:
        return await asyncio.wait_for(
            asyncio.to_thread(model.feed, stream, pcm), timeout=timeout
        )


async def _rnnt_flush_limited(
    model: GigaAMRNNTModel,
    stream: Any,
    timeout: float,
) -> str:
    """Завершает поток RNNT с ограничением времени."""
    semaphore = _state.get("stt_sem")
    if semaphore is None:
        return await asyncio.wait_for(
            asyncio.to_thread(model.flush, stream), timeout=timeout
        )
    async with semaphore:
        return await asyncio.wait_for(
            asyncio.to_thread(model.flush, stream), timeout=timeout
        )


async def handle_voice_ws_rnnt(request: web.Request) -> web.WebSocketResponse:
    """Потоковая диктовка через GigaAM v4 RNNT.

    В отличие от CTC-пути здесь нет повторного распознавания сегментов:
    модель хранит состояние и на каждый пакет возвращает только новую
    часть текста. Черновик всегда содержит весь накопленный текст, потому
    что клиент заменяет им предыдущий черновик.
    """
    ws = web.WebSocketResponse(max_msg_size=4 * 1024 * 1024, heartbeat=None)
    await ws.prepare(request)

    language = normalize_language(request.query.get("language"))
    model = _state.get("model")
    if model is None or not hasattr(model, "create_stream"):
        await safe_send(
            ws,
            {
                "type": "TranscriptError",
                "error_code": "model_unavailable",
                "description": _state.get("model_error") or "модель не загружена",
            },
        )
        await safe_send(ws, {"type": "TranscriptEndpoint"})
        await ws.close()
        return ws

    try:
        stream = model.create_stream()
    except Exception as exc:  # noqa: BLE001 — клиенту нужен внятный ответ
        LOG.exception("Голос RNNT: не удалось создать поток")
        await safe_send(
            ws,
            {
                "type": "TranscriptError",
                "error_code": "transcription_failed",
                "description": type(exc).__name__,
            },
        )
        await safe_send(ws, {"type": "TranscriptEndpoint"})
        await ws.close()
        return ws

    pcm = bytearray()
    offset = 0
    text = ""
    voiced_frames = 0
    last_interim_text = ""
    last_delta_at = 0.0
    interim_count = 0
    closed = False
    started = time.monotonic()
    packet_bytes = model.packet_bytes

    try:
        async for message in ws:
            if message.type == aiohttp.WSMsgType.BINARY:
                if closed:
                    continue
                pcm.extend(message.data)
                while len(pcm) - offset >= packet_bytes:
                    packet = bytes(pcm[offset : offset + packet_bytes])
                    offset += packet_bytes
                    voiced_frames += pcm_voiced_frames(packet)
                    try:
                        delta = await _rnnt_feed_limited(
                            model, stream, packet, STT_INTERIM_TIMEOUT
                        )
                    except asyncio.TimeoutError:
                        LOG.debug(
                            "Голос RNNT: пакет не успел за %.1f с",
                            STT_INTERIM_TIMEOUT,
                        )
                        continue
                    except Exception:  # noqa: BLE001 — черновик не рвёт сессию
                        LOG.exception("Голос RNNT: ошибка обработки пакета")
                        continue
                    now = time.monotonic()
                    if delta:
                        text += delta
                        last_delta_at = now
                    display = voice_stable_text(text)
                    # На паузе новых токенов нет, поэтому пробел после
                    # последнего слова может не появиться до возобновления
                    # речи. Если слово уже не меняется STT_INTERIM_HOLD
                    # секунд, показываем его без пробела.
                    stripped = text.strip()
                    if (
                        stripped
                        and stripped != display
                        and now - last_delta_at >= STT_INTERIM_HOLD
                    ):
                        display = stripped
                    display = voice_monotone_draft(
                        stripped, display, last_interim_text
                    )
                    if (
                        STT_INTERIM_ENABLED
                        and display
                        and display != last_interim_text
                        and voiced_frames >= 5
                    ):
                        if await safe_send(
                            ws, {"type": "TranscriptInterim", "data": display}
                        ):
                            last_interim_text = display
                            interim_count += 1
                continue

            if message.type == aiohttp.WSMsgType.TEXT:
                try:
                    payload = json.loads(message.data)
                except (TypeError, ValueError):
                    continue
                if not isinstance(payload, dict):
                    continue

                message_type = payload.get("type")
                if message_type in ("CloseStream", "Finalize"):
                    if closed:
                        continue
                    closed = True
                    if not pcm:
                        await safe_send(ws, {"type": "TranscriptEndpoint"})
                        continue
                    remainder = bytes(pcm[offset:])
                    if (
                        voiced_frames + pcm_voiced_frames(remainder) < 5
                    ):
                        await safe_send(ws, {"type": "TranscriptEndpoint"})
                        continue

                    await safe_send(
                        ws, {"type": "TranscriptInterim", "data": ""}
                    )

                    if remainder:
                        try:
                            text += await _rnnt_feed_limited(
                                model, stream, remainder, STT_TIMEOUT
                            )
                        except asyncio.TimeoutError:
                            LOG.warning(
                                "Голос RNNT: хвост не успел за %.1f с",
                                STT_TIMEOUT,
                            )
                        except Exception:  # noqa: BLE001
                            LOG.exception("Голос RNNT: ошибка хвоста")

                    try:
                        text += await _rnnt_flush_limited(
                            model, stream, STT_TIMEOUT
                        )
                    except asyncio.TimeoutError:
                        LOG.warning(
                            "Голос RNNT: финализация не успела за %.1f с",
                            STT_TIMEOUT,
                        )
                    except Exception:  # noqa: BLE001
                        LOG.exception("Голос RNNT: ошибка финализации")

                    final_text = text.strip()
                    if final_text and final_text != last_interim_text:
                        await safe_send(
                            ws, {"type": "TranscriptText", "data": final_text}
                        )
                    await safe_send(ws, {"type": "TranscriptEndpoint"})
                    LOG.info(
                        "Голос RNNT: язык=%s, аудио=%.2f с, текст=%d символов, "
                        "промежуточных=%d, всего=%.0f мс",
                        language,
                        len(pcm) / 32000,
                        len(final_text),
                        interim_count,
                        (time.monotonic() - started) * 1000,
                    )
                elif message_type == "KeepAlive":
                    continue
                continue

            if message.type in (
                aiohttp.WSMsgType.ERROR,
                aiohttp.WSMsgType.CLOSE,
                aiohttp.WSMsgType.CLOSED,
            ):
                break
    finally:
        await ws.close()

    return ws


async def handle_voice_ws(request: web.Request) -> web.WebSocketResponse:
    ws = web.WebSocketResponse(max_msg_size=4 * 1024 * 1024, heartbeat=None)
    await ws.prepare(request)

    language = normalize_language(request.query.get("language"))
    pcm = bytearray()
    window_start = 0
    committed_end = 0
    committed_text = ""
    closed = False
    interim_enabled = STT_INTERIM_ENABLED and STT_INTERIM_INTERVAL > 0
    interim_min_bytes = max(3200, int(STT_INTERIM_MIN_AUDIO * 32000))
    preroll_bytes = max(0, int(STT_INTERIM_PREROLL * 32000))
    forced_preroll_bytes = max(
        preroll_bytes, int(STT_INTERIM_FORCED_PREROLL * 32000)
    )
    last_interim_at = 0.0
    last_split_check_at = 0.0
    last_interim_text = ""
    interim_count = 0
    segment_count = 0

    try:
        async for message in ws:
            if message.type == aiohttp.WSMsgType.BINARY:
                if closed:
                    continue
                pcm.extend(message.data)
                if not interim_enabled or _state["model"] is None:
                    continue

                now = time.monotonic()
                did_split = False
                if now - last_split_check_at >= 0.2:
                    last_split_check_at = now
                    window = bytes(pcm[window_start:])
                    split_result = plan_voice_split(window)
                    if split_result is not None:
                        split, forced = split_result
                        prefix = trim_voice_silence(window[:split])
                        part = ""
                        failed = False
                        if prefix and pcm_has_speech(prefix):
                            try:
                                part = await asyncio.wait_for(
                                    transcribe_limited(prefix, language),
                                    timeout=STT_INTERIM_TIMEOUT,
                                )
                            except asyncio.TimeoutError:
                                LOG.debug(
                                    "Голос: сегмент не успел за %.1f с "
                                    "(аудио %.2f с)",
                                    STT_INTERIM_TIMEOUT,
                                    len(prefix) / 32000,
                                )
                                failed = True
                            except Exception:  # noqa: BLE001 — черновик не рвёт сессию
                                LOG.exception(
                                    "Голос: ошибка распознавания сегмента"
                                )
                                failed = True
                        if failed:
                            # Не теряем аудио: окно не сдвигаем, повторим позже.
                            last_split_check_at = time.monotonic() + 2.0
                        else:
                            part = (part or "").strip()
                            if forced and part:
                                # Принудительный срез мог пройти через слово.
                                # Последнее слово вернём вместе со следующим
                                # сегментом, где у модели будет левый контекст.
                                words = part.split()
                                if words and not words[-1].endswith(
                                    (".", "!", "?", "…")
                                ):
                                    part = " ".join(words[:-1]).strip()
                            if part:
                                committed_text = merge_voice_text(
                                    committed_text, part
                                )
                                segment_count += 1
                            cut_abs = window_start + split
                            if forced:
                                window_start = max(
                                    window_start,
                                    cut_abs - forced_preroll_bytes,
                                )
                            else:
                                window_start = max(
                                    window_start,
                                    voice_context_start(pcm, cut_abs),
                                )
                            committed_end = cut_abs
                            LOG.info(
                                "Голос: сегмент %.2f с, принудительный=%s, "
                                "слов=%d",
                                split / 32000,
                                forced,
                                len(part.split()),
                            )
                            last_interim_at = time.monotonic()
                            did_split = True

                if (
                    not did_split
                    and len(pcm) - window_start >= interim_min_bytes
                    and time.monotonic() - last_interim_at >= STT_INTERIM_INTERVAL
                ):
                    new_audio = bytes(pcm[committed_end:])
                    snapshot = trim_voice_silence(bytes(pcm[window_start:]))
                    display = committed_text
                    if (
                        pcm_has_speech(new_audio, min_frames=5)
                        and snapshot
                        and pcm_has_speech(snapshot)
                    ):
                        try:
                            partial = await asyncio.wait_for(
                                transcribe_limited(snapshot, language),
                                timeout=STT_INTERIM_TIMEOUT,
                            )
                        except asyncio.TimeoutError:
                            LOG.debug(
                                "Голос: черновик не успел за %.1f с "
                                "(аудио %.2f с)",
                                STT_INTERIM_TIMEOUT,
                                len(snapshot) / 32000,
                            )
                            partial = ""
                        except Exception:  # noqa: BLE001 — черновик не рвёт сессию
                            LOG.exception(
                                "Голос: ошибка промежуточного распознавания"
                            )
                            partial = ""
                        display = merge_voice_text(
                            committed_text, (partial or "").strip()
                        )
                    last_interim_at = time.monotonic()
                    authoritative = bool(committed_text) and (
                        display == committed_text
                    )
                    if (
                        display
                        and display != last_interim_text
                        and (
                            authoritative
                            or not last_interim_text
                            or len(display) >= len(last_interim_text)
                        )
                    ):
                        if await safe_send(
                            ws, {"type": "TranscriptInterim", "data": display}
                        ):
                            last_interim_text = display
                            interim_count += 1
                continue

            if message.type == aiohttp.WSMsgType.TEXT:
                try:
                    payload = json.loads(message.data)
                except (TypeError, ValueError):
                    continue
                if not isinstance(payload, dict):
                    continue

                message_type = payload.get("type")
                if message_type in ("CloseStream", "Finalize"):
                    if closed:
                        continue
                    closed = True
                    pending = bytes(pcm[window_start:])
                    if not pcm_has_speech(
                        bytes(pcm[committed_end:]), min_frames=5
                    ):
                        # После последнего среза новой речи не было.
                        # Перекрытие уже зафиксировано и повторно не нужно.
                        pending = b""
                    await finalize_voice(
                        ws,
                        language,
                        committed_text,
                        pending,
                        len(pcm),
                        last_interim_text,
                        interim_count,
                        segment_count,
                    )
                    pcm.clear()
                    window_start = 0
                    committed_end = 0
                    committed_text = ""
                elif message_type == "KeepAlive":
                    continue
                continue

            if message.type in (
                aiohttp.WSMsgType.ERROR,
                aiohttp.WSMsgType.CLOSE,
                aiohttp.WSMsgType.CLOSED,
            ):
                break
    finally:
        await ws.close()

    return ws


def health_payload() -> dict[str, Any]:
    model_loaded = _state["model"] is not None
    return {
        "ok": model_loaded,
        "backend": STT_BACKEND,
        "model": _state["model_name"] if model_loaded else None,
        "model_loaded": model_loaded,
        "model_error": _state["model_error"],
    }


async def handle_http(request: web.Request) -> web.StreamResponse:
    path = request.path

    if path == VOICE_WS_PATH:
        if request.headers.get("Upgrade", "").lower() != "websocket":
            return web.Response(status=426, text="websocket required\n")
        if STT_BACKEND in RNNT_BACKENDS:
            return await handle_voice_ws_rnnt(request)
        return await handle_voice_ws(request)

    if path == "/health":
        return web.json_response(health_payload())

    # Служебные запросы клиента, которым не нужен языковой API.
    if path.startswith("/api/"):
        return web.json_response({})

    return web.json_response(
        {
            "type": "error",
            "error": {"type": "not_found_error", "message": "not found"},
        },
        status=404,
    )


def main() -> None:
    logging.basicConfig(
        level=env("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    app = web.Application(client_max_size=256 * 1024 * 1024)
    app.on_startup.append(on_startup)
    app.router.add_route("*", "/{tail:.*}", handle_http)

    LOG.info(
        "Шлюз распознавания речи: http://%s:%d, STT=%s, модель=%s, "
        "язык по умолчанию=%s",
        HOST,
        PORT,
        STT_BACKEND,
        STT_MODEL_NAME,
        STT_DEFAULT_LANGUAGE,
    )
    web.run_app(app, host=HOST, port=PORT, access_log=None, print=None)


if __name__ == "__main__":
    main()
