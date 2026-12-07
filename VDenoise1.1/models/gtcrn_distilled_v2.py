"""
models/gtcrn_distilled_v2.py - Local GTCRN Distilled v2 (Tiny 16 kHz) AI Denoising Engine.

Pluggable AudioDenoiseEngine implementation (Contract CT-02) bridging the exported
PyTorch checkpoint located in ``ml/models/gtcrn_distilled_v2`` into the application's
modular engine architecture.

Activate with:
    $env:DENOISE_ENGINE="gtcrn_distilled_v2"; python app.py   (PowerShell)
    # or using alias:
    $env:DENOISE_ENGINE="gtcrn_distilled"; python app.py
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import scipy.signal as signal
import soundfile as sf

from src.audio_io import extract_ola_stream_chunk
from src.engine_interface import (
    AudioDenoiseEngine,
    EngineInitializationError,
    EngineProcessingError,
    EngineRegistry,
    EngineValidationError,
    FileProcessResult,
)

logger = logging.getLogger(__name__)

OUTPUT_SR = 48000
DEFAULT_NATIVE_SR = 16000
DEFAULT_ARCH = "gtcrn_tiny"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_REL_PATH = Path("ml") / "models" / "gtcrn_distilled_v2"


# ==============================================================================
# 1. STREAMING STATE & HELPERS
# ==============================================================================

@dataclass
class GTCRNDistilledV2StreamState:
    """Session state for streaming: rolling input history at the caller's sample rate."""

    history: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    prev_tail: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    sample_rate: int = OUTPUT_SR
    chunk_count: int = 0
    total_samples: int = 0
    total_elapsed_ms: float = 0.0
    last_chunk_latency_ms: float = 0.0

    def reset(self) -> None:
        self.history = np.zeros(0, dtype=np.float32)
        self.prev_tail = np.zeros(0, dtype=np.float32)
        self.chunk_count = 0
        self.total_samples = 0
        self.total_elapsed_ms = 0.0
        self.last_chunk_latency_ms = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chunk_count": self.chunk_count,
            "total_samples": self.total_samples,
            "sample_rate": self.sample_rate,
            "history_samples": int(self.history.size),
            "total_elapsed_ms": round(self.total_elapsed_ms, 3),
            "last_chunk_latency_ms": round(self.last_chunk_latency_ms, 3),
        }


def _resample(data: np.ndarray, sr_from: int, sr_to: int) -> np.ndarray:
    """Polyphase resample of a 1D float32 array."""
    if sr_from == sr_to or data.size == 0:
        return data.astype(np.float32, copy=False)
    g = math.gcd(sr_to, sr_from)
    return signal.resample_poly(data, sr_to // g, sr_from // g).astype(np.float32)


def _fit_length(data: np.ndarray, target_len: int) -> np.ndarray:
    """Trim or right-pad a 1D array to match target_len exactly."""
    if data.size == target_len:
        return data.astype(np.float32, copy=False)
    if data.size > target_len:
        return data[:target_len].astype(np.float32, copy=False)
    out = np.zeros(target_len, dtype=np.float32)
    out[: data.size] = data
    return out


def _resolve_model_dir(custom_dir: Optional[Union[str, Path]] = None) -> Path:
    """Resolve the directory containing arch.json, metadata.json, and weights.pt for gtcrn_distilled_v2."""
    candidates: List[Path] = []
    if custom_dir is not None and str(custom_dir).strip():
        p = Path(custom_dir)
        candidates.append(p if p.is_absolute() else (PROJECT_ROOT / p))

    env_dir = os.environ.get("GTCRN_DISTILLED_V2_MODEL_DIR", "").strip()
    if env_dir:
        p_env = Path(env_dir)
        candidates.append(p_env if p_env.is_absolute() else (PROJECT_ROOT / p_env))

    candidates.extend([
        PROJECT_ROOT / DEFAULT_MODEL_REL_PATH,
        PROJECT_ROOT.parent / DEFAULT_MODEL_REL_PATH,
        PROJECT_ROOT / "models" / "gtcrn_distilled_v2",
    ])

    for cand in candidates:
        if cand.exists() and cand.is_dir():
            return cand.resolve()

    return (PROJECT_ROOT / DEFAULT_MODEL_REL_PATH).resolve()


# ==============================================================================
# 2. ENGINE
# ==============================================================================

@EngineRegistry.register("gtcrn_distilled_v2", aliases=["gtcrn_distilled", "gtcrn_tiny"])
class GTCRNDistilledV2Engine(AudioDenoiseEngine):
    """GTCRN Distilled v2 tiny (16 kHz native, 48 kHz I/O) speech enhancement engine."""

    ENGINE_ID = "gtcrn_distilled_v2"
    DISPLAY_NAME = "GTCRN Distilled v2 (Tiny 16kHz)"
    ENGINE_TYPE = "Mạng U-Net Chưng Cất (2+1)D + GRU Siêu Nhẹ (16kHz Native)"
    SAMPLE_RATE_LABEL = "16 kHz (Resample 48 kHz)"
    STATUS_LABEL = "Hoạt động (Active / Local)"
    DESCRIPTION = (
        "Mô hình GTCRN Tiny chưng cất v2 (~800 KB, 56 băng ERB, 16kHz native) từ "
        "ml/models/gtcrn_distilled_v2, tối ưu tốc độ suy luận thời gian thực trên CPU."
    )

    def __init__(
        self,
        model_base_dir: Optional[Union[str, Path]] = None,
        context_seconds: float = 0.4,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.model_dir: Path = _resolve_model_dir(model_base_dir)
        self.model_name: str = self.model_dir.name
        self.context_seconds: float = max(0.0, float(context_seconds))

        self._model: Any = None
        self._torch: Any = None
        self._device: str = "cpu"
        self._arch_name: str = DEFAULT_ARCH
        self._native_sr: int = DEFAULT_NATIVE_SR
        self._n_fft: int = 512
        self._model_metadata: Dict[str, Any] = {}
        self._infer_lock = threading.Lock()

    # ---- properties ---------------------------------------------------------

    @property
    def name(self) -> str:
        return "gtcrn_distilled_v2"

    @property
    def description(self) -> str:
        version = self._model_metadata.get("version", "0.1.0")
        return (
            f"GTCRN Distilled v2 v{version} "
            f"(arch='{self._arch_name}', native_sr={self._native_sr} Hz)"
        )

    @property
    def supported_sample_rates(self) -> List[int]:
        return [8000, 16000, 22050, 32000, 44100, 48000]

    # ---- lifecycle ----------------------------------------------------------

    def initialize(self, **kwargs: Any) -> None:
        """Validate model files, lazily import PyTorch, and load GTCRN Tiny weights (idempotent)."""
        if self._is_initialized and self._model is not None:
            return

        if not self.model_dir.exists() or not self.model_dir.is_dir():
            raise EngineInitializationError(
                f"Không tìm thấy thư mục mô hình tại: '{self.model_dir}'",
                engine_name=self.name,
            )

        weights_path = self.model_dir / "weights.pt"
        if not weights_path.is_file():
            raise EngineInitializationError(
                f"Thiếu tệp trọng số 'weights.pt' trong thư mục mô hình: '{self.model_dir}'",
                engine_name=self.name,
            )

        arch_cfg: Dict[str, Any] = {}
        arch_path = self.model_dir / "arch.json"
        if arch_path.is_file():
            try:
                raw_arch = json.loads(arch_path.read_text(encoding="utf-8"))
                if isinstance(raw_arch, dict):
                    arch_cfg = raw_arch
            except Exception as exc:
                raise EngineInitializationError(
                    f"Không thể đọc arch.json tại '{arch_path}': {exc}",
                    engine_name=self.name,
                    cause=exc,
                ) from exc

        meta_path = self.model_dir / "metadata.json"
        if meta_path.is_file():
            try:
                raw_meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(raw_meta, dict):
                    self._model_metadata = raw_meta
            except Exception as exc:
                logger.warning("Không thể đọc metadata.json tại '%s': %s", meta_path, exc)

        arch_name = str(
            arch_cfg.get("arch")
            or self._model_metadata.get("arch")
            or DEFAULT_ARCH
        )
        raw_config = arch_cfg.get("config")
        if not isinstance(raw_config, dict):
            raw_config = self._model_metadata.get("config")
        model_config: Dict[str, Any] = dict(raw_config) if isinstance(raw_config, dict) else {}

        try:
            import torch
            from models._ml_archs import build_ml_model
        except ImportError as exc:
            raise EngineInitializationError(
                f"Thiếu thư viện PyTorch hoặc module kiến trúc nội bộ: {exc}",
                engine_name=self.name,
                cause=exc,
            ) from exc

        try:
            model, arch_native_sr = build_ml_model(arch_name, **model_config)
            state = torch.load(weights_path, map_location="cpu", weights_only=True)
            model.load_state_dict(state)
            device = "cuda" if torch.cuda.is_available() else "cpu"
            model = model.to(device)
            model.eval()
        except Exception as exc:
            raise EngineInitializationError(
                f"Không thể tải trọng số GTCRN Distilled v2 từ '{weights_path}': {exc}",
                engine_name=self.name,
                cause=exc,
            ) from exc

        native_sr = int(
            arch_cfg.get("native_sr")
            or self._model_metadata.get("native_sr")
            or arch_native_sr
            or DEFAULT_NATIVE_SR
        )

        self._torch = torch
        self._model = model
        self._device = device
        self._arch_name = arch_name
        self._native_sr = native_sr
        self._n_fft = int(getattr(model, "n_fft", 512))
        self._is_initialized = True
        logger.info(
            "Initialized GTCRNDistilledV2Engine (model_dir='%s', arch='%s', native_sr=%d, device='%s')",
            self.model_dir,
            self._arch_name,
            self._native_sr,
            self._device,
        )

    # ---- core inference -----------------------------------------------------

    def _enhance_native(self, audio_native: np.ndarray) -> np.ndarray:
        """Run GTCRN Distilled v2 on a 1D float32 array at self._native_sr; returns exact same length."""
        if not self._is_initialized:
            self.initialize()

        orig_len = int(audio_native.size)
        if orig_len == 0:
            return np.zeros(0, dtype=np.float32)

        audio_1d = np.ascontiguousarray(np.nan_to_num(audio_native), dtype=np.float32)
        if orig_len < self._n_fft:
            audio_1d = np.pad(audio_1d, (0, self._n_fft - orig_len), mode="constant")

        torch = self._torch
        tensor = torch.from_numpy(audio_1d).unsqueeze(0).to(self._device)
        with self._infer_lock, torch.inference_mode():
            out = self._model(tensor)

        out_np = out.squeeze(0).detach().cpu().numpy().astype(np.float32)
        return _fit_length(out_np, orig_len)

    # ---- array / file mode --------------------------------------------------

    def process_array(self, audio: np.ndarray, sample_rate: int = OUTPUT_SR) -> np.ndarray:
        """Process an in-memory audio array and return a 48 kHz mono float32 array."""
        if audio is None or not isinstance(audio, np.ndarray):
            raise EngineValidationError(
                "Input audio must be a non-null NumPy ndarray",
                engine_name=self.name,
            )
        if sample_rate <= 0:
            raise EngineValidationError(
                f"Invalid sample rate: {sample_rate}. Must be positive.",
                engine_name=self.name,
            )

        if not self._is_initialized:
            self.initialize()

        arr = np.asarray(audio, dtype=np.float32)
        if arr.ndim > 1:
            arr = np.mean(arr, axis=-1)
        elif arr.ndim == 0:
            arr = arr.reshape(-1)

        if arr.size == 0:
            return np.zeros(0, dtype=np.float32)

        arr_48k = _resample(arr, sample_rate, OUTPUT_SR) if sample_rate != OUTPUT_SR else arr
        target_len_48k = int(arr_48k.size)

        arr_native = (
            _resample(arr_48k, OUTPUT_SR, self._native_sr)
            if self._native_sr != OUTPUT_SR
            else arr_48k
        )
        cleaned_native = self._enhance_native(arr_native)
        cleaned_48k = (
            _resample(cleaned_native, self._native_sr, OUTPUT_SR)
            if self._native_sr != OUTPUT_SR
            else cleaned_native
        )
        cleaned_48k = _fit_length(cleaned_48k, target_len_48k)
        return np.clip(np.nan_to_num(cleaned_48k), -1.0, 1.0).astype(np.float32)

    def process_file(self, input_path: str, output_path: str) -> FileProcessResult:
        """Process a full audio file synchronously (Contract CT-02)."""
        t0 = time.perf_counter()
        in_p, out_p = Path(input_path), Path(output_path)

        if not in_p.exists() or not in_p.is_file():
            raise FileNotFoundError(f"Input audio file not found: {input_path}")

        try:
            data, sr = sf.read(str(in_p), dtype="float32")
        except Exception as exc:
            raise EngineProcessingError(
                f"Failed to read input audio file '{input_path}': {exc}",
                engine_name=self.name,
            ) from exc

        total_frames = int(data.shape[0]) if data.ndim > 1 else int(data.size)
        duration = total_frames / float(sr) if sr > 0 else 0.0

        cleaned = self.process_array(data, sr)

        try:
            out_p.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(out_p), cleaned, OUTPUT_SR, subtype="PCM_16")
        except Exception as exc:
            raise EngineProcessingError(
                f"Failed to write output audio file '{output_path}': {exc}",
                engine_name=self.name,
            ) from exc

        elapsed = time.perf_counter() - t0
        rtf = elapsed / duration if duration > 0 else 0.0
        return FileProcessResult(
            status="success",
            output_path=str(out_p.resolve()),
            metrics={
                "elapsed_seconds": round(elapsed, 4),
                "audio_duration_seconds": round(duration, 4),
                "rtf": round(rtf, 4),
                "sample_rate": OUTPUT_SR,
                "native_sample_rate": self._native_sr,
                "channels": 1,
                "model": self.model_name,
                "model_version": self._model_metadata.get("version", "0.1.0"),
                "base_arch": self._arch_name,
                "samples_processed": int(cleaned.size),
            },
            message=f"GTCRN Distilled v2 denoising completed (RTF={rtf:.3f})",
        )

    # ---- streaming mode -----------------------------------------------------

    def reset_stream_state(self, sample_rate: int = OUTPUT_SR) -> GTCRNDistilledV2StreamState:
        return GTCRNDistilledV2StreamState(sample_rate=sample_rate)

    def process_stream_chunk(
        self,
        chunk: np.ndarray,
        sample_rate: int = OUTPUT_SR,
        state: Optional[Any] = None,
    ) -> Tuple[np.ndarray, GTCRNDistilledV2StreamState]:
        t0 = time.perf_counter()
        chunk_clean = self.validate_stream_chunk(chunk, sample_rate)

        if not isinstance(state, GTCRNDistilledV2StreamState):
            state = self.reset_stream_state(sample_rate)
        elif state.sample_rate != sample_rate:
            state.reset()
            state.sample_rate = sample_rate

        if chunk_clean.size == 0:
            return chunk_clean, state

        window = np.concatenate([state.history, chunk_clean])
        try:
            window_native = _resample(window, sample_rate, self._native_sr)
            enhanced_native = self._enhance_native(window_native)
            enhanced = _resample(enhanced_native, self._native_sr, sample_rate)
        except EngineInitializationError:
            raise
        except Exception as exc:
            raise EngineProcessingError(
                f"GTCRN Distilled v2 streaming inference failed: {exc}",
                engine_name=self.name,
                is_streaming=True,
            ) from exc

        n = chunk_clean.size
        lookahead_samples = int(0.010 * sample_rate)
        out_chunk, state.prev_tail = extract_ola_stream_chunk(
            enhanced=enhanced,
            window_len=window.size,
            chunk_len=n,
            prev_tail=state.prev_tail,
            lookahead_samples=lookahead_samples,
        )

        max_hist = int(self.context_seconds * sample_rate)
        state.history = window[-max_hist:].copy() if max_hist > 0 else np.zeros(0, np.float32)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        state.chunk_count += 1
        state.total_samples += n
        state.total_elapsed_ms += elapsed_ms
        state.last_chunk_latency_ms = elapsed_ms
        return out_chunk, state
