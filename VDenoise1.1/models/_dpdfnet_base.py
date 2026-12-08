"""
models/_dpdfnet_base.py - Native ONNX Runtime Base Engine for Ceva-IP/DPDFNet.

Shared base implementation for all 8 DPDFNet speech enhancement variants
(8 kHz, 16 kHz, and 48 kHz High-Resolution) using ONNX Runtime CPUExecutionProvider,
pure-NumPy/SciPy Vorbis-window STFT/ISTFT, true causal stateful streaming, and
hybrid local + Hugging Face auto-download weight resolution.

Note: Leading underscore prevents EngineRegistry from treating this shared base
module as a concrete engine entry during ``models/`` directory scanning.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import logging
import math
import os
from pathlib import Path
import threading
import time
from typing import Any, Deque, Dict, List, Optional, Tuple, Union
from urllib.request import Request, urlopen
import uuid

import numpy as np
import scipy.signal as signal
import soundfile as sf

from src.engine_interface import (
    AudioDenoiseEngine,
    EngineInitializationError,
    EngineProcessingError,
    EngineValidationError,
    FileProcessResult,
)

logger = logging.getLogger(__name__)

OUTPUT_SR = 48000
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_REL_PATH = Path("ml") / "models" / "dpdfnet"
DEFAULT_HF_BASE_URL = "https://huggingface.co"
DEFAULT_HF_REPO = "Ceva-IP/DPDFNet"
DEFAULT_HF_SUBDIR = "onnx"
ATTN_LIMIT_NOISY_FRAME_OFFSET = 4
DOWNLOAD_TIMEOUT_SEC = 60
DOWNLOAD_RETRIES = 3


@dataclass(frozen=True)
class DPDFNetVariantSpec:
    """Static metadata describing one official Ceva-IP/DPDFNet ONNX variant."""

    engine_id: str
    model_key: str
    onnx_filename: str
    native_sr: int
    params_m: float
    macs_g: float
    onnx_mb: float
    display_name: str


DPDFNET_VARIANTS: Dict[str, DPDFNetVariantSpec] = {
    "dpdfnet_baseline": DPDFNetVariantSpec(
        engine_id="dpdfnet_baseline",
        model_key="baseline",
        onnx_filename="baseline.onnx",
        native_sr=16000,
        params_m=2.31,
        macs_g=0.36,
        onnx_mb=8.3,
        display_name="DPDFNet Baseline (DFN2-Style 16kHz)",
    ),
    "dpdfnet2": DPDFNetVariantSpec(
        engine_id="dpdfnet2",
        model_key="dpdfnet2",
        onnx_filename="dpdfnet2.onnx",
        native_sr=16000,
        params_m=2.49,
        macs_g=1.35,
        onnx_mb=9.7,
        display_name="DPDFNet-2 (Balanced 16kHz)",
    ),
    "dpdfnet4": DPDFNetVariantSpec(
        engine_id="dpdfnet4",
        model_key="dpdfnet4",
        onnx_filename="dpdfnet4.onnx",
        native_sr=16000,
        params_m=2.84,
        macs_g=2.36,
        onnx_mb=11.1,
        display_name="DPDFNet-4 (High Quality 16kHz)",
    ),
    "dpdfnet8": DPDFNetVariantSpec(
        engine_id="dpdfnet8",
        model_key="dpdfnet8",
        onnx_filename="dpdfnet8.onnx",
        native_sr=16000,
        params_m=3.54,
        macs_g=4.37,
        onnx_mb=13.9,
        display_name="DPDFNet-8 (Max Quality 16kHz)",
    ),
    "dpdfnet2_8khz": DPDFNetVariantSpec(
        engine_id="dpdfnet2_8khz",
        model_key="dpdfnet2_8khz",
        onnx_filename="dpdfnet2_8khz.onnx",
        native_sr=8000,
        params_m=2.51,
        macs_g=1.29,
        onnx_mb=9.7,
        display_name="DPDFNet-2 (8kHz Narrowband)",
    ),
    "dpdfnet8_8khz": DPDFNetVariantSpec(
        engine_id="dpdfnet8_8khz",
        model_key="dpdfnet8_8khz",
        onnx_filename="dpdfnet8_8khz.onnx",
        native_sr=8000,
        params_m=3.56,
        macs_g=3.99,
        onnx_mb=13.8,
        display_name="DPDFNet-8 (8kHz Narrowband Max)",
    ),
    "dpdfnet2_48khz_hr": DPDFNetVariantSpec(
        engine_id="dpdfnet2_48khz_hr",
        model_key="dpdfnet2_48khz_hr",
        onnx_filename="dpdfnet2_48khz_hr.onnx",
        native_sr=48000,
        params_m=2.58,
        macs_g=2.42,
        onnx_mb=10.0,
        display_name="DPDFNet-2 48kHz HR (Full-Band Realtime)",
    ),
    "dpdfnet8_48khz_hr": DPDFNetVariantSpec(
        engine_id="dpdfnet8_48khz_hr",
        model_key="dpdfnet8_48khz_hr",
        onnx_filename="dpdfnet8_48khz_hr.onnx",
        native_sr=48000,
        params_m=3.63,
        macs_g=7.17,
        onnx_mb=14.2,
        display_name="DPDFNet-8 48kHz HR (Full-Band Max Quality)",
    ),
}


# ==============================================================================
# 1. STREAMING STATE & DSP HELPERS
# ==============================================================================

@dataclass
class DPDFNetStreamState:
    """Stateful causal streaming buffer and RNN state for DPDFNet ONNX inference."""

    rnn_state: Optional[np.ndarray] = None
    in_buf: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    out_ola: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    out_queue: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    noisy_ring: Deque[np.ndarray] = field(
        default_factory=lambda: deque(maxlen=ATTN_LIMIT_NOISY_FRAME_OFFSET)
    )
    sample_rate: int = OUTPUT_SR
    stream_started_output: bool = False
    chunk_count: int = 0
    total_samples: int = 0
    total_elapsed_ms: float = 0.0
    last_chunk_latency_ms: float = 0.0

    def reset(self) -> None:
        self.rnn_state = None
        self.in_buf = np.zeros(0, dtype=np.float32)
        self.out_ola = np.zeros(0, dtype=np.float32)
        self.out_queue = np.zeros(0, dtype=np.float32)
        self.noisy_ring.clear()
        self.stream_started_output = False
        self.chunk_count = 0
        self.total_samples = 0
        self.total_elapsed_ms = 0.0
        self.last_chunk_latency_ms = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chunk_count": self.chunk_count,
            "total_samples": self.total_samples,
            "sample_rate": self.sample_rate,
            "in_buf_samples": int(self.in_buf.size),
            "out_queue_samples": int(self.out_queue.size),
            "total_elapsed_ms": round(self.total_elapsed_ms, 3),
            "last_chunk_latency_ms": round(self.last_chunk_latency_ms, 3),
        }


def vorbis_window(window_len: int) -> np.ndarray:
    """Compute the Vorbis analysis/synthesis window satisfying COLA at 50% overlap."""
    half = window_len / 2.0
    indices = np.arange(window_len, dtype=np.float64)
    s = np.sin(0.5 * np.pi * (indices + 0.5) / half)
    return np.sin(0.5 * np.pi * s * s).astype(np.float32)


def _resample(data: np.ndarray, sr_from: int, sr_to: int) -> np.ndarray:
    """Polyphase resample of a 1D float32 array."""
    if sr_from == sr_to or data.size == 0:
        return data.astype(np.float32, copy=False)
    g = math.gcd(sr_to, sr_from)
    return signal.resample_poly(data, sr_to // g, sr_from // g).astype(np.float32)


def _fit_length(data: np.ndarray, target_len: int) -> np.ndarray:
    """Trim or right-pad a 1D float32 array to match target_len exactly."""
    arr = np.asarray(data, dtype=np.float32).reshape(-1)
    if arr.size == target_len:
        return arr
    if arr.size > target_len:
        return arr[:target_len]
    out = np.zeros(target_len, dtype=np.float32)
    out[: arr.size] = arr
    return out


def _normalize_atten_lim_db(
    value: Optional[float], engine_name: Optional[str] = None
) -> Optional[float]:
    """Normalize attenuation limit (None, inf, or >= 100.0 -> None = unlimited)."""
    if value is None:
        return None
    val = float(value)
    if math.isnan(val) or val < 0.0:
        raise EngineValidationError(
            f"Invalid atten_lim_db={value}: must be non-negative.",
            engine_name=engine_name,
        )
    if math.isinf(val) or val >= 100.0:
        return None
    return val


def _stft_centered(
    waveform: np.ndarray,
    win_len: int,
    hop_size: int,
    window: np.ndarray,
) -> np.ndarray:
    """Pure-NumPy centered reflection-padded STFT returning (1, T, F, 2) float32."""
    x = np.asarray(waveform, dtype=np.float32).reshape(-1)
    pad = win_len // 2
    pad_mode = "reflect" if x.size > pad else "edge"
    y_pad = np.pad(x, (pad, pad), mode=pad_mode) if x.size > 0 else np.zeros(win_len, dtype=np.float32)
    if y_pad.size < win_len:
        y_pad = np.pad(y_pad, (0, win_len - y_pad.size), mode="constant")

    frames = np.lib.stride_tricks.sliding_window_view(y_pad, win_len)[::hop_size]
    windowed = frames * window[np.newaxis, :]
    spec = np.fft.rfft(windowed, n=win_len, axis=-1)
    spec_ri = np.stack(
        [spec.real.astype(np.float32), spec.imag.astype(np.float32)],
        axis=-1,
    )
    return np.ascontiguousarray(spec_ri[np.newaxis, ...], dtype=np.float32)


def _istft_centered(
    spec_ri: np.ndarray,
    win_len: int,
    hop_size: int,
    window: np.ndarray,
) -> np.ndarray:
    """Pure-NumPy centered overlap-add ISTFT from (1, T, F, 2) float32."""
    spec_c = np.asarray(spec_ri[0], dtype=np.float32)
    n_frames = int(spec_c.shape[0])
    if n_frames == 0:
        return np.zeros(0, dtype=np.float32)

    complex_spec = spec_c[..., 0] + 1j * spec_c[..., 1]
    frames = np.fft.irfft(complex_spec, n=win_len, axis=-1).astype(np.float32) * window[np.newaxis, :]

    out_len = win_len + (n_frames - 1) * hop_size
    out = np.zeros(out_len, dtype=np.float32)
    win_sq_sum = np.zeros(out_len, dtype=np.float32)
    win_sq = window * window

    for t in range(n_frames):
        start = t * hop_size
        out[start : start + win_len] += frames[t]
        win_sq_sum[start : start + win_len] += win_sq

    valid = win_sq_sum > 1e-8
    out[valid] /= win_sq_sum[valid]

    pad = win_len // 2
    if out.size <= 2 * pad:
        return np.zeros(0, dtype=np.float32)
    return np.ascontiguousarray(out[pad : out_len - pad], dtype=np.float32)


def _apply_attn_limit_offline(
    spec_noisy: np.ndarray,
    spec_enh: np.ndarray,
    attn_limit_db: Optional[float],
) -> np.ndarray:
    """Blend enhanced spectrum with 4-frame-aligned noisy input to cap suppression."""
    if attn_limit_db is None:
        return np.asarray(spec_enh, dtype=np.float32)

    noisy = np.asarray(spec_noisy, dtype=np.float32)
    enhanced = np.asarray(spec_enh, dtype=np.float32)
    aligned_noisy = np.zeros_like(noisy, dtype=np.float32)
    if noisy.shape[1] > ATTN_LIMIT_NOISY_FRAME_OFFSET:
        aligned_noisy[:, ATTN_LIMIT_NOISY_FRAME_OFFSET:, :, :] = noisy[
            :, :-ATTN_LIMIT_NOISY_FRAME_OFFSET, :, :
        ]

    alpha = float(10.0 ** (-float(attn_limit_db) / 20.0))
    return np.ascontiguousarray(alpha * aligned_noisy + (1.0 - alpha) * enhanced, dtype=np.float32)


# ==============================================================================
# 2. MODEL DIRECTORY & HYBRID DOWNLOADER
# ==============================================================================

_DOWNLOAD_LOCK = threading.Lock()


def _resolve_model_dir(custom_dir: Optional[Union[str, Path]] = None) -> Path:
    """Resolve the directory storing DPDFNet .onnx files."""
    if custom_dir is not None and str(custom_dir).strip():
        p = Path(custom_dir)
        return (p if p.is_absolute() else (PROJECT_ROOT / p)).resolve()

    env_dir = os.environ.get("DPDFNET_MODEL_DIR", "").strip()
    if env_dir:
        p_env = Path(env_dir)
        return (p_env if p_env.is_absolute() else (PROJECT_ROOT / p_env)).resolve()

    candidates = [
        PROJECT_ROOT / DEFAULT_MODEL_REL_PATH,
        PROJECT_ROOT.parent / DEFAULT_MODEL_REL_PATH,
        PROJECT_ROOT / "models" / "dpdfnet",
    ]
    for cand in candidates:
        if cand.exists() and cand.is_dir():
            return cand.resolve()

    return (PROJECT_ROOT / DEFAULT_MODEL_REL_PATH).resolve()


def _build_hf_onnx_url(onnx_filename: str) -> str:
    base = os.environ.get("DPDFNET_HF_BASE_URL", DEFAULT_HF_BASE_URL).rstrip("/")
    repo = os.environ.get("DPDFNET_HF_REPO", DEFAULT_HF_REPO).strip("/")
    subdir = os.environ.get("DPDFNET_HF_SUBDIR", DEFAULT_HF_SUBDIR).strip("/")
    revision = os.environ.get("DPDFNET_HF_REVISION", "main").strip("/") or "main"
    rel = f"{subdir}/{onnx_filename}" if subdir else onnx_filename
    return f"{base}/{repo}/resolve/{revision}/{rel}"


def ensure_onnx_file(
    model_dir: Path,
    onnx_filename: str,
    *,
    auto_download: bool = True,
    engine_name: Optional[str] = None,
) -> Path:
    """
    Locate ``model_dir / onnx_filename`` locally, or atomically download it from
    Hugging Face ``Ceva-IP/DPDFNet`` if missing and ``auto_download`` is True.
    """
    target_path = model_dir / onnx_filename
    if target_path.is_file() and target_path.stat().st_size > 0:
        return target_path

    if not auto_download:
        raise EngineInitializationError(
            f"Không tìm thấy tệp ONNX '{onnx_filename}' trong '{model_dir}'.",
            engine_name=engine_name,
        )

    with _DOWNLOAD_LOCK:
        if target_path.is_file() and target_path.stat().st_size > 0:
            return target_path

        model_dir.mkdir(parents=True, exist_ok=True)
        url = _build_hf_onnx_url(onnx_filename)
        last_exc: Optional[Exception] = None

        for attempt in range(1, DOWNLOAD_RETRIES + 1):
            tmp_path = model_dir / f".{onnx_filename}.{uuid.uuid4().hex[:8]}.tmp"
            try:
                logger.info(
                    "[%s] Downloading '%s' from %s (attempt %d/%d)...",
                    engine_name or "dpdfnet",
                    onnx_filename,
                    url,
                    attempt,
                    DOWNLOAD_RETRIES,
                )
                req = Request(url, headers={"User-Agent": "AcousticStudio-DPDFNet/1.0"})
                with urlopen(req, timeout=DOWNLOAD_TIMEOUT_SEC) as resp:
                    status = getattr(resp, "status", 200)
                    if status >= 400:
                        raise IOError(f"HTTP {status} from {url}")
                    bytes_written = 0
                    with open(tmp_path, "wb") as fout:
                        while True:
                            chunk = resp.read(1024 * 1024)
                            if not chunk:
                                break
                            fout.write(chunk)
                            bytes_written += len(chunk)
                    if bytes_written <= 0:
                        raise IOError(f"Empty download payload from {url}")
                os.replace(tmp_path, target_path)
                logger.info(
                    "[%s] Saved '%s' (%.2f MB)",
                    engine_name or "dpdfnet",
                    target_path,
                    target_path.stat().st_size / (1024.0 * 1024.0),
                )
                return target_path
            except Exception as exc:
                last_exc = exc
                if tmp_path.exists():
                    try:
                        tmp_path.unlink()
                    except OSError:
                        pass
                if attempt < DOWNLOAD_RETRIES:
                    time.sleep(0.5 * attempt)

        raise EngineInitializationError(
            f"Không thể tải mô hình DPDFNet '{onnx_filename}' từ '{url}': {last_exc}",
            engine_name=engine_name,
            cause=last_exc,
        )


def _load_init_state_from_session(session: Any, engine_name: str) -> np.ndarray:
    """Extract initial normalized RNN/norm state vector from ONNX custom metadata."""
    if len(session.get_inputs()) < 2 or len(session.get_outputs()) < 2:
        raise EngineInitializationError(
            "Mô hình ONNX DPDFNet không đúng chữ ký 2 input / 2 output (spec, state).",
            engine_name=engine_name,
        )

    meta = session.get_modelmeta().custom_metadata_map
    try:
        state_size = int(meta["state_size"])
        erb_norm_size = int(meta["erb_norm_state_size"])
        spec_norm_size = int(meta["spec_norm_state_size"])
        erb_init = np.array([float(x) for x in meta["erb_norm_init"].split(",")], dtype=np.float32)
        spec_init = np.array([float(x) for x in meta["spec_norm_init"].split(",")], dtype=np.float32)
    except Exception as exc:
        raise EngineInitializationError(
            f"Thiếu hoặc sai metadata trạng thái trong ONNX DPDFNet: {exc}",
            engine_name=engine_name,
            cause=exc,
        ) from exc

    init_state = np.zeros(state_size, dtype=np.float32)
    init_state[0:erb_norm_size] = erb_init
    init_state[erb_norm_size : erb_norm_size + spec_norm_size] = spec_init
    return np.ascontiguousarray(init_state)


def _infer_win_len(session: Any, default_sr: int) -> int:
    """Infer STFT window length from ONNX spec tensor shape."""
    spec_shape = session.get_inputs()[0].shape
    freq_bins = spec_shape[-2] if len(spec_shape) >= 2 else None
    if isinstance(freq_bins, int) and freq_bins > 1:
        return int((freq_bins - 1) * 2)
    return int(round(default_sr * 0.02))


# ==============================================================================
# 3. BASE ENGINE CLASS
# ==============================================================================

class DPDFNetBaseEngine(AudioDenoiseEngine):
    """Base ONNX Runtime engine for all Ceva-IP/DPDFNet speech enhancement variants."""

    VARIANT_KEY: str = "dpdfnet2"

    def __init__(
        self,
        model_base_dir: Optional[Union[str, Path]] = None,
        atten_lim_db: Optional[float] = None,
        auto_download: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if self.VARIANT_KEY not in DPDFNET_VARIANTS:
            raise EngineInitializationError(
                f"Unknown DPDFNet variant '{self.VARIANT_KEY}'",
                engine_name=self.VARIANT_KEY,
            )

        self.spec: DPDFNetVariantSpec = DPDFNET_VARIANTS[self.VARIANT_KEY]
        self.model_dir: Path = _resolve_model_dir(model_base_dir)
        self.auto_download: bool = bool(auto_download)

        if atten_lim_db is None:
            env_atten = os.environ.get("DPDFNET_ATTN_LIMIT_DB", "").strip()
            if env_atten:
                try:
                    atten_lim_db = float(env_atten)
                except ValueError as exc:
                    raise EngineValidationError(
                        f"Invalid DPDFNET_ATTN_LIMIT_DB='{env_atten}': {exc}",
                        engine_name=self.spec.engine_id,
                    ) from exc

        self.atten_lim_db: Optional[float] = _normalize_atten_lim_db(
            atten_lim_db, engine_name=self.spec.engine_id
        )

        self._session: Any = None
        self._init_state: np.ndarray = np.zeros(0, dtype=np.float32)
        self._in_spec_name: str = ""
        self._in_state_name: str = ""
        self._out_spec_name: str = ""
        self._out_state_name: str = ""
        self._native_sr: int = self.spec.native_sr
        self._win_len: int = int(round(self.spec.native_sr * 0.02))
        self._hop_size: int = self._win_len // 2
        self._window: np.ndarray = vorbis_window(self._win_len)
        self._onnx_path: Optional[Path] = None
        self._infer_lock = threading.Lock()

    # ---- properties & attenuation limit controls ----------------------------

    @property
    def name(self) -> str:
        return self.spec.engine_id

    @property
    def description(self) -> str:
        return (
            f"{self.spec.display_name} "
            f"(native_sr={self._native_sr} Hz, params={self.spec.params_m}M, "
            f"MACs={self.spec.macs_g}G)"
        )

    @property
    def supported_sample_rates(self) -> List[int]:
        return [8000, 16000, 22050, 32000, 44100, 48000]

    @property
    def supports_atten_lim_db(self) -> bool:
        return True

    def get_atten_lim_db(self) -> Optional[float]:
        with self._infer_lock:
            return self.atten_lim_db

    def set_atten_lim_db(self, atten_lim_db: Optional[float]) -> None:
        normalized = _normalize_atten_lim_db(atten_lim_db, engine_name=self.name)
        with self._infer_lock:
            self.atten_lim_db = normalized

    # ---- lifecycle ----------------------------------------------------------

    def initialize(self, **kwargs: Any) -> None:
        """Ensure local ONNX file exists, lazily import onnxruntime, and build CPU session."""
        if self._is_initialized and self._session is not None:
            return

        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise EngineInitializationError(
                "Thiếu thư viện onnxruntime để chạy DPDFNet. Cài bằng: "
                f"pip install onnxruntime (chi tiết: {exc})",
                engine_name=self.name,
                cause=exc,
            ) from exc

        onnx_path = ensure_onnx_file(
            self.model_dir,
            self.spec.onnx_filename,
            auto_download=self.auto_download,
            engine_name=self.name,
        )

        try:
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            options.inter_op_num_threads = 1
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

            session = ort.InferenceSession(
                str(onnx_path),
                sess_options=options,
                providers=["CPUExecutionProvider"],
            )
            init_state = _load_init_state_from_session(session, self.name)
        except EngineInitializationError:
            raise
        except Exception as exc:
            raise EngineInitializationError(
                f"Không thể khởi tạo phiên ONNX Runtime cho '{onnx_path}': {exc}",
                engine_name=self.name,
                cause=exc,
            ) from exc

        win_len = _infer_win_len(session, self.spec.native_sr)
        hop_size = max(1, win_len // 2)

        self._session = session
        self._init_state = init_state
        self._in_spec_name = session.get_inputs()[0].name
        self._in_state_name = session.get_inputs()[1].name
        self._out_spec_name = session.get_outputs()[0].name
        self._out_state_name = session.get_outputs()[1].name
        self._win_len = win_len
        self._hop_size = hop_size
        self._window = vorbis_window(win_len)
        self._onnx_path = onnx_path
        self._is_initialized = True
        logger.info(
            "Initialized %s (onnx='%s', native_sr=%d, win_len=%d, state_size=%d)",
            self.__class__.__name__,
            onnx_path,
            self._native_sr,
            self._win_len,
            int(self._init_state.size),
        )

    # ---- offline inference --------------------------------------------------

    def _enhance_native(self, audio_native: np.ndarray) -> np.ndarray:
        """Run DPDFNet ONNX offline enhancement on 1D float32 audio at native_sr."""
        if not self._is_initialized or self._session is None:
            self.initialize()

        orig_len = int(audio_native.size)
        if orig_len == 0:
            return np.zeros(0, dtype=np.float32)

        audio_1d = np.ascontiguousarray(
            np.nan_to_num(audio_native, nan=0.0, posinf=1.0, neginf=-1.0),
            dtype=np.float32,
        )
        # Pad 2 * win_len (4 hops) at the end to compensate for the 4-frame lookahead shift
        # without truncating short inputs (< 2 * win_len samples).
        waveform_padded = np.pad(audio_1d, (0, self._win_len * 2), mode="constant")
        spec_r = _stft_centered(waveform_padded, self._win_len, self._hop_size, self._window)

        total_frames = int(spec_r.shape[1])
        if total_frames == 0:
            return audio_1d

        with self._infer_lock:
            atten_lim_db = self.atten_lim_db
            state = self._init_state.copy()
            frames: List[np.ndarray] = []
            for t in range(total_frames):
                spec_t = np.ascontiguousarray(spec_r[:, t : t + 1, :, :], dtype=np.float32)
                spec_e_t, state = self._session.run(
                    [self._out_spec_name, self._out_state_name],
                    {self._in_spec_name: spec_t, self._in_state_name: state},
                )
                frames.append(np.ascontiguousarray(spec_e_t, dtype=np.float32))

        spec_e = np.concatenate(frames, axis=1)
        spec_e = _apply_attn_limit_offline(spec_r, spec_e, atten_lim_db)
        enhanced_full = _istft_centered(spec_e, self._win_len, self._hop_size, self._window)
        aligned = enhanced_full[self._win_len * 2 :]
        return _fit_length(aligned, orig_len)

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

        arr = np.nan_to_num(arr, copy=False, nan=0.0, posinf=1.0, neginf=-1.0)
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
                "model": self.spec.model_key,
                "base_arch": "DPDFNet",
                "atten_lim_db": self.get_atten_lim_db(),
                "samples_processed": int(cleaned.size),
            },
            message=f"{self.spec.display_name} denoising completed (RTF={rtf:.3f})",
        )

    # ---- true causal stateful streaming mode --------------------------------

    def reset_stream_state(self, sample_rate: int = OUTPUT_SR) -> DPDFNetStreamState:
        return DPDFNetStreamState(sample_rate=sample_rate)

    def process_stream_chunk(
        self,
        chunk: np.ndarray,
        sample_rate: int = OUTPUT_SR,
        state: Optional[Any] = None,
    ) -> Tuple[np.ndarray, DPDFNetStreamState]:
        """
        Process a streaming audio chunk with persistent RNN state & causal OLA STFT/ISTFT.

        Always returns an array of the exact same sample count as the validated input chunk.
        """
        t0 = time.perf_counter()
        chunk_clean = self.validate_stream_chunk(chunk, sample_rate)

        if not self._is_initialized or self._session is None:
            self.initialize()

        if not isinstance(state, DPDFNetStreamState):
            state = self.reset_stream_state(sample_rate)
        elif state.sample_rate != sample_rate:
            state.reset()
            state.sample_rate = sample_rate

        if chunk_clean.size == 0:
            return chunk_clean, state

        if state.rnn_state is None or state.out_ola.size != self._win_len:
            state.rnn_state = self._init_state.copy()
            state.out_ola = np.zeros(self._win_len, dtype=np.float32)

        n = int(chunk_clean.size)
        try:
            chunk_native = (
                _resample(chunk_clean, sample_rate, self._native_sr)
                if sample_rate != self._native_sr
                else chunk_clean
            )
            state.in_buf = np.concatenate([state.in_buf, chunk_native])

            committed_frames: List[np.ndarray] = []
            with self._infer_lock:
                atten_lim_db = self.atten_lim_db
                alpha = (
                    float(10.0 ** (-float(atten_lim_db) / 20.0))
                    if atten_lim_db is not None
                    else None
                )
                while state.in_buf.size >= self._win_len:
                    windowed = state.in_buf[: self._win_len] * self._window
                    spec_complex = np.fft.rfft(windowed, n=self._win_len)
                    spec_ri = np.stack(
                        [
                            spec_complex.real.astype(np.float32),
                            spec_complex.imag.astype(np.float32),
                        ],
                        axis=-1,
                    )
                    spec_t = np.ascontiguousarray(spec_ri[np.newaxis, np.newaxis, :, :], dtype=np.float32)

                    spec_e_t, state.rnn_state = self._session.run(
                        [self._out_spec_name, self._out_state_name],
                        {self._in_spec_name: spec_t, self._in_state_name: state.rnn_state},
                    )
                    spec_e_t = np.ascontiguousarray(spec_e_t, dtype=np.float32)

                    if len(state.noisy_ring) == ATTN_LIMIT_NOISY_FRAME_OFFSET:
                        delayed_noisy = state.noisy_ring[0]
                    else:
                        delayed_noisy = np.zeros_like(spec_t)
                    state.noisy_ring.append(spec_t)

                    if alpha is not None:
                        spec_e_t = np.ascontiguousarray(
                            alpha * delayed_noisy + (1.0 - alpha) * spec_e_t,
                            dtype=np.float32,
                        )

                    ri = spec_e_t[0, 0]
                    complex_frame = ri[:, 0] + 1j * ri[:, 1]
                    time_frame = (
                        np.fft.irfft(complex_frame, n=self._win_len) * self._window
                    ).astype(np.float32)

                    state.out_ola += time_frame
                    committed_frames.append(state.out_ola[: self._hop_size].copy())
                    state.out_ola[: self._win_len - self._hop_size] = state.out_ola[self._hop_size :]
                    state.out_ola[self._win_len - self._hop_size :] = 0.0
                    state.in_buf = state.in_buf[self._hop_size :]

            if committed_frames:
                enhanced_native = np.concatenate(committed_frames)
                enhanced_out = (
                    _resample(enhanced_native, self._native_sr, sample_rate)
                    if self._native_sr != sample_rate
                    else enhanced_native
                )
                state.out_queue = np.concatenate([state.out_queue, enhanced_out])

            if state.out_queue.size >= n:
                out_chunk = state.out_queue[:n].copy()
                state.out_queue = state.out_queue[n:]
                state.stream_started_output = True
            else:
                avail = int(state.out_queue.size)
                pad_len = n - avail
                if not state.stream_started_output:
                    out_chunk = np.concatenate(
                        [np.zeros(pad_len, dtype=np.float32), state.out_queue]
                    )
                    if avail > 0:
                        state.stream_started_output = True
                else:
                    fill_val = float(state.out_queue[-1]) if avail > 0 else 0.0
                    out_chunk = np.concatenate(
                        [state.out_queue, np.full(pad_len, fill_val, dtype=np.float32)]
                    )
                state.out_queue = np.zeros(0, dtype=np.float32)
        except EngineInitializationError:
            raise
        except Exception as exc:
            raise EngineProcessingError(
                f"{self.spec.display_name} streaming inference failed: {exc}",
                engine_name=self.name,
                is_streaming=True,
            ) from exc

        out_chunk = np.clip(np.nan_to_num(out_chunk), -1.0, 1.0).astype(np.float32)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        state.chunk_count += 1
        state.total_samples += n
        state.total_elapsed_ms += elapsed_ms
        state.last_chunk_latency_ms = elapsed_ms
        return out_chunk, state
