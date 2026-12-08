"""
src/webrtc_stream.py - True Real-Time WebRTC Audio Streaming Backend & Client UI.

Implements bidirectional low-latency WebRTC audio streaming via ``aiortc`` and
``PyAV`` mounted alongside the Gradio 6.31.0 application on FastAPI/Uvicorn.

Why this exists:
Gradio's ``gr.Audio(streaming=True)`` with a non-generator ``.stream()`` handler
writes a discrete static WAV file every tick and forces the browser audio player
to tear down and reload every 200ms, causing constant audible stuttering.
This module replaces that path with a continuous 48 kHz Opus/RTP WebRTC
media stream backed by a dedicated per-session DSP worker thread and jitter
buffer, while keeping all ``aiortc``/``av``/``fastapi`` imports isolated from
``app.py`` (preserving Layer 3 architectural decoupling).
"""

from __future__ import annotations

import asyncio
from collections import deque
from contextlib import asynccontextmanager
from fractions import Fraction
import logging
import math
import os
import socket
import threading
import time
from typing import Any, Deque, Dict, List, Optional, Tuple
import uuid

import gradio as gr
import numpy as np

from src.audio_io import downmix_to_mono
from src.engine_interface import EngineRegistry

try:
    import av
    from aiortc import (
        MediaStreamTrack,
        RTCConfiguration,
        RTCIceServer,
        RTCPeerConnection,
        RTCSessionDescription,
    )
    from aiortc.mediastreams import MediaStreamError

    WEBRTC_DEPS_AVAILABLE = True
    _WEBRTC_IMPORT_ERROR: Optional[str] = None
except Exception as exc:  # pragma: no cover - environment fallback
    av = None  # type: ignore[assignment]
    MediaStreamTrack = object  # type: ignore[assignment,misc]
    RTCConfiguration = None  # type: ignore[assignment]
    RTCIceServer = None  # type: ignore[assignment]
    RTCPeerConnection = None  # type: ignore[assignment]
    RTCSessionDescription = None  # type: ignore[assignment]
    MediaStreamError = Exception  # type: ignore[assignment,misc]
    WEBRTC_DEPS_AVAILABLE = False
    _WEBRTC_IMPORT_ERROR = str(exc)

try:
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import JSONResponse
    from pydantic import BaseModel
    import uvicorn

    SERVER_DEPS_AVAILABLE = True
except Exception as exc:  # pragma: no cover - environment fallback
    FastAPI = None  # type: ignore[assignment]
    HTTPException = Exception  # type: ignore[assignment,misc]
    JSONResponse = None  # type: ignore[assignment]
    BaseModel = object  # type: ignore[assignment,misc]
    uvicorn = None  # type: ignore[assignment]
    SERVER_DEPS_AVAILABLE = False
    _WEBRTC_IMPORT_ERROR = _WEBRTC_IMPORT_ERROR or str(exc)

logger = logging.getLogger(__name__)

WEBRTC_SR = 48000
FRAME_SAMPLES = 960          # 20 ms RTP Opus frame at 48 kHz
HOP_SAMPLES = 4800           # 100 ms DSP processing block at 48 kHz
JITTER_PREFILL_SAMPLES = 4800  # 100 ms initial playout buffer to prevent startup stutter
MAX_INPUT_SAMPLES = 19200    # 400 ms max input backlog (drop older excess if CPU stalls)
MAX_OUTPUT_SAMPLES = 24000   # 500 ms max playout backlog to cap end-to-end latency
UNDERRUN_FADE_SAMPLES = 64   # Smooth ramp-to-zero on buffer underrun to avoid clicks
DTLS_MAX_DATAGRAM_BYTES = 1200


def _split_dtls_datagrams(raw: bytes, max_datagram: int = DTLS_MAX_DATAGRAM_BYTES) -> List[bytes]:
    """
    Split raw DTLS bytes drained from OpenSSL's memory BIO along 13-byte DTLS
    record boundaries into UDP datagrams <= ``max_datagram`` bytes.

    Why this is required:
    OpenSSL 3.5+/4.x (bundled in modern ``cryptography``/``pyOpenSSL`` wheels)
    emits >1500-byte fragmented DTLS ClientHello/ServerHello flights (e.g.
    7x256-byte records = 1656 bytes with ML-KEM hybrid keyshares). ``aiortc``'s
    default ``_write_ssl()`` performs a single ``bio_read(1500)``, slicing a
    DTLS record in half and stranding the trailing bytes in the BIO so the DTLS
    handshake times out forever while ICE reports connected.
    """
    if not raw:
        return []

    records: List[bytes] = []
    pos = 0
    n = len(raw)
    while pos + 13 <= n:
        content_type = raw[pos]
        if not (20 <= content_type <= 63):
            break
        rec_len = int.from_bytes(raw[pos + 11 : pos + 13], "big")
        rec_end = pos + 13 + rec_len
        if rec_end > n:
            break
        records.append(raw[pos:rec_end])
        pos = rec_end

    if pos < n:
        records.append(raw[pos:])

    datagrams: List[bytes] = []
    cur = bytearray()
    for rec in records:
        if cur and len(cur) + len(rec) > max_datagram:
            datagrams.append(bytes(cur))
            cur = bytearray()
        cur.extend(rec)
    if cur:
        datagrams.append(bytes(cur))
    return datagrams


def _apply_aiortc_compat_patches() -> None:
    """Apply idempotent runtime compatibility fixes to aiortc DTLS and aioice ICE."""
    if not WEBRTC_DEPS_AVAILABLE:
        return

    # 1. Fix aiortc RTCDtlsTransport._write_ssl() truncation on OpenSSL 3.5+/4.x
    try:
        from OpenSSL import SSL
        from aiortc.rtcdtlstransport import RTCDtlsTransport

        if not getattr(RTCDtlsTransport, "_vd_dtls_bio_patched", False):
            async def _patched_write_ssl(self: Any) -> None:
                chunks: List[bytes] = []
                while True:
                    try:
                        part = self._ssl.bio_read(4096)
                    except SSL.Error:
                        break
                    if not part:
                        break
                    chunks.append(part)
                if not chunks:
                    return
                raw = b"".join(chunks)
                for dgram in _split_dtls_datagrams(raw, max_datagram=DTLS_MAX_DATAGRAM_BYTES):
                    await self.transport._send(dgram)
                    if hasattr(self, "_RTCDtlsTransport__tx_bytes"):
                        self._RTCDtlsTransport__tx_bytes += len(dgram)
                    if hasattr(self, "_RTCDtlsTransport__tx_packets"):
                        self._RTCDtlsTransport__tx_packets += 1

            RTCDtlsTransport._write_ssl = _patched_write_ssl  # type: ignore[method-assign]
            RTCDtlsTransport._vd_dtls_bio_patched = True  # type: ignore[attr-defined]
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("Could not apply aiortc DTLS BIO compatibility patch: %s", exc)

    # 2. Ensure aioice prioritizes reachable IPv4 addresses, drops unbindable APIPA
    #    (169.254.x.x), and includes 127.0.0.1 fallback for offline/firewalled localhost.
    try:
        import aioice.ice as _aioice_ice

        if not getattr(_aioice_ice, "_vd_host_addrs_patched", False):
            _orig_get_host_addresses = _aioice_ice.get_host_addresses

            def _patched_get_host_addresses(use_ipv4: bool, use_ipv6: bool) -> List[str]:
                raw_addrs = _orig_get_host_addresses(use_ipv4=use_ipv4, use_ipv6=use_ipv6)
                ipv4: List[str] = []
                ipv6: List[str] = []
                seen = set()
                for addr in raw_addrs:
                    if not isinstance(addr, str) or addr in seen:
                        continue
                    if ":" in addr:
                        if use_ipv6:
                            ipv6.append(addr)
                            seen.add(addr)
                    else:
                        if use_ipv4 and not addr.startswith("169.254."):
                            ipv4.append(addr)
                            seen.add(addr)
                if use_ipv4 and "127.0.0.1" not in seen:
                    ipv4.append("127.0.0.1")
                return ipv4 + ipv6

            _aioice_ice.get_host_addresses = _patched_get_host_addresses  # type: ignore[assignment]
            _aioice_ice._vd_host_addrs_patched = True  # type: ignore[attr-defined]
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("Could not apply aioice host address compatibility patch: %s", exc)


_apply_aiortc_compat_patches()


def _build_server_rtc_configuration() -> Any:
    """
    Build server RTCPeerConnection configuration.
    Defaults to no external STUN servers (matching the browser client) so local/LAN
    sessions connect immediately even when offline or behind strict firewalls.
    Set WEBRTC_STUN_SERVER (comma-separated URLs) to enable STUN for WAN setups.
    """
    ice_servers: List[Any] = []
    stun_env = os.environ.get("WEBRTC_STUN_SERVER", "").strip()
    if stun_env and RTCIceServer is not None:
        for url in [u.strip() for u in stun_env.split(",") if u.strip()]:
            ice_servers.append(RTCIceServer(urls=url))
    return RTCConfiguration(iceServers=ice_servers) if RTCConfiguration is not None else None


def is_webrtc_available() -> bool:
    """Return True when both aiortc/PyAV and FastAPI/Uvicorn are importable."""
    return bool(WEBRTC_DEPS_AVAILABLE and SERVER_DEPS_AVAILABLE)


def _level_to_dbfs(level: float, floor_db: float = -60.0) -> float:
    if not math.isfinite(level) or level <= 1e-6:
        return floor_db
    return max(floor_db, min(0.0, 20.0 * math.log10(level)))


_UNSET = object()


def _normalize_atten_lim(val: Optional[float]) -> Optional[float]:
    if val is None:
        return None
    f = float(val)
    if math.isnan(f) or math.isinf(f) or f >= 100.0:
        return None
    return max(0.0, f)


# ==============================================================================
# 1. PER-SESSION REAL-TIME DSP BUFFER & WORKER THREAD
# ==============================================================================

class WebRTCDenoiseSession:
    """
    Thread-safe real-time audio denoising session decoupling WebRTC 20ms RTP I/O
    from neural engine chunk inference via a dedicated background worker thread.
    """

    def __init__(
        self,
        session_id: Optional[str] = None,
        engine_name: str = "dfnet2",
        stream_mode: str = "wet",
        mix_pct: float = 100.0,
        atten_lim_db: Optional[float] = None,
        hop_samples: int = HOP_SAMPLES,
        prefill_samples: int = JITTER_PREFILL_SAMPLES,
    ) -> None:
        self.session_id: str = session_id or uuid.uuid4().hex[:12]
        self.hop_samples: int = max(FRAME_SAMPLES, int(hop_samples))
        self.prefill_samples: int = max(0, int(prefill_samples))

        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()

        self._engine_name: str = (engine_name or "dfnet2").strip().lower()
        self._stream_mode: str = "dry" if str(stream_mode).strip().lower() == "dry" else "wet"
        self._mix_pct: int = int(max(0, min(100, round(float(mix_pct)))))
        self._atten_lim_db: Optional[float] = _normalize_atten_lim(atten_lim_db)
        self._connection_state: str = "new"
        self._frames_received: int = 0
        self._last_error: Optional[str] = None

        self._engine_state: Any = None
        self._engine_dirty: bool = True

        self._in_chunks: Deque[np.ndarray] = deque()
        self._in_total: int = 0
        self._out_chunks: Deque[np.ndarray] = deque()
        self._out_total: int = 0
        self._prefilled: bool = self.prefill_samples == 0
        self._last_sample: float = 0.0
        self._underruns: int = 0

        self._metrics: Dict[str, Any] = self._empty_metrics()
        self._worker: Optional[threading.Thread] = None

    def _empty_metrics(self) -> Dict[str, Any]:
        return {
            "chunk_count": 0,
            "total_samples": 0,
            "session_duration_sec": 0.0,
            "chunk_ms": (self.hop_samples / float(WEBRTC_SR)) * 1000.0,
            "last_latency_ms": 0.0,
            "ema_latency_ms": 0.0,
            "last_rtf": 0.0,
            "ema_rtf": 0.0,
            "sample_rate": WEBRTC_SR,
            "input_channels": 1,
            "input_dtype": "float32",
            "in_rms_dbfs": -60.0,
            "in_peak_dbfs": -60.0,
            "out_rms_dbfs": -60.0,
            "out_peak_dbfs": -60.0,
            "attenuation_db": 0.0,
            "clipping": False,
            "buffer_ms": 0.0,
            "underruns": 0,
            "transport": "webrtc",
        }

    def start(self) -> None:
        """Start the background DSP worker thread (idempotent)."""
        with self._lock:
            if self._worker is not None and self._worker.is_alive():
                return
            self._stop.clear()
            self._worker = threading.Thread(
                target=self._worker_loop,
                name=f"webrtc-dsp-{self.session_id}",
                daemon=True,
            )
            self._worker.start()

    def stop(self, timeout: float = 1.5) -> None:
        """Signal the background DSP worker thread to terminate and wait briefly."""
        self._stop.set()
        self._wake.set()
        worker = self._worker
        if worker is not None and worker.is_alive() and threading.current_thread() is not worker:
            worker.join(timeout=timeout)
        with self._lock:
            self._connection_state = "closed"

    def set_connection_state(self, state: str) -> None:
        with self._lock:
            self._connection_state = str(state)

    def set_last_error(self, message: Optional[str]) -> None:
        with self._lock:
            self._last_error = str(message) if message else None

    def record_frame_received(self) -> None:
        with self._lock:
            self._frames_received += 1

    def update_config(
        self,
        engine_name: Optional[str] = None,
        stream_mode: Optional[str] = None,
        mix_pct: Optional[float] = None,
        atten_lim_db: Any = _UNSET,
    ) -> None:
        """Update AI engine, Dry/Wet bypass mode, mix percentage, or attenuation limit live mid-stream."""
        with self._lock:
            if engine_name is not None and str(engine_name).strip():
                new_engine = str(engine_name).strip().lower()
                if new_engine != self._engine_name:
                    self._engine_name = new_engine
                    self._engine_state = None
                    self._engine_dirty = True
            if stream_mode is not None:
                self._stream_mode = "dry" if str(stream_mode).strip().lower() == "dry" else "wet"
            if mix_pct is not None:
                self._mix_pct = int(max(0, min(100, round(float(mix_pct)))))
            if atten_lim_db is not _UNSET:
                self._atten_lim_db = _normalize_atten_lim(atten_lim_db)
        self._wake.set()

    def reset_state(self, engine_name: Optional[str] = None) -> None:
        """Clear audio jitter buffers, AI streaming state, and session metrics."""
        with self._lock:
            if engine_name is not None and str(engine_name).strip():
                self._engine_name = str(engine_name).strip().lower()
            self._engine_state = None
            self._engine_dirty = True
            self._in_chunks.clear()
            self._in_total = 0
            self._out_chunks.clear()
            self._out_total = 0
            self._prefilled = self.prefill_samples == 0
            self._last_sample = 0.0
            self._underruns = 0
            self._frames_received = 0
            self._last_error = None
            self._metrics = self._empty_metrics()

    def push_input(self, samples: np.ndarray) -> None:
        """Append incoming 48 kHz mono float32 microphone samples to the input queue."""
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return
        arr = np.clip(np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0), -1.0, 1.0)
        with self._lock:
            self._in_chunks.append(arr)
            self._in_total += int(arr.size)
            while self._in_total > MAX_INPUT_SAMPLES and len(self._in_chunks) > 1:
                dropped = self._in_chunks.popleft()
                self._in_total -= int(dropped.size)
        self._wake.set()

    def _pop_input_locked(self, n_samples: int) -> Optional[np.ndarray]:
        if self._in_total < n_samples:
            return None
        parts: List[np.ndarray] = []
        remaining = n_samples
        while remaining > 0 and self._in_chunks:
            head = self._in_chunks[0]
            if head.size <= remaining:
                parts.append(self._in_chunks.popleft())
                remaining -= int(head.size)
                self._in_total -= int(head.size)
            else:
                parts.append(head[:remaining])
                self._in_chunks[0] = head[remaining:]
                self._in_total -= remaining
                remaining = 0
        if not parts:
            return None
        return parts[0] if len(parts) == 1 else np.concatenate(parts)

    def _push_output_locked(self, samples: np.ndarray) -> None:
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return
        self._out_chunks.append(arr)
        self._out_total += int(arr.size)
        while self._out_total > MAX_OUTPUT_SAMPLES and len(self._out_chunks) > 1:
            dropped = self._out_chunks.popleft()
            self._out_total -= int(dropped.size)
        if not self._prefilled and self._out_total >= self.prefill_samples:
            self._prefilled = True

    def pop_output(self, n_samples: int = FRAME_SAMPLES) -> np.ndarray:
        """
        Pop ``n_samples`` (20ms = 960 samples) of processed 48 kHz mono float32 audio.
        Smoothly fades out on underrun or prefill warmup so RTP playback never clicks.
        """
        with self._lock:
            if not self._prefilled or self._out_total < n_samples:
                if self._prefilled and self._out_total < n_samples:
                    self._underruns += 1
                    self._metrics["underruns"] = self._underruns
                out = np.zeros(n_samples, dtype=np.float32)
                if abs(self._last_sample) > 1e-5:
                    fade = min(UNDERRUN_FADE_SAMPLES, n_samples)
                    out[:fade] = self._last_sample * np.linspace(1.0, 0.0, fade, dtype=np.float32)
                self._last_sample = 0.0
                return out

            parts: List[np.ndarray] = []
            remaining = n_samples
            while remaining > 0 and self._out_chunks:
                head = self._out_chunks[0]
                if head.size <= remaining:
                    parts.append(self._out_chunks.popleft())
                    remaining -= int(head.size)
                    self._out_total -= int(head.size)
                else:
                    parts.append(head[:remaining])
                    self._out_chunks[0] = head[remaining:]
                    self._out_total -= remaining
                    remaining = 0
            out = parts[0] if len(parts) == 1 else np.concatenate(parts)
            self._last_sample = float(out[-1]) if out.size > 0 else 0.0
            self._metrics["buffer_ms"] = (self._out_total / float(WEBRTC_SR)) * 1000.0
            return out

    def process_available_once(self) -> bool:
        """
        Process a single ``hop_samples`` block synchronously if available.
        Useful both for the worker loop and deterministic unit testing.
        Returns True if a block was processed.
        """
        with self._lock:
            raw = self._pop_input_locked(self.hop_samples)
            if raw is None:
                return False
            engine_name = self._engine_name
            mode = self._stream_mode
            mix_pct = self._mix_pct
            atten_lim_db = self._atten_lim_db
            engine_state = self._engine_state
            engine_dirty = self._engine_dirty

        t0 = time.perf_counter()
        if mode == "dry":
            out_f32 = raw
            new_state = engine_state
        else:
            engine = EngineRegistry.get_engine(engine_name)
            if not engine.is_initialized:
                engine.initialize()
            if getattr(engine, "supports_atten_lim_db", False):
                engine.set_atten_lim_db(atten_lim_db)
            if engine_dirty or engine_state is None:
                engine_state = engine.reset_stream_state()
            wet_out, new_state = engine.process_stream_chunk(
                raw,
                sample_rate=WEBRTC_SR,
                state=engine_state,
            )
            wet_f32 = np.clip(
                np.nan_to_num(np.asarray(wet_out, dtype=np.float32).reshape(-1)),
                -1.0,
                1.0,
            )
            if wet_f32.size != raw.size:
                fitted = np.zeros(raw.size, dtype=np.float32)
                take = min(raw.size, wet_f32.size)
                fitted[:take] = wet_f32[:take]
                wet_f32 = fitted
            if mix_pct < 100:
                alpha = mix_pct / 100.0
                out_f32 = np.clip((alpha * wet_f32) + ((1.0 - alpha) * raw), -1.0, 1.0).astype(
                    np.float32
                )
            else:
                out_f32 = wet_f32
        latency_ms = (time.perf_counter() - t0) * 1000.0

        in_rms = float(np.sqrt(np.mean(np.square(raw)))) if raw.size > 0 else 0.0
        in_peak = float(np.max(np.abs(raw))) if raw.size > 0 else 0.0
        out_rms = float(np.sqrt(np.mean(np.square(out_f32)))) if out_f32.size > 0 else 0.0
        out_peak = float(np.max(np.abs(out_f32))) if out_f32.size > 0 else 0.0

        in_rms_dbfs = _level_to_dbfs(in_rms)
        in_peak_dbfs = _level_to_dbfs(in_peak)
        out_rms_dbfs = _level_to_dbfs(out_rms)
        out_peak_dbfs = _level_to_dbfs(out_peak)
        if mode == "dry" or in_rms_dbfs <= -58.0:
            attenuation_db = 0.0
        else:
            attenuation_db = max(0.0, in_rms_dbfs - out_rms_dbfs)

        chunk_ms = (raw.size / float(WEBRTC_SR)) * 1000.0
        last_rtf = (latency_ms / chunk_ms) if chunk_ms > 0 else 0.0

        with self._lock:
            # Only preserve new_state if user did not switch engines mid-inference
            if self._engine_name == engine_name:
                self._engine_state = new_state
                self._engine_dirty = False
            self._push_output_locked(out_f32)

            prev = self._metrics
            chunk_count = int(prev["chunk_count"]) + 1
            if chunk_count == 1:
                ema_lat = latency_ms
                ema_rtf = last_rtf
            else:
                a = 0.35
                ema_lat = (a * latency_ms) + ((1.0 - a) * float(prev["ema_latency_ms"]))
                ema_rtf = (a * last_rtf) + ((1.0 - a) * float(prev["ema_rtf"]))

            self._last_error = None
            self._metrics = {
                "chunk_count": chunk_count,
                "total_samples": int(prev["total_samples"]) + int(raw.size),
                "session_duration_sec": float(prev["session_duration_sec"]) + (raw.size / float(WEBRTC_SR)),
                "chunk_ms": chunk_ms,
                "last_latency_ms": latency_ms,
                "ema_latency_ms": ema_lat,
                "last_rtf": last_rtf,
                "ema_rtf": ema_rtf,
                "sample_rate": WEBRTC_SR,
                "input_channels": 1,
                "input_dtype": "float32",
                "in_rms_dbfs": in_rms_dbfs,
                "in_peak_dbfs": in_peak_dbfs,
                "out_rms_dbfs": out_rms_dbfs,
                "out_peak_dbfs": out_peak_dbfs,
                "attenuation_db": attenuation_db,
                "clipping": bool(in_peak >= 0.95),
                "buffer_ms": (self._out_total / float(WEBRTC_SR)) * 1000.0,
                "underruns": self._underruns,
                "transport": "webrtc",
            }
        return True

    def _worker_loop(self) -> None:
        # Pre-initialize selected engine off the asyncio event loop
        try:
            with self._lock:
                init_engine_name = self._engine_name
            eng = EngineRegistry.get_engine(init_engine_name)
            if not eng.is_initialized:
                eng.initialize()
        except Exception as exc:
            self.set_last_error(f"Engine init error ({init_engine_name}): {exc}")
            logger.warning("WebRTC worker engine pre-init warning (%s): %s", self.session_id, exc)

        while not self._stop.is_set():
            try:
                processed = self.process_available_once()
                if not processed:
                    self._wake.wait(timeout=0.05)
                    self._wake.clear()
            except Exception as exc:
                self.set_last_error(f"DSP worker error: {exc}")
                logger.exception("WebRTC DSP worker error (%s): %s", self.session_id, exc)
                time.sleep(0.02)

    def snapshot(self) -> Dict[str, Any]:
        """Return a thread-safe snapshot of session configuration and live telemetry."""
        with self._lock:
            return {
                "active": self._connection_state not in ("closed", "failed") and not self._stop.is_set(),
                "session_id": self.session_id,
                "connection_state": self._connection_state,
                "frames_received": self._frames_received,
                "last_error": self._last_error,
                "engine_name": self._engine_name,
                "stream_mode": self._stream_mode,
                "mix_pct": self._mix_pct,
                "metrics": dict(self._metrics),
            }


# ==============================================================================
# 2. AIORTC BIDIRECTIONAL AUDIO TRACK
# ==============================================================================

class AudioDenoiseTrack(MediaStreamTrack):  # type: ignore[misc]
    """
    Outbound WebRTC audio track receiving 48 kHz mono float32 samples from
    ``WebRTCDenoiseSession`` and pacing 20ms RTP frames cleanly.
    """

    kind = "audio"

    def __init__(self, session: WebRTCDenoiseSession) -> None:
        if WEBRTC_DEPS_AVAILABLE:
            super().__init__()
        self.session = session
        self._pts: int = 0
        self._start_time: Optional[float] = None
        self._ingest_task: Optional[asyncio.Task[Any]] = None
        self._resampler = (
            av.AudioResampler(format="s16", layout="mono", rate=WEBRTC_SR)
            if WEBRTC_DEPS_AVAILABLE
            else None
        )

    def attach_input(self, track: Any) -> None:
        """Attach the browser's incoming microphone track and start async frame ingestion."""
        if self._ingest_task is not None and not self._ingest_task.done():
            self._ingest_task.cancel()
        self.session.start()
        self._ingest_task = asyncio.ensure_future(self._ingest_loop(track))

    async def _ingest_loop(self, track: Any) -> None:
        try:
            while True:
                frame = await track.recv()
                self.session.record_frame_received()
                if self._resampler is None:
                    continue
                for resampled in self._resampler.resample(frame):
                    arr = resampled.to_ndarray()
                    if arr.ndim > 1:
                        arr = arr[0] if arr.shape[0] == 1 else downmix_to_mono(arr)
                    if np.issubdtype(arr.dtype, np.integer):
                        f32 = arr.astype(np.float32) / 32768.0
                    else:
                        f32 = arr.astype(np.float32, copy=False)
                    self.session.push_input(f32)
        except asyncio.CancelledError:
            pass
        except MediaStreamError:
            pass
        except Exception as exc:
            self.session.set_last_error(f"Audio ingest error: {exc}")
            logger.warning("WebRTC ingest loop ended (%s): %s", self.session.session_id, exc)

    async def recv(self) -> Any:
        if not WEBRTC_DEPS_AVAILABLE:
            raise RuntimeError(f"WebRTC dependencies unavailable: {_WEBRTC_IMPORT_ERROR}")

        if self._start_time is None:
            self._start_time = time.monotonic()
        else:
            target_time = self._start_time + (self._pts / float(WEBRTC_SR))
            wait = target_time - time.monotonic()
            if wait > 0:
                await asyncio.sleep(wait)

        pcm_f32 = self.session.pop_output(FRAME_SAMPLES)
        pcm_i16 = (np.clip(pcm_f32, -1.0, 1.0) * 32767.0).astype(np.int16)

        frame = av.AudioFrame.from_ndarray(pcm_i16[None, :], format="s16", layout="mono")
        frame.sample_rate = WEBRTC_SR
        frame.pts = self._pts
        frame.time_base = Fraction(1, WEBRTC_SR)
        self._pts += FRAME_SAMPLES
        return frame

    def stop(self) -> None:
        if self._ingest_task is not None and not self._ingest_task.done():
            self._ingest_task.cancel()
        self.session.stop()
        if WEBRTC_DEPS_AVAILABLE:
            try:
                super().stop()
            except Exception:
                pass


# ==============================================================================
# 3. WEBRTC PEER CONNECTION MANAGER & THREAD-SAFE CONTROL HOOKS
# ==============================================================================

class WebRTCManager:
    """Manages active WebRTC peer connections, sessions, and UI-synced defaults."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pcs: Dict[str, Any] = {}
        self._sessions: Dict[str, WebRTCDenoiseSession] = {}
        self._tracks: Dict[str, AudioDenoiseTrack] = {}
        self._latest_session_id: Optional[str] = None
        self._default_config: Dict[str, Any] = {
            "engine_name": "dfnet2",
            "stream_mode": "wet",
            "mix_pct": 100,
            "atten_lim_db": None,
        }

    def get_default_config(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._default_config)

    def update_config(
        self,
        session_id: Optional[str] = None,
        engine_name: Optional[str] = None,
        stream_mode: Optional[str] = None,
        mix_pct: Optional[float] = None,
        atten_lim_db: Any = _UNSET,
    ) -> bool:
        with self._lock:
            if engine_name is not None and str(engine_name).strip():
                self._default_config["engine_name"] = str(engine_name).strip().lower()
            if stream_mode is not None:
                self._default_config["stream_mode"] = (
                    "dry" if str(stream_mode).strip().lower() == "dry" else "wet"
                )
            if mix_pct is not None:
                self._default_config["mix_pct"] = int(max(0, min(100, round(float(mix_pct)))))
            if atten_lim_db is not _UNSET:
                self._default_config["atten_lim_db"] = _normalize_atten_lim(atten_lim_db)

            if session_id and session_id in self._sessions:
                targets = [self._sessions[session_id]]
            else:
                targets = list(self._sessions.values())

        for sess in targets:
            sess.update_config(
                engine_name=engine_name,
                stream_mode=stream_mode,
                mix_pct=mix_pct,
                atten_lim_db=atten_lim_db,
            )
        return len(targets) > 0

    def reset_sessions(
        self,
        session_id: Optional[str] = None,
        engine_name: Optional[str] = None,
    ) -> bool:
        with self._lock:
            if engine_name is not None and str(engine_name).strip():
                self._default_config["engine_name"] = str(engine_name).strip().lower()
            if session_id and session_id in self._sessions:
                targets = [self._sessions[session_id]]
            else:
                targets = list(self._sessions.values())
        for sess in targets:
            sess.reset_state(engine_name=engine_name)
        return len(targets) > 0

    def get_snapshot(self, session_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
        with self._lock:
            sid = session_id or self._latest_session_id
            sess = self._sessions.get(sid) if sid else None
            if sess is None and self._sessions:
                sess = list(self._sessions.values())[-1]
        if sess is None:
            return None
        return sess.snapshot()

    async def handle_offer(
        self,
        sdp: str,
        sdp_type: str,
        engine_name: Optional[str] = None,
        stream_mode: Optional[str] = None,
        mix_pct: Optional[float] = None,
        atten_lim_db: Any = _UNSET,
        replace_existing: bool = True,
    ) -> Dict[str, Any]:
        if not WEBRTC_DEPS_AVAILABLE:
            raise RuntimeError(f"WebRTC dependencies unavailable: {_WEBRTC_IMPORT_ERROR}")

        if replace_existing:
            await self.close_all()

        defaults = self.get_default_config()
        resolved_engine = (
            str(engine_name).strip().lower()
            if engine_name is not None and str(engine_name).strip()
            else defaults["engine_name"]
        )
        resolved_mode = (
            ("dry" if str(stream_mode).strip().lower() == "dry" else "wet")
            if stream_mode is not None
            else defaults["stream_mode"]
        )
        resolved_mix = (
            int(max(0, min(100, round(float(mix_pct)))))
            if mix_pct is not None
            else int(defaults["mix_pct"])
        )
        resolved_atten_lim = (
            _normalize_atten_lim(atten_lim_db)
            if atten_lim_db is not _UNSET
            else defaults.get("atten_lim_db")
        )

        session = WebRTCDenoiseSession(
            engine_name=resolved_engine,
            stream_mode=resolved_mode,
            mix_pct=resolved_mix,
            atten_lim_db=resolved_atten_lim,
        )
        pc = RTCPeerConnection(configuration=_build_server_rtc_configuration())
        out_track = AudioDenoiseTrack(session)
        # Add outbound audio track BEFORE createAnswer() so negotiated SDP is sendrecv.
        pc.addTrack(out_track)

        with self._lock:
            self._pcs[session.session_id] = pc
            self._sessions[session.session_id] = session
            self._tracks[session.session_id] = out_track
            self._latest_session_id = session.session_id

        @pc.on("track")
        def _on_track(track: Any) -> None:
            if getattr(track, "kind", None) == "audio":
                out_track.attach_input(track)

        @pc.on("connectionstatechange")
        async def _on_conn_state() -> None:
            state = str(pc.connectionState)
            session.set_connection_state(state)
            if state in ("failed", "closed", "disconnected"):
                await self.close_session(session.session_id)

        offer = RTCSessionDescription(sdp=sdp, type=sdp_type)
        await pc.setRemoteDescription(offer)
        answer = await pc.createAnswer()
        await pc.setLocalDescription(answer)

        return {
            "sdp": pc.localDescription.sdp,
            "type": pc.localDescription.type,
            "session_id": session.session_id,
            "engine_name": resolved_engine,
            "stream_mode": resolved_mode,
            "mix_pct": resolved_mix,
        }

    async def close_session(self, session_id: Optional[str] = None) -> bool:
        with self._lock:
            sid = session_id or self._latest_session_id
            if not sid:
                return False
            pc = self._pcs.pop(sid, None)
            sess = self._sessions.pop(sid, None)
            track = self._tracks.pop(sid, None)
            if self._latest_session_id == sid:
                self._latest_session_id = next(reversed(self._sessions), None)

        if track is not None:
            try:
                track.stop()
            except Exception:
                pass
        if sess is not None:
            sess.stop()
        if pc is not None:
            try:
                await pc.close()
            except Exception:
                pass
        return bool(pc or sess or track)

    async def close_all(self) -> None:
        with self._lock:
            sids = list(self._sessions.keys())
        for sid in sids:
            await self.close_session(sid)


webrtc_manager = WebRTCManager()


def update_active_webrtc_config(
    engine_name: Optional[str] = None,
    stream_mode: Optional[str] = None,
    mix_pct: Optional[float] = None,
    atten_lim_db: Any = _UNSET,
) -> bool:
    """Thread-safe sync hook for app.py controls to update WebRTC defaults & live sessions."""
    return webrtc_manager.update_config(
        engine_name=engine_name,
        stream_mode=stream_mode,
        mix_pct=mix_pct,
        atten_lim_db=atten_lim_db,
    )


def reset_active_webrtc_sessions(engine_name: Optional[str] = None) -> bool:
    """Thread-safe sync hook for app.py reset button to flush WebRTC buffers & state."""
    return webrtc_manager.reset_sessions(engine_name=engine_name)


def get_active_webrtc_snapshot() -> Optional[Dict[str, Any]]:
    """Return telemetry & state snapshot for the active WebRTC session, or None."""
    return webrtc_manager.get_snapshot()


# ==============================================================================
# 4. FASTAPI SIGNALING ROUTES & GRADIO APP LAUNCHER
# ==============================================================================

if SERVER_DEPS_AVAILABLE:

    class _OfferPayload(BaseModel):
        sdp: str
        type: str = "offer"
        engine_name: Optional[str] = None
        stream_mode: Optional[str] = None
        mix_pct: Optional[float] = None

    class _ConfigPayload(BaseModel):
        session_id: Optional[str] = None
        engine_name: Optional[str] = None
        stream_mode: Optional[str] = None
        mix_pct: Optional[float] = None
        reset: bool = False

    class _StopPayload(BaseModel):
        session_id: Optional[str] = None


def create_fastapi_app(
    demo: gr.Blocks,
    theme: Any = None,
    css: Optional[str] = None,
) -> Any:
    """Create a FastAPI app hosting WebRTC signaling endpoints + Gradio 6 UI at '/'."""
    if not SERVER_DEPS_AVAILABLE:
        raise RuntimeError(f"FastAPI/Uvicorn unavailable: {_WEBRTC_IMPORT_ERROR}")

    @asynccontextmanager
    async def lifespan(_app: Any):
        yield
        await webrtc_manager.close_all()

    api = FastAPI(title="Acoustic Studio WebRTC Server", lifespan=lifespan)

    @api.post("/api/webrtc/offer")
    async def webrtc_offer(payload: _OfferPayload) -> Any:
        if not WEBRTC_DEPS_AVAILABLE:
            raise HTTPException(status_code=503, detail=f"WebRTC unavailable: {_WEBRTC_IMPORT_ERROR}")
        try:
            ans = await webrtc_manager.handle_offer(
                sdp=payload.sdp,
                sdp_type=payload.type,
                engine_name=payload.engine_name,
                stream_mode=payload.stream_mode,
                mix_pct=payload.mix_pct,
            )
            return JSONResponse(ans)
        except Exception as exc:
            logger.exception("WebRTC offer handling failed: %s", exc)
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @api.post("/api/webrtc/config")
    async def webrtc_config(payload: _ConfigPayload) -> Any:
        if payload.reset:
            webrtc_manager.reset_sessions(
                session_id=payload.session_id,
                engine_name=payload.engine_name,
            )
        updated = webrtc_manager.update_config(
            session_id=payload.session_id,
            engine_name=payload.engine_name,
            stream_mode=payload.stream_mode,
            mix_pct=payload.mix_pct,
        )
        return JSONResponse({"ok": True, "active_updated": updated, "defaults": webrtc_manager.get_default_config()})

    @api.get("/api/webrtc/stats")
    async def webrtc_stats(session_id: Optional[str] = None) -> Any:
        snap = webrtc_manager.get_snapshot(session_id=session_id)
        if snap is None:
            return JSONResponse({
                "active": False,
                "defaults": webrtc_manager.get_default_config(),
            })
        return JSONResponse(snap)

    @api.post("/api/webrtc/stop")
    async def webrtc_stop(payload: Optional[_StopPayload] = None) -> Any:
        sid = payload.session_id if payload is not None else None
        if sid:
            closed = await webrtc_manager.close_session(sid)
        else:
            await webrtc_manager.close_all()
            closed = True
        return JSONResponse({"ok": True, "closed": closed})

    return gr.mount_gradio_app(api, demo, path="/", theme=theme, css=css)


def _find_open_port(host: str, preferred_port: int) -> int:
    for port in range(preferred_port, preferred_port + 20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind((host, port))
                return port
            except OSError:
                continue
    return preferred_port


def launch_app_with_webrtc(
    demo: gr.Blocks,
    theme: Any = None,
    css: Optional[str] = None,
    host: Optional[str] = None,
    port: Optional[int] = None,
) -> None:
    """
    Launch Acoustic Studio with FastAPI + aiortc WebRTC mounted alongside Gradio 6.
    Falls back cleanly to ``demo.launch()`` if WebRTC dependencies are missing.
    """
    import os

    if not is_webrtc_available():
        msg = (
            f"[WARNING] WebRTC bi tat vi thieu thu vien ({_WEBRTC_IMPORT_ERROR}). "
            "Hay chay lai run.bat hoac: pip install -r requirements.txt (can aiortc, fastapi, uvicorn, gradio>=6.0)."
        )
        print(msg)
        logger.warning(msg)
        demo.launch(theme=theme, css=css)
        return

    server_host = (host or os.environ.get("GRADIO_SERVER_NAME") or "127.0.0.1").strip()
    env_port = os.environ.get("GRADIO_SERVER_PORT", "").strip()
    preferred_port = int(port if port is not None else (int(env_port) if env_port else 7860))
    chosen_port = _find_open_port(server_host, preferred_port)

    fastapi_app = create_fastapi_app(demo, theme=theme, css=css)
    display_host = "127.0.0.1" if server_host in ("0.0.0.0", "::") else server_host
    print(f"* Running Acoustic Studio (Gradio + WebRTC) on local URL: http://{display_host}:{chosen_port}")
    uvicorn.run(fastapi_app, host=server_host, port=chosen_port, log_level="info")


# ==============================================================================
# 5. GRADIO 6 FRONTEND WEBRTC CONTROLLER HTML + JS_ON_LOAD TEMPLATES
# ==============================================================================

def get_webrtc_mic_panel_html() -> str:
    """Render the Left-Rail WebRTC Microphone & Transport Control Card."""
    return """
<div class="daw-webrtc-card">
    <div class="daw-webrtc-head">
        <span class="daw-rail-section-label" style="margin: 0;">LUỒNG MICROPHONE WEBRTC // REAL-TIME TRANSPORT</span>
        <span class="daw-webrtc-pill is-standby" data-role="status-pill">STANDBY</span>
    </div>
    <div class="daw-webrtc-field">
        <label class="daw-webrtc-label">THIẾT BỊ THU ÂM (MICROPHONE)</label>
        <select class="daw-webrtc-select" data-role="mic-select">
            <option value="">Microphone mặc định (Default)</option>
        </select>
    </div>
    <div class="daw-webrtc-toggles">
        <label class="daw-webrtc-check" title="Bật chống vọng khi dùng loa ngoài; nên tắt nếu đeo tai nghe để âm thanh trung thực hơn">
            <input type="checkbox" data-role="aec-toggle" checked />
            <span>Echo Cancel</span>
        </label>
        <label class="daw-webrtc-check" title="Tự động khuếch đại micro của trình duyệt">
            <input type="checkbox" data-role="agc-toggle" />
            <span>Auto Gain</span>
        </label>
        <label class="daw-webrtc-check" title="Tắt lọc nhiễu mặc định của trình duyệt để mô hình AI xử lý trực tiếp">
            <input type="checkbox" data-role="ns-toggle" />
            <span>Browser NS</span>
        </label>
    </div>
    <button type="button" class="daw-webrtc-btn is-idle" data-role="toggle-btn">
        Bắt đầu Live WebRTC (Không giật)
    </button>
    <div class="daw-webrtc-subnote" data-role="subnote">
        48 kHz Opus · Jitter Buffer 100ms · Độ trễ thấp liên tục
    </div>
</div>
"""


def get_webrtc_mic_js_on_load() -> str:
    """Return Gradio 6 ``js_on_load`` script wiring browser RTCPeerConnection mic capture."""
    return """
(function() {
    const root = element;
    const selectEl = root.querySelector('[data-role="mic-select"]');
    const aecEl = root.querySelector('[data-role="aec-toggle"]');
    const agcEl = root.querySelector('[data-role="agc-toggle"]');
    const nsEl = root.querySelector('[data-role="ns-toggle"]');
    const btnEl = root.querySelector('[data-role="toggle-btn"]');
    const pillEl = root.querySelector('[data-role="status-pill"]');
    const noteEl = root.querySelector('[data-role="subnote"]');

    const ctrl = window.__dawWebRTC = window.__dawWebRTC || {
        pc: null,
        localStream: null,
        remoteStream: null,
        sessionId: null,
        active: false,
        audioEl: null,
        scopeCanvas: null,
        scopeStatusEl: null,
        audioCtx: null,
        analyser: null,
        rafId: null,
        attachRemote: null,
        clearRemote: null,
    };

    function setUIState(state, message) {
        if (!btnEl || !pillEl) return;
        pillEl.classList.remove('is-standby', 'is-connecting', 'is-live', 'is-error');
        btnEl.classList.remove('is-idle', 'is-live', 'is-connecting');
        if (state === 'live') {
            pillEl.classList.add('is-live');
            pillEl.textContent = 'LIVE · 48kHz';
            btnEl.classList.add('is-live');
            btnEl.textContent = 'Dừng Live WebRTC';
            btnEl.disabled = false;
        } else if (state === 'connecting') {
            pillEl.classList.add('is-connecting');
            pillEl.textContent = 'CONNECTING...';
            btnEl.classList.add('is-connecting');
            btnEl.textContent = 'Đang kết nối WebRTC...';
            btnEl.disabled = true;
        } else if (state === 'error') {
            pillEl.classList.add('is-error');
            pillEl.textContent = 'ERROR';
            btnEl.classList.add('is-idle');
            btnEl.textContent = 'Thử lại Live WebRTC';
            btnEl.disabled = false;
        } else {
            pillEl.classList.add('is-standby');
            pillEl.textContent = 'STANDBY';
            btnEl.classList.add('is-idle');
            btnEl.textContent = 'Bắt đầu Live WebRTC (Không giật)';
            btnEl.disabled = false;
        }
        if (noteEl && message) {
            noteEl.textContent = message;
        }
    }

    async function refreshDevices() {
        if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices || !selectEl) return;
        try {
            const devices = await navigator.mediaDevices.enumerateDevices();
            const mics = devices.filter(d => d.kind === 'audioinput');
            const prev = selectEl.value;
            selectEl.innerHTML = '<option value="">Microphone mặc định (Default)</option>';
            mics.forEach((d, idx) => {
                const opt = document.createElement('option');
                opt.value = d.deviceId;
                opt.textContent = d.label || ('Microphone ' + (idx + 1));
                selectEl.appendChild(opt);
            });
            if (prev) selectEl.value = prev;
        } catch (err) {
            console.warn('enumerateDevices failed:', err);
        }
    }

    async function waitForIceComplete(pc, timeoutMs) {
        if (pc.iceGatheringState === 'complete') return;
        await new Promise((resolve) => {
            const timer = setTimeout(resolve, timeoutMs);
            function check() {
                if (pc.iceGatheringState === 'complete') {
                    clearTimeout(timer);
                    pc.removeEventListener('icegatheringstatechange', check);
                    resolve();
                }
            }
            pc.addEventListener('icegatheringstatechange', check);
        });
    }

    async function stopStream(preserveError) {
        if (ctrl.connectTimer) {
            clearTimeout(ctrl.connectTimer);
            ctrl.connectTimer = null;
        }
        const sid = ctrl.sessionId;
        ctrl.active = false;
        ctrl.sessionId = null;
        if (ctrl.pc) {
            try { ctrl.pc.close(); } catch (_) {}
            ctrl.pc = null;
        }
        if (ctrl.localStream) {
            ctrl.localStream.getTracks().forEach(t => { try { t.stop(); } catch (_) {} });
            ctrl.localStream = null;
        }
        ctrl.remoteStream = null;
        if (typeof ctrl.clearRemote === 'function') ctrl.clearRemote();
        if (sid) {
            try {
                await fetch('/api/webrtc/stop', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ session_id: sid }),
                });
            } catch (_) {}
        }
        if (!preserveError) {
            setUIState('standby', '48 kHz Opus · Jitter Buffer 100ms · Độ trễ thấp liên tục');
        }
    }

    async function startStream() {
        if (ctrl.active) return;
        if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
            setUIState('error', 'Trình duyệt không hỗ trợ WebRTC getUserMedia (cần HTTPS hoặc localhost).');
            return;
        }
        setUIState('connecting', 'Đang xin quyền Microphone & thiết lập kết nối WebRTC...');
        try {
            const audioConstraints = {
                channelCount: 1,
                sampleRate: 48000,
                echoCancellation: aecEl ? !!aecEl.checked : true,
                autoGainControl: agcEl ? !!agcEl.checked : false,
                noiseSuppression: nsEl ? !!nsEl.checked : false,
            };
            if (selectEl && selectEl.value) {
                audioConstraints.deviceId = { exact: selectEl.value };
            }
            let stream;
            try {
                stream = await navigator.mediaDevices.getUserMedia({ audio: audioConstraints, video: false });
            } catch (micErr) {
                if (audioConstraints.deviceId && (micErr.name === 'OverconstrainedError' || micErr.name === 'NotFoundError')) {
                    delete audioConstraints.deviceId;
                    stream = await navigator.mediaDevices.getUserMedia({ audio: audioConstraints, video: false });
                } else {
                    throw micErr;
                }
            }
            ctrl.localStream = stream;
            await refreshDevices();

            const pc = new RTCPeerConnection({ iceServers: [] });
            ctrl.pc = pc;
            let resolvedEngine = 'AI';

            pc.ontrack = (ev) => {
                const remote = (ev.streams && ev.streams[0]) ? ev.streams[0] : new MediaStream([ev.track]);
                ctrl.remoteStream = remote;
                if (typeof ctrl.attachRemote === 'function') {
                    ctrl.attachRemote(remote);
                }
            };

            function markConnected() {
                if (ctrl.connectTimer) {
                    clearTimeout(ctrl.connectTimer);
                    ctrl.connectTimer = null;
                }
                setUIState('live', 'WebRTC đã kết nối (' + resolvedEngine + ' · 48 kHz liên tục).');
            }

            pc.onconnectionstatechange = () => {
                const st = pc.connectionState;
                if (st === 'connected') {
                    markConnected();
                } else if (st === 'failed') {
                    const iceSt = pc.iceConnectionState || 'unknown';
                    stopStream(true).then(() => {
                        setUIState('error', 'Kết nối WebRTC thất bại (state=failed, ice=' + iceSt + '). Kiểm tra Firewall/UDP hoặc dùng chế độ HTTP Chunk.');
                    });
                } else if (st === 'closed') {
                    if (ctrl.active) stopStream(false);
                }
            };

            pc.oniceconnectionstatechange = () => {
                const iceSt = pc.iceConnectionState;
                if (iceSt === 'failed') {
                    stopStream(true).then(() => {
                        setUIState('error', 'ICE/UDP thất bại (ice=failed). Kiểm tra Firewall/VPN hoặc dùng chế độ dự phòng HTTP Chunk.');
                    });
                }
            };

            stream.getAudioTracks().forEach(track => pc.addTrack(track, stream));

            const offer = await pc.createOffer();
            await pc.setLocalDescription(offer);
            await waitForIceComplete(pc, 2500);

            const resp = await fetch('/api/webrtc/offer', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    sdp: pc.localDescription.sdp,
                    type: pc.localDescription.type,
                }),
            });
            if (!resp.ok) {
                if (resp.status === 404) {
                    throw new Error('Backend WebRTC chua kich hoat (thieu aiortc/fastapi/uvicorn). Hay chay lai run.bat hoac pip install -r requirements.txt.');
                }
                throw new Error('HTTP ' + resp.status + ' khi kết nối /api/webrtc/offer');
            }
            const ans = await resp.json();
            resolvedEngine = (ans.engine_name || 'AI').toUpperCase();
            ctrl.sessionId = ans.session_id;
            ctrl.active = true;
            await pc.setRemoteDescription(new RTCSessionDescription({ sdp: ans.sdp, type: ans.type }));

            if (pc.connectionState === 'connected') {
                markConnected();
            } else {
                setUIState('connecting', 'Đang hoàn tất bắt tay ICE/DTLS (' + resolvedEngine + ' · 48 kHz)...');
                ctrl.connectTimer = setTimeout(() => {
                    if (ctrl.pc === pc && pc.connectionState !== 'connected') {
                        const cs = pc.connectionState || 'unknown';
                        const is = pc.iceConnectionState || 'unknown';
                        stopStream(true).then(() => {
                            setUIState('error', 'Hết thời gian kết nối WebRTC (conn=' + cs + ', ice=' + is + '). Hãy thử lại hoặc dùng HTTP Chunk.');
                        });
                    }
                }, 12000);
            }
        } catch (err) {
            console.error('WebRTC start error:', err);
            await stopStream(true);
            setUIState('error', 'Lỗi WebRTC: ' + (err && err.message ? err.message : String(err)));
        }
    }

    if (btnEl && !btnEl.dataset.bound) {
        btnEl.dataset.bound = '1';
        btnEl.addEventListener('click', () => {
            if (ctrl.active || ctrl.pc) {
                stopStream();
            } else {
                startStream();
            }
        });
    }

    refreshDevices();
    if (navigator.mediaDevices && navigator.mediaDevices.addEventListener) {
        navigator.mediaDevices.addEventListener('devicechange', refreshDevices);
    }
})();
"""


def get_webrtc_monitor_html() -> str:
    """Render the Right-Stage continuous WebRTC Live Monitor + Oscilloscope Deck."""
    return """
<div class="daw-webrtc-monitor-card">
    <div class="daw-webrtc-monitor-top">
        <span class="daw-webrtc-monitor-title">WEBRTC LIVE MONITOR // CONTINUOUS STREAM</span>
        <span class="daw-webrtc-monitor-state" data-role="monitor-state">CHỜ KẾT NỐI WEBRTC</span>
    </div>
    <canvas class="daw-webrtc-scope" data-role="scope" width="640" height="72"></canvas>
    <div class="daw-webrtc-monitor-controls">
        <button
            type="button"
            class="daw-webrtc-mute-btn"
            data-role="mute-btn"
            aria-pressed="false"
            title="Tắt / Mở tiếng đầu ra Monitor"
        >
            <svg class="daw-webrtc-mute-icon-on" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
                <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"></polygon>
                <path d="M15.54 8.46a5 5 0 0 1 0 7.07"></path>
                <path d="M19.07 4.93a10 10 0 0 1 0 14.14"></path>
            </svg>
            <svg class="daw-webrtc-mute-icon-off" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
                <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"></polygon>
                <line x1="23" y1="9" x2="17" y2="15"></line>
                <line x1="17" y1="9" x2="23" y2="15"></line>
            </svg>
            <span data-role="mute-label">MỞ TIẾNG</span>
        </button>
        <div class="daw-webrtc-vol-wrap">
            <span class="daw-webrtc-vol-label">ÂM LƯỢNG</span>
            <input
                type="range"
                class="daw-webrtc-vol-slider"
                data-role="vol-slider"
                min="0"
                max="100"
                step="1"
                value="100"
                aria-label="Âm lượng đầu ra Monitor"
            />
            <span class="daw-webrtc-vol-value" data-role="vol-value">100%</span>
        </div>
        <button type="button" class="daw-webrtc-resume-btn" data-role="resume-btn" hidden>▶ Bật tiếng</button>
    </div>
    <audio class="daw-webrtc-audio" data-role="audio" autoplay playsinline></audio>
</div>
"""


def get_webrtc_monitor_js_on_load() -> str:
    """Return Gradio 6 ``js_on_load`` script binding WebRTC MediaStream audio + 60fps scope."""
    return """
(function() {
    const root = element;
    const audioEl = root.querySelector('[data-role="audio"]');
    const canvas = root.querySelector('[data-role="scope"]');
    const stateEl = root.querySelector('[data-role="monitor-state"]');
    const muteBtn = root.querySelector('[data-role="mute-btn"]');
    const muteLabel = root.querySelector('[data-role="mute-label"]');
    const volSlider = root.querySelector('[data-role="vol-slider"]');
    const volValue = root.querySelector('[data-role="vol-value"]');
    const resumeBtn = root.querySelector('[data-role="resume-btn"]');

    const ctrl = window.__dawWebRTC = window.__dawWebRTC || {};
    ctrl.audioEl = audioEl;
    ctrl.scopeCanvas = canvas;
    ctrl.scopeStatusEl = stateEl;

    if (typeof ctrl.monitorVolume !== 'number') ctrl.monitorVolume = 100;
    if (typeof ctrl.monitorMuted !== 'boolean') ctrl.monitorMuted = false;
    if (typeof ctrl.lastNonZeroVol !== 'number' || ctrl.lastNonZeroVol <= 0) ctrl.lastNonZeroVol = 100;

    if (volSlider) {
        volSlider.value = String(Math.max(0, Math.min(100, Math.round(ctrl.monitorVolume))));
    }

    function applyAudioOutput() {
        const rawVol = volSlider ? Number(volSlider.value) : ctrl.monitorVolume;
        const vol = Math.max(0, Math.min(100, Math.round(Number.isFinite(rawVol) ? rawVol : 100)));
        ctrl.monitorVolume = vol;
        const isMuted = Boolean(ctrl.monitorMuted) || vol === 0;

        if (audioEl) {
            audioEl.volume = vol / 100;
            audioEl.muted = isMuted;
        }
        if (muteBtn) {
            muteBtn.classList.toggle('is-muted', isMuted);
            muteBtn.setAttribute('aria-pressed', isMuted ? 'true' : 'false');
        }
        if (muteLabel) {
            muteLabel.textContent = isMuted ? 'TẮT TIẾNG' : 'MỞ TIẾNG';
        }
        if (volValue) {
            volValue.textContent = isMuted ? 'MUTE' : (vol + '%');
            volValue.classList.toggle('is-muted', isMuted);
        }
        if (volSlider) {
            volSlider.style.setProperty('--vol-pct', (isMuted ? 0 : vol) + '%');
        }
    }

    if (muteBtn && !muteBtn.dataset.bound) {
        muteBtn.dataset.bound = '1';
        muteBtn.addEventListener('click', () => {
            const curVol = volSlider ? Number(volSlider.value) : ctrl.monitorVolume;
            const currentlyMuted = Boolean(ctrl.monitorMuted) || curVol === 0;
            if (currentlyMuted) {
                ctrl.monitorMuted = false;
                if (volSlider && Number(volSlider.value) === 0) {
                    const restored = ctrl.lastNonZeroVol > 0 ? ctrl.lastNonZeroVol : 100;
                    volSlider.value = String(restored);
                    ctrl.monitorVolume = restored;
                }
            } else {
                if (curVol > 0) ctrl.lastNonZeroVol = curVol;
                ctrl.monitorMuted = true;
            }
            applyAudioOutput();
            if (audioEl && audioEl.srcObject && audioEl.paused) {
                const p = audioEl.play();
                if (p && typeof p.then === 'function') {
                    p.then(() => { if (resumeBtn) resumeBtn.hidden = true; }).catch(() => {});
                }
            }
        });
    }

    if (volSlider && !volSlider.dataset.bound) {
        volSlider.dataset.bound = '1';
        volSlider.addEventListener('input', () => {
            const v = Math.max(0, Math.min(100, Math.round(Number(volSlider.value))));
            ctrl.monitorVolume = v;
            if (v > 0) {
                ctrl.lastNonZeroVol = v;
                ctrl.monitorMuted = false;
            } else {
                ctrl.monitorMuted = true;
            }
            applyAudioOutput();
        });
    }

    if (resumeBtn && !resumeBtn.dataset.bound) {
        resumeBtn.dataset.bound = '1';
        resumeBtn.addEventListener('click', () => {
            if (!audioEl) return;
            const p = audioEl.play();
            if (p && typeof p.then === 'function') {
                p.then(() => { resumeBtn.hidden = true; }).catch(() => {});
            } else {
                resumeBtn.hidden = true;
            }
        });
    }

    function drawIdle() {
        if (!canvas) return;
        const ctx = canvas.getContext('2d');
        if (!ctx) return;
        const w = canvas.width;
        const h = canvas.height;
        ctx.fillStyle = '#090a0c';
        ctx.fillRect(0, 0, w, h);
        ctx.strokeStyle = '#1f2937';
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(0, h / 2);
        ctx.lineTo(w, h / 2);
        ctx.stroke();
    }

    function stopVisualizer() {
        if (ctrl.rafId) {
            cancelAnimationFrame(ctrl.rafId);
            ctrl.rafId = null;
        }
        if (ctrl.audioCtx) {
            try { ctrl.audioCtx.close(); } catch (_) {}
            ctrl.audioCtx = null;
        }
        ctrl.analyser = null;
        drawIdle();
    }

    function startVisualizer(stream) {
        stopVisualizer();
        if (!canvas) return;
        const AudioCtx = window.AudioContext || window.webkitAudioContext;
        if (!AudioCtx) return;
        try {
            const audioCtx = new AudioCtx();
            const src = audioCtx.createMediaStreamSource(stream);
            const analyser = audioCtx.createAnalyser();
            analyser.fftSize = 1024;
            src.connect(analyser);
            ctrl.audioCtx = audioCtx;
            ctrl.analyser = analyser;

            const buf = new Uint8Array(analyser.frequencyBinCount);
            const ctx = canvas.getContext('2d');

            function render() {
                if (!ctrl.analyser || !ctx) return;
                ctrl.rafId = requestAnimationFrame(render);
                analyser.getByteTimeDomainData(buf);
                const w = canvas.width;
                const h = canvas.height;
                ctx.fillStyle = '#090a0c';
                ctx.fillRect(0, 0, w, h);

                ctx.strokeStyle = '#18181b';
                ctx.lineWidth = 1;
                ctx.beginPath();
                ctx.moveTo(0, h / 2);
                ctx.lineTo(w, h / 2);
                ctx.stroke();

                ctx.strokeStyle = '#10b981';
                ctx.lineWidth = 1.75;
                ctx.beginPath();
                const slice = w / buf.length;
                for (let i = 0; i < buf.length; i++) {
                    const v = buf[i] / 128.0;
                    const y = (v * h) / 2;
                    if (i === 0) ctx.moveTo(0, y);
                    else ctx.lineTo(i * slice, y);
                }
                ctx.stroke();
            }
            render();
        } catch (err) {
            console.warn('Scope visualizer skipped:', err);
        }
    }

    ctrl.attachRemote = (stream) => {
        if (audioEl) {
            audioEl.srcObject = stream;
            applyAudioOutput();
            const p = audioEl.play();
            if (p && typeof p.then === 'function') {
                p.then(() => {
                    if (resumeBtn) resumeBtn.hidden = true;
                }).catch(() => {
                    if (resumeBtn) resumeBtn.hidden = false;
                });
            }
        }
        if (stateEl) {
            stateEl.textContent = 'ON-AIR · CONTINUOUS RTP STREAM';
            stateEl.classList.add('is-live');
        }
        startVisualizer(stream);
    };

    ctrl.clearRemote = () => {
        if (audioEl) {
            try { audioEl.pause(); } catch (_) {}
            audioEl.srcObject = null;
        }
        if (resumeBtn) {
            resumeBtn.hidden = true;
        }
        if (stateEl) {
            stateEl.textContent = 'CHỜ KẾT NỐI WEBRTC';
            stateEl.classList.remove('is-live');
        }
        stopVisualizer();
    };

    applyAudioOutput();
    drawIdle();
    if (ctrl.remoteStream) {
        ctrl.attachRemote(ctrl.remoteStream);
    }
})();
"""
