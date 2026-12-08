"""
tests/test_webrtc_and_ola.py - Verification Suite for WebRTC Streaming & OLA Crossfading.

Covers:
1. Lookahead-OLA helper edge cases and exact sample-boundary continuity.
2. Neural engine streaming smoothness & CPU real-time speed on speech_plus_noise_48k_mono.wav.
3. WebRTCDenoiseSession ring-buffer, DSP worker thread, dry/wet bypass, and reset lifecycle.
4. FastAPI WebRTC signaling endpoints (/api/webrtc/offer, /config, /stats, /stop) with real aiortc SDP.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
import time

import numpy as np
import pytest
import soundfile as sf

import app
from src.audio_io import extract_ola_stream_chunk
from src.engine_interface import EngineRegistry
from src.theme import get_daw_theme
from src.webrtc_stream import (
    DTLS_MAX_DATAGRAM_BYTES,
    FRAME_SAMPLES,
    HOP_SAMPLES,
    WEBRTC_SR,
    WebRTCDenoiseSession,
    WebRTCManager,
    _split_dtls_datagrams,
    create_fastapi_app,
    get_webrtc_monitor_html,
    get_webrtc_monitor_js_on_load,
    is_webrtc_available,
)

SAMPLES_DIR = Path(__file__).resolve().parent / "samples"


# ==============================================================================
# 1. LOOKAHEAD-OLA STREAM HELPER UNIT TESTS
# ==============================================================================

class TestExtractOLAStreamChunk:
    """Verify extract_ola_stream_chunk handles steady-state, cold start, and edge cases."""

    def test_exact_continuity_on_continuous_sine_wave(self) -> None:
        sr = 48000
        lookahead = 480
        chunk_len = 4800
        hist_len = 19200
        t = np.arange(sr * 2, dtype=np.float32) / sr
        sine = (0.4 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)

        prev_tail = np.zeros(0, dtype=np.float32)
        outputs = []
        for k in range(10):
            start = max(0, (k + 1) * chunk_len - (hist_len + chunk_len))
            end = (k + 1) * chunk_len
            win = sine[start:end]
            out, prev_tail = extract_ola_stream_chunk(
                enhanced=win,
                window_len=win.size,
                chunk_len=chunk_len,
                prev_tail=prev_tail,
                lookahead_samples=lookahead,
            )
            assert out.shape == (chunk_len,)
            assert out.dtype == np.float32
            outputs.append(out)

        jumps = [abs(float(outputs[k][0] - outputs[k - 1][-1])) for k in range(1, len(outputs))]
        assert max(jumps) < 0.03, f"Expected smooth boundary continuity, got max jump {max(jumps)}"

    def test_edge_cases_empty_and_tiny_chunks(self) -> None:
        empty_out, tail = extract_ola_stream_chunk(np.zeros(100, np.float32), 100, 0, None, 480)
        assert empty_out.size == 0

        tiny_in = np.linspace(-0.5, 0.5, 128, dtype=np.float32)
        out1, tail1 = extract_ola_stream_chunk(tiny_in, 128, 128, None, 480)
        assert out1.shape == (128,)
        assert np.all(np.isfinite(out1))

        # Resampled mismatch fallback length handling
        out2, tail2 = extract_ola_stream_chunk(np.ones(955, np.float32) * 0.2, 960, 480, np.ones(480, np.float32) * 0.1, 480)
        assert out2.shape == (480,)
        assert np.all(np.isfinite(out2))


# ==============================================================================
# 2. NEURAL ENGINE STREAMING SMOOTHNESS & REAL-TIME PERFORMANCE
# ==============================================================================

class TestNeuralEngineStreamingOLA:
    """Verify all neural engines stream click-free and faster than real-time with 0.4s context."""

    @pytest.mark.parametrize("engine_name", [
        "dfnet2",
        "dfn3",
        "dfn3_ft_vivos_v1",
        "gtcrn48_v2",
        "dtln_v2",
        "gtcrn_distilled_v2",
    ])
    def test_neural_engine_boundary_smoothness_and_speed(self, engine_name: str) -> None:
        sample_path = SAMPLES_DIR / "speech_plus_noise_48k_mono.wav"
        assert sample_path.exists()
        sig, sr = sf.read(str(sample_path), dtype="float32")
        if sig.ndim > 1:
            sig = np.mean(sig, axis=-1)

        EngineRegistry.sync_models(interactive=False)
        engine = EngineRegistry.get_engine(engine_name)
        state = engine.reset_stream_state()

        hop = 4800  # 100ms chunks
        outputs = []
        latencies = []
        for k in range(10):
            chunk = sig[k * hop : (k + 1) * hop]
            t0 = time.perf_counter()
            out, state = engine.process_stream_chunk(chunk, sample_rate=sr, state=state)
            latencies.append((time.perf_counter() - t0) * 1000.0)
            assert out.shape == (hop,)
            assert np.all(np.isfinite(out))
            outputs.append(out)

        jumps = [abs(float(outputs[k][0] - outputs[k - 1][-1])) for k in range(2, len(outputs))]
        max_jump = max(jumps)
        steady_ms = float(np.mean(latencies[4:]))

        assert max_jump < 0.02, f"[{engine_name}] Boundary discontinuity too high: {max_jump:.4f}"
        assert steady_ms < 100.0, f"[{engine_name}] Steady-state 100ms chunk exceeded real-time: {steady_ms:.1f}ms"


# ==============================================================================
# 3. WEBRTC SESSION BUFFER & DSP WORKER TESTS
# ==============================================================================

class TestWebRTCDenoiseSession:
    """Verify WebRTCDenoiseSession background DSP pipeline, controls, and reset."""

    def test_session_worker_processes_hops_and_controls(self) -> None:
        session = WebRTCDenoiseSession(
            engine_name="mock",
            stream_mode="wet",
            mix_pct=100,
            hop_samples=HOP_SAMPLES,
            prefill_samples=HOP_SAMPLES,
        )
        session.start()
        try:
            t = np.arange(HOP_SAMPLES * 3, dtype=np.float32) / WEBRTC_SR
            sig = (0.35 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)

            # Push 100ms in 20ms WebRTC frames
            for i in range(0, HOP_SAMPLES * 2, FRAME_SAMPLES):
                session.push_input(sig[i : i + FRAME_SAMPLES])

            # Wait up to 2s for worker thread to process 2 hops
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                snap = session.snapshot()
                if snap["metrics"]["chunk_count"] >= 2:
                    break
                time.sleep(0.01)

            snap = session.snapshot()
            assert snap["metrics"]["chunk_count"] >= 2
            assert snap["metrics"]["transport"] == "webrtc"
            assert snap["metrics"]["in_rms_dbfs"] > -30.0
            assert snap["metrics"]["out_rms_dbfs"] > -40.0

            # Pop 5 x 20ms RTP frames and verify non-silent finite output
            frames = [session.pop_output(FRAME_SAMPLES) for _ in range(5)]
            joined = np.concatenate(frames)
            assert joined.shape == (5 * FRAME_SAMPLES,)
            assert np.all(np.isfinite(joined))
            assert float(np.max(np.abs(joined))) > 0.05

            # Switch to dry bypass + 50% mix, push another hop
            session.update_config(stream_mode="dry", mix_pct=50)
            for i in range(HOP_SAMPLES * 2, HOP_SAMPLES * 3, FRAME_SAMPLES):
                session.push_input(sig[i : i + FRAME_SAMPLES])

            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                if session.snapshot()["metrics"]["chunk_count"] >= 3:
                    break
                time.sleep(0.01)

            snap_dry = session.snapshot()
            assert snap_dry["stream_mode"] == "dry"
            assert snap_dry["mix_pct"] == 50
            assert snap_dry["metrics"]["attenuation_db"] == 0.0

            # Reset clears counters and buffers
            session.reset_state()
            snap_reset = session.snapshot()
            assert snap_reset["metrics"]["chunk_count"] == 0
            assert snap_reset["metrics"]["total_samples"] == 0
        finally:
            session.stop()


# ==============================================================================
# 4. FASTAPI WEBRTC SIGNALING & AIORTC SDP NEGOTIATION
# ==============================================================================

class TestFastAPIWebRTCSignaling:
    """Verify FastAPI signaling routes and real aiortc SDP offer/answer negotiation."""

    def test_signaling_endpoints_and_sdp_offer_answer(self) -> None:
        if not is_webrtc_available():
            pytest.skip("aiortc/FastAPI not installed")

        from fastapi.testclient import TestClient
        from aiortc import RTCPeerConnection
        from aiortc.mediastreams import AudioStreamTrack

        demo = app.create_app()
        theme, css = get_daw_theme()
        fastapi_app = create_fastapi_app(demo, theme=theme, css=css)

        async def _make_offer_sdp() -> tuple[str, str]:
            pc = RTCPeerConnection()
            pc.addTrack(AudioStreamTrack())
            try:
                offer = await pc.createOffer()
                await pc.setLocalDescription(offer)
                return pc.localDescription.sdp, pc.localDescription.type
            finally:
                await pc.close()

        with TestClient(fastapi_app) as client:
            stats_res = client.get("/api/webrtc/stats")
            assert stats_res.status_code == 200
            assert stats_res.json()["active"] is False

            cfg_res = client.post(
                "/api/webrtc/config",
                json={"engine_name": "mock", "stream_mode": "wet", "mix_pct": 85},
            )
            assert cfg_res.status_code == 200
            assert cfg_res.json()["defaults"]["engine_name"] == "mock"
            assert cfg_res.json()["defaults"]["mix_pct"] == 85

            sdp_str, sdp_type = asyncio.run(_make_offer_sdp())
            offer_res = client.post(
                "/api/webrtc/offer",
                json={"sdp": sdp_str, "type": sdp_type, "engine_name": "mock"},
            )
            assert offer_res.status_code == 200
            payload = offer_res.json()
            assert payload["type"] == "answer"
            assert "m=audio" in payload["sdp"]
            assert "a=sendrecv" in payload["sdp"]
            assert payload["session_id"]
            assert payload["engine_name"] == "mock"

            stats_active = client.get("/api/webrtc/stats").json()
            assert stats_active["active"] is True
            assert stats_active["session_id"] == payload["session_id"]

            stop_res = client.post("/api/webrtc/stop", json={"session_id": payload["session_id"]})
            assert stop_res.status_code == 200
            assert stop_res.json()["closed"] is True

            stats_after = client.get("/api/webrtc/stats").json()
            assert stats_after["active"] is False


# ==============================================================================
# 5. WEBRTC LIVE MONITOR DARK-MODE CONTROLS
# ==============================================================================

class TestWebRTCMonitorControls:
    """Verify the native white <audio controls> bar is replaced by dark monitor controls."""

    def test_monitor_html_js_and_theme_css(self) -> None:
        html = get_webrtc_monitor_html()
        js = get_webrtc_monitor_js_on_load()
        _, css = get_daw_theme()

        assert "<audio" in html
        assert "autoplay" in html
        assert "playsinline" in html
        assert "controls>" not in html
        assert 'data-role="mute-btn"' in html
        assert 'data-role="vol-slider"' in html
        assert 'data-role="vol-value"' in html
        assert 'data-role="resume-btn"' in html

        assert "mute-btn" in js
        assert "vol-slider" in js
        assert "audioEl.muted" in js
        assert "audioEl.volume" in js

        assert ".daw-webrtc-monitor-controls" in css
        assert ".daw-webrtc-mute-btn" in css
        assert ".daw-webrtc-vol-slider" in css


# ==============================================================================
# 6. WEBRTC DTLS BIO FRAMING & FULL END-TO-END BIDIRECTIONAL LOOPBACK
# ==============================================================================

class TestWebRTCDtlsAndEndToEndMedia:
    """Regression tests for OpenSSL 3.5+/4.x >1500-byte DTLS ClientHello and live RTP audio."""

    def test_split_dtls_datagrams_preserves_record_boundaries(self) -> None:
        # Simulate OpenSSL 4.x 7-record ClientHello (6 x 256B + 1 x 120B = 1656B > 1500B)
        records = []
        for idx, payload_len in enumerate([243, 243, 243, 243, 243, 243, 107]):
            header = bytes([22, 0xFE, 0xFD, 0, 0, 0, 0, 0, 0, 0, idx]) + payload_len.to_bytes(2, "big")
            records.append(header + bytes([idx & 0xFF]) * payload_len)
        raw = b"".join(records)
        assert len(raw) == 1656

        datagrams = _split_dtls_datagrams(raw, max_datagram=DTLS_MAX_DATAGRAM_BYTES)
        assert len(datagrams) == 2
        assert b"".join(datagrams) == raw
        for dgram in datagrams:
            assert len(dgram) <= DTLS_MAX_DATAGRAM_BYTES
            # Every datagram must contain only complete DTLS records
            pos = 0
            while pos < len(dgram):
                rlen = int.from_bytes(dgram[pos + 11 : pos + 13], "big")
                pos += 13 + rlen
            assert pos == len(dgram)

    def test_end_to_end_webrtc_dtls_and_bidirectional_audio_loopback(self) -> None:
        if not is_webrtc_available():
            pytest.skip("aiortc/PyAV not installed")

        from fractions import Fraction
        import av
        from aiortc import MediaStreamTrack, RTCConfiguration, RTCPeerConnection, RTCSessionDescription

        class _SineAudioTrack(MediaStreamTrack):
            kind = "audio"

            def __init__(self) -> None:
                super().__init__()
                self._pts = 0
                self._t0 = None

            async def recv(self):
                if self._t0 is None:
                    self._t0 = time.monotonic()
                else:
                    wait = self._t0 + (self._pts / float(WEBRTC_SR)) - time.monotonic()
                    if wait > 0:
                        await asyncio.sleep(wait)
                t = (np.arange(FRAME_SAMPLES, dtype=np.float32) + self._pts) / float(WEBRTC_SR)
                pcm = (0.4 * np.sin(2.0 * np.pi * 440.0 * t) * 32767.0).astype(np.int16)
                frame = av.AudioFrame.from_ndarray(pcm[None, :], format="s16", layout="mono")
                frame.sample_rate = WEBRTC_SR
                frame.pts = self._pts
                frame.time_base = Fraction(1, WEBRTC_SR)
                self._pts += FRAME_SAMPLES
                return frame

        async def _run_loopback() -> tuple[dict, int]:
            mgr = WebRTCManager()
            client_pc = RTCPeerConnection(configuration=RTCConfiguration(iceServers=[]))
            rx_count = 0
            rx_task = None

            @client_pc.on("track")
            def _on_track(track):
                nonlocal rx_task

                async def _reader():
                    nonlocal rx_count
                    try:
                        while rx_count < 15:
                            await track.recv()
                            rx_count += 1
                    except Exception:
                        pass

                rx_task = asyncio.ensure_future(_reader())

            client_pc.addTrack(_SineAudioTrack())
            try:
                offer = await client_pc.createOffer()
                await client_pc.setLocalDescription(offer)
                ans = await mgr.handle_offer(
                    sdp=client_pc.localDescription.sdp,
                    sdp_type=client_pc.localDescription.type,
                    engine_name="mock",
                    stream_mode="wet",
                    mix_pct=100,
                )
                await client_pc.setRemoteDescription(
                    RTCSessionDescription(sdp=ans["sdp"], type=ans["type"])
                )

                deadline = time.monotonic() + 6.0
                snap = None
                while time.monotonic() < deadline:
                    snap = mgr.get_snapshot(ans["session_id"])
                    if (
                        snap
                        and snap["connection_state"] == "connected"
                        and snap["metrics"]["chunk_count"] >= 3
                        and rx_count >= 10
                    ):
                        break
                    await asyncio.sleep(0.05)
                assert snap is not None
                return snap, rx_count
            finally:
                if rx_task is not None and not rx_task.done():
                    rx_task.cancel()
                await client_pc.close()
                await mgr.close_all()

        snap, rx_count = asyncio.run(_run_loopback())
        assert snap["connection_state"] == "connected"
        assert snap["frames_received"] >= 10
        assert snap["metrics"]["chunk_count"] >= 3
        assert snap["metrics"]["in_rms_dbfs"] > -30.0
        assert snap["metrics"]["out_rms_dbfs"] > -40.0
        assert rx_count >= 10
