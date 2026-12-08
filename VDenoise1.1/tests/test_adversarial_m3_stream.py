"""
tests/test_adversarial_m3_stream.py - Empirical Adversarial Stress Test Suite for Milestone 3.

Adversarially challenges app.py Live Streaming Mode and streaming chunk stability:
1. Chunk Input Variations:
   - Tuple (sample_rate, np.ndarray), raw np.ndarray, stereo (N, 2), 1D mono (N,), int16 dtype vs float32 dtype.
   - Multi-channel surround (N, 6), unusual sampling rates (16k, 44.1k, 48k).
   - Mid-stream sample rate switching.
2. Chunk Size Variations:
   - 128 samples (sub-millisecond: ~2.67ms at 48k).
   - 480 samples (10ms at 48k).
   - 960 samples (20ms at 48k).
   - 4800 samples (100ms at 48k).
   - 48000 samples (1s at 48k).
   - Irregular and dynamic chunk sizes (1 sample, 73 samples, variable chunk sizes in sequence).
3. Edge Cases & Adversarial Inputs:
   - Empty chunk (0 samples, 1D and 2D).
   - NaN / Inf chunks (all NaN, all Inf, mixed pathological values).
   - None chunk and tuple with None.
   - Extreme amplitude inputs (clipping protection).
   - Corrupted or foreign state recovery, poisoned filter state healing.
4. Stream State Continuity & Mathematical Reconstruction:
   - 100 consecutive chunks streamed through process_stream_chunk with state continuity.
   - Exact mathematical equivalence between 100 streamed chunks vs single batch filter (error < 1e-5).
   - Stream recovery after catastrophic NaN injection.
   - Long-running 1000 consecutive chunks stability (zero register explosion / runaway feedback).
5. Session Reset:
   - reset_stream_session() clears state cleanly, zeroes delay registers, returns confirmation HTML.
   - Verified that subsequent processing after reset starts a clean, fresh session.
6. Latency Benchmarking:
   - Validates chunk processing completes in < 5ms per chunk (sub-real-time performance) across 128, 480, and 960 sample chunks.
"""

from __future__ import annotations

import time
from typing import Any, List, Tuple

import numpy as np
import pytest

import app
from src.engine_interface import EngineRegistry
from models.mock_engine import MockStreamState


# ==============================================================================
# 1. CHUNK INPUT VARIATIONS
# ==============================================================================

class TestStreamChunkInputVariations:
    """Challenge format, channel configuration, sample rate, and dtype variations."""

    def test_tuple_input_float32(self) -> None:
        """Tuple (sample_rate, 1D float32) should return matching tuple and valid state."""
        sr = 48000
        chunk_data = np.sin(2 * np.pi * 440.0 * np.linspace(0, 0.01, 480, dtype=np.float32))
        res, state = app.process_stream_chunk((sr, chunk_data))

        assert res is not None, "Expected valid output tuple from process_stream_chunk"
        out_sr, out_audio = res
        assert out_sr == sr
        assert isinstance(out_audio, np.ndarray)
        assert out_audio.dtype == np.float32
        assert out_audio.shape == (480,)
        assert np.all(np.isfinite(out_audio))
        assert isinstance(state, MockStreamState)
        assert state.chunk_count == 1

    def test_tuple_input_int16(self) -> None:
        """Tuple (sample_rate, 1D int16) should return int16 output to prevent Gradio warning."""
        sr = 48000
        # Generate int16 sinusoid in range [-20000, 20000]
        t = np.linspace(0, 0.01, 480, endpoint=False)
        chunk_data = (np.sin(2 * np.pi * 440.0 * t) * 20000.0).astype(np.int16)

        res, state = app.process_stream_chunk((sr, chunk_data))

        assert res is not None
        out_sr, out_audio = res
        assert out_sr == sr
        assert isinstance(out_audio, np.ndarray)
        assert out_audio.dtype == np.int16, f"Expected int16 output for int16 input, got {out_audio.dtype}"
        assert out_audio.shape == (480,)
        assert np.all(np.isfinite(out_audio))

    def test_raw_ndarray_input(self) -> None:
        """Raw 1D np.ndarray without tuple should default to 48000 Hz gracefully."""
        chunk_data = np.zeros(480, dtype=np.float32)
        res, state = app.process_stream_chunk(chunk_data)

        assert res is not None
        out_sr, out_audio = res
        assert out_sr == 48000
        assert out_audio.shape == (480,)
        assert out_audio.dtype == np.float32

    def test_stereo_input_downmix(self) -> None:
        """Stereo (N, 2) input should be automatically downmixed to 1D mono (N,)."""
        sr = 48000
        stereo_chunk = np.random.randn(480, 2).astype(np.float32) * 0.5
        res, state = app.process_stream_chunk((sr, stereo_chunk))

        assert res is not None
        out_sr, out_audio = res
        assert out_audio.ndim == 1, f"Expected 1D mono output, got shape {out_audio.shape}"
        assert out_audio.shape == (480,)
        assert np.all(np.isfinite(out_audio))

    def test_stereo_int16_input(self) -> None:
        """Stereo (N, 2) in int16 format should downmix and process cleanly."""
        sr = 48000
        stereo_int16 = (np.random.randn(480, 2) * 10000.0).astype(np.int16)
        res, state = app.process_stream_chunk((sr, stereo_int16))

        assert res is not None
        out_sr, out_audio = res
        assert out_audio.ndim == 1
        assert out_audio.shape == (480,)
        assert np.all(np.isfinite(out_audio))

    def test_multichannel_surround_input(self) -> None:
        """5.1 surround sound (N, 6) should be safely downmixed without crash."""
        sr = 48000
        surround_chunk = np.random.randn(480, 6).astype(np.float32) * 0.2
        res, state = app.process_stream_chunk((sr, surround_chunk))

        assert res is not None
        out_sr, out_audio = res
        assert out_audio.ndim == 1
        assert out_audio.shape == (480,)

    @pytest.mark.parametrize("sr", [16000, 22050, 44100, 48000])
    def test_various_sampling_rates(self, sr: int) -> None:
        """Process chunks with various standard audio sampling frequencies."""
        chunk_len = sr // 50  # 20ms of audio at given sample rate
        chunk = np.ones(chunk_len, dtype=np.float32) * 0.1
        res, state = app.process_stream_chunk((sr, chunk))

        assert res is not None
        out_sr, out_audio = res
        assert out_sr == sr
        assert len(out_audio) == chunk_len
        assert np.all(np.isfinite(out_audio))

    def test_mid_stream_sample_rate_switch(self) -> None:
        """Switching sample rate mid-stream should adapt filter and reset registers cleanly."""
        chunk_48k = np.ones(480, dtype=np.float32) * 0.1
        res1, state = app.process_stream_chunk((48000, chunk_48k))
        assert state.sample_rate == 48000

        # Switch to 16kHz
        chunk_16k = np.ones(320, dtype=np.float32) * 0.1
        res2, state = app.process_stream_chunk((16000, chunk_16k), state)

        assert res2 is not None
        assert res2[0] == 16000
        assert len(res2[1]) == 320
        assert state.sample_rate == 16000
        assert np.all(np.isfinite(res2[1]))


# ==============================================================================
# 2. CHUNK SIZE VARIATIONS
# ==============================================================================

class TestStreamChunkSizeVariations:
    """Stress test chunk sizing from sub-millisecond (128) up to 1 second (48000)."""

    @pytest.mark.parametrize("size", [
        128,    # Sub-millisecond (~2.67ms at 48k)
        480,    # 10ms at 48k
        960,    # 20ms at 48k
        4800,   # 100ms at 48k
        48000,  # 1s at 48k
    ])
    def test_standard_and_extreme_chunk_sizes(self, size: int) -> None:
        """Verify processing across standard and wide chunk sizes."""
        chunk = np.random.randn(size).astype(np.float32) * 0.3
        res, state = app.process_stream_chunk((48000, chunk))

        assert res is not None
        out_sr, out_audio = res
        assert len(out_audio) == size
        assert np.all(np.isfinite(out_audio))
        assert state.total_samples == size

    @pytest.mark.parametrize("irregular_size", [1, 7, 73, 513, 2049, 10007])
    def test_irregular_non_power_of_two_sizes(self, irregular_size: int) -> None:
        """Filter should seamlessly handle odd, prime, or non-power-of-two chunk sizes."""
        chunk = np.random.randn(irregular_size).astype(np.float32) * 0.2
        res, state = app.process_stream_chunk((48000, chunk))

        assert res is not None
        out_sr, out_audio = res
        assert len(out_audio) == irregular_size
        assert np.all(np.isfinite(out_audio))

    def test_variable_chunk_sizes_in_sequence(self) -> None:
        """Stream chunks with randomly fluctuating sizes in the same session."""
        sizes = [128, 960, 480, 73, 4800, 256, 1024, 1]
        state = None
        total_expected = sum(sizes)

        for s in sizes:
            chunk = np.random.randn(s).astype(np.float32) * 0.2
            res, state = app.process_stream_chunk((48000, chunk), state)
            assert res is not None
            assert len(res[1]) == s

        assert state.total_samples == total_expected
        assert state.chunk_count == len(sizes)
        assert np.all(np.isfinite(state.filter_state))


# ==============================================================================
# 3. EDGE CASES & ADVERSARIAL INPUTS
# ==============================================================================

class TestStreamEdgeCasesAndAdversarialInputs:
    """Stress test boundary conditions, degenerate shapes, and pathological samples."""

    def test_none_chunk(self) -> None:
        """None input should return (None, state) without raising exceptions."""
        res, state = app.process_stream_chunk(None, state=None)
        assert res is None
        assert state is None

    def test_tuple_with_none_data(self) -> None:
        """Tuple (sample_rate, None) should return (None, state)."""
        res, state = app.process_stream_chunk((48000, None), state=None)
        assert res is None
        assert state is None

    def test_empty_1d_chunk(self) -> None:
        """Empty 1D array (0 samples) should return (None, state) safely."""
        empty_chunk = np.array([], dtype=np.float32)
        res, state = app.process_stream_chunk(empty_chunk)
        assert res is None

        # As tuple
        res, state = app.process_stream_chunk((48000, empty_chunk))
        assert res is None

    def test_empty_2d_chunk(self) -> None:
        """Empty 2D array (0, 2) should return (None, state) safely."""
        empty_stereo = np.zeros((0, 2), dtype=np.float32)
        res, state = app.process_stream_chunk((48000, empty_stereo))
        assert res is None

    def test_all_nan_chunk(self) -> None:
        """Chunk entirely filled with NaNs should be sanitized to finite numbers."""
        nan_chunk = np.full(480, np.nan, dtype=np.float32)
        res, state = app.process_stream_chunk((48000, nan_chunk))

        assert res is not None
        out_sr, out_audio = res
        assert np.all(np.isfinite(out_audio)), "Output contained non-finite values from NaN input"
        assert np.all(np.isfinite(state.filter_state)), "Filter delay registers poisoned with NaN"

    def test_all_inf_chunk(self) -> None:
        """Chunk entirely filled with +Inf and -Inf should be clamped and sanitized."""
        inf_chunk = np.array([np.inf, -np.inf] * 240, dtype=np.float32)
        res, state = app.process_stream_chunk((48000, inf_chunk))

        assert res is not None
        out_sr, out_audio = res
        assert np.all(np.isfinite(out_audio)), "Output contained non-finite values from Inf input"
        assert np.all(np.abs(out_audio) <= 1.0), "Output exceeded range [-1.0, 1.0]"
        assert np.all(np.isfinite(state.filter_state)), "Filter delay registers poisoned with Inf"

    def test_mixed_pathological_values(self) -> None:
        """Chunk with mixed finite, NaN, +Inf, -Inf, and huge numbers."""
        mixed = np.array([np.nan, 1e20, -np.inf, 0.5, -0.5, np.inf, -1e20], dtype=np.float32)
        res, state = app.process_stream_chunk((48000, mixed))

        assert res is not None
        out_sr, out_audio = res
        assert np.all(np.isfinite(out_audio))
        assert np.all(np.abs(out_audio) <= 1.0)

    def test_extreme_amplitude_clipping(self) -> None:
        """Huge amplitude signals (+/- 1e6) should be safely clipped to [-1.0, 1.0]."""
        extreme = np.full(480, 1e6, dtype=np.float32)
        res, state = app.process_stream_chunk((48000, extreme))

        assert res is not None
        out_sr, out_audio = res
        assert np.all(out_audio <= 1.0)
        assert np.all(out_audio >= -1.0)

    def test_corrupted_foreign_state_recovery(self) -> None:
        """If state passed in is corrupted or an invalid type, reset automatically."""
        chunk = np.ones(480, dtype=np.float32) * 0.1
        # Pass integer or dict as state
        res, state = app.process_stream_chunk((48000, chunk), state="corrupt_state_string")

        assert res is not None
        assert isinstance(state, MockStreamState)
        assert state.chunk_count == 1

    def test_poisoned_filter_state_healing(self) -> None:
        """If filter_state inside MockStreamState gets corrupted, healing logic restores it."""
        chunk = np.ones(480, dtype=np.float32) * 0.1
        res1, state = app.process_stream_chunk((48000, chunk))

        # Manually poison delay registers with NaN
        state.filter_state = np.full_like(state.filter_state, np.nan)

        # Next chunk should heal state rather than propagating NaN
        res2, state = app.process_stream_chunk((48000, chunk), state)
        assert res2 is not None
        assert np.all(np.isfinite(res2[1]))
        assert np.all(np.isfinite(state.filter_state))


# ==============================================================================
# 4. STREAM STATE CONTINUITY & MATHEMATICAL RECONSTRUCTION
# ==============================================================================

class TestStreamStateContinuityAndReconstruction:
    """Verify filter delay register carryover, boundary continuity, and BIBO stability."""

    def test_100_consecutive_chunks_continuity(self) -> None:
        """Stream 100 consecutive chunks (10ms each = 1s total); verify state progression."""
        sr = 48000
        chunk_len = 480
        t = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)
        signal_full = (0.4 * np.sin(2 * np.pi * 440.0 * t) + 0.2 * np.sin(2 * np.pi * 1200.0 * t)).astype(np.float32)

        state = None
        outputs = []

        for i in range(100):
            chunk = signal_full[i * chunk_len : (i + 1) * chunk_len]
            res, state = app.process_stream_chunk((sr, chunk), state)
            assert res is not None
            outputs.append(res[1])

        # Assertions on state continuity
        assert state.chunk_count == 100
        assert state.total_samples == 48000
        assert state.filter_state is not None
        assert np.all(np.isfinite(state.filter_state))
        assert np.max(np.abs(state.filter_state)) < 10.0, "Filter registers exploded"

        # Concatenate outputs
        concatenated = np.concatenate(outputs)
        assert len(concatenated) == 48000
        assert np.all(np.isfinite(concatenated))

    def test_exact_mathematical_continuity_vs_batch(self) -> None:
        """
        Verify that 100 streamed chunks processed through process_stream_chunk
        match the single batch filter output to machine precision (error < 1e-5).
        This proves Second-Order Sections (SOS) delay registers carry over perfectly.
        """
        engine = EngineRegistry.get_engine()
        sr = 48000
        t = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)
        sig = (0.5 * np.sin(2 * np.pi * 300.0 * t) + 0.3 * np.sin(2 * np.pi * 2500.0 * t)).astype(np.float32)

        # 1. Batch reference filtering
        batch_clean = engine._filter_batch(sig, sr)

        # 2. Sequential streaming in 100 chunks of 480 samples
        state = engine.reset_stream_state(sr)
        stream_chunks = []
        for i in range(100):
            chunk = sig[i * 480 : (i + 1) * 480]
            out, state = app.process_stream_chunk((sr, chunk), state)
            assert out is not None
            stream_chunks.append(out[1])

        stream_clean = np.concatenate(stream_chunks)

        # Measure error
        diff = np.abs(batch_clean - stream_clean)
        max_error = float(np.max(diff))
        rms_error = float(np.sqrt(np.mean(diff ** 2)))

        assert max_error < 1e-5, f"Discontinuity detected across chunk boundaries! Max error: {max_error:.2e}"
        assert rms_error < 1e-6, f"RMS error too high: {rms_error:.2e}"

    def test_stream_recovery_after_nan_injection(self) -> None:
        """Send 20 valid chunks -> 1 all-NaN chunk -> 20 valid chunks; verify recovery."""
        sr = 48000
        valid_chunk = np.ones(480, dtype=np.float32) * 0.2
        nan_chunk = np.full(480, np.nan, dtype=np.float32)

        state = None
        # Phase 1: 20 normal chunks
        for _ in range(20):
            res, state = app.process_stream_chunk((sr, valid_chunk), state)
            assert res is not None

        # Phase 2: 1 NaN chunk
        res_nan, state = app.process_stream_chunk((sr, nan_chunk), state)
        assert res_nan is not None
        assert np.all(np.isfinite(res_nan[1]))

        # Phase 3: 20 normal chunks
        for _ in range(20):
            res, state = app.process_stream_chunk((sr, valid_chunk), state)
            assert res is not None
            assert np.all(np.isfinite(res[1]))

        assert np.all(np.isfinite(state.filter_state))
        assert state.chunk_count == 41

    def test_long_running_1000_chunks_stability(self) -> None:
        """Stream 1000 chunks (10s total audio) continuously; check BIBO stability and no OOM."""
        sr = 48000
        chunk = np.random.randn(480).astype(np.float32) * 0.3
        state = None

        for _ in range(1000):
            res, state = app.process_stream_chunk((sr, chunk), state)
            assert res is not None

        assert state.chunk_count == 1000
        assert state.total_samples == 480000
        assert np.all(np.isfinite(state.filter_state))
        assert np.max(np.abs(state.filter_state)) < 20.0, "Filter registers diverged"
        assert state.peak_amplitude <= 1.0


# ==============================================================================
# 5. SESSION RESET
# ==============================================================================

class TestStreamSessionReset:
    """Verify reset_stream_session() functionality and state sanitization."""

    def test_reset_clears_active_state(self) -> None:
        """reset_stream_session() should return an empty state with zeroed registers."""
        # 1. Dirty the state with 50 chunks
        state = None
        for _ in range(50):
            _, state = app.process_stream_chunk((48000, np.ones(480, dtype=np.float32) * 0.5), state)

        assert state.chunk_count == 50
        assert state.total_samples == 24000
        assert not np.all(state.filter_state == 0.0)

        # 2. Trigger reset
        new_state, feedback_html = app.reset_stream_session()

        # 3. Verify clean state
        assert isinstance(new_state, MockStreamState)
        assert new_state.chunk_count == 0
        assert new_state.total_samples == 0
        assert new_state.total_elapsed_ms == 0.0
        assert new_state.last_chunk_latency_ms == 0.0
        assert new_state.filter_state is not None
        assert np.all(new_state.filter_state == 0.0), "Delay registers were not zeroed"

        # 4. Verify feedback HTML
        assert isinstance(feedback_html, str)
        assert "bộ đệm streaming đã được đặt lại thành công" in feedback_html.lower()

    def test_post_reset_streaming_fresh_session(self) -> None:
        """Processing a chunk with newly reset state should act exactly like a cold start."""
        new_state, _ = app.reset_stream_session()
        chunk = np.ones(480, dtype=np.float32) * 0.3
        res, post_state = app.process_stream_chunk((48000, chunk), new_state)

        assert res is not None
        assert post_state.chunk_count == 1
        assert post_state.total_samples == 480
        assert np.all(np.isfinite(post_state.filter_state))


# ==============================================================================
# 6. STREAMING LATENCY BENCHMARK (< 5ms TARGET)
# ==============================================================================

class TestStreamLatencyBenchmark:
    """Benchmark per-chunk inference latency to confirm sub-real-time performance."""

    def test_sub_5ms_latency_10ms_chunk_480_samples(self) -> None:
        """
        480 samples = 10ms of audio at 48kHz.
        Must complete in < 5ms per chunk (sub-real-time factor < 0.5).
        """
        chunk = np.random.randn(480).astype(np.float32) * 0.2
        state = None

        # Warmup (5 iterations)
        for _ in range(5):
            _, state = app.process_stream_chunk((48000, chunk), state)

        latencies_ms: List[float] = []
        iterations = 100

        for _ in range(iterations):
            t0 = time.perf_counter()
            _, state = app.process_stream_chunk((48000, chunk), state)
            t1 = time.perf_counter()
            latencies_ms.append((t1 - t0) * 1000.0)

        mean_ms = float(np.mean(latencies_ms))
        median_ms = float(np.median(latencies_ms))
        p95_ms = float(np.percentile(latencies_ms, 95))
        p99_ms = float(np.percentile(latencies_ms, 99))
        max_ms = float(np.max(latencies_ms))

        print(
            f"\n[BENCHMARK 480 samples (10ms)] "
            f"Mean: {mean_ms:.3f}ms | Median: {median_ms:.3f}ms | "
            f"P95: {p95_ms:.3f}ms | P99: {p99_ms:.3f}ms | Max: {max_ms:.3f}ms"
        )

        assert mean_ms < 5.0, f"Mean latency exceeded 5ms: {mean_ms:.3f}ms"
        assert p95_ms < 5.0, f"95th percentile latency exceeded 5ms: {p95_ms:.3f}ms"
        # Real-time factor (RTF) check: compute_time / chunk_duration (10ms)
        rtf = (mean_ms / 10.0)
        assert rtf < 0.5, f"Real-time factor {rtf:.3f} is not well below real-time threshold"

    def test_sub_5ms_latency_20ms_chunk_960_samples(self) -> None:
        """960 samples = 20ms of audio at 48kHz. Must complete in < 5ms."""
        chunk = np.random.randn(960).astype(np.float32) * 0.2
        state = None

        # Warmup
        for _ in range(5):
            _, state = app.process_stream_chunk((48000, chunk), state)

        latencies_ms: List[float] = []
        for _ in range(100):
            t0 = time.perf_counter()
            _, state = app.process_stream_chunk((48000, chunk), state)
            t1 = time.perf_counter()
            latencies_ms.append((t1 - t0) * 1000.0)

        mean_ms = float(np.mean(latencies_ms))
        p95_ms = float(np.percentile(latencies_ms, 95))

        print(f"\n[BENCHMARK 960 samples (20ms)] Mean: {mean_ms:.3f}ms | P95: {p95_ms:.3f}ms")

        assert mean_ms < 5.0, f"Mean latency exceeded 5ms: {mean_ms:.3f}ms"
        assert p95_ms < 5.0, f"P95 latency exceeded 5ms: {p95_ms:.3f}ms"

    def test_sub_5ms_latency_sub_millisecond_chunk_128_samples(self) -> None:
        """128 samples (~2.67ms) must complete in < 5ms."""
        chunk = np.random.randn(128).astype(np.float32) * 0.2
        state = None

        for _ in range(5):
            _, state = app.process_stream_chunk((48000, chunk), state)

        latencies_ms: List[float] = []
        for _ in range(100):
            t0 = time.perf_counter()
            _, state = app.process_stream_chunk((48000, chunk), state)
            t1 = time.perf_counter()
            latencies_ms.append((t1 - t0) * 1000.0)

        mean_ms = float(np.mean(latencies_ms))
        assert mean_ms < 5.0, f"Mean latency exceeded 5ms: {mean_ms:.3f}ms"
