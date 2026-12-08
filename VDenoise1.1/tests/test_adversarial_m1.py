"""
tests/test_adversarial_m1.py - Adversarial Stress & Sabotage Harness for Milestone 1.

Carries out empirical stress tests against:
1. Extreme inputs: 0-length chunks (1D & 2D), 10M samples, NaN/Inf floats, silence, clipped values.
2. DSP frequency verification: Pure 1kHz vs 10kHz tone attenuation measurement in dB.
3. Registry sabotage: Unregistered names, invalid aliases, factory overrides, invalid kwargs, env sabotage, alias hijacking.
4. Latency SLA verification: 1,000 consecutive streaming iterations (<1.0ms SLA target).
"""

import math
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import pytest
import scipy.signal as signal

from src.engine_interface import (
    AudioDenoiseEngine,
    EngineError,
    EngineInitializationError,
    EngineNotFoundError,
    EngineProcessingError,
    EngineRegistry,
    EngineValidationError,
    FileProcessResult,
    StreamChunkResult,
    get_engine,
    list_available_engines,
)
from models.mock_engine import MockDenoiseEngine, MockStreamState


class TestAdversarialExtremeInputs:
    """Stress testing edge, extreme, and corrupted numerical audio inputs."""

    def test_zero_length_1d_chunk(self):
        engine = MockDenoiseEngine(mode="dsp_filter")
        zero_chunk = np.array([], dtype=np.float32)
        out, state = engine.process_stream_chunk(zero_chunk, sample_rate=48000)
        assert isinstance(out, np.ndarray)
        assert out.shape == (0,)
        assert out.ndim == 1
        assert out.dtype == np.float32
        assert state is not None

    def test_bug_empty_2d_returns_2d_shape_violation(self):
        """
        [BUG 1] Contract CT-02 states process_stream_chunk returns 1D array.
        When an empty 2D array (0, 2) is supplied, validate_stream_chunk exits early
        before downmixing, returning a 2D array (0, 2) instead of 1D (0,).
        """
        engine = MockDenoiseEngine(mode="dsp_filter")
        zero_chunk_2d = np.zeros((0, 2), dtype=np.float32)
        out, state = engine.process_stream_chunk(zero_chunk_2d, sample_rate=48000)
        assert isinstance(out, np.ndarray)
        assert out.ndim == 1, (
            f"[BUG CONFIRMED] process_stream_chunk returned shape {out.shape} (ndim={out.ndim}) "
            f"for empty 2D chunk, violating 1D contract requirement!"
        )

    def test_massive_10m_samples_chunk(self):
        """Massive 10M sample chunk (~208 seconds at 48kHz)."""
        engine = MockDenoiseEngine(mode="dsp_filter")
        n_samples = 10_000_000
        massive_chunk = np.ones(n_samples, dtype=np.float32) * 0.05
        t0 = time.perf_counter()
        out, state = engine.process_stream_chunk(massive_chunk, sample_rate=48000)
        elapsed = time.perf_counter() - t0
        assert out.shape == (n_samples,)
        assert out.dtype == np.float32
        assert np.isfinite(out).all()
        assert state.total_samples == n_samples
        print(f"\n[10M Samples] Processed in {elapsed:.3f}s, Throughput: {n_samples/elapsed/1e6:.2f} MSamples/s")

    def test_bug_nan_poisons_future_clean_stream_chunks(self):
        """
        [BUG 2] State Poisoning via NaN:
        Input with NaNs is sanitized and does not poison filter state registers.
        All subsequent clean audio chunks processed with that state remain clean.
        """
        engine = MockDenoiseEngine(mode="dsp_filter")
        nan_chunk = np.array([0.1, np.nan, 0.2, 0.3], dtype=np.float32)
        out1, state1 = engine.process_stream_chunk(nan_chunk, sample_rate=48000)
        
        # Verify that state filter registers were sanitized and NOT poisoned with NaN
        assert state1.filter_state is not None
        assert not np.isnan(state1.filter_state).any(), "Filter state register must not be poisoned"
        assert not np.isnan(out1).any(), "Output chunk must not contain NaNs"

        # Now pass a completely valid, clean chunk
        clean_chunk = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)
        out2, state2 = engine.process_stream_chunk(clean_chunk, sample_rate=48000, state=state1)
        
        # In a robust audio engine, subsequent clean audio must not be contaminated
        is_contaminated = np.isnan(out2).any()
        assert not is_contaminated, (
            "Subsequent clean audio chunk was poisoned by NaN filter state!"
        )

        # Also verify that passing an externally poisoned filter_state is safely reset
        poisoned_state = MockStreamState(
            filter_state=np.full_like(state1.filter_state, np.nan),
            sos=state1.sos,
            sample_rate=48000,
        )
        out3, state3 = engine.process_stream_chunk(clean_chunk, sample_rate=48000, state=poisoned_state)
        assert not np.isnan(out3).any(), "Externally poisoned state corrupted output chunk"
        assert not np.isnan(state3.filter_state).any(), "Externally poisoned state filter registers were not reset"

    def test_inf_floating_point_chunk_behavior(self):
        """Verify Inf values do not cause uncaught math exceptions."""
        engine = MockDenoiseEngine(mode="dsp_filter")
        inf_chunk = np.array([0.1, np.inf, -np.inf, 0.3], dtype=np.float32)
        out, state = engine.process_stream_chunk(inf_chunk, sample_rate=48000)
        assert isinstance(out, np.ndarray)

    def test_silent_chunk(self):
        """Ensure all-zero chunk produces all-zero output and zero peak amplitude."""
        engine = MockDenoiseEngine(mode="dsp_filter")
        silence = np.zeros(960, dtype=np.float32)
        out, state = engine.process_stream_chunk(silence, sample_rate=48000)
        assert out.shape == (960,)
        assert np.all(out == 0.0)
        assert state.peak_amplitude == 0.0

    def test_full_scale_clipped_audio(self):
        """Verify clipping behavior at and beyond [-1.0, 1.0]."""
        engine = MockDenoiseEngine(mode="dsp_filter")
        extreme = np.array([-5.0, -1.0, -0.99, 0.0, 0.99, 1.0, 5.0], dtype=np.float32)
        out, state = engine.process_stream_chunk(extreme, sample_rate=48000)
        assert np.all(out >= -1.0)
        assert np.all(out <= 1.0)
        assert state.peak_amplitude <= 1.0


class TestAdversarialFrequencyVerification:
    """Rigorous empirical measurement of DSP filter attenuation at 1kHz vs 10kHz."""

    def test_frequency_attenuation_metrics(self):
        """
        Synthesize pure tones:
        - 1 kHz (speech passband)
        - 10 kHz (ultrasonic/stopband)
        Measure RMS input vs output and compute attenuation in dB:
        Attenuation (dB) = 20 * log10(RMS_out / RMS_in)
        """
        sr = 48000
        duration = 1.0  # 1 second
        t = np.linspace(0, duration, int(sr * duration), endpoint=False, dtype=np.float32)
        amplitude = 0.5

        tone_1k = amplitude * np.sin(2 * np.pi * 1000.0 * t).astype(np.float32)
        tone_10k = amplitude * np.sin(2 * np.pi * 10000.0 * t).astype(np.float32)

        engine = MockDenoiseEngine(mode="dsp_filter")

        out_1k = engine._filter_batch(tone_1k, sr)
        out_10k = engine._filter_batch(tone_10k, sr)

        steady_slice = slice(2000, None)

        rms_in_1k = np.sqrt(np.mean(tone_1k[steady_slice] ** 2))
        rms_out_1k = np.sqrt(np.mean(out_1k[steady_slice] ** 2))
        gain_1k_db = 20 * np.log10(rms_out_1k / rms_in_1k)

        rms_in_10k = np.sqrt(np.mean(tone_10k[steady_slice] ** 2))
        rms_out_10k = np.sqrt(np.mean(out_10k[steady_slice] ** 2))
        gain_10k_db = 20 * np.log10(rms_out_10k / rms_in_10k)

        attenuation_10k_rel_1k = gain_1k_db - gain_10k_db

        print(f"\n[Frequency Verification Results]")
        print(f"  1 kHz Tone Gain:  {gain_1k_db:.2f} dB (Expected near 0 dB)")
        print(f"  10 kHz Tone Gain: {gain_10k_db:.2f} dB (Expected heavily attenuated)")
        print(f"  Relative Attenuation (10kHz vs 1kHz): {attenuation_10k_rel_1k:.2f} dB")

        assert -3.0 <= gain_1k_db <= 0.5, f"1kHz tone attenuated too much: {gain_1k_db:.2f} dB"
        assert gain_10k_db < -10.0, f"10kHz tone not attenuated enough: {gain_10k_db:.2f} dB"
        assert attenuation_10k_rel_1k > 10.0

    def test_frequency_attenuation_in_streaming_mode(self):
        """Verify frequency attenuation holds across sequential streaming chunks."""
        sr = 48000
        chunk_size = 480
        total_chunks = 100
        t_chunk = np.arange(chunk_size, dtype=np.float32) / sr

        engine = MockDenoiseEngine(mode="dsp_filter")

        state_1k = None
        out_chunks_1k = []
        for i in range(total_chunks):
            t0 = i * (chunk_size / sr)
            chunk = (0.5 * np.sin(2 * np.pi * 1000.0 * (t0 + t_chunk))).astype(np.float32)
            out_c, state_1k = engine.process_stream_chunk(chunk, sr, state_1k)
            out_chunks_1k.append(out_c)

        state_10k = None
        out_chunks_10k = []
        for i in range(total_chunks):
            t0 = i * (chunk_size / sr)
            chunk = (0.5 * np.sin(2 * np.pi * 10000.0 * (t0 + t_chunk))).astype(np.float32)
            out_c, state_10k = engine.process_stream_chunk(chunk, sr, state_10k)
            out_chunks_10k.append(out_c)

        full_out_1k = np.concatenate(out_chunks_1k[10:])
        full_out_10k = np.concatenate(out_chunks_10k[10:])

        rms_1k = np.sqrt(np.mean(full_out_1k ** 2))
        rms_10k = np.sqrt(np.mean(full_out_10k ** 2))

        db_ratio = 20 * np.log10(rms_1k / (rms_10k + 1e-12))
        print(f"\n[Streaming Frequency Verification] 1kHz/10kHz Power Ratio: {db_ratio:.2f} dB")
        assert db_ratio > 10.0, f"Expected >10dB ratio between 1k and 10k in streaming, got {db_ratio:.2f} dB"


class TestAdversarialRegistrySabotage:
    """Stress tests and sabotage scenarios for EngineRegistry and factory."""

    def test_unregistered_engine_raises_engine_not_found(self):
        with pytest.raises(EngineNotFoundError) as exc_info:
            EngineRegistry.get_engine("non_existent_deep_net_v99")
        assert "not found in registry" in str(exc_info.value)
        assert exc_info.value.engine_name == "non_existent_deep_net_v99"

    def test_whitespace_and_none_engine_name(self):
        with pytest.raises(EngineNotFoundError):
            EngineRegistry.get_engine("   ")

    def test_invalid_class_registration(self):
        class NonConformingClass:
            pass

        with pytest.raises(TypeError) as exc_info:
            EngineRegistry.register_class("bad_class", NonConformingClass)  # type: ignore
        assert "must inherit from AudioDenoiseEngine" in str(exc_info.value)

    def test_invalid_kwarg_injection_to_get_engine(self):
        with pytest.raises(EngineValidationError) as exc_info:
            EngineRegistry.get_engine("mock", cache_instance=False, mode="non_existent_dsp_mode")
        assert "Unsupported mode" in str(exc_info.value)

    def test_factory_override_force_flag(self):
        class DummyEngineA(AudioDenoiseEngine):
            @property
            def name(self): return "dummy_a"
            def process_file(self, *a, **kw): pass
            def process_stream_chunk(self, *a, **kw): pass

        class DummyEngineB(AudioDenoiseEngine):
            @property
            def name(self): return "dummy_b"
            def process_file(self, *a, **kw): pass
            def process_stream_chunk(self, *a, **kw): pass

        EngineRegistry.register_class("sabotage_test", DummyEngineA, force=True)
        assert EngineRegistry.get_engine_class("sabotage_test") is DummyEngineA

        EngineRegistry.register_class("sabotage_test", DummyEngineB, force=False)
        assert EngineRegistry.get_engine_class("sabotage_test") is DummyEngineA

        EngineRegistry.register_class("sabotage_test", DummyEngineB, force=True)
        assert EngineRegistry.get_engine_class("sabotage_test") is DummyEngineB

        EngineRegistry.unregister("sabotage_test")

    def test_env_var_override_sabotage(self, monkeypatch):
        monkeypatch.setenv("DENOISE_ENGINE", "malicious_injected_engine")
        with pytest.raises(EngineNotFoundError):
            get_engine(None)

    def test_bug_alias_hijacking(self):
        """
        [BUG 3] Alias Hijacking:
        register_class does not allow an alias to conflict with an existing
        canonical registration without force=True.
        """
        class HijackEngine(AudioDenoiseEngine):
            @property
            def name(self): return "hijacker"
            def process_file(self, *a, **kw): pass
            def process_stream_chunk(self, *a, **kw): pass

        try:
            with pytest.raises(ValueError, match=r"(?i)collides with canonical"):
                EngineRegistry.register_class("hijacker", HijackEngine, aliases=["mock"], force=False)
            resolved = EngineRegistry._resolve_canonical_name("mock")
            assert resolved == "mock", (
                f"Canonical 'mock' engine was silently hijacked by alias pointing to '{resolved}'!"
            )
        finally:
            EngineRegistry.unregister("hijacker")
            EngineRegistry._register_defaults()


class TestAdversarialExceptionContract:
    """Verify that inputs violating contracts raise EngineValidationError, not raw library exceptions."""

    def test_bug_sample_rate_zero_or_negative_exception_wrapping(self):
        """
        [BUG 4] Contract CT-02 process_stream_chunk docstring states:
        'Raises: EngineValidationError: If chunk shape, type, or sample_rate is unsupported.'
        Currently, sample_rate <= 0 bypasses validation and raises raw scipy ValueError.
        """
        engine = MockDenoiseEngine()
        dummy_chunk = np.zeros(480, dtype=np.float32)

        with pytest.raises(EngineValidationError, match=r"(?i)sample rate"):
            engine.process_stream_chunk(dummy_chunk, sample_rate=0)

    def test_bug_string_array_chunk_exception_wrapping(self):
        """
        [BUG 5] Non-numeric numpy array dtype:
        Passing string numpy array raises raw numpy ValueError instead of EngineValidationError.
        """
        engine = MockDenoiseEngine()
        str_chunk = np.array(["a", "b", "c"])

        with pytest.raises(EngineValidationError, match=r"(?i)dtype|numeric|type"):
            engine.process_stream_chunk(str_chunk, sample_rate=48000)


class TestAdversarialLatencySLA:
    """Verify latency SLA: <1.0ms across 1,000 consecutive streaming iterations."""

    def test_1000_iterations_latency_sla(self):
        engine = MockDenoiseEngine(mode="dsp_filter", simulated_delay_ms=0.0)
        sr = 48000
        chunk_size = 480  # 10ms chunk at 48kHz
        dummy_chunk = (0.1 * np.sin(np.linspace(0, 1, chunk_size, endpoint=False))).astype(np.float32)

        # Warm-up (50 iterations)
        state = None
        for _ in range(50):
            _, state = engine.process_stream_chunk(dummy_chunk, sample_rate=sr, state=state)

        latencies_ms: List[float] = []
        n_iterations = 1000

        for _ in range(n_iterations):
            t_start = time.perf_counter()
            _, state = engine.process_stream_chunk(dummy_chunk, sample_rate=sr, state=state)
            t_end = time.perf_counter()
            latencies_ms.append((t_end - t_start) * 1000.0)

        lat_arr = np.array(latencies_ms)
        min_lat = np.min(lat_arr)
        max_lat = np.max(lat_arr)
        mean_lat = np.mean(lat_arr)
        median_lat = np.median(lat_arr)
        p95_lat = np.percentile(lat_arr, 95)
        p99_lat = np.percentile(lat_arr, 99)
        violations = np.sum(lat_arr >= 1.0)

        print(f"\n[Latency SLA Benchmark: 1,000 Iterations of {chunk_size} samples (10ms)]")
        print(f"  Min:    {min_lat:.4f} ms")
        print(f"  Mean:   {mean_lat:.4f} ms")
        print(f"  Median: {median_lat:.4f} ms")
        print(f"  P95:    {p95_lat:.4f} ms")
        print(f"  P99:    {p99_lat:.4f} ms")
        print(f"  Max:    {max_lat:.4f} ms")
        print(f"  SLA Violations (>= 1.0ms): {violations} / {n_iterations} ({violations/n_iterations*100:.2f}%)")

        assert mean_lat < 1.0, f"Mean latency {mean_lat:.4f}ms exceeds 1.0ms SLA!"
        assert median_lat < 1.0, f"Median latency {median_lat:.4f}ms exceeds 1.0ms SLA!"
        assert p95_lat < 1.0, f"P95 latency {p95_lat:.4f}ms exceeds 1.0ms SLA!"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
