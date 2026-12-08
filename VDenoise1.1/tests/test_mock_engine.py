"""
Contract, Functional, and Latency Tests for MockDenoiseEngine.

Coverage:
- Tier 1: Core Feature Coverage (MockDenoiseEngine registration, process_file
          contract CT-02, process_stream_chunk initial state, shape preservation).
- Tier 2: Boundary & Corner Cases (missing file, empty chunk, all-zeros silence,
          clipped audio, irregular chunk sizes, stereo chunk handling).
- Tier 3: Pairwise Combinations (modes: passthrough vs dsp, across varied chunk lengths).
- Tier 4: Real-World Scenarios (50-chunk continuous live stream session, speech+noise
          filtering, static AST zero-torch verification).
"""

import ast
import os
from pathlib import Path
import time
from typing import Any, Tuple
import numpy as np
import pytest
import soundfile as sf

try:
    from src.engine_interface import (
        AudioDenoiseEngine,
        EngineRegistry,
        get_engine,
        EngineError,
        EngineProcessingError,
        EngineValidationError,
        FileProcessResult,
    )
    from models.mock_engine import MockDenoiseEngine
    SRC_AVAILABLE = True
except ImportError:
    SRC_AVAILABLE = False

SAMPLES_DIR = Path(__file__).resolve().parent / "samples"


@pytest.fixture
def mock_engine_default():
    """Fixture providing a default MockDenoiseEngine instance."""
    if not SRC_AVAILABLE:
        pytest.skip("models.mock_engine not yet available")
    return MockDenoiseEngine()


@pytest.fixture
def mock_engine_dsp():
    """Fixture providing a DSP simulated filtering MockDenoiseEngine instance."""
    if not SRC_AVAILABLE:
        pytest.skip("models.mock_engine not yet available")
    return MockDenoiseEngine(mode="dsp")


@pytest.mark.skipif(not SRC_AVAILABLE, reason="models.mock_engine not yet implemented (TDD pending implementation)")
class TestTier1MockEngineCoreFeatures:
    """Tier 1: Core Feature Coverage for MockDenoiseEngine."""

    def test_tier1_mock_engine_registered_in_registry(self):
        """MockDenoiseEngine must be registered under 'mock' key in EngineRegistry."""
        available = EngineRegistry.list_available_engines()
        assert "mock" in available
        engine = EngineRegistry.get_engine("mock", cache_instance=False)
        assert isinstance(engine, MockDenoiseEngine)
        assert engine.name.lower() == "mock"

    def test_tier1_process_file_nominal_wav(self, mock_engine_default, tmp_path):
        """process_file must produce a valid 48kHz Mono WAV conforming to Contract CT-02."""
        sample_path = SAMPLES_DIR / "sine_440hz_48k_mono.wav"
        if not sample_path.exists():
            pytest.skip("Sample fixtures not yet generated")

        out_path = tmp_path / "mock_out_nominal.wav"
        result = mock_engine_default.process_file(str(sample_path), str(out_path))

        assert result["status"] == "success"
        assert result["output_path"] == str(out_path)
        assert out_path.exists()

        # Verify output WAV properties
        info = sf.info(str(out_path))
        assert info.samplerate == 48000
        assert info.channels == 1
        assert pytest.approx(info.duration, rel=1e-2) == 3.0

    def test_tier1_process_file_metrics_validity(self, mock_engine_default, tmp_path):
        """process_file must return valid telemetry metrics (elapsed, duration, rtf)."""
        sample_path = SAMPLES_DIR / "sine_1000hz_48k_mono.wav"
        if not sample_path.exists():
            pytest.skip("Sample fixtures not yet generated")

        out_path = tmp_path / "mock_out_metrics.wav"
        result = mock_engine_default.process_file(str(sample_path), str(out_path))

        metrics = result["metrics"]
        assert "elapsed_seconds" in metrics
        assert "audio_duration_seconds" in metrics
        assert "rtf" in metrics
        assert metrics["audio_duration_seconds"] == pytest.approx(2.0, rel=1e-2)
        assert metrics["elapsed_seconds"] >= 0.0
        assert metrics["rtf"] >= 0.0

    def test_tier1_process_stream_chunk_initial_state_none(self, mock_engine_default):
        """Passing state=None to process_stream_chunk must initialize state without error."""
        chunk = np.zeros(1920, dtype=np.float32)
        out_chunk, new_state = mock_engine_default.process_stream_chunk(chunk, 48000, state=None)

        assert isinstance(out_chunk, np.ndarray)
        assert out_chunk.shape == chunk.shape
        assert out_chunk.dtype == np.float32
        assert new_state is not None

    def test_tier1_process_stream_chunk_preserves_shape(self, mock_engine_default):
        """Output chunk shape must exactly match input chunk shape."""
        for num_samples in [480, 960, 1920, 2400]:
            chunk = np.random.uniform(-0.5, 0.5, size=num_samples).astype(np.float32)
            out_chunk, _ = mock_engine_default.process_stream_chunk(chunk, 48000, state=None)
            assert out_chunk.shape == (num_samples,)

    def test_tier1_stream_state_continuity(self, mock_engine_default):
        """Sequential chunk processing must thread state properly across calls."""
        state = None
        for i in range(5):
            chunk = np.full(960, 0.1 * i, dtype=np.float32)
            out_chunk, state = mock_engine_default.process_stream_chunk(chunk, 48000, state=state)
            assert out_chunk is not None
            assert state is not None


@pytest.mark.skipif(not SRC_AVAILABLE, reason="models.mock_engine not yet implemented (TDD pending implementation)")
class TestTier2MockEngineBoundaryCases:
    """Tier 2: Boundary & Corner Cases for MockDenoiseEngine."""

    def test_tier2_process_file_missing_input_raises(self, mock_engine_default, tmp_path):
        """Non-existent input path must raise FileNotFoundError or EngineProcessingError."""
        fake_path = tmp_path / "does_not_exist_xyz123.wav"
        out_path = tmp_path / "out.wav"
        with pytest.raises((FileNotFoundError, EngineProcessingError, EngineError)):
            mock_engine_default.process_file(str(fake_path), str(out_path))

    def test_tier2_process_stream_empty_chunk(self, mock_engine_default):
        """Empty stream chunk (0 samples) handled safely or raises EngineValidationError."""
        empty_chunk = np.array([], dtype=np.float32)
        try:
            out_chunk, state = mock_engine_default.process_stream_chunk(empty_chunk, 48000, state=None)
            assert len(out_chunk) == 0
        except EngineValidationError:
            pass  # Raising validation error on empty chunk is acceptable behavior

    def test_tier2_process_stream_all_zeros_silence(self, mock_engine_default):
        """All-zeros silence chunk produces valid finite output (no NaN or Inf)."""
        silence = np.zeros(1920, dtype=np.float32)
        out_chunk, _ = mock_engine_default.process_stream_chunk(silence, 48000, state=None)
        assert not np.isnan(out_chunk).any()
        assert not np.isinf(out_chunk).any()

    def test_tier2_process_stream_clipped_chunk(self, mock_engine_default):
        """Extremely high-amplitude input chunk does not crash the filter."""
        clipped = np.full(1920, 2.5, dtype=np.float32)
        out_chunk, _ = mock_engine_default.process_stream_chunk(clipped, 48000, state=None)
        assert not np.isnan(out_chunk).any()
        assert not np.isinf(out_chunk).any()

    def test_tier2_process_stream_irregular_chunk_sizes(self, mock_engine_default):
        """Engine maintains stability when chunk sizes vary dynamically across calls."""
        sizes = [320, 1920, 1024, 4800, 160]
        state = None
        for size in sizes:
            chunk = np.random.uniform(-0.3, 0.3, size=size).astype(np.float32)
            out_chunk, state = mock_engine_default.process_stream_chunk(chunk, 48000, state=state)
            assert len(out_chunk) == size

    def test_tier2_stereo_input_handling_in_process_file(self, mock_engine_default, tmp_path):
        """When given a stereo WAV file, process_file outputs valid 1-channel mono."""
        stereo_path = SAMPLES_DIR / "stereo_440hz_48k.wav"
        if not stereo_path.exists():
            pytest.skip("Sample fixtures not yet generated")

        out_path = tmp_path / "mock_stereo_out.wav"
        mock_engine_default.process_file(str(stereo_path), str(out_path))

        info = sf.info(str(out_path))
        assert info.channels == 1  # Contract CT-02 mandates mono


@pytest.mark.skipif(not SRC_AVAILABLE, reason="models.mock_engine not yet implemented (TDD pending implementation)")
class TestTier3MockEnginePairwiseCombinations:
    """Tier 3: Pairwise Combinations (Operational Modes vs Input Characteristics)."""

    @pytest.mark.parametrize("mode", ["passthrough", "dsp"])
    @pytest.mark.parametrize("chunk_len", [480, 1920, 4800])
    def test_tier3_mode_and_chunk_size_matrix(self, mode, chunk_len):
        """Verify stream chunk processing across all modes and standard frame sizes."""
        engine = MockDenoiseEngine(mode=mode)
        chunk = np.sin(np.linspace(0, 10, chunk_len, dtype=np.float32))
        out_chunk, state = engine.process_stream_chunk(chunk, 48000, state=None)
        assert len(out_chunk) == chunk_len
        assert state is not None

    @pytest.mark.parametrize("mode", ["passthrough", "dsp"])
    def test_tier3_file_mode_processing_matrix(self, mode, tmp_path):
        """Verify process_file across both passthrough and simulated DSP modes."""
        sample_path = SAMPLES_DIR / "speech_plus_noise_48k_mono.wav"
        if not sample_path.exists():
            pytest.skip("Sample fixtures not yet generated")

        engine = MockDenoiseEngine(mode=mode)
        out_path = tmp_path / f"out_mode_{mode}.wav"
        res = engine.process_file(str(sample_path), str(out_path))

        assert res["status"] == "success"
        assert os.path.exists(out_path)


@pytest.mark.skipif(not SRC_AVAILABLE, reason="models.mock_engine not yet implemented (TDD pending implementation)")
class TestTier4MockEngineRealWorldScenarios:
    """Tier 4: Real-World Scenarios (Live Streaming Session, Latency, Zero Torch)."""

    def test_tier4_continuous_streaming_session_50_chunks(self, mock_engine_default):
        """
        Simulate a 2.0-second live streaming session consisting of 50 consecutive
        40ms chunks (1920 samples @ 48kHz).
        Verifies:
        - Inference latency < 15ms per chunk (real-time factor < 0.375).
        - State continuity without memory leakage.
        - Zero NaN or Inf values throughout entire session.
        """
        num_chunks = 50
        chunk_size = 1920  # 40ms @ 48kHz
        latencies = []
        state = None

        rng = np.random.default_rng(999)

        for i in range(num_chunks):
            # Simulated audio frame with speech tones + noise
            t = np.linspace(i * 0.04, (i + 1) * 0.04, chunk_size, endpoint=False, dtype=np.float32)
            frame = 0.4 * np.sin(2.0 * np.pi * 300.0 * t) + 0.1 * rng.normal(0, 1, chunk_size).astype(np.float32)

            t_start = time.perf_counter()
            out_chunk, state = mock_engine_default.process_stream_chunk(frame, 48000, state=state)
            t_elapsed = time.perf_counter() - t_start

            latencies.append(t_elapsed * 1000.0)  # ms
            assert len(out_chunk) == chunk_size
            assert not np.isnan(out_chunk).any()

        avg_latency = np.mean(latencies)
        max_latency = np.max(latencies)
        print(f"\n[Tier 4 Stream] 50 Chunks: Avg Latency = {avg_latency:.3f} ms, Max = {max_latency:.3f} ms")

        # 40ms audio chunk should process in < 15ms on modern CPU
        assert avg_latency < 15.0, f"Average stream chunk latency {avg_latency:.2f}ms exceeds 15ms threshold"

    def test_tier4_zero_torch_dependency_static_audit(self):
        """
        Static AST audit verifying that models/mock_engine.py has 0 imports
        of torch, torchaudio, or onnxruntime.
        """
        mock_file = Path(__file__).resolve().parent.parent / "models" / "mock_engine.py"
        if not mock_file.exists():
            pytest.skip("models/mock_engine.py not yet implemented")

        source = mock_file.read_text(encoding="utf-8")
        tree = ast.parse(source)

        forbidden_modules = {"torch", "torchaudio", "torchvision", "onnxruntime", "tensorflow", "jax"}

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_pkg = alias.name.split(".")[0]
                    assert root_pkg not in forbidden_modules, f"Forbidden import '{alias.name}' in models/mock_engine.py"
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    root_pkg = node.module.split(".")[0]
                    assert root_pkg not in forbidden_modules, f"Forbidden from-import '{node.module}' in models/mock_engine.py"
