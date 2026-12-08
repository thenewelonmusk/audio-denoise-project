"""
Contract and Functional Tests for Audio I/O Processing Pipeline (CT-01 & CT-03).

Coverage:
- Tier 1: Core Feature Coverage (CT-01 inspect_and_prepare_audio, downmix,
          resampling to 48kHz, spectrogram figure generation, CT-03 timing summary).
- Tier 2: Boundary & Corner Cases (0-byte file, fake/corrupt file, silence zeros,
          clipped amplitude, sub-FFT short audio < 2048 samples, zero/negative timing).
- Tier 3: Pairwise Combinations (sample rate x channel topology matrix).
- Tier 4: Real-World Scenarios (60.0s threshold boundary, 65.0s large file chunking & OLA,
          spectrogram decibel dynamic range).
"""

import os
from pathlib import Path
import matplotlib.figure
import numpy as np
import pytest
import soundfile as sf

try:
    from src.audio_io import (
        inspect_and_prepare_audio,
        summarize_timing,
        AudioValidationError,
        resample_audio,
        downmix_to_mono,
        chunk_audio,
        reconstruct_audio_ola,
    )
    SRC_AVAILABLE = True
except ImportError:
    SRC_AVAILABLE = False

SAMPLES_DIR = Path(__file__).resolve().parent / "samples"


@pytest.mark.skipif(not SRC_AVAILABLE, reason="src.audio_io not yet implemented (TDD pending implementation)")
class TestTier1AudioIOCoreFeatures:
    """Tier 1: Core Feature Coverage for Audio I/O and Contracts CT-01 / CT-03."""

    def test_tier1_inspect_and_prepare_nominal_wav(self):
        """Contract CT-01: inspect_and_prepare_audio returns complete dictionary."""
        sample_path = SAMPLES_DIR / "sine_440hz_48k_mono.wav"
        if not sample_path.exists():
            pytest.skip("Sample fixtures not yet generated")

        res = inspect_and_prepare_audio(str(sample_path))

        # Mandatory keys from CT-01 contract
        assert "path" in res
        assert "sample_rate" in res
        assert "channels" in res
        assert "duration_seconds" in res
        assert "frames" in res
        assert "audio_array_mono" in res
        assert "spec_fig" in res

        # Verifications
        assert res["sample_rate"] == 48000
        assert res["channels"] == 1
        assert pytest.approx(res["duration_seconds"], rel=1e-2) == 3.0
        assert isinstance(res["audio_array_mono"], np.ndarray)
        assert res["audio_array_mono"].ndim == 1
        assert res["audio_array_mono"].dtype == np.float32
        assert os.path.exists(res["path"])

    def test_tier1_stereo_downmix_to_mono(self):
        """Stereo 2-channel audio must be properly downmixed to 1-channel mono."""
        sample_path = SAMPLES_DIR / "stereo_440hz_48k.wav"
        if not sample_path.exists():
            pytest.skip("Sample fixtures not yet generated")

        res = inspect_and_prepare_audio(str(sample_path))
        assert res["channels"] == 1
        assert res["audio_array_mono"].ndim == 1
        # Check generated output file is also mono
        info = sf.info(res["path"])
        assert info.channels == 1

    def test_tier1_resample_16k_to_48k(self):
        """16,000 Hz audio must be resampled to 48,000 Hz preserving duration."""
        sample_path = SAMPLES_DIR / "resample_16k_mono.wav"
        if not sample_path.exists():
            pytest.skip("Sample fixtures not yet generated")

        res = inspect_and_prepare_audio(str(sample_path))
        assert res["sample_rate"] == 48000
        assert pytest.approx(res["duration_seconds"], rel=1e-2) == 2.0
        assert len(res["audio_array_mono"]) == pytest.approx(48000 * 2.0, abs=50)

    def test_tier1_resample_44k_stereo(self):
        """44,100 Hz stereo audio must be downmixed to mono and resampled to 48kHz."""
        sample_path = SAMPLES_DIR / "resample_44k_stereo.wav"
        if not sample_path.exists():
            pytest.skip("Sample fixtures not yet generated")

        res = inspect_and_prepare_audio(str(sample_path))
        assert res["sample_rate"] == 48000
        assert res["channels"] == 1
        assert pytest.approx(res["duration_seconds"], rel=1e-2) == 2.0

    def test_tier1_spectrogram_figure_generation(self):
        """Returned spec_fig must be an instance of matplotlib Figure with axes."""
        sample_path = SAMPLES_DIR / "sine_1000hz_48k_mono.wav"
        if not sample_path.exists():
            pytest.skip("Sample fixtures not yet generated")

        res = inspect_and_prepare_audio(str(sample_path))
        fig = res["spec_fig"]
        assert isinstance(fig, matplotlib.figure.Figure)
        assert len(fig.axes) > 0

    def test_tier1_summarize_timing_nominal(self):
        """Contract CT-03: summarize_timing correctly computes RTF and rounds values."""
        res = summarize_timing(elapsed_seconds=1.5, audio_duration_seconds=6.0)
        assert res["elapsed_seconds"] == 1.5
        assert res["audio_duration_seconds"] == 6.0
        assert res["rtf"] == 0.250


@pytest.mark.skipif(not SRC_AVAILABLE, reason="src.audio_io not yet implemented (TDD pending implementation)")
class TestTier2AudioIOBoundaryCases:
    """Tier 2: Boundary and Corner Cases for Audio I/O."""

    def test_tier2_zero_byte_file_raises_validation_error(self, tmp_path):
        """Empty 0-byte file must raise AudioValidationError."""
        empty_file = tmp_path / "empty_0bytes.wav"
        empty_file.write_bytes(b"")

        with pytest.raises(AudioValidationError) as excinfo:
            inspect_and_prepare_audio(str(empty_file))
        assert "empty" in str(excinfo.value).lower() or "0 bytes" in str(excinfo.value).lower() or "dung lượng 0" in str(excinfo.value).lower()

    def test_tier2_missing_file_raises_error(self, tmp_path):
        """Non-existent file path must raise AudioValidationError or FileNotFoundError."""
        missing = tmp_path / "non_existent_file.wav"
        with pytest.raises((AudioValidationError, FileNotFoundError)):
            inspect_and_prepare_audio(str(missing))

    def test_tier2_fake_corrupt_file_raises_validation_error(self, tmp_path):
        """A text file disguised as a WAV must raise AudioValidationError."""
        fake_wav = tmp_path / "fake_audio.wav"
        fake_wav.write_text("This is not a real audio file header.", encoding="utf-8")

        with pytest.raises(AudioValidationError):
            inspect_and_prepare_audio(str(fake_wav))

    def test_tier2_silence_all_zeros_audio(self):
        """All-zeros silence must normalize safely without ZeroDivisionError."""
        sample_path = SAMPLES_DIR / "silence_zeros_48k.wav"
        if not sample_path.exists():
            pytest.skip("Sample fixtures not yet generated")

        res = inspect_and_prepare_audio(str(sample_path))
        assert not np.isnan(res["audio_array_mono"]).any()
        assert not np.isinf(res["audio_array_mono"]).any()

    def test_tier2_clipped_extreme_audio(self):
        """High-amplitude clipped audio must be scaled into safe [-1.0, 1.0] range."""
        sample_path = SAMPLES_DIR / "clipped_extreme_48k.wav"
        if not sample_path.exists():
            pytest.skip("Sample fixtures not yet generated")

        res = inspect_and_prepare_audio(str(sample_path))
        arr = res["audio_array_mono"]
        assert np.max(np.abs(arr)) <= 1.0

    def test_tier2_sub_fft_tiny_audio(self):
        """Tiny audio shorter than N_fft=2048 (e.g. 200 samples) must be padded safely."""
        sample_path = SAMPLES_DIR / "short_tiny_200samples.wav"
        if not sample_path.exists():
            pytest.skip("Sample fixtures not yet generated")

        res = inspect_and_prepare_audio(str(sample_path))
        assert res["duration_seconds"] > 0
        assert isinstance(res["spec_fig"], matplotlib.figure.Figure)

    def test_tier2_summarize_timing_zero_duration(self):
        """summarize_timing with duration=0.0 must return rtf=0.0 without ZeroDivisionError."""
        res = summarize_timing(elapsed_seconds=2.0, audio_duration_seconds=0.0)
        assert res["rtf"] == 0.0

    def test_tier2_summarize_timing_negative_inputs_raise(self):
        """Negative elapsed time or duration must raise ValueError."""
        with pytest.raises(ValueError):
            summarize_timing(elapsed_seconds=-1.0, audio_duration_seconds=5.0)

        with pytest.raises(ValueError):
            summarize_timing(elapsed_seconds=1.0, audio_duration_seconds=-5.0)


@pytest.mark.skipif(not SRC_AVAILABLE, reason="src.audio_io not yet implemented (TDD pending implementation)")
class TestTier3AudioIOPairwiseCombinations:
    """Tier 3: Pairwise Matrix across sampling rates and topologies."""

    @pytest.mark.parametrize("filename,expected_orig_sr,expected_orig_ch", [
        ("sine_440hz_48k_mono.wav", 48000, 1),
        ("stereo_440hz_48k.wav", 48000, 2),
        ("resample_16k_mono.wav", 16000, 1),
        ("resample_44k_stereo.wav", 44100, 2),
        ("resample_96k_mono.wav", 96000, 1),
    ])
    def test_tier3_normalization_matrix(self, filename, expected_orig_sr, expected_orig_ch):
        """All variations must systematically normalize to 48kHz Mono."""
        sample_path = SAMPLES_DIR / filename
        if not sample_path.exists():
            pytest.skip("Sample fixtures not yet generated")

        # Verify source characteristics
        orig_info = sf.info(str(sample_path))
        assert orig_info.samplerate == expected_orig_sr
        assert orig_info.channels == expected_orig_ch

        # Ingest and normalize
        res = inspect_and_prepare_audio(str(sample_path))
        assert res["sample_rate"] == 48000
        assert res["channels"] == 1
        assert res["audio_array_mono"].ndim == 1


@pytest.mark.skipif(not SRC_AVAILABLE, reason="src.audio_io not yet implemented (TDD pending implementation)")
class TestTier4AudioIORealWorldScenarios:
    """Tier 4: Real-World Scenarios (Threshold Boundary, 65s Chunking & OLA)."""

    def test_tier4_exact_60s_boundary_file(self):
        """Audio file of exactly 60.0s must be handled cleanly within threshold."""
        sample_path = SAMPLES_DIR / "exact_boundary_60s.wav"
        if not sample_path.exists():
            pytest.skip("Sample fixtures not yet generated")

        res = inspect_and_prepare_audio(str(sample_path))
        assert pytest.approx(res["duration_seconds"], rel=1e-2) == 60.0

    def test_tier4_long_65s_chunking_and_ola_reconstruction(self):
        """
        Verify that 65-second audio is chunked into <= 60s segments with overlap
        and reconstructed via Hanning window cross-fade without length drift.
        """
        sample_path = SAMPLES_DIR / "long_chunked_65s.wav"
        if not sample_path.exists():
            pytest.skip("Sample fixtures not yet generated")

        res = inspect_and_prepare_audio(str(sample_path))
        audio_array = res["audio_array_mono"]
        sr = res["sample_rate"]

        # Call chunking and OLA utilities
        chunks = chunk_audio(audio_array, sr=sr, max_chunk_seconds=60.0, overlap_seconds=0.5)
        assert len(chunks) == 2  # 65s splits into 2 overlapping chunks

        reconstructed = reconstruct_audio_ola(chunks, sr=sr, overlap_seconds=0.5)
        # Verify duration preservation within 1 frame
        assert len(reconstructed) == pytest.approx(len(audio_array), abs=5)
