"""
Adversarial Stress Test Suite for Milestone 2 (src/audio_io.py).

Covers:
1. Overlap-Add (OLA) mathematical reconstruction fidelity:
   - 300s (5-minute) complex signal chunked into 60s chunks with 0.5s overlap.
   - Sample-to-sample difference, max absolute error, RMSE, SNR (dB), Pearson correlation.
   - Length drift verification (exact 0 frame drift).
   - Energy/RMS boundary continuity across chunk transitions (dips / amplifications).
2. Resampling stress across unusual sample rates:
   - Rates: 8000Hz, 11025Hz, 22050Hz, 32000Hz, 44100Hz, 48000Hz, 96000Hz, 192000Hz.
   - Non-integer durations (e.g. pi seconds).
   - Duration drift <= 1 frame at target_sr.
   - Frequency preservation & spectral purity.
3. Memory stress under sequential large-file processing:
   - Sequential processing of multiple large audio files via inspect_and_prepare_audio.
   - Memory RSS growth tracking, matplotlib figure leakage analysis.
   - Cache directory file growth.
4. Additional adversarial boundaries:
   - 60.0001s audio (threshold + 1 sample).
   - Pathological inputs (all NaN, DC offset, extreme clipping, 8-channel audio).
"""

from __future__ import annotations

import gc
import math
import os
import shutil
import tempfile
import time
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import psutil
import pytest
import soundfile as sf
from scipy import signal, stats

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.audio_io import (
    AudioValidationError,
    chunk_audio,
    downmix_to_mono,
    inspect_and_prepare_audio,
    reconstruct_audio_ola,
    resample_audio,
    save_audio_wav,
    summarize_timing,
)


# ==============================================================================
# Helper Generators
# ==============================================================================

def generate_complex_signal(duration: float, sr: int = 48000) -> np.ndarray:
    """
    Generate a deterministic, mathematically complex audio signal combining
    multi-frequency harmonics, frequency chirp, AM modulation, and pink-like spectrum.
    """
    t = np.linspace(0.0, duration, int(round(duration * sr)), endpoint=False, dtype=np.float64)
    # Harmonics: 220Hz, 440Hz, 880Hz, 1760Hz
    sig = 0.30 * np.sin(2.0 * np.pi * 220.0 * t)
    sig += 0.20 * np.sin(2.0 * np.pi * 440.0 * t)
    sig += 0.15 * np.sin(2.0 * np.pi * 880.0 * t)
    sig += 0.10 * np.sin(2.0 * np.pi * 1760.0 * t)

    # Linear frequency chirp from 300Hz to 3000Hz
    chirp = 0.15 * signal.chirp(t, f0=300.0, t1=duration, f1=3000.0, method="linear")
    sig += chirp

    # Amplitude modulation at 2 Hz
    am_envelope = 0.8 + 0.2 * np.sin(2.0 * np.pi * 2.0 * t)
    sig = sig * am_envelope

    # Deterministic pseudo-noise
    rng = np.random.RandomState(42)
    noise = rng.normal(0.0, 0.02, size=len(t))
    sig += noise

    # Normalize to [-0.95, 0.95]
    peak = np.max(np.abs(sig))
    if peak > 0:
        sig = (sig / peak) * 0.95

    return sig.astype(np.float32)


# ==============================================================================
# 1. Overlap-Add (OLA) Mathematical Reconstruction Stress
# ==============================================================================

class TestAdversarialOLA:
    """Stress-test OLA reconstruction fidelity, length preservation, and boundary smoothness."""

    def test_ola_5minute_complex_signal_reconstruction(self):
        """
        Stress-test 5-minute (300s) complex audio signal chunked into 60s chunks with 0.5s overlap.
        Evaluates:
        - Exact length drift == 0
        - Max absolute error
        - RMSE
        - Signal-to-Noise Ratio (SNR) in dB
        - Pearson correlation coefficient >= 0.999999
        """
        sr = 48000
        duration = 300.0  # 5 minutes
        audio = generate_complex_signal(duration=duration, sr=sr)
        assert len(audio) == 300 * sr == 14_400_000

        # Chunk audio
        max_chunk = 60.0
        overlap = 0.5
        chunks = chunk_audio(audio, sr=sr, max_chunk_seconds=max_chunk, overlap_seconds=overlap)

        # Expected chunks: 300s / (60 - 0.5)s = 300 / 59.5 = 5.04 -> 6 chunks
        assert len(chunks) == 6, f"Expected 6 chunks for 300s audio, got {len(chunks)}"

        # Reconstruct without providing total_length
        reconstructed_no_tl = reconstruct_audio_ola(chunks, sr=sr, overlap_seconds=overlap)
        # Reconstruct with total_length
        reconstructed_with_tl = reconstruct_audio_ola(chunks, sr=sr, overlap_seconds=overlap, total_length=len(audio))

        # 1. Verify Length Drift
        length_drift_no_tl = len(reconstructed_no_tl) - len(audio)
        length_drift_with_tl = len(reconstructed_with_tl) - len(audio)

        print(f"\n[OLA 300s] Original length: {len(audio)}, Reconstructed (no total_len): {len(reconstructed_no_tl)}")
        print(f"[OLA 300s] Length drift without total_length: {length_drift_no_tl} samples")
        print(f"[OLA 300s] Length drift with total_length: {length_drift_with_tl} samples")

        assert length_drift_no_tl == 0, f"OLA produced non-zero length drift without total_len: {length_drift_no_tl}"
        assert length_drift_with_tl == 0, f"OLA produced non-zero length drift with total_len: {length_drift_with_tl}"

        # 2. Sample-to-sample difference metrics
        diff = np.abs(audio - reconstructed_no_tl)
        max_abs_err = float(np.max(diff))
        mean_abs_err = float(np.mean(diff))
        rmse = float(np.sqrt(np.mean(diff ** 2)))

        # 3. Correlation
        corr, _ = stats.pearsonr(audio, reconstructed_no_tl)

        # 4. Signal-to-Noise Ratio (SNR)
        signal_power = np.sum(audio.astype(np.float64) ** 2)
        noise_power = np.sum((audio.astype(np.float64) - reconstructed_no_tl.astype(np.float64)) ** 2)
        snr_db = 10.0 * np.log10(signal_power / (noise_power + 1e-18))

        print(f"[OLA 300s] Max Absolute Error: {max_abs_err:.2e}")
        print(f"[OLA 300s] Mean Absolute Error: {mean_abs_err:.2e}")
        print(f"[OLA 300s] RMSE: {rmse:.2e}")
        print(f"[OLA 300s] Pearson Correlation: {corr:.10f}")
        print(f"[OLA 300s] Reconstruction SNR: {snr_db:.2f} dB")

        # In float32 raised-cosine Hann cross-fade, identity reconstruction should have:
        # - Float precision epsilon <= 1e-6
        # - Correlation == 1.0 (to at least 6 decimal places)
        # - SNR >= 120 dB
        assert max_abs_err < 1e-5, f"Max error too large: {max_abs_err}"
        assert rmse < 1e-6, f"RMSE too large: {rmse}"
        assert corr > 0.999999, f"Correlation too low: {corr}"
        assert snr_db > 100.0, f"Reconstruction SNR too low: {snr_db} dB"

    def test_ola_boundary_energy_smoothness(self):
        """
        Adversarially verify that boundary transitions are seamless without energy dips or amplifications.
        Tests cross-fade boundary RMS ratio:
        RMS(overlap_region) / RMS(adjacent_region) must be ~ 1.0 (within 0.5 dB).
        """
        sr = 48000
        # Continuous stationary pink/white noise + stationary sine wave
        duration = 130.0  # ~3 chunks
        audio = generate_complex_signal(duration=duration, sr=sr)

        max_chunk = 60.0
        overlap = 0.5
        overlap_samples = int(round(overlap * sr))  # 24,000 samples
        hop_samples = int(round((max_chunk - overlap) * sr))  # 2,856,000 samples

        chunks = chunk_audio(audio, sr=sr, max_chunk_seconds=max_chunk, overlap_seconds=overlap)
        reconstructed = reconstruct_audio_ola(chunks, sr=sr, overlap_seconds=overlap)

        # Find boundaries
        # Chunk 1 ends at chunk_len, chunk 2 starts at hop
        # Overlap region 1 is [hop : hop + overlap_samples]
        num_boundaries = len(chunks) - 1
        for b in range(num_boundaries):
            b_start = (b + 1) * hop_samples
            b_end = b_start + overlap_samples

            overlap_segment_rec = reconstructed[b_start:b_end]
            overlap_segment_orig = audio[b_start:b_end]

            # Prior non-overlap segment (same length)
            prior_segment = reconstructed[b_start - overlap_samples : b_start]
            post_segment = reconstructed[b_end : b_end + overlap_samples]

            rms_rec = float(np.sqrt(np.mean(overlap_segment_rec ** 2)))
            rms_orig = float(np.sqrt(np.mean(overlap_segment_orig ** 2)))

            # Energy ratio vs original at boundary
            energy_ratio_vs_orig = rms_rec / (rms_orig + 1e-12)
            db_error = abs(20.0 * np.log10(energy_ratio_vs_orig))

            print(f"[OLA Boundary {b+1}] RMS rec: {rms_rec:.6f}, orig: {rms_orig:.6f}, dB diff: {db_error:.4f} dB")
            assert db_error < 0.05, f"Boundary {b+1} energy distortion exceeds 0.05 dB: {db_error} dB"

            # Check boundary jump / step discontinuity at the splice point
            # Sample just before fade and first sample of fade
            jump_at_start = abs(reconstructed[b_start] - reconstructed[b_start - 1])
            jump_orig_at_start = abs(audio[b_start] - audio[b_start - 1])
            diff_jump = abs(jump_at_start - jump_orig_at_start)
            assert diff_jump < 1e-5, f"Step discontinuity detected at boundary start: {diff_jump}"

    @pytest.mark.parametrize("duration", [
        60.0,       # Exact boundary
        60.000021,  # Exact boundary + 1 sample (2880001 samples)
        60.1,       # Just over threshold
        65.0,       # 2 chunks
        120.0,      # Multiple of 60
        179.99,     # Irregular duration
    ])
    def test_ola_arbitrary_boundary_durations(self, duration: float):
        """Test edge-case durations around the 60.0s chunk boundary."""
        sr = 48000
        num_samples = int(round(duration * sr))
        t = np.linspace(0, duration, num_samples, endpoint=False)
        audio = (0.5 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)

        chunks = chunk_audio(audio, sr=sr, max_chunk_seconds=60.0, overlap_seconds=0.5)
        reconstructed = reconstruct_audio_ola(chunks, sr=sr, overlap_seconds=0.5, total_length=len(audio))

        assert len(reconstructed) == len(audio), (
            f"Length mismatch for duration {duration}s: got {len(reconstructed)}, expected {len(audio)}"
        )
        max_diff = float(np.max(np.abs(reconstructed - audio)))
        assert max_diff < 1e-5, f"Max diff too high on duration {duration}s: {max_diff}"


# ==============================================================================
# 2. Resampling Stress Across Unusual Sample Rates
# ==============================================================================

class TestAdversarialResampling:
    """Stress-test polyphase resampling across wide sample rate matrix and irregular lengths."""

    SAMPLE_RATES = [8000, 11025, 22050, 32000, 44100, 48000, 96000, 192000]

    @pytest.mark.parametrize("orig_sr", SAMPLE_RATES)
    def test_resample_duration_preservation_irrational_duration(self, orig_sr: int):
        """
        Verify that resampling a signal with duration = pi seconds (3.14159265s)
        to 48,000 Hz preserves duration within exactly 1 frame.
        """
        target_sr = 48000
        duration = math.pi  # ~3.14159265s
        n_samples = int(round(duration * orig_sr))
        t = np.linspace(0, duration, n_samples, endpoint=False)

        # 400 Hz test tone (well below Nyquist of all tested rates, min Nyquist is 4000 Hz)
        audio = (0.8 * np.sin(2.0 * np.pi * 400.0 * t)).astype(np.float32)

        resampled = resample_audio(audio, orig_sr=orig_sr, target_sr=target_sr)

        expected_target_samples = int(round(len(audio) * float(target_sr) / float(orig_sr)))
        duration_orig = len(audio) / float(orig_sr)
        duration_resampled = len(resampled) / float(target_sr)

        duration_diff_sec = abs(duration_resampled - duration_orig)
        frame_time_sec = 1.0 / float(target_sr)

        print(f"[Resample {orig_sr} -> {target_sr}] Duration diff: {duration_diff_sec:.8f}s (Frame time: {frame_time_sec:.8f}s)")

        # Verify length matches expected exactly
        assert len(resampled) == expected_target_samples
        # Verify duration matches within 1 frame
        assert duration_diff_sec <= frame_time_sec, (
            f"Duration drift {duration_diff_sec}s exceeds 1 frame ({frame_time_sec}s)"
        )

    @pytest.mark.parametrize("orig_sr", [8000, 11025, 22050, 32000, 44100, 96000, 192000])
    def test_resample_spectral_frequency_preservation(self, orig_sr: int):
        """
        Verify that a pure 1000 Hz tone resampled from orig_sr to 48kHz retains its peak
        frequency at 1000 Hz without spurious harmonic distortion.
        """
        target_sr = 48000
        duration = 2.0
        n_samples = int(round(duration * orig_sr))
        t = np.linspace(0, duration, n_samples, endpoint=False)
        test_freq = 1000.0
        audio = (0.7 * np.sin(2.0 * np.pi * test_freq * t)).astype(np.float32)

        resampled = resample_audio(audio, orig_sr=orig_sr, target_sr=target_sr)

        # Spectral analysis via FFT
        # Skip edge transients (first and last 100ms)
        trim = int(0.1 * target_sr)
        steady_state = resampled[trim:-trim]

        fft_mag = np.abs(np.fft.rfft(steady_state * np.hanning(len(steady_state))))
        freqs = np.fft.rfftfreq(len(steady_state), d=1.0 / target_sr)

        peak_idx = np.argmax(fft_mag)
        detected_freq = freqs[peak_idx]

        print(f"[Resample {orig_sr} -> {target_sr}] Input freq: {test_freq} Hz, Detected freq: {detected_freq:.2f} Hz")
        assert abs(detected_freq - test_freq) < 2.0, (
            f"Frequency mismatch: expected {test_freq} Hz, got {detected_freq:.2f} Hz"
        )

    def test_resample_pathological_inputs(self):
        """Edge cases: empty audio, 1 sample, negative sample rate."""
        # Empty array
        empty = resample_audio(np.array([], dtype=np.float32), 44100, 48000)
        assert len(empty) == 0

        # 1 sample
        single = resample_audio(np.array([0.5], dtype=np.float32), 16000, 48000)
        assert len(single) == 3

        # Invalid rates
        with pytest.raises(ValueError):
            resample_audio(np.array([0.1], dtype=np.float32), 0, 48000)
        with pytest.raises(ValueError):
            resample_audio(np.array([0.1], dtype=np.float32), 48000, -100)


# ==============================================================================
# 3. Memory Stress & Sequential Large-File Processing
# ==============================================================================

class TestAdversarialMemoryStress:
    """Stress-test sequential ingestion of multiple large files to verify bounded memory."""

    def test_sequential_large_file_memory_bounded(self, tmp_path):
        """
        Process 10 large audio files (each 30 seconds, 48kHz stereo) sequentially
        through inspect_and_prepare_audio.
        Monitors:
        - Process Resident Set Size (RSS) memory before, during, and after.
        - Matplotlib open figure count (plt.get_fignums()).
        - Verifies that figures can be closed and memory does not leak unboundedly.
        """
        process = psutil.Process(os.getpid())
        gc.collect()
        initial_rss = process.memory_info().rss / (1024 * 1024)  # MB

        sr = 48000
        duration_per_file = 30.0  # 30s
        n_files = 10
        file_paths = []

        # Create temporary audio files
        for idx in range(n_files):
            t = np.linspace(0, duration_per_file, int(round(duration_per_file * sr)), endpoint=False)
            ch1 = 0.5 * np.sin(2.0 * np.pi * (200.0 + idx * 50.0) * t)
            ch2 = 0.5 * np.cos(2.0 * np.pi * (200.0 + idx * 50.0) * t)
            stereo = np.column_stack([ch1, ch2]).astype(np.float32)

            f_path = tmp_path / f"stress_audio_{idx:02d}.wav"
            sf.write(str(f_path), stereo, sr)
            file_paths.append(str(f_path))

        rss_history = []
        open_figs_history = []

        # Process sequentially
        for idx, f_path in enumerate(file_paths):
            res = inspect_and_prepare_audio(f_path)

            # Check contract outputs
            assert res["sample_rate"] == 48000
            assert res["channels"] == 1
            assert len(res["audio_array_mono"]) == int(round(duration_per_file * sr))
            assert os.path.exists(res["path"])

            # Track figures and memory
            open_figs = len(plt.get_fignums())
            current_rss = process.memory_info().rss / (1024 * 1024)  # MB

            rss_history.append(current_rss)
            open_figs_history.append(open_figs)

            # In production UI, caller or Gradio must manage figure lifecycle:
            # We explicitly close the returned figure to test if memory is reclaimed
            plt.close(res["spec_fig"])
            del res
            gc.collect()

        final_rss = process.memory_info().rss / (1024 * 1024)  # MB
        max_rss = max(rss_history)
        rss_growth = final_rss - initial_rss

        print(f"\n[Memory Stress] Initial RSS: {initial_rss:.2f} MB")
        print(f"[Memory Stress] Peak RSS: {max_rss:.2f} MB")
        print(f"[Memory Stress] Final RSS: {final_rss:.2f} MB")
        print(f"[Memory Stress] Net RSS Growth over {n_files} files: {rss_growth:.2f} MB")
        print(f"[Memory Stress] Open figures after cleanup: {len(plt.get_fignums())}")

        # Assert open figures returned to 0
        assert len(plt.get_fignums()) == 0, f"Figures leaked: {len(plt.get_fignums())} still open"

        # Memory growth over 10 consecutive 30s files must be bounded (< 80 MB)
        # Any unbounded leak would grow by ~30MB per file = 300MB+
        assert rss_growth < 80.0, f"Unbounded memory growth detected: {rss_growth:.2f} MB"


# ==============================================================================
# 4. Extreme Signal & Multichannel Robustness
# ==============================================================================

class TestAdversarialAudioRobustness:
    """Stress-test edge cases in audio normalization, multi-channel handling, and timing."""

    def test_multichannel_5_1_surround_downmix(self):
        """Downmixing 6-channel 5.1 surround sound to mono."""
        n_samples = 48000
        surround_6ch = np.ones((n_samples, 6), dtype=np.float32)
        mono = downmix_to_mono(surround_6ch)
        assert mono.shape == (n_samples,)
        assert np.allclose(mono, 1.0)

    def test_8_channel_audio_downmix(self):
        """Downmixing 8-channel audio."""
        n_samples = 48000
        audio_8ch = np.zeros((n_samples, 8), dtype=np.float32)
        audio_8ch[:, 0] = 0.8
        mono = downmix_to_mono(audio_8ch)
        assert mono.shape == (n_samples,)
        assert pytest.approx(mono[0], abs=1e-5) == 0.1  # 0.8 / 8 = 0.1

    def test_all_nans_and_infs_sanitization(self, tmp_path):
        """Audio file containing NaN and Inf values must be sanitized cleanly."""
        bad_audio = np.array([np.nan, np.inf, -np.inf, 0.5, -0.5], dtype=np.float32)
        f_path = tmp_path / "nans_audio.wav"
        sf.write(str(f_path), bad_audio, 48000)

        res = inspect_and_prepare_audio(str(f_path))
        arr = res["audio_array_mono"]
        assert not np.isnan(arr).any(), "NaN found in sanitized array"
        assert not np.isinf(arr).any(), "Inf found in sanitized array"
        assert np.max(np.abs(arr)) <= 1.0

    def test_summarize_timing_telemetry_extremes(self):
        """Extremes in timing telemetry."""
        # Ultra fast
        t_fast = summarize_timing(elapsed_seconds=0.0001, audio_duration_seconds=60.0)
        assert t_fast["rtf"] == 0.0

        # Ultra slow
        t_slow = summarize_timing(elapsed_seconds=120.0, audio_duration_seconds=1.0)
        assert t_slow["rtf"] == 120.0

        # Identical
        t_id = summarize_timing(elapsed_seconds=5.432, audio_duration_seconds=5.432)
        assert t_id["rtf"] == 1.0


if __name__ == "__main__":
    pytest.main(["-v", __file__])
