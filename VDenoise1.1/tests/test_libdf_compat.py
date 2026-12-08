"""
Unit & Mathematical Verification Test Suite for _libdf_compat.py.

Validates:
1. Vorbis window synthesis and Princen-Bradley condition: w[n]^2 + w[n + H]^2 = 1.0.
2. ERB filterbank widths, partitions, and erb / erb_inv shapes.
3. Analysis-Synthesis STFT/ISTFT roundtrip reconstruction SNR > 60 dB.
4. erb_norm & unit_norm recursive first-order IIR filtering parity vs explicit formula.
5. Multi-channel state isolation across channels (C > 1).
"""

import math
import numpy as np
import pytest
from src._libdf_compat import (
    DF,
    erb,
    erb_inv,
    erb_norm,
    unit_norm,
    MEAN_NORM_INIT,
    UNIT_NORM_INIT,
)


class TestLibDFCompatMathematics:
    """Verifies the core DSP components of the pure-Python libdf replacement."""

    def test_vorbis_window_princen_bradley_condition(self):
        """
        Verify that the Vorbis window satisfies the Princen-Bradley condition
        for 50% overlap (W = 2 * H):
            w[n]^2 + w[n + H]^2 == 1.0 for all n in [0, H).
        """
        fft_size = 960
        hop_size = 480
        df = DF(sr=48000, fft_size=fft_size, hop_size=hop_size)
        w = df.fft_window()

        assert len(w) == fft_size
        h = hop_size
        sum_sq = w[:h] ** 2 + w[h:] ** 2
        max_deviation = np.max(np.abs(sum_sq - 1.0))
        assert max_deviation < 1e-6, f"Princen-Bradley violation: max deviation {max_deviation}"

    def test_erb_filterbank_bins_partition(self):
        """
        Verify that the sum of ERB band widths covers exactly all frequency bins
        up to the Nyquist frequency: fft_size // 2 + 1.
        """
        fft_size = 960
        hop_size = 480
        nb_bands = 32
        df = DF(sr=48000, fft_size=fft_size, hop_size=hop_size, nb_bands=nb_bands)

        widths = df.erb_widths()
        assert len(widths) == nb_bands
        expected_freq_bins = fft_size // 2 + 1  # 481 bins
        assert int(np.sum(widths)) == expected_freq_bins
        assert np.all(widths >= 1), "Every ERB band must have at least 1 frequency bin"

    def test_erb_and_erb_inv_transform(self):
        """Verify erb and erb_inv transformations match shapes and inverse mapping."""
        fft_size = 960
        hop_size = 480
        df = DF(sr=48000, fft_size=fft_size, hop_size=hop_size, nb_bands=32)
        widths = df.erb_widths()

        c, t_steps, f_bins = 1, 10, fft_size // 2 + 1
        spec = (np.random.randn(c, t_steps, f_bins) + 1j * np.random.randn(c, t_steps, f_bins)).astype(np.complex64)

        erb_power = erb(spec, widths, db=False)
        assert erb_power.shape == (c, t_steps, 32)
        assert np.all(erb_power >= 0.0), "Power spectral density cannot be negative"

        erb_db = erb(spec, widths, db=True)
        assert erb_db.shape == (c, t_steps, 32)
        assert np.all(np.isfinite(erb_db))

        # Test inverse ERB expansion
        inv_power = erb_inv(erb_power, widths)
        assert inv_power.shape == (c, t_steps, f_bins)

    def test_analysis_synthesis_reconstruction_fidelity(self):
        """
        Verify that passing audio through analysis -> synthesis reconstructs the original
        signal with SNR > 60 dB (after accounting for the algorithmic delay W - H).
        """
        sr = 48000
        fft_size = 960
        hop_size = 480
        df = DF(sr=sr, fft_size=fft_size, hop_size=hop_size)

        duration = 0.5  # 0.5 seconds = 24,000 samples
        t = np.linspace(0.0, duration, int(sr * duration), endpoint=False, dtype=np.float32)

        # Multi-harmonic synthetic audio test tone
        audio = (
            0.5 * np.sin(2 * np.pi * 440.0 * t)
            + 0.3 * np.sin(2 * np.pi * 1000.0 * t)
            + 0.1 * np.cos(2 * np.pi * 3200.0 * t)
        ).astype(np.float32)
        audio_2d = audio.reshape(1, -1)

        spec = df.analysis(audio_2d, reset=True)
        reconstructed = df.synthesis(spec, reset=True)

        assert reconstructed.shape == audio_2d.shape

        # Algorithmic delay for 50% overlap is W - H = 480 samples
        delay = fft_size - hop_size
        ref = audio[delay : -delay]
        rec = reconstructed[0, 2 * delay :]

        min_len = min(len(ref), len(rec))
        ref_cut = ref[:min_len]
        rec_cut = rec[:min_len]

        signal_power = np.sum(ref_cut ** 2)
        noise_power = np.sum((ref_cut - rec_cut) ** 2)
        snr_db = 10.0 * np.log10(signal_power / (noise_power + 1e-12))

        assert snr_db > 60.0, f"Reconstruction SNR {snr_db:.2f} dB is below 60 dB threshold"

    def test_erb_norm_recursion_matches_explicit_formula(self):
        """
        Verify that vector-filtered erb_norm identically matches the true recurrence:
            s[t] = (1 - alpha) * x[t] + alpha * s[t - 1]
            out[t] = (x[t] - s[t]) / 40.0
        """
        c, t_steps, nb_bands = 1, 20, 32
        rng = np.random.RandomState(42)
        x = rng.uniform(-80.0, 0.0, size=(c, t_steps, nb_bands)).astype(np.float32)
        alpha = 0.9

        # Run _libdf_compat implementation
        norm_result = erb_norm(x, alpha)

        # Compute explicit ground-truth step-by-step
        s0 = np.linspace(MEAN_NORM_INIT[0], MEAN_NORM_INIT[1], nb_bands, dtype=np.float32)
        s = s0.copy()
        expected = np.zeros_like(x)
        for t in range(t_steps):
            s = (1.0 - alpha) * x[0, t] + alpha * s
            expected[0, t] = (x[0, t] - s) / 40.0

        max_err = np.max(np.abs(norm_result - expected))
        assert max_err < 1e-5, f"erb_norm recurrence mismatch: {max_err}"

    def test_unit_norm_recursion_matches_explicit_formula(self):
        """
        Verify that vector-filtered unit_norm identically matches the true recurrence:
            s[t] = (1 - alpha) * |x[t]| + alpha * s[t - 1]
            out[t] = x[t] / sqrt(s[t])
        """
        c, t_steps, n_freqs = 1, 15, 64
        rng = np.random.RandomState(123)
        real = rng.randn(c, t_steps, n_freqs).astype(np.float32)
        imag = rng.randn(c, t_steps, n_freqs).astype(np.float32)
        spec = (real + 1j * imag).astype(np.complex64)
        alpha = 0.85

        norm_result = unit_norm(spec, alpha)

        # Compute explicit ground-truth
        s0 = np.linspace(UNIT_NORM_INIT[0], UNIT_NORM_INIT[1], n_freqs, dtype=np.float32)
        s = s0.copy()
        expected = np.zeros_like(spec)
        for t in range(t_steps):
            mag = np.abs(spec[0, t])
            s = (1.0 - alpha) * mag + alpha * s
            expected[0, t] = spec[0, t] / np.sqrt(s)

        max_err = np.max(np.abs(norm_result - expected))
        assert max_err < 1e-5, f"unit_norm recurrence mismatch: {max_err}"

    def test_multi_channel_state_isolation(self):
        """
        Verify that multi-channel input (C=2) maintains strictly isolated analysis and synthesis
        memories between channels.
        """
        sr = 48000
        fft_size = 512
        hop_size = 256
        df = DF(sr=sr, fft_size=fft_size, hop_size=hop_size)

        # Generate 2 completely different channels
        ch1 = (0.8 * np.sin(np.linspace(0, 10, 1024))).astype(np.float32)
        ch2 = np.zeros(1024, dtype=np.float32)
        input_2ch = np.stack([ch1, ch2], axis=0)  # shape (2, 1024)

        spec = df.analysis(input_2ch, reset=True)
        assert spec.shape == (2, 4, 257)  # 1024 // 256 = 4 frames

        # Channel 2 is pure zeros, so its spectrogram must be all zeros
        assert np.allclose(spec[1], 0.0), "Channel 2 memory was corrupted by Channel 1"
        assert not np.allclose(spec[0], 0.0), "Channel 1 should be non-zero"

        # Synthesis
        recon = df.synthesis(spec, reset=True)
        assert recon.shape == (2, 1024)
        assert np.allclose(recon[1], 0.0), "Channel 2 output was corrupted by Channel 1 memory"
