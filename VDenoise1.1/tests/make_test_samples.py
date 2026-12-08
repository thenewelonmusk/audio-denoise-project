"""
Synthetic Test Audio Samples Generator.

Generates deterministic, standardized WAV test audio fixtures covering:
- Pure sine tones (440Hz, 1kHz)
- Gaussian white noise
- Speech-like modulated harmonic signals with additive noise
- Stereo 2-channel audio (for mono downmix testing)
- Varied sample rate audio (16kHz, 44.1kHz, 96kHz for 48kHz resampling testing)
- Sub-FFT and ultra-short audio (<1s, <2048 samples)
- Long audio (>60s and exactly 60s for chunking & Overlap-Add testing)
- Silent audio (all zeros)
- Extremely loud/clipped audio (for normalization verification)
"""

import math
import os
from pathlib import Path
from typing import Dict, Tuple
import numpy as np
import soundfile as sf

# Output directory for test fixtures
SAMPLES_DIR = Path(__file__).resolve().parent / "samples"


def generate_pure_sine(
    freq_hz: float,
    duration_s: float,
    sample_rate: int = 48000,
    amplitude: float = 0.5,
) -> np.ndarray:
    """Generate a pure sinusoidal waveform."""
    num_samples = int(round(duration_s * sample_rate))
    t = np.linspace(0.0, duration_s, num_samples, endpoint=False, dtype=np.float32)
    return amplitude * np.sin(2.0 * np.pi * freq_hz * t)


def generate_white_noise(
    duration_s: float,
    sample_rate: int = 48000,
    std: float = 0.2,
    seed: int = 42,
) -> np.ndarray:
    """Generate deterministic Gaussian white noise."""
    rng = np.random.default_rng(seed)
    num_samples = int(round(duration_s * sample_rate))
    noise = rng.normal(loc=0.0, scale=std, size=num_samples).astype(np.float32)
    return np.clip(noise, -1.0, 1.0)


def generate_speech_like_signal(
    duration_s: float,
    sample_rate: int = 48000,
    noise_snr_db: float = 12.0,
    seed: int = 1234,
) -> np.ndarray:
    """
    Generate synthetic speech-like signal:
    - Fundamental pitch F0 ~ 130 Hz with vocal tract harmonic formants (500Hz, 1500Hz, 2500Hz).
    - Amplitude envelope modulation (3 Hz syllable rhythm).
    - Additive Gaussian white noise at specified SNR.
    """
    num_samples = int(round(duration_s * sample_rate))
    t = np.linspace(0.0, duration_s, num_samples, endpoint=False, dtype=np.float32)

    # Harmonics
    f0 = 130.0
    speech = np.zeros(num_samples, dtype=np.float32)
    for harmonic_idx, weight in [(1, 0.4), (2, 0.3), (4, 0.25), (8, 0.15), (12, 0.1), (19, 0.08)]:
        speech += weight * np.sin(2.0 * np.pi * (f0 * harmonic_idx) * t)

    # Syllable rhythm envelope modulation (2 - 4 Hz)
    envelope = 0.5 * (1.0 + np.sin(2.0 * np.pi * 3.0 * t))
    speech = speech * envelope

    # Normalize speech power
    speech_power = np.mean(speech ** 2) + 1e-12
    # Additive noise
    rng = np.random.default_rng(seed)
    raw_noise = rng.normal(0.0, 1.0, size=num_samples).astype(np.float32)
    noise_power = np.mean(raw_noise ** 2) + 1e-12

    # Scale noise for desired SNR (SNR_dB = 10 * log10(P_speech / P_noise))
    snr_linear = 10.0 ** (noise_snr_db / 10.0)
    target_noise_power = speech_power / snr_linear
    scaled_noise = raw_noise * np.sqrt(target_noise_power / noise_power)

    mixed = speech + scaled_noise
    # Peak normalize to 0.9
    max_val = np.max(np.abs(mixed))
    if max_val > 0:
        mixed = 0.9 * (mixed / max_val)

    return mixed.astype(np.float32)


def generate_stereo_signal(
    duration_s: float,
    sample_rate: int = 48000,
) -> np.ndarray:
    """Generate 2-channel stereo audio with distinct content per channel."""
    num_samples = int(round(duration_s * sample_rate))
    t = np.linspace(0.0, duration_s, num_samples, endpoint=False, dtype=np.float32)
    left = 0.5 * np.sin(2.0 * np.pi * 440.0 * t)
    right = 0.5 * np.sin(2.0 * np.pi * 880.0 * t)
    return np.column_stack((left, right)).astype(np.float32)


def generate_all_samples(output_dir: Path = SAMPLES_DIR) -> Dict[str, Path]:
    """Generate all test WAV files into the specified directory."""
    output_dir.mkdir(parents=True, exist_ok=True)
    generated_files: Dict[str, Path] = {}

    def save_wav(name: str, data: np.ndarray, sr: int, subtype: str = "PCM_16") -> Path:
        filepath = output_dir / name
        sf.write(str(filepath), data, sr, subtype=subtype)
        generated_files[name] = filepath
        return filepath

    # 1. Pure sine tones
    sine_440 = generate_pure_sine(440.0, duration_s=3.0, sample_rate=48000, amplitude=0.6)
    save_wav("sine_440hz_48k_mono.wav", sine_440, 48000)

    sine_1000 = generate_pure_sine(1000.0, duration_s=2.0, sample_rate=48000, amplitude=0.5)
    save_wav("sine_1000hz_48k_mono.wav", sine_1000, 48000)

    # 2. Gaussian white noise
    noise = generate_white_noise(duration_s=3.0, sample_rate=48000, std=0.25)
    save_wav("white_noise_48k_mono.wav", noise, 48000)

    # 3. Speech-like modulated harmonic signal with additive noise
    speech_noise = generate_speech_like_signal(duration_s=4.0, sample_rate=48000, noise_snr_db=10.0)
    save_wav("speech_plus_noise_48k_mono.wav", speech_noise, 48000)

    # 4. Stereo 2-channel audio
    stereo = generate_stereo_signal(duration_s=3.0, sample_rate=48000)
    save_wav("stereo_440hz_48k.wav", stereo, 48000)

    # 5. Alternate sample rates for resampling testing
    sine_16k = generate_pure_sine(440.0, duration_s=2.0, sample_rate=16000, amplitude=0.5)
    save_wav("resample_16k_mono.wav", sine_16k, 16000)

    stereo_44k = generate_stereo_signal(duration_s=2.0, sample_rate=44100)
    save_wav("resample_44k_stereo.wav", stereo_44k, 44100)

    sine_96k = generate_pure_sine(1000.0, duration_s=1.5, sample_rate=96000, amplitude=0.5)
    save_wav("resample_96k_mono.wav", sine_96k, 96000)

    # 6. Short sub-FFT audio (<1s and <2048 samples)
    short_50ms = generate_pure_sine(440.0, duration_s=0.05, sample_rate=48000, amplitude=0.5)
    save_wav("short_sub_fft_50ms.wav", short_50ms, 48000)

    # Tiny audio with only 200 samples (far smaller than FFT N_fft=2048)
    tiny_200 = generate_pure_sine(440.0, duration_s=200 / 48000, sample_rate=48000, amplitude=0.5)
    save_wav("short_tiny_200samples.wav", tiny_200, 48000)

    # 7. Exact threshold boundary (60.0s)
    # Using repeating sine pattern for fast generation
    block_1s = generate_pure_sine(440.0, duration_s=1.0, sample_rate=48000, amplitude=0.4)
    boundary_60s = np.tile(block_1s, 60)
    save_wav("exact_boundary_60s.wav", boundary_60s, 48000)

    # 8. Long audio (>60s, 65.0s for chunking & Overlap-Add testing)
    long_65s = np.tile(block_1s, 65)
    # Add slight modulation so it's not completely uniform
    t_65 = np.linspace(0.0, 65.0, len(long_65s), endpoint=False, dtype=np.float32)
    long_65s = long_65s * (0.8 + 0.2 * np.sin(2.0 * np.pi * 0.1 * t_65))
    save_wav("long_chunked_65s.wav", long_65s.astype(np.float32), 48000)

    # 9. Silent audio (zeros)
    silence = np.zeros(int(48000 * 2.0), dtype=np.float32)
    save_wav("silence_zeros_48k.wav", silence, 48000)

    # 10. Extremely loud / clipped audio (un-normalized values up to 2.5)
    t_clip = np.linspace(0.0, 2.0, 48000 * 2, endpoint=False, dtype=np.float32)
    raw_clipped = 2.5 * np.sin(2.0 * np.pi * 440.0 * t_clip)
    # Save as 32-bit float to preserve values > 1.0
    save_wav("clipped_extreme_48k.wav", raw_clipped, 48000, subtype="FLOAT")

    return generated_files


if __name__ == "__main__":
    print(f"Generating synthetic audio samples into {SAMPLES_DIR}...")
    files = generate_all_samples()
    print(f"Successfully generated {len(files)} test audio samples:")
    for name, path in files.items():
        info = sf.info(str(path))
        print(f"  - {name}: {info.samplerate}Hz, {info.channels}ch, {info.duration:.3f}s ({info.subtype})")
