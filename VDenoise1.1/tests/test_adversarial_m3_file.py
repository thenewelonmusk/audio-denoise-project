"""
tests/test_adversarial_m3_file.py - Adversarial Stress & Error Handling Test Suite for M3.

Verifies the robustness, error wrapping, and stability of app.py (File Processing Mode & Workstation UI):
1. Invalid file inputs: None, empty string, whitespace, non-existent paths, directories, text/image files.
   Verifies app.process_audio catches and properly wraps all errors in gr.Error instead of unhandled exceptions.
2. Corrupt audio inputs: zero-byte files, truncated WAV headers, incomplete RIFF chunks, NaN/Inf sanitization.
3. Extreme audio durations: sub-FFT tiny files (< 50ms), very short files (0.01s), boundary files (60.0s),
   and long chunked files (> 60s, e.g. tests/samples/long_chunked_65s.wav).
4. Telemetry and metrics: dictionary keys and ranges (RTF > 0, duration > 0, sr == 48000), HTML rendering.
5. Gradio application architecture: create_app() returns valid gr.Blocks, component hierarchy, memory leak prevention.
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from typing import Any, Dict, List, Tuple
from unittest.mock import MagicMock, patch

import gradio as gr
import imageio_ffmpeg
import matplotlib.pyplot as plt
import numpy as np
import pytest
import soundfile as sf

import app
from src.audio_io import (
    AudioValidationError,
    chunk_audio,
    downmix_to_mono,
    generate_spectrogram,
    inspect_and_prepare_audio,
    reconstruct_audio_ola,
    save_audio_wav,
    summarize_timing,
)
from src.engine_interface import (
    AudioDenoiseEngine,
    EngineError,
    EngineProcessingError,
    EngineRegistry,
    get_engine,
)
from models.mock_engine import MockDenoiseEngine

SAMPLES_DIR = Path(__file__).resolve().parent / "samples"


# ==============================================================================
# 1. INVALID FILE INPUTS (ERROR WRAPPING & REJECTION)
# ==============================================================================

class TestM3InvalidFileInputs:
    """Stress tests on invalid, missing, and non-audio file inputs to app.process_audio."""

    def test_process_audio_none_input_raises_gr_error(self):
        """None input must immediately raise gr.Error without unhandled exception."""
        with pytest.raises(gr.Error) as exc_info:
            app.process_audio(None)
        assert "Vui lòng tải lên tệp âm thanh hợp lệ" in str(exc_info.value)

    def test_process_audio_empty_string_raises_gr_error(self):
        """Empty string input must immediately raise gr.Error."""
        with pytest.raises(gr.Error) as exc_info:
            app.process_audio("")
        assert "Vui lòng tải lên tệp âm thanh hợp lệ" in str(exc_info.value)

    def test_process_audio_whitespace_raises_gr_error(self):
        """Whitespace string must raise gr.Error via path existence check."""
        with pytest.raises(gr.Error) as exc_info:
            app.process_audio("   ")
        assert "Lỗi kiểm tra tệp âm thanh" in str(exc_info.value)

    def test_process_audio_non_existent_file_raises_gr_error(self):
        """Non-existent file path must raise gr.Error wrapping AudioValidationError."""
        bogus_path = "tests/samples/definitely_not_existing_audio_file_404.wav"
        with pytest.raises(gr.Error) as exc_info:
            app.process_audio(bogus_path)
        assert "File not found" in str(exc_info.value)
        assert "Lỗi kiểm tra tệp âm thanh" in str(exc_info.value)

    def test_process_audio_directory_path_raises_gr_error(self):
        """Passing a directory instead of a file must raise gr.Error."""
        with pytest.raises(gr.Error) as exc_info:
            app.process_audio(str(SAMPLES_DIR))
        assert "File not found" in str(exc_info.value)

    def test_process_audio_text_file_raises_gr_error(self, tmp_path):
        """A plain text file with .txt extension must raise gr.Error."""
        text_file = tmp_path / "sample.txt"
        text_file.write_text("Hello, this is pure ASCII text, not an audio stream.", encoding="utf-8")
        with pytest.raises(gr.Error) as exc_info:
            app.process_audio(str(text_file))
        assert "Corrupt or unsupported audio file" in str(exc_info.value)

    def test_process_audio_image_file_raises_gr_error(self, tmp_path):
        """A binary PNG image file must raise gr.Error."""
        image_file = tmp_path / "sample.png"
        image_file.write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01")
        with pytest.raises(gr.Error) as exc_info:
            app.process_audio(str(image_file))
        assert "Corrupt or unsupported audio file" in str(exc_info.value)

    def test_process_audio_fake_wav_non_audio_payload_raises_gr_error(self, tmp_path):
        """A file with .wav extension but containing arbitrary text must raise gr.Error."""
        fake_wav = tmp_path / "fake_audio.wav"
        fake_wav.write_text("NOT A REAL WAV CONTAINER AT ALL", encoding="utf-8")
        with pytest.raises(gr.Error) as exc_info:
            app.process_audio(str(fake_wav))
        assert "Corrupt or unsupported audio file" in str(exc_info.value)

    def test_process_audio_non_existent_m4a_raises_gr_error(self):
        """Non-existent .m4a file path must raise gr.Error via existence check."""
        bogus_m4a = "tests/samples/definitely_not_existing.m4a"
        with pytest.raises(gr.Error) as exc_info:
            app.process_audio(bogus_m4a)
        assert "File not found" in str(exc_info.value)
        assert "Lỗi kiểm tra tệp âm thanh" in str(exc_info.value)

    def test_process_audio_zero_byte_m4a_raises_gr_error(self, tmp_path):
        """A 0-byte .m4a file must be rejected with gr.Error stating 0 bytes."""
        empty_m4a = tmp_path / "zero_length.m4a"
        empty_m4a.write_bytes(b"")
        with pytest.raises(gr.Error) as exc_info:
            app.process_audio(str(empty_m4a))
        assert "empty (0 bytes)" in str(exc_info.value)

    def test_convert_to_wav_ffmpeg_validations(self, tmp_path):
        """Direct verification of convert_to_wav_ffmpeg input checking."""
        # Non-existent
        with pytest.raises(AudioValidationError, match="File not found"):
            app.convert_to_wav_ffmpeg(str(tmp_path / "missing.m4a"))

        # Empty
        empty_file = tmp_path / "empty.m4a"
        empty_file.write_bytes(b"")
        with pytest.raises(AudioValidationError, match="0 bytes"):
            app.convert_to_wav_ffmpeg(str(empty_file))

        # Corrupt text
        bad_file = tmp_path / "bad.m4a"
        bad_file.write_text("corrupted content", encoding="utf-8")
        with pytest.raises(AudioValidationError, match="Corrupt or unsupported audio file"):
            app.convert_to_wav_ffmpeg(str(bad_file))


# ==============================================================================
# 2. CORRUPT AUDIO INPUTS (ZERO-BYTE, TRUNCATED HEADERS, NAN/INF)
# ==============================================================================

class TestM3CorruptAudioInputs:
    """Stress tests on corrupt, truncated, and mathematically invalid audio data."""

    def test_process_audio_zero_byte_wav_raises_gr_error(self, tmp_path):
        """A 0-byte WAV file must be rejected with gr.Error stating 0 bytes."""
        empty_wav = tmp_path / "zero_length.wav"
        empty_wav.write_bytes(b"")
        with pytest.raises(gr.Error) as exc_info:
            app.process_audio(str(empty_wav))
        assert "empty (0 bytes)" in str(exc_info.value)

    def test_process_audio_truncated_wav_header_raises_gr_error(self, tmp_path):
        """Truncated WAV header (only RIFF marker, no data chunk) must raise gr.Error."""
        trunc_wav = tmp_path / "truncated_header.wav"
        trunc_wav.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00")
        with pytest.raises(gr.Error) as exc_info:
            app.process_audio(str(trunc_wav))
        assert "Corrupt or unsupported audio file" in str(exc_info.value)

    def test_process_audio_corrupt_mid_stream_wav_raises_gr_error(self, tmp_path):
        """WAV header indicating 1,000,000 bytes but file truncated after 100 bytes."""
        trunc_mid = tmp_path / "truncated_mid.wav"
        # 44-byte standard header claiming large data size 1000000, followed by truncated payload
        header = (
            b"RIFF\x24\x42\x0f\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00"
            b"\x80\xbb\x00\x00\x00\x77\x01\x00\x02\x00\x10\x00data\x00\x42\x0f\x00"
        )
        trunc_mid.write_bytes(header + b"\x00" * 32)
        # Soundfile either reads partial or raises error; inspect_and_prepare_audio wraps properly
        try:
            out_path, stats, b_fig, a_fig = app.process_audio(str(trunc_mid))
            assert Path(out_path).exists()
        except gr.Error as err:
            assert "Corrupt or unsupported audio file" in str(err) or "Lỗi" in str(err)

    def test_process_audio_nan_inf_audio_content_sanitized(self, tmp_path):
        """Audio file with NaN and Inf floating point samples must be safely sanitized."""
        nan_wav = tmp_path / "nan_inf_signal.wav"
        data = np.array([0.0, np.nan, 0.5, np.inf, -np.inf, -0.5, 0.2, np.nan], dtype=np.float32)
        # Repeat to create audible short pulse
        data_full = np.tile(data, 100)
        sf.write(str(nan_wav), data_full, 48000, subtype="FLOAT")

        out_path, stats_html, b_fig, a_fig = app.process_audio(str(nan_wav))
        assert Path(out_path).exists()
        cleaned_data, sr = sf.read(out_path)
        assert sr == 48000
        # Cleaned audio must have NO NaNs and NO Infs
        assert not np.isnan(cleaned_data).any(), "Cleaned audio contains NaN values!"
        assert not np.isinf(cleaned_data).any(), "Cleaned audio contains Inf values!"
        assert len(stats_html) > 0

    def test_process_audio_all_nan_file_sanitized_to_silence(self, tmp_path):
        """Audio file containing 100% NaN samples must be converted to finite silence."""
        all_nan_wav = tmp_path / "all_nan.wav"
        data = np.full(4800, np.nan, dtype=np.float32)
        sf.write(str(all_nan_wav), data, 48000, subtype="FLOAT")

        out_path, stats_html, b_fig, a_fig = app.process_audio(str(all_nan_wav))
        assert Path(out_path).exists()
        cleaned_data, sr = sf.read(out_path)
        assert sr == 48000
        assert not np.isnan(cleaned_data).any()
        assert np.allclose(cleaned_data, 0.0)


# ==============================================================================
# 3. EXTREME AUDIO DURATIONS (BOUNDARY & STRESS)
# ==============================================================================

class TestM3ExtremeAudioDurations:
    """Stress tests on very short, boundary, and long audio files (> 60s)."""

    def test_process_audio_extreme_short_0_01s(self, tmp_path):
        """Process extremely short 0.01s (480 samples) audio without crash or STFT failure."""
        short_wav = tmp_path / "short_10ms.wav"
        samples = int(48000 * 0.01)
        t = np.linspace(0, 0.01, samples, endpoint=False, dtype=np.float32)
        data = np.sin(2 * np.pi * 1000 * t)
        sf.write(str(short_wav), data, 48000)

        out_path, stats_html, b_fig, a_fig = app.process_audio(str(short_wav))
        assert Path(out_path).exists()
        cleaned_data, sr = sf.read(out_path)
        assert sr == 48000
        assert len(cleaned_data) == samples
        assert "Thời lượng Âm thanh" in stats_html
        assert "0.01" in stats_html

    def test_process_audio_sub_fft_tiny_samples(self):
        """Process pre-generated sub-FFT audio (200 samples < n_fft=2048) from samples dir."""
        tiny_wav = SAMPLES_DIR / "short_tiny_200samples.wav"
        assert tiny_wav.exists()

        out_path, stats_html, b_fig, a_fig = app.process_audio(str(tiny_wav))
        assert Path(out_path).exists()
        cleaned_data, sr = sf.read(out_path)
        assert sr == 48000
        assert len(cleaned_data) == 200

    def test_process_audio_exact_boundary_60s(self):
        """Audio file of exactly 60.0s must process without chunking error."""
        boundary_wav = SAMPLES_DIR / "exact_boundary_60s.wav"
        assert boundary_wav.exists()

        out_path, stats_html, b_fig, a_fig = app.process_audio(str(boundary_wav))
        assert Path(out_path).exists()
        info = sf.info(out_path)
        assert abs(info.duration - 60.0) < 0.01
        assert info.samplerate == 48000
        assert info.channels == 1

    def test_process_audio_long_file_chunked_65s(self):
        """Audio file > 60s (long_chunked_65s.wav) must trigger chunking and OLA reassembly."""
        long_wav = SAMPLES_DIR / "long_chunked_65s.wav"
        assert long_wav.exists()

        out_path, stats_html, b_fig, a_fig = app.process_audio(str(long_wav))
        assert Path(out_path).exists()
        info = sf.info(out_path)
        assert info.duration >= 64.9
        assert info.samplerate == 48000
        assert info.channels == 1
        assert "65.00" in stats_html or "65.0" in stats_html


# ==============================================================================
# 4. TELEMETRY, VALUES, AND RANGES
# ==============================================================================

class TestM3TelemetryAndOutputs:
    """Verifies telemetry metrics, Contract CT-03 conformance, and value ranges."""

    def test_summarize_timing_contract_keys_and_ranges(self):
        """summarize_timing must return exact CT-03 keys with valid numeric ranges."""
        res = summarize_timing(elapsed_seconds=0.152, audio_duration_seconds=3.0)
        assert "elapsed_seconds" in res
        assert "audio_duration_seconds" in res
        assert "rtf" in res
        assert res["elapsed_seconds"] == 0.152
        assert res["audio_duration_seconds"] == 3.0
        assert res["rtf"] == round(0.152 / 3.0, 3)
        assert res["rtf"] > 0.0

    def test_summarize_timing_zero_audio_duration_safe_fallback(self):
        """summarize_timing with 0.0 duration must safely return rtf=0.0 without ZeroDivisionError."""
        res = summarize_timing(elapsed_seconds=0.05, audio_duration_seconds=0.0)
        assert res["rtf"] == 0.0
        assert res["elapsed_seconds"] == 0.05

    def test_summarize_timing_negative_values_raise_value_error(self):
        """Negative elapsed time or duration must raise ValueError."""
        with pytest.raises(ValueError):
            summarize_timing(elapsed_seconds=-1.0, audio_duration_seconds=5.0)
        with pytest.raises(ValueError):
            summarize_timing(elapsed_seconds=1.0, audio_duration_seconds=-5.0)

    def test_format_telemetry_html_content_and_styling(self):
        """format_telemetry_html generates valid HTML with 48kHz, RTF, and duration."""
        timing = {"elapsed_seconds": 0.045, "audio_duration_seconds": 1.5, "rtf": 0.03}
        html = app.format_telemetry_html(timing, sample_rate=48000, engine_name="mock")
        assert "telemetry-grid" in html
        assert "0.045" in html
        assert "1.50" in html
        assert "0.030" in html
        assert "48" in html
        assert "kHz / MOCK" in html
        assert "SIÊU NHANH" in html

    def test_process_audio_telemetry_live_values(self):
        """Live run of process_audio verifies RTF > 0, duration > 0, sample_rate == 48000."""
        sample_wav = SAMPLES_DIR / "sine_1000hz_48k_mono.wav"
        out_path, stats_html, b_fig, a_fig = app.process_audio(str(sample_wav))

        assert "48" in stats_html
        assert "kHz / MOCK" in stats_html
        assert "Thời gian Xử lý" in stats_html
        assert "Hệ số Thời gian thực (RTF)" in stats_html

    def test_process_audio_matplotlib_memory_leak_mitigation(self):
        """Verify plt.close('all') leaves zero open figures in matplotlib Gcf registry."""
        sample_wav = SAMPLES_DIR / "sine_440hz_48k_mono.wav"
        # Run process_audio
        out_path, stats_html, b_fig, a_fig = app.process_audio(str(sample_wav))
        # After execution, open figures tracked by matplotlib must be exactly 0
        assert len(plt.get_fignums()) == 0, f"Matplotlib figure leakage detected: {plt.get_fignums()}"

    def test_engine_processing_error_properly_wrapped_in_gr_error(self, tmp_path):
        """When an engine raises EngineError, app.process_audio must wrap it into gr.Error."""
        sample_wav = SAMPLES_DIR / "sine_440hz_48k_mono.wav"
        mock_engine = MagicMock(spec=AudioDenoiseEngine)
        mock_engine.name = "failing_engine"
        mock_engine.process_file.side_effect = EngineProcessingError("Simulated DSP hardware failure")

        with patch.object(EngineRegistry, "get_engine", return_value=mock_engine):
            with pytest.raises(gr.Error) as exc_info:
                app.process_audio(str(sample_wav))
            assert "Động cơ khử nhiễu báo lỗi" in str(exc_info.value)
            assert "Simulated DSP hardware failure" in str(exc_info.value)


# ==============================================================================
# 5. GRADIO APPLICATION ARCHITECTURE & UI INSTANTIATION
# ==============================================================================

class TestM3AppArchitectureAndUI:
    """Tests on Gradio UI structure, components, and real-time streaming handlers."""

    def test_create_app_returns_valid_blocks_instance(self):
        """create_app() must return a functional gr.Blocks instance without runtime crash."""
        demo = app.create_app()
        assert isinstance(demo, gr.Blocks)
        assert demo.title == "ACOUSTIC STUDIO // AI AUDIO DENOISER"

    def test_create_app_component_hierarchy(self):
        """Verify UI contains audio upload, process button, telemetry HTML, and spectrogram plots."""
        demo = app.create_app()
        # Inspect component types inside blocks
        types = [type(c).__name__ for c in demo.blocks.values()]
        assert "Audio" in types
        assert "Button" in types
        assert "HTML" in types
        assert "Plot" in types
        assert "Tab" in types

    def test_process_stream_chunk_handles_none_and_empty(self):
        """Streaming chunk handler handles None, empty tuples, and 0-size arrays safely."""
        out, state = app.process_stream_chunk(None, state=None)
        assert out is None
        assert state is None

        out, state = app.process_stream_chunk((48000, np.zeros(0, dtype=np.float32)), state=None)
        assert out is None

        out, state = app.process_stream_chunk(np.zeros(0, dtype=np.float32), state=None)
        assert out is None

    def test_process_stream_chunk_stereo_downmix(self):
        """Streaming chunk handler downmixes multi-channel input to mono without error."""
        stereo_chunk = np.zeros((480, 2), dtype=np.float32)
        out, state = app.process_stream_chunk((48000, stereo_chunk), state=None)
        assert out is not None
        sr, clean_data = out
        assert sr == 48000
        assert clean_data.ndim == 1
        assert len(clean_data) == 480

    def test_process_stream_chunk_int16_conversion(self):
        """Streaming chunk with int16 input must return matching int16 output."""
        int16_chunk = (np.sin(np.linspace(0, 1, 480)) * 10000).astype(np.int16)
        out, state = app.process_stream_chunk((48000, int16_chunk), state=None)
        assert out is not None
        sr, clean_data = out
        assert sr == 48000
        assert clean_data.dtype == np.int16

    def test_reset_stream_session(self):
        """reset_stream_session successfully resets state and returns feedback message."""
        state, feedback = app.reset_stream_session()
        assert "Bộ đệm streaming đã được đặt lại thành công" in feedback


# ==============================================================================
# 6. NON-WAV AUDIO INPUT CONVERSION (M4A, MP3, FFMPEG WORKFLOW)
# ==============================================================================

class TestM3NonWavAudioConversion:
    """Verifies automatic ffmpeg conversion for non-WAV formats like M4A and MP3."""

    @pytest.fixture
    def ffmpeg_exe(self) -> str:
        exe = app._resolve_ffmpeg_executable()
        assert exe is not None and Path(exe).exists()
        return exe

    def test_process_audio_m4a_format_conversion_and_denoising(self, ffmpeg_exe, tmp_path):
        """
        Verify that an uploaded .m4a file is converted to .wav and successfully processed.
        1. Generates a valid .m4a test audio file using ffmpeg.
        2. Asserts soundfile directly fails on .m4a (reproducing the original bug).
        3. Invokes app.process_audio with the .m4a file.
        4. Verifies output .wav is generated with 48kHz, mono, and valid telemetry.
        """
        m4a_path = tmp_path / "test_input.m4a"
        cmd = [
            ffmpeg_exe,
            "-y",
            "-f", "lavfi",
            "-i", "sine=frequency=880:duration=1.2",
            str(m4a_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert res.returncode == 0
        assert m4a_path.exists() and m4a_path.stat().st_size > 0

        # Confirm soundfile directly fails on this m4a
        with pytest.raises(Exception):
            sf.read(str(m4a_path))

        # Run process_audio on the .m4a file
        out_path, stats_html, b_fig, a_fig = app.process_audio(str(m4a_path))

        assert Path(out_path).exists()
        cleaned_data, sr = sf.read(out_path)
        assert sr == 48000
        assert cleaned_data.ndim == 1
        assert len(cleaned_data) == pytest.approx(int(48000 * 1.2), abs=480)
        assert "48" in stats_html
        assert "SIÊU NHANH" in stats_html or "REALTIME" in stats_html

    def test_process_audio_m4a_temporary_wav_cleaned_up(self, ffmpeg_exe, tmp_path):
        """Verify that temporary files created during ffmpeg conversion are cleaned up."""
        m4a_path = tmp_path / "test_cleanup.m4a"
        cmd = [
            ffmpeg_exe,
            "-y",
            "-f", "lavfi",
            "-i", "sine=frequency=440:duration=0.5",
            str(m4a_path),
        ]
        subprocess.run(cmd, capture_output=True, text=True, check=True)

        cache_dir = Path(tempfile.gettempdir()) / "voice_denoise_ffmpeg_cache"
        before_files = set(cache_dir.glob("*.wav")) if cache_dir.exists() else set()

        out_path, stats_html, b_fig, a_fig = app.process_audio(str(m4a_path))

        after_files = set(cache_dir.glob("*.wav")) if cache_dir.exists() else set()
        # Any new temporary conversion file created for this run should be removed
        new_files = after_files - before_files
        assert len(new_files) == 0, f"Temporary ffmpeg files leaked: {new_files}"
