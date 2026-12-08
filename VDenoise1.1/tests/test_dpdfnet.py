"""
tests/test_dpdfnet.py - Unit, Streaming, Attenuation-Limit, and UI Integration Tests
for the 8 Ceva-IP/DPDFNet ONNX Speech Enhancement Engines.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from unittest.mock import MagicMock, patch

import gradio as gr
import numpy as np
import pytest
import soundfile as sf

import app
from models._dpdfnet_base import (
    DPDFNET_VARIANTS,
    DPDFNetStreamState,
    ensure_onnx_file,
)
from src.engine_interface import EngineInitializationError, EngineRegistry, EngineValidationError
from src.webrtc_stream import WebRTCDenoiseSession

SAMPLES_DIR = Path(__file__).resolve().parent / "samples"
PROJECT_ROOT = Path(__file__).resolve().parent.parent


class TestDPDFNetRegistryAndLazyLoading:
    """Verify all 8 DPDFNet variants are registered, synced, and lazily loaded."""

    def test_all_eight_variants_registered_with_aliases(self):
        available = EngineRegistry.list_available_engines()
        for engine_id in DPDFNET_VARIANTS:
            assert engine_id in available, f"Missing '{engine_id}' from EngineRegistry"

        assert EngineRegistry._resolve_canonical_name("dpdf_baseline") == "dpdfnet_baseline"
        assert EngineRegistry._resolve_canonical_name("dpdf2") == "dpdfnet2"
        assert EngineRegistry._resolve_canonical_name("dpdfnet") == "dpdfnet2"
        assert EngineRegistry._resolve_canonical_name("dpdf4") == "dpdfnet4"
        assert EngineRegistry._resolve_canonical_name("dpdf8") == "dpdfnet8"
        assert EngineRegistry._resolve_canonical_name("dpdf2_8k") == "dpdfnet2_8khz"
        assert EngineRegistry._resolve_canonical_name("dpdf8_8k") == "dpdfnet8_8khz"
        assert EngineRegistry._resolve_canonical_name("dpdf2_48k") == "dpdfnet2_48khz_hr"
        assert EngineRegistry._resolve_canonical_name("dpdf8_48k") == "dpdfnet8_48khz_hr"

    def test_models_registry_json_contains_all_eight_entries_and_dfnet2_default(self):
        registry_path = PROJECT_ROOT / "models" / "models_registry.json"
        data = json.loads(registry_path.read_text(encoding="utf-8"))
        for engine_id in DPDFNET_VARIANTS:
            py_name = f"{engine_id}.py"
            assert py_name in data, f"'{py_name}' missing from models_registry.json"
            assert data[py_name]["engine_id"] == engine_id

        engines = app.get_available_engines()
        assert engines[0] == "dfnet2"

    def test_lazy_import_does_not_pull_onnxruntime(self, monkeypatch):
        """Importing DPDFNet module classes must not eagerly import onnxruntime."""
        monkeypatch.setitem(sys.modules, "onnxruntime", None)  # type: ignore[arg-type]
        from models.dpdfnet2_48khz_hr import DPDFNet2_48kHzHREngine

        eng = DPDFNet2_48kHzHREngine(auto_download=False)
        assert eng.name == "dpdfnet2_48khz_hr"
        assert not eng.is_initialized
        with pytest.raises(EngineInitializationError):
            eng.initialize()


class TestDPDFNetInitializationAndOffline:
    """Verify all 8 local ONNX models initialize and enhance audio accurately."""

    @pytest.mark.parametrize("engine_id", list(DPDFNET_VARIANTS.keys()))
    def test_all_eight_models_initialize_from_local_onnx(self, engine_id):
        engine = EngineRegistry.get_engine(engine_id)
        assert engine.is_initialized
        assert engine.supports_atten_lim_db is True
        assert engine._win_len in (160, 320, 960)
        assert engine._init_state.size > 0

    @pytest.mark.parametrize(
        "engine_id",
        ["dpdfnet2_8khz", "dpdfnet2", "dpdfnet2_48khz_hr"],
    )
    def test_process_array_and_file_across_sample_rate_families(self, engine_id, tmp_path):
        noisy_wav = SAMPLES_DIR / "speech_plus_noise_48k_mono.wav"
        assert noisy_wav.exists()

        engine = EngineRegistry.get_engine(engine_id)
        engine.set_atten_lim_db(None)

        out_wav = tmp_path / f"clean_{engine_id}.wav"
        res = engine.process_file(str(noisy_wav), str(out_wav))
        assert res["status"] == "success"
        assert out_wav.is_file()

        in_data, in_sr = sf.read(str(noisy_wav), dtype="float32")
        out_data, out_sr = sf.read(str(out_wav), dtype="float32")
        assert out_sr == 48000
        assert out_data.ndim == 1
        assert out_data.shape[0] == in_data.shape[0]
        assert np.all(np.isfinite(out_data))
        assert float(np.max(np.abs(out_data))) <= 1.0

        # Verify actual noise attenuation in the noisy silence tail/intro or overall energy reduction
        noise_wav = SAMPLES_DIR / "white_noise_48k_mono.wav"
        noise_data, noise_sr = sf.read(str(noise_wav), dtype="float32")
        cleaned_noise = engine.process_array(noise_data[:48000], sample_rate=noise_sr)
        assert cleaned_noise.shape == (48000,)
        in_rms = float(np.sqrt(np.mean(np.square(noise_data[:48000]))))
        out_rms = float(np.sqrt(np.mean(np.square(cleaned_noise))))
        assert out_rms < in_rms * 0.5, f"{engine_id} did not attenuate white noise sufficiently"

    def test_edge_cases_short_empty_stereo_and_nan(self):
        engine = EngineRegistry.get_engine("dpdfnet2")
        engine.set_atten_lim_db(None)

        # Tiny 200-sample audio (< 2 * win_len)
        tiny_wav = SAMPLES_DIR / "short_tiny_200samples.wav"
        tiny_data, tiny_sr = sf.read(str(tiny_wav), dtype="float32")
        out_tiny = engine.process_array(tiny_data, sample_rate=tiny_sr)
        assert out_tiny.shape == (tiny_data.shape[0],)
        assert np.all(np.isfinite(out_tiny))

        # Empty array
        empty = np.zeros(0, dtype=np.float32)
        out_empty = engine.process_array(empty, sample_rate=48000)
        assert out_empty.size == 0

        # Stereo input + NaN/Inf sanitization
        t = np.linspace(0, 0.25, 12000, endpoint=False, dtype=np.float32)
        stereo = np.stack([0.2 * np.sin(2 * np.pi * 440.0 * t), 0.2 * np.sin(2 * np.pi * 440.0 * t)], axis=-1)
        stereo[10, 0] = np.nan
        stereo[20, 1] = np.inf
        out_stereo = engine.process_array(stereo, sample_rate=48000)
        assert out_stereo.shape == (12000,)
        assert np.all(np.isfinite(out_stereo))


class TestDPDFNetAttenuationLimit:
    """Verify attenuation limit (dB) controls on DPDFNet and DFN3 engines."""

    def test_atten_lim_db_caps_suppression_monotonically(self):
        engine = EngineRegistry.get_engine("dpdfnet2_48khz_hr")
        rng = np.random.default_rng(42)
        noisy = (0.15 * rng.standard_normal(24000)).astype(np.float32)

        engine.set_atten_lim_db(None)
        assert engine.get_atten_lim_db() is None
        out_unlim = engine.process_array(noisy, sample_rate=48000)

        engine.set_atten_lim_db(12.0)
        assert engine.get_atten_lim_db() == 12.0
        out_12 = engine.process_array(noisy, sample_rate=48000)

        engine.set_atten_lim_db(0.0)
        assert engine.get_atten_lim_db() == 0.0
        out_0 = engine.process_array(noisy, sample_rate=48000)

        rms_unlim = float(np.sqrt(np.mean(np.square(out_unlim))))
        rms_12 = float(np.sqrt(np.mean(np.square(out_12))))
        rms_0 = float(np.sqrt(np.mean(np.square(out_0))))
        assert rms_0 > rms_12 > rms_unlim

        # Slider >= 100 normalizes to None (unlimited)
        engine.set_atten_lim_db(100.0)
        assert engine.get_atten_lim_db() is None

        with pytest.raises(EngineValidationError):
            engine.set_atten_lim_db(-5.0)

    def test_dfn3_engines_expose_atten_lim_contract(self):
        from models.dfn3 import DFN3Engine
        from models.dfn3_vivos import DFN3VivosEngine

        for cls in (DFN3Engine, DFN3VivosEngine):
            eng = cls()
            assert eng.supports_atten_lim_db is True
            assert eng.get_atten_lim_db() is None
            eng.set_atten_lim_db(18.0)
            assert eng.get_atten_lim_db() == 18.0
            eng.set_atten_lim_db(100.0)
            assert eng.get_atten_lim_db() is None


class TestDPDFNetStreamingAndWebRTC:
    """Verify stateful causal streaming, arbitrary chunk sizes, and WebRTC integration."""

    @pytest.mark.parametrize("engine_id", ["dpdfnet2_48khz_hr", "dpdfnet2", "dpdfnet2_8khz"])
    def test_streaming_preserves_exact_chunk_lengths_and_state(self, engine_id):
        engine = EngineRegistry.get_engine(engine_id)
        engine.set_atten_lim_db(None)
        state = engine.reset_stream_state(48000)
        assert isinstance(state, DPDFNetStreamState)

        rng = np.random.default_rng(7)
        for chunk_len in (960, 960, 480, 1000, 960):
            chunk = (0.1 * rng.standard_normal(chunk_len)).astype(np.float32)
            out, state = engine.process_stream_chunk(chunk, sample_rate=48000, state=state)
            assert out.shape == (chunk_len,)
            assert out.dtype == np.float32
            assert np.all(np.isfinite(out))

        assert state.chunk_count == 5
        assert state.rnn_state is not None

        # Switching sample rate resets state cleanly
        chunk_16k = (0.1 * rng.standard_normal(320)).astype(np.float32)
        out_16k, state = engine.process_stream_chunk(chunk_16k, sample_rate=16000, state=state)
        assert out_16k.shape == (320,)
        assert state.sample_rate == 16000
        assert state.chunk_count == 1

    def test_streaming_atten_lim_db_affects_output(self):
        engine = EngineRegistry.get_engine("dpdfnet2_48khz_hr")
        rng = np.random.default_rng(123)
        chunks = [(0.15 * rng.standard_normal(960)).astype(np.float32) for _ in range(12)]

        engine.set_atten_lim_db(None)
        s_unlim = engine.reset_stream_state(48000)
        outs_unlim = []
        for c in chunks:
            o, s_unlim = engine.process_stream_chunk(c, sample_rate=48000, state=s_unlim)
            outs_unlim.append(o)

        engine.set_atten_lim_db(0.0)
        s_0 = engine.reset_stream_state(48000)
        outs_0 = []
        for c in chunks:
            o, s_0 = engine.process_stream_chunk(c, sample_rate=48000, state=s_0)
            outs_0.append(o)

        rms_unlim = float(np.sqrt(np.mean(np.square(np.concatenate(outs_unlim[4:])))))
        rms_0 = float(np.sqrt(np.mean(np.square(np.concatenate(outs_0[4:])))))
        assert rms_0 > rms_unlim

    def test_webrtc_session_runs_dpdfnet_with_atten_lim(self):
        session = WebRTCDenoiseSession(
            engine_name="dpdfnet2_48khz_hr",
            stream_mode="wet",
            mix_pct=100,
            atten_lim_db=15.0,
            prefill_samples=0,
        )
        rng = np.random.default_rng(99)
        session.push_input((0.1 * rng.standard_normal(session.hop_samples)).astype(np.float32))
        assert session.process_available_once() is True
        out = session.pop_output(960)
        assert out.shape == (960,)
        assert np.all(np.isfinite(out))

        eng = EngineRegistry.get_engine("dpdfnet2_48khz_hr")
        assert eng.get_atten_lim_db() == 15.0

        session.update_config(atten_lim_db=100.0)
        session.push_input((0.1 * rng.standard_normal(session.hop_samples)).astype(np.float32))
        assert session.process_available_once() is True
        assert eng.get_atten_lim_db() is None


class TestDPDFNetAutoDownloadFallback:
    """Verify hybrid auto-download fallback writes atomically when ONNX file is missing."""

    def test_atomic_download_fallback_into_tmp_dir(self, tmp_path):
        fake_payload = b"ONNX_FAKE_BYTES_" * 64
        mock_resp = MagicMock()
        mock_resp.status = 200
        mock_resp.read.side_effect = [fake_payload, b""]
        mock_resp.__enter__.return_value = mock_resp
        mock_resp.__exit__.return_value = False

        with patch("models._dpdfnet_base.urlopen", return_value=mock_resp) as mock_urlopen:
            out_path = ensure_onnx_file(
                tmp_path,
                "dpdfnet2.onnx",
                auto_download=True,
                engine_name="dpdfnet2",
            )
            assert mock_urlopen.called
            assert out_path == tmp_path / "dpdfnet2.onnx"
            assert out_path.read_bytes() == fake_payload
            assert not list(tmp_path.glob(".*.tmp"))

        # Second call uses local file without network access
        with patch("models._dpdfnet_base.urlopen") as mock_urlopen2:
            out_path2 = ensure_onnx_file(tmp_path, "dpdfnet2.onnx", auto_download=True)
            assert out_path2 == out_path
            assert not mock_urlopen2.called


class TestDPDFNetUIIntegration:
    """Verify Attenuation Limit slider visibility and UI dispatch wiring."""

    def test_engine_supports_atten_lim_classification(self):
        for eid in DPDFNET_VARIANTS:
            assert app.engine_supports_atten_lim(eid) is True
        assert app.engine_supports_atten_lim("dfn3") is True
        assert app.engine_supports_atten_lim("dfn3_ft_vivos_v1") is True
        assert app.engine_supports_atten_lim("vivos") is True

        for unsupported in ("dfnet2", "mock", "dtln_v2", "gtcrn48_v2", "gtcrn_distilled_v2"):
            assert app.engine_supports_atten_lim(unsupported) is False

    def test_create_app_contains_atten_lim_slider_and_dpdfnet_choices(self):
        demo = app.create_app()
        sliders = [s for s in demo.blocks.values() if isinstance(s, gr.Slider)]
        atten_sliders = [
            s for s in sliders if "daw-atten-lim-slider" in (s.elem_classes or [])
        ]
        assert len(atten_sliders) == 1
        slider = atten_sliders[0]
        assert slider.minimum == 0
        assert slider.maximum == 100
        assert slider.value == 100
        # Default engine is dfnet2 -> initially hidden
        assert slider.visible is False

        dropdowns = [d for d in demo.blocks.values() if isinstance(d, gr.Dropdown)]
        choice_vals = {val for _, val in dropdowns[0].choices}
        for eid in DPDFNET_VARIANTS:
            assert eid in choice_vals

    def test_process_audio_for_ui_with_dpdfnet_and_atten_lim(self):
        sample_wav = SAMPLES_DIR / "speech_plus_noise_48k_mono.wav"
        before_p, after_p, stats, b_fig, a_fig = app.process_audio_for_ui(
            str(sample_wav),
            engine_name="dpdfnet2",
            atten_lim_db=12,
        )
        assert before_p == str(sample_wav)
        assert Path(after_p).is_file()
        assert stats["engine_name"] == "dpdfnet2"
        assert "DPDFNET2" in stats
