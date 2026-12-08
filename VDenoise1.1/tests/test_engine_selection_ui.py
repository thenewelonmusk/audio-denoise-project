"""
tests/test_engine_selection_ui.py - Tests for Engine Selection UI Feature in app.py.

Verifies:
1. Engine listing with default dfnet2 prioritized first.
2. Engine metadata, choices and informative HTML cards.
3. on_engine_change callback resets streaming state and updates telemetry info.
4. process_audio dispatches to explicitly selected engine (mock vs dfnet2).
5. Backward compatibility when engine_name is None.
"""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import gradio as gr
import numpy as np
import pytest

import app
from src.engine_interface import EngineRegistry

SAMPLES_DIR = Path(__file__).resolve().parent / "samples"


class TestEngineSelectionFeature:
    """Verifies model selector components and dispatching in app.py."""

    def test_get_available_engines_prioritizes_dfnet2_default(self):
        """dfnet2 must be the very first engine in the list."""
        engines = app.get_available_engines()
        assert len(engines) >= 2
        assert engines[0] == "dfnet2", f"Expected 'dfnet2' first, got {engines[0]}"
        assert "mock" in engines

    def test_get_engine_choices_labels_default(self):
        """Dropdown choices must contain descriptive tuples and mark dfnet2 as default."""
        choices = app.get_engine_choices()
        assert isinstance(choices, list)
        values = [val for label, val in choices]
        assert values[0] == "dfnet2"
        labels = [label for label, val in choices]
        assert "[Mặc định]" in labels[0] or "Mặc định" in labels[0]

    def test_get_engine_info_html_returns_valid_markup(self):
        """HTML cards for dfnet2 and mock contain technical specs."""
        html_dfnet = app.get_engine_info_html("dfnet2")
        assert "DeepFilterNet2" in html_dfnet
        assert "daw-engine-meta-card" in html_dfnet

        html_mock = app.get_engine_info_html("mock")
        assert "Mock DSP" in html_mock
        assert "daw-engine-meta-card" in html_mock

    def test_on_engine_change_resets_stream_and_returns_markup(self):
        """on_engine_change must return info html, fresh stream state, and telemetry HTML."""
        info_html, new_state, telemetry_html = app.on_engine_change("mock")
        assert "Mock DSP" in info_html
        assert "MOCK" in telemetry_html
        assert new_state is not None

    def test_process_audio_dispatches_to_selected_engine_mock(self):
        """Passing engine_name='mock' routes execution through mock engine."""
        sample_wav = SAMPLES_DIR / "sine_1000hz_48k_mono.wav"
        assert sample_wav.exists()

        out_path, stats_html, b_fig, a_fig = app.process_audio(str(sample_wav), engine_name="mock")
        assert Path(out_path).exists()
        assert "kHz / MOCK" in stats_html
        assert stats_html["engine_name"] == "mock"

    def test_process_stream_chunk_dispatches_to_selected_engine_mock(self):
        """process_stream_chunk with engine_name='mock' operates cleanly."""
        chunk = np.zeros(480, dtype=np.float32)
        res, state = app.process_stream_chunk((48000, chunk), state=None, engine_name="mock")
        assert res is not None
        assert res[0] == 48000
        assert len(res[1]) == 480

    def test_reset_stream_session_with_engine_name(self):
        """reset_stream_session accepts engine_name and confirms in message."""
        state, feedback = app.reset_stream_session(engine_name="mock")
        assert "MOCK" in feedback
        assert state is not None

    def test_create_app_includes_engine_toggle_and_dropdown(self):
        """create_app contains the ENGINE: READY button and engine dropdown."""
        demo = app.create_app()
        # Verify button with ENGINE: READY
        buttons = [b for b in demo.blocks.values() if isinstance(b, gr.Button)]
        btn_labels = [b.value for b in buttons]
        assert "ENGINE: READY" in btn_labels, f"Expected 'ENGINE: READY' in buttons, found {btn_labels}"

        # Verify dropdown for engine selection
        dropdowns = [d for d in demo.blocks.values() if isinstance(d, gr.Dropdown)]
        assert len(dropdowns) >= 1
        assert dropdowns[0].value == "dfnet2"

    def test_ui_layout_classes_and_symmetry(self):
        """Verify UI contains balanced audio panels, close rack button and badge wrapper."""
        demo = app.create_app()
        # Verify close rack button
        close_btns = [b for b in demo.blocks.values() if isinstance(b, gr.Button) and "Đóng" in (b.value or "")]
        assert len(close_btns) >= 1
        assert "daw-close-rack-btn" in (close_btns[0].elem_classes or [])

        # Verify Audio panels have daw-audio-panel class
        audios = [a for a in demo.blocks.values() if isinstance(a, gr.Audio)]
        assert len(audios) >= 4  # File in/out and stream in/out
        for audio in audios:
            assert "daw-audio-panel" in (audio.elem_classes or [])

    def test_theme_contains_panel_and_badge_css(self):
        """Verify get_daw_theme returns custom CSS addressing badges, rack, and audio symmetry."""
        theme, css = app.get_daw_theme()
        assert ".daw-badge-wrapper" in css
        assert ".daw-badge-mono" in css
        assert ".daw-close-rack-btn" in css
        assert ".daw-audio-comparison-row" in css
        assert ".daw-audio-panel" in css
        assert "white-space: nowrap !important;" in css
        assert ".daw-left-rail" in css
        assert ".daw-right-stage" in css
        assert ".daw-spectrogram-stack" in css
        # Upload dropzone unclipped & label unfloated
        assert 'label[data-testid="block-label"]' in css
        assert "min-height: 240px !important;" in css
        assert "min-height: 155px !important;" in css
        # Engine dropdown text & arrow icon separation
        assert "padding: 2px 34px 2px 10px !important;" in css
        assert 'input[role="combobox"]' in css
        assert "text-overflow: ellipsis !important;" in css
        assert ".daw-rail-engine-card .icon-wrap" in css
        assert "right: 10px !important;" in css

    def test_asymmetric_30_70_console_layout_and_quick_samples(self):
        """Verify 30/70 Asymmetric Signal Console containers, header badge, and sample loaders."""
        demo = app.create_app()
        all_classes = {
            cls
            for block in demo.blocks.values()
            for cls in (getattr(block, "elem_classes", None) or [])
        }
        assert "daw-console-workspace" in all_classes
        assert "daw-left-rail" in all_classes
        assert "daw-right-stage" in all_classes
        assert "daw-rail-engine-card" in all_classes
        assert "daw-spectrogram-stack" in all_classes
        assert "daw-spec-stacked" in all_classes

        radios = [r for r in demo.blocks.values() if isinstance(r, gr.Radio)]
        assert not any("daw-spec-layout-toggle" in (r.elem_classes or []) for r in radios)

        badge_html = app.get_active_engine_badge_html("mock")
        assert "ACTIVE: MOCK" in badge_html

        samples = app.get_quick_sample_files()
        assert isinstance(samples, list)
        for label, path in samples:
            assert label
            assert Path(path).exists()

    def test_before_after_audio_comparison_stage_and_layout_balance(self):
        """Verify Issues #4 and #5 fixes: Before/After comparison decks and column balance CSS."""
        demo = app.create_app()
        audios = [a for a in demo.blocks.values() if isinstance(a, gr.Audio)]
        audio_labels = [a.label for a in audios]
        assert "Âm thanh Gốc (Before)" in audio_labels
        assert "Âm thanh Đã Khử Nhiễu (After)" in audio_labels

        all_classes = {
            cls
            for block in demo.blocks.values()
            for cls in (getattr(block, "elem_classes", None) or [])
        }
        assert "daw-audio-comparison-row" in all_classes
        assert "daw-compare-before" in all_classes
        assert "daw-compare-after" in all_classes

        assert app.sync_before_preview(None) is None
        assert app.sync_before_preview("") is None
        assert app.sync_before_preview("/tmp/sample.wav") == "/tmp/sample.wav"

        sample_wav = SAMPLES_DIR / "sine_1000hz_48k_mono.wav"
        assert sample_wav.exists()
        before_path, after_path, stats_html, b_fig, a_fig = app.process_audio_for_ui(
            str(sample_wav), engine_name="mock"
        )
        assert before_path == str(sample_wav)
        assert Path(after_path).exists()
        assert "kHz / MOCK" in stats_html
        assert b_fig is not None
        assert a_fig is not None

        _, css = app.get_daw_theme()
        assert "align-items: stretch !important;" in css
        assert "grid-template-columns: repeat(2, minmax(0, 1fr)) !important;" in css
        assert ".daw-engine-details" in css
        assert ".daw-compare-before" in css
        assert ".daw-compare-after" in css

    def test_realtime_stream_console_ui_components_and_css(self):
        """Verify redesigned Live Streaming Channel Strip, VU Bridge, and Broadcast CSS tokens."""
        demo = app.create_app()
        all_classes = {
            cls
            for block in demo.blocks.values()
            for cls in (getattr(block, "elem_classes", None) or [])
        }
        assert "daw-live-channel-strip" in all_classes
        assert "daw-stream-mode-radio" in all_classes
        assert "daw-stream-mix-slider" in all_classes
        assert "daw-stream-stage-header" in all_classes

        sliders = [s for s in demo.blocks.values() if isinstance(s, gr.Slider)]
        assert any("daw-stream-mix-slider" in (s.elem_classes or []) for s in sliders)

        _, css = app.get_daw_theme()
        for token in (
            ".daw-stream-status-pill",
            ".daw-live-channel-strip",
            ".daw-vu-bridge-card",
            ".daw-vu-meter-track",
            ".daw-signal-node-meta",
            ".daw-monitor-hint",
        ):
            assert token in css, f"Expected CSS selector '{token}' in DAW theme"

    def test_realtime_stream_ui_wrapper_wet_dry_and_reset(self):
        """Verify process_stream_chunk_for_ui, Dry/Wet Mix, Bypass, and Reset flow."""
        sr = 48000
        t = np.linspace(0, 0.2, 9600, endpoint=False, dtype=np.float32)
        noisy_chunk = (0.35 * np.sin(2 * np.pi * 440.0 * t) + 0.15 * np.sin(2 * np.pi * 14000.0 * t)).astype(
            np.float32
        )

        # 1. Active WET processing (100% mix)
        out_wet, state, metrics, telem_html, vu_html, chain_html, badge_html = app.process_stream_chunk_for_ui(
            (sr, noisy_chunk),
            state=None,
            ui_metrics=None,
            engine_name="mock",
            stream_mode="wet",
            mix_pct=100,
        )
        assert out_wet is not None
        assert out_wet[0] == sr
        assert out_wet[1].shape == (9600,)
        assert metrics is not None and metrics["chunk_count"] == 1
        assert "● LIVE" in telem_html
        assert "daw-vu-bridge-card" in vu_html
        assert "AI WET · MIX 100%" in vu_html
        assert "ON-AIR // WET 100%" in badge_html
        assert "is-active" in chain_html

        # 2. Blended WET processing (50% mix) with int16 input
        int16_chunk = (noisy_chunk * 20000.0).astype(np.int16)
        out_blend, state, metrics, telem_html, vu_html, chain_html, badge_html = app.process_stream_chunk_for_ui(
            (sr, int16_chunk),
            state=state,
            ui_metrics=metrics,
            engine_name="mock",
            stream_mode="wet",
            mix_pct=50,
        )
        assert out_blend is not None
        assert out_blend[1].dtype == np.int16
        assert metrics["chunk_count"] == 2
        assert "ON-AIR // WET 50%" in badge_html

        # 3. DRY Bypass mode passes raw audio directly
        out_dry, state_after_dry, metrics, telem_html, vu_html, chain_html, badge_html = (
            app.process_stream_chunk_for_ui(
                (sr, noisy_chunk),
                state=state,
                ui_metrics=metrics,
                engine_name="mock",
                stream_mode="dry",
                mix_pct=100,
            )
        )
        assert out_dry is not None
        np.testing.assert_allclose(out_dry[1], noisy_chunk, atol=1e-5)
        assert state_after_dry is state
        assert "BYPASS // RAW MIC" in badge_html
        assert "BYPASS · RAW MIC" in vu_html
        assert "is-bypass" in chain_html

        # 4. Live controls change callback
        ctrl_telem, ctrl_vu, ctrl_chain, ctrl_badge = app.on_stream_controls_change("mock", "wet", 75, metrics)
        assert "MIX 75%" in ctrl_telem
        assert "MIX 75%" in ctrl_vu
        assert "MIX 75%" in ctrl_chain
        assert "WET 75%" in ctrl_badge

        # 5. Reset session for UI clears metrics & restores standby
        rst_state, rst_metrics, rst_telem, rst_vu, rst_chain, rst_badge = app.reset_stream_session_for_ui(
            engine_name="mock",
            stream_mode="wet",
            mix_pct=100,
        )
        assert rst_state is not None
        assert rst_metrics is None
        assert "bộ đệm streaming đã được đặt lại thành công" in rst_telem.lower()
        assert "HEADROOM IDLE" in rst_vu
        assert "STANDBY // MOCK" in rst_badge
        assert "STANDBY" in rst_chain

        # 6. None chunk returns safe standby
        none_out, _, _, _, _, _, none_badge = app.process_stream_chunk_for_ui(None, engine_name="mock")
        assert none_out is None
        assert "STANDBY // MOCK" in none_badge

    def test_live_stream_events_hide_progress_to_prevent_flicker(self):
        """Ensure all live streaming and stream-stage listeners hide progress overlays."""
        demo = app.create_app()
        cfg = demo.get_config_file()
        deps = cfg["dependencies"]

        stream_deps = [d for d in deps if any(ev == "stream" for _, ev in d.get("targets", []))]
        assert len(stream_deps) == 1
        assert stream_deps[0]["show_progress"] == "hidden"

        stream_stage_blocks = [
            b for b in demo.blocks.values()
            if "daw-stream-stage" in (getattr(b, "elem_classes", None) or [])
        ]
        assert len(stream_stage_blocks) == 1

        def _collect_descendant_ids(block) -> set:
            ids = {block._id}
            for child in getattr(block, "children", []) or []:
                ids.update(_collect_descendant_ids(child))
            return ids

        live_stage_ids = _collect_descendant_ids(stream_stage_blocks[0])
        live_monitor_ids = {
            b._id
            for b in demo.blocks.values()
            if b._id in live_stage_ids and isinstance(b, (gr.HTML, gr.Audio))
        }
        assert len(live_monitor_ids) >= 5  # badge, telemetry, vu_bridge, live_output, signal_chain

        for dep in deps:
            if set(dep.get("outputs", [])) & live_monitor_ids:
                assert dep["show_progress"] == "hidden", (
                    f"Dependency {dep.get('id')} targeting live stream monitor must use show_progress='hidden'"
                )

        process_btns = [
            b for b in demo.blocks.values()
            if isinstance(b, gr.Button) and b.value == "Khử Nhiễu Âm Thanh"
        ]
        assert len(process_btns) == 1
        process_btn_id = process_btns[0]._id
        process_deps = [
            d for d in deps if any(tid == process_btn_id and ev == "click" for tid, ev in d.get("targets", []))
        ]
        assert len(process_deps) == 1
        assert process_deps[0]["show_progress"] == "full"

        _, css = app.get_daw_theme()
        assert ".daw-stream-stage .html-container.pending" in css
        assert "opacity: 1 !important;" in css


class TestDynamicModelsDirDiscovery:
    """Verifies automatic scanning of models/ for new and deleted .py model files."""

    def test_default_sync_models_discovers_project_models_dir(self):
        """Default sync_models() scans <root>/models and registers dfnet_engine & mock_engine."""
        records = EngineRegistry.sync_models(interactive=False)
        assert "dfnet_engine.py" in records
        assert "mock_engine.py" in records
        info_dfnet = app.get_engine_info_html("dfnet2")
        assert "models/dfnet_engine.py" in info_dfnet
        info_mock = app.get_engine_info_html("mock")
        assert "models/mock_engine.py" in info_mock

    def test_sync_models_prompts_for_new_py_file_and_prunes_deleted(self, tmp_path):
        """
        1. When a new .py engine file is added to models/, sync_models(interactive=True)
           displays the .py filename and prompts the user for a display name.
        2. When that .py file is later deleted, sync_models removes the model
           from the registry and unregisters it from EngineRegistry.
        """
        import json

        fake_models = tmp_path / "models"
        fake_models.mkdir(parents=True, exist_ok=True)
        reg_file = fake_models / "models_registry.json"

        new_engine_py = fake_models / "spectral_gate_engine.py"
        new_engine_py.write_text(
            '''"""Spectral Gate Denoiser Module."""
import numpy as np
from src.engine_interface import AudioDenoiseEngine, EngineRegistry, FileProcessResult

@EngineRegistry.register("specgate", aliases=["sgate"])
class SpectralGateEngine(AudioDenoiseEngine):
    """Mô hình lọc cổng phổ tần số."""

    @property
    def name(self) -> str:
        return "specgate"

    def process_file(self, input_path: str, output_path: str) -> FileProcessResult:
        return FileProcessResult(status="success", output_path=output_path)

    def process_stream_chunk(self, chunk: np.ndarray, sample_rate: int = 48000, state=None):
        return chunk, state
''',
            encoding="utf-8",
        )

        prompts_seen = []
        outputs_seen = []

        def fake_input(prompt_str: str) -> str:
            prompts_seen.append(prompt_str)
            return "Spectral Gate Pro v2"

        try:
            records = EngineRegistry.sync_models(
                models_dir=fake_models,
                registry_file=reg_file,
                interactive=True,
                input_fn=fake_input,
                output_fn=outputs_seen.append,
            )

            # Verify prompt included the .py filename under models/
            assert len(prompts_seen) == 1
            assert "spectral_gate_engine.py" in prompts_seen[0]
            assert any("models/spectral_gate_engine.py" in line for line in outputs_seen)

            # Verify saved registry JSON
            assert reg_file.exists()
            saved_json = json.loads(reg_file.read_text(encoding="utf-8"))
            assert "spectral_gate_engine.py" in saved_json
            assert saved_json["spectral_gate_engine.py"]["display_name"] == "Spectral Gate Pro v2"
            assert saved_json["spectral_gate_engine.py"]["engine_id"] == "specgate"

            # Verify registered in EngineRegistry and UI choices
            assert "specgate" in EngineRegistry.list_available_engines()
            choices_dict = {val: label for label, val in app.get_engine_choices()}
            assert "specgate" in choices_dict
            assert choices_dict["specgate"] == "Spectral Gate Pro v2"

            info_html = app.get_engine_info_html("specgate")
            assert "Spectral Gate Pro v2" in info_html
            assert "models/spectral_gate_engine.py" in info_html

            # Running sync again without changes must NOT prompt again
            prompts_seen.clear()
            EngineRegistry.sync_models(
                models_dir=fake_models,
                registry_file=reg_file,
                interactive=True,
                input_fn=fake_input,
                output_fn=outputs_seen.append,
            )
            assert len(prompts_seen) == 0

            # Now delete the .py file and re-run sync_models
            new_engine_py.unlink()
            outputs_seen.clear()
            EngineRegistry.sync_models(
                models_dir=fake_models,
                registry_file=reg_file,
                interactive=True,
                input_fn=fake_input,
                output_fn=outputs_seen.append,
            )

            # Verify deleted from JSON and unregistered from EngineRegistry
            saved_after = json.loads(reg_file.read_text(encoding="utf-8"))
            assert "spectral_gate_engine.py" not in saved_after
            assert "specgate" not in EngineRegistry.list_available_engines()
            assert any(
                "Đã xoá model 'Spectral Gate Pro v2'" in line and "models/spectral_gate_engine.py" in line
                for line in outputs_seen
            )
        finally:
            EngineRegistry.clear()
