"""
tests/test_temp_cleanup.py - Unit and integration tests for stale temp file cleanup.

Verifies extended cleanup behavior before launch_app_with_webrtc() / demo.launch() in app.py:
1. Cleans clean_*.wav in voice_denoise_app_outputs, temp root (non-recursive),
   and Gradio cache (including pruning emptied hash subdirectories).
2. Cleans leftover ffmpeg_conv_*.wav and prep_*.wav files from interrupted runs.
3. Preserves unrelated files/subdirectories and handles missing directories safely.
4. Handles locked files (OSError / PermissionError) without crashing startup.
5. Respects GRADIO_TEMP_DIR when set and avoids recursive root scans.
6. Runs inside if __name__ == "__main__" strictly before launch_app_with_webrtc() / demo.launch().
"""

from __future__ import annotations

import ast
import logging
from pathlib import Path
import runpy
import tempfile

import gradio as gr
import pytest

import app

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"
SAMPLES_DIR = Path(__file__).resolve().parent / "samples"


class TestExtendedTempCleanup:
    """Verify cleanup_stale_temp_files across all targeted cache locations."""

    def test_cleans_all_extended_targets_and_preserves_unrelated_files(self, tmp_path: Path):
        # 1. voice_denoise_app_outputs
        outputs_dir = tmp_path / app.OUTPUT_CACHE_DIR_NAME
        outputs_dir.mkdir()
        (outputs_dir / "clean_aaa111222333.wav").write_bytes(b"wav1")
        (outputs_dir / "clean_bbb444555666.wav").write_bytes(b"wav2")
        keep_output = outputs_dir / "custom_keep.wav"
        keep_output.write_bytes(b"keep")

        # 2. temp_root (non-recursive) + unrelated subdir
        (tmp_path / "clean_stray_root.wav").write_bytes(b"stray")
        unrelated_dir = tmp_path / "unrelated_app"
        unrelated_dir.mkdir()
        unrelated_clean = unrelated_dir / "clean_other_app.wav"
        unrelated_clean.write_bytes(b"other_app")

        # 3. gradio cache (recursive + empty hash subdir pruning)
        gradio_dir = tmp_path / "gradio"
        hash_dir_empty_after = gradio_dir / "hash_only_clean"
        hash_dir_empty_after.mkdir(parents=True)
        (hash_dir_empty_after / "clean_cached_1.wav").write_bytes(b"cached1")

        hash_dir_mixed = gradio_dir / "hash_mixed"
        hash_dir_mixed.mkdir(parents=True)
        (hash_dir_mixed / "clean_cached_2.wav").write_bytes(b"cached2")
        gradio_input_copy = hash_dir_mixed / "user_upload.wav"
        gradio_input_copy.write_bytes(b"upload")

        # 4. ffmpeg_cache & prep_cache
        ffmpeg_dir = tmp_path / app.FFMPEG_CACHE_DIR_NAME
        ffmpeg_dir.mkdir()
        (ffmpeg_dir / "ffmpeg_conv_123456abcdef.wav").write_bytes(b"ff")

        prep_dir = tmp_path / app.PREP_CACHE_DIR_NAME
        prep_dir.mkdir()
        (prep_dir / "prep_abcdef123456.wav").write_bytes(b"prep")

        summary = app.cleanup_stale_temp_files(temp_root=tmp_path)

        assert summary == {
            "outputs": 2,
            "temp_root": 1,
            "gradio_cache": 2,
            "ffmpeg_cache": 1,
            "prep_cache": 1,
            "total": 7,
        }

        assert not (outputs_dir / "clean_aaa111222333.wav").exists()
        assert not (outputs_dir / "clean_bbb444555666.wav").exists()
        assert keep_output.exists()

        assert not (tmp_path / "clean_stray_root.wav").exists()
        assert unrelated_clean.exists()

        assert not hash_dir_empty_after.exists()
        assert not (hash_dir_mixed / "clean_cached_2.wav").exists()
        assert gradio_input_copy.exists()
        assert hash_dir_mixed.exists()

        assert not (ffmpeg_dir / "ffmpeg_conv_123456abcdef.wav").exists()
        assert not (prep_dir / "prep_abcdef123456.wav").exists()

    def test_handles_missing_directories_without_creating_them(self, tmp_path: Path):
        empty_root = tmp_path / "nonexistent_temp"
        summary = app.cleanup_stale_temp_files(temp_root=empty_root)

        assert summary == {
            "outputs": 0,
            "temp_root": 0,
            "gradio_cache": 0,
            "ffmpeg_cache": 0,
            "prep_cache": 0,
            "total": 0,
        }
        assert not empty_root.exists()

    def test_skips_directories_matching_glob_pattern(self, tmp_path: Path):
        outputs_dir = tmp_path / app.OUTPUT_CACHE_DIR_NAME
        outputs_dir.mkdir()
        dir_matching_glob = outputs_dir / "clean_dir.wav"
        dir_matching_glob.mkdir()
        (outputs_dir / "clean_real_file.wav").write_bytes(b"wav")

        summary = app.cleanup_stale_temp_files(temp_root=tmp_path)

        assert summary["outputs"] == 1
        assert summary["total"] == 1
        assert dir_matching_glob.exists() and dir_matching_glob.is_dir()

    def test_continues_gracefully_when_file_unlink_raises_oserror(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ):
        outputs_dir = tmp_path / app.OUTPUT_CACHE_DIR_NAME
        outputs_dir.mkdir()
        locked_file = outputs_dir / "clean_locked.wav"
        removable_file = outputs_dir / "clean_removable.wav"
        locked_file.write_bytes(b"locked")
        removable_file.write_bytes(b"free")

        orig_unlink = Path.unlink

        def fake_unlink(self: Path, missing_ok: bool = False) -> None:
            if self.name == "clean_locked.wav":
                raise PermissionError("File is locked by another process")
            orig_unlink(self, missing_ok=missing_ok)

        monkeypatch.setattr(Path, "unlink", fake_unlink)

        with caplog.at_level(logging.WARNING):
            summary = app.cleanup_stale_temp_files(temp_root=tmp_path)

        assert summary["outputs"] == 1
        assert summary["total"] == 1
        assert locked_file.exists()
        assert not removable_file.exists()
        assert "clean_locked.wav" in caplog.text

    def test_respects_gradio_temp_dir_env_and_guards_against_temp_root_overlap(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        temp_dir = tmp_path / "sys_temp"
        custom_gradio = tmp_path / "custom_gradio_cache"
        (custom_gradio / "sess1").mkdir(parents=True)
        (custom_gradio / "sess1" / "clean_env_cached.wav").write_bytes(b"wav")
        temp_dir.mkdir()

        monkeypatch.setattr(tempfile, "gettempdir", lambda: str(temp_dir))
        monkeypatch.setenv("GRADIO_TEMP_DIR", str(custom_gradio))

        summary = app.cleanup_stale_temp_files()
        assert summary["gradio_cache"] == 1
        assert summary["total"] == 1
        assert not (custom_gradio / "sess1").exists()

        # Edge case: if GRADIO_TEMP_DIR points directly to temp_root, avoid recursive walk of unrelated subdirs
        unrelated = temp_dir / "unrelated_nested"
        unrelated.mkdir()
        unrelated_file = unrelated / "clean_unrelated.wav"
        unrelated_file.write_bytes(b"keep")
        monkeypatch.setenv("GRADIO_TEMP_DIR", str(temp_dir))

        overlap_summary = app.cleanup_stale_temp_files()
        assert overlap_summary["gradio_cache"] == 0
        assert unrelated_file.exists()


class TestProcessAudioAndMainIntegration:
    """Verify integration with process_audio and execution before app launch."""

    def test_process_audio_output_is_removed_by_cleanup(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        sample_wav = SAMPLES_DIR / "sine_1000hz_48k_mono.wav"
        assert sample_wav.exists()

        monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))
        monkeypatch.delenv("GRADIO_TEMP_DIR", raising=False)

        out_path, _, _, _ = app.process_audio(str(sample_wav), engine_name="mock")
        out_file = Path(out_path)
        assert out_file.exists()
        assert out_file.parent == app.get_output_cache_dir()
        assert out_file.name.startswith("clean_") and out_file.suffix == ".wav"

        summary = app.cleanup_stale_temp_files()
        assert summary["outputs"] == 1
        assert summary["total"] == 1
        assert not out_file.exists()

    def test_ast_main_guard_calls_cleanup_before_demo_launch(self):
        tree = ast.parse(APP_PATH.read_text(encoding="utf-8"), filename=str(APP_PATH))

        main_if = None
        for node in tree.body:
            if isinstance(node, ast.If):
                test = node.test
                if (
                    isinstance(test, ast.Compare)
                    and isinstance(test.left, ast.Name)
                    and test.left.id == "__name__"
                    and len(test.comparators) == 1
                    and isinstance(test.comparators[0], ast.Constant)
                    and test.comparators[0].value == "__main__"
                ):
                    main_if = node
                    break

        assert main_if is not None, "Missing if __name__ == '__main__' guard in app.py"

        cleanup_line = None
        launch_line = None
        for subnode in ast.walk(main_if):
            if isinstance(subnode, ast.Call):
                if isinstance(subnode.func, ast.Name) and subnode.func.id == "cleanup_stale_temp_files":
                    cleanup_line = subnode.lineno
                elif (
                    (isinstance(subnode.func, ast.Name) and subnode.func.id == "launch_app_with_webrtc")
                    or (
                        isinstance(subnode.func, ast.Attribute)
                        and subnode.func.attr == "launch"
                        and isinstance(subnode.func.value, ast.Name)
                        and subnode.func.value.id == "demo"
                    )
                ):
                    launch_line = subnode.lineno

        assert cleanup_line is not None, "cleanup_stale_temp_files() must be called in __main__"
        assert launch_line is not None, "launch_app_with_webrtc() or demo.launch() must be called in __main__"
        assert cleanup_line < launch_line, (
            f"Expected cleanup_stale_temp_files() (line {cleanup_line}) before app launch (line {launch_line})"
        )

    def test_running_app_as_main_cleans_stale_files_before_launch(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ):
        outputs_dir = tmp_path / app.OUTPUT_CACHE_DIR_NAME
        outputs_dir.mkdir()
        stale_file = outputs_dir / "clean_stale999.wav"
        stale_file.write_bytes(b"stale")

        gradio_dir = tmp_path / "gradio" / "hash_abc"
        gradio_dir.mkdir(parents=True)
        stale_gradio = gradio_dir / "clean_stale999.wav"
        stale_gradio.write_bytes(b"stale_gradio")

        monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))
        monkeypatch.delenv("GRADIO_TEMP_DIR", raising=False)

        observed_during_launch = {}

        def record_launch(*args, **kwargs):
            observed_during_launch["stale_file_exists"] = stale_file.exists()
            observed_during_launch["stale_gradio_exists"] = stale_gradio.exists()
            observed_during_launch["called"] = True
            return None

        import src.engine_interface as engine_interface
        import src.webrtc_stream as webrtc_stream

        monkeypatch.setattr(
            engine_interface.EngineRegistry,
            "sync_models",
            classmethod(lambda cls, *args, **kwargs: {}),
        )
        monkeypatch.setattr(webrtc_stream, "launch_app_with_webrtc", record_launch)
        monkeypatch.setattr(gr.Blocks, "launch", record_launch)

        runpy.run_path(str(APP_PATH), run_name="__main__")

        assert observed_during_launch == {
            "stale_file_exists": False,
            "stale_gradio_exists": False,
            "called": True,
        }
        captured = capsys.readouterr()
        assert "[Cleanup]" in captured.out
