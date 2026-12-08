"""
Contract and Integration Tests for Audio Denoising Engine Interface & Registry.

Coverage:
- Tier 1: Core Feature Coverage (AudioDenoiseEngine ABC, EngineRegistry factory,
          1-line config switch, DTO mapping/tuple interop, metadata).
- Tier 2: Boundary & Corner Cases (unregistered engines, empty strings, case-insensitivity,
          alias lookups, abstract method enforcement, exception hierarchy).
- Tier 3: Pairwise Combinations (caching flags, multi-engine registration isolation).
- Tier 4: Real-World Scenarios (concurrent multi-threaded get_engine access, context manager lifecycle).
"""

import os
import threading
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pytest

try:
    from src.engine_interface import (
        AudioDenoiseEngine,
        EngineRegistry,
        get_engine,
        EngineError,
        EngineNotFoundError,
        EngineInitializationError,
        EngineProcessingError,
        EngineValidationError,
        FileProcessResult,
        StreamChunkResult,
        EngineMetadata,
    )
    SRC_AVAILABLE = True
except ImportError:
    SRC_AVAILABLE = False


# Concrete dummy engine implementation for interface contract testing
if SRC_AVAILABLE:
    class ConcreteDummyEngine(AudioDenoiseEngine):
        """Minimal concrete engine for contract verification."""

        def __init__(self, sample_rate: int = 48000, **kwargs):
            super().__init__(**kwargs)
            self._sr = sample_rate
            self.file_process_calls = 0
            self.stream_chunk_calls = 0

        @property
        def name(self) -> str:
            return "dummy_test"

        @property
        def description(self) -> str:
            return "Concrete test dummy engine."

        def process_file(self, input_path: str, output_path: str) -> FileProcessResult:
            self.file_process_calls += 1
            if not os.path.exists(input_path):
                raise FileNotFoundError(f"Input file not found: {input_path}")
            # Simulate output creation
            os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
            with open(output_path, "wb") as f:
                f.write(b"RIFF dummy wav data")
            return FileProcessResult(
                status="success",
                output_path=output_path,
                metrics={
                    "elapsed_seconds": 0.05,
                    "audio_duration_seconds": 3.0,
                    "rtf": 0.017,
                    "sample_rate": self._sr,
                    "channels": 1,
                    "num_chunks": 1,
                },
                message="Denoising simulated successfully",
            )

        def process_stream_chunk(
            self,
            chunk: np.ndarray,
            sample_rate: int,
            state: Optional[Any] = None,
        ) -> Tuple[np.ndarray, Any]:
            self.stream_chunk_calls += 1
            if chunk.size == 0:
                raise EngineValidationError("Chunk cannot be empty", engine_name=self.name)
            current_count = 0 if state is None else state.get("count", 0)
            new_state = {"count": current_count + 1, "last_size": len(chunk)}
            # Return same chunk as pass-through
            return chunk.astype(np.float32), new_state


@pytest.mark.skipif(not SRC_AVAILABLE, reason="src.engine_interface not yet implemented (TDD pending implementation)")
class TestTier1EngineInterfaceContract:
    """Tier 1: Core Feature Coverage for Engine Interface & Registry."""

    def test_tier1_abc_cannot_be_instantiated_directly(self):
        """AudioDenoiseEngine ABC must not be instantiable without abstract methods."""
        with pytest.raises(TypeError) as excinfo:
            AudioDenoiseEngine()
        assert "Can't instantiate abstract class" in str(excinfo.value) or "abstract methods" in str(excinfo.value)

    def test_tier1_concrete_engine_implementation(self, tmp_path):
        """A complete concrete subclass must instantiate and fulfill contracts."""
        engine = ConcreteDummyEngine()
        assert engine.name == "dummy_test"
        assert engine.description == "Concrete test dummy engine."
        assert 48000 in engine.supported_sample_rates

        # Test process_file contract
        dummy_in = tmp_path / "dummy_in.wav"
        dummy_in.write_bytes(b"dummy audio header")
        dummy_out = tmp_path / "dummy_out.wav"

        result = engine.process_file(str(dummy_in), str(dummy_out))
        assert result["status"] == "success"
        assert result["output_path"] == str(dummy_out)
        assert os.path.exists(dummy_out)
        assert result["metrics"]["rtf"] == 0.017

        # Test process_stream_chunk contract
        chunk = np.zeros(1920, dtype=np.float32)
        out_chunk, state = engine.process_stream_chunk(chunk, 48000, state=None)
        assert isinstance(out_chunk, np.ndarray)
        assert len(out_chunk) == 1920
        assert state["count"] == 1

    def test_tier1_engine_registry_decorator_registration(self):
        """Registering an engine via @EngineRegistry.register decorator works."""
        @EngineRegistry.register("test_decorator_engine")
        class RegisteredDummy(ConcreteDummyEngine):
            @property
            def name(self) -> str:
                return "test_decorator_engine"

        assert "test_decorator_engine" in EngineRegistry.list_available_engines()
        engine = EngineRegistry.get_engine("test_decorator_engine", cache_instance=False)
        assert isinstance(engine, RegisteredDummy)
        assert engine.name == "test_decorator_engine"

    def test_tier1_engine_registry_factory_retrieval(self):
        """EngineRegistry.get_engine retrieves registered classes."""
        EngineRegistry.register("direct_key")(ConcreteDummyEngine)
        engine1 = EngineRegistry.get_engine("direct_key", cache_instance=True)
        engine2 = EngineRegistry.get_engine("direct_key", cache_instance=True)
        assert engine1 is engine2  # Cached singleton

    def test_tier1_engine_registry_list_available(self):
        """list_available_engines returns a sorted list of registered keys."""
        engines = EngineRegistry.list_available_engines()
        assert isinstance(engines, list)
        assert len(engines) > 0

    def test_tier1_one_line_config_env_switch(self, monkeypatch):
        """get_engine() without arguments switches engine via DENOISE_ENGINE env var."""
        @EngineRegistry.register("env_switched_engine")
        class EnvEngine(ConcreteDummyEngine):
            @property
            def name(self) -> str:
                return "env_switched_engine"

        monkeypatch.setenv("DENOISE_ENGINE", "env_switched_engine")
        engine = get_engine(cache_instance=False)
        assert engine.name == "env_switched_engine"

    def test_tier1_file_process_result_dto_mapping(self):
        """FileProcessResult supports both attribute and dictionary access."""
        metrics = {"elapsed_seconds": 1.2, "audio_duration_seconds": 4.0, "rtf": 0.3}
        res = FileProcessResult(
            status="success",
            output_path="/tmp/out.wav",
            metrics=metrics,
            message="OK",
        )
        assert res.status == "success"
        assert res.output_path == "/tmp/out.wav"
        assert res["status"] == "success"
        assert res["output_path"] == "/tmp/out.wav"
        assert res["metrics"]["rtf"] == 0.3
        d = res.to_dict()
        assert isinstance(d, dict)
        assert d["output_path"] == "/tmp/out.wav"

    def test_tier1_stream_chunk_result_dto_tuple(self):
        """StreamChunkResult supports attribute access and .to_tuple() contract."""
        arr = np.ones(960, dtype=np.float32)
        res = StreamChunkResult(
            chunk=arr,
            sample_rate=48000,
            state={"buffer": 1},
            latency_ms=4.5,
        )
        assert res.sample_rate == 48000
        assert res.latency_ms == 4.5
        tup_chunk, tup_state = res.to_tuple()
        assert np.array_equal(tup_chunk, arr)
        assert tup_state == {"buffer": 1}


@pytest.mark.skipif(not SRC_AVAILABLE, reason="src.engine_interface not yet implemented (TDD pending implementation)")
class TestTier2BoundaryAndCornerCases:
    """Tier 2: Boundary and Corner Cases for Engine Interface & Registry."""

    def test_tier2_unregistered_engine_raises_not_found(self):
        """Requesting an unregistered engine name raises EngineNotFoundError."""
        with pytest.raises(EngineNotFoundError) as excinfo:
            EngineRegistry.get_engine("definitely_non_existent_engine_key_12345")
        assert "not found" in str(excinfo.value).lower()

    def test_tier2_case_insensitive_engine_lookup(self):
        """Registry lookup must be case-insensitive (e.g. 'DUMMY', 'Dummy', 'dummy')."""
        EngineRegistry.register("case_test")(ConcreteDummyEngine)
        e1 = EngineRegistry.get_engine("CASE_TEST", cache_instance=False)
        e2 = EngineRegistry.get_engine("Case_Test", cache_instance=False)
        e3 = EngineRegistry.get_engine("case_test", cache_instance=False)
        assert e1.name == e2.name == e3.name == "dummy_test"

    def test_tier2_alias_lookup(self):
        """Looking up an engine via registered alias succeeds."""
        EngineRegistry.register("primary_engine", aliases=["alias_engine_1", "alias_engine_2"])(ConcreteDummyEngine)
        e1 = EngineRegistry.get_engine("primary_engine", cache_instance=False)
        e2 = EngineRegistry.get_engine("alias_engine_1", cache_instance=False)
        e3 = EngineRegistry.get_engine("alias_engine_2", cache_instance=False)
        assert e1.name == e2.name == e3.name

    def test_tier2_empty_or_whitespace_engine_name(self):
        """Empty or whitespace-only engine name raises EngineNotFoundError."""
        with pytest.raises((EngineNotFoundError, ValueError)):
            EngineRegistry.get_engine("   ")

    def test_tier2_subclass_missing_stream_chunk_raises(self):
        """Subclass missing process_stream_chunk cannot be instantiated."""
        class IncompleteEngine1(AudioDenoiseEngine):
            @property
            def name(self) -> str:
                return "incomplete1"

            def process_file(self, input_path: str, output_path: str) -> FileProcessResult:
                return FileProcessResult()

        with pytest.raises(TypeError):
            IncompleteEngine1()

    def test_tier2_subclass_missing_name_property_raises(self):
        """Subclass missing abstract name property cannot be instantiated."""
        class IncompleteEngine2(AudioDenoiseEngine):
            def process_file(self, input_path: str, output_path: str) -> FileProcessResult:
                return FileProcessResult()

            def process_stream_chunk(self, chunk: np.ndarray, sample_rate: int, state: Any = None):
                return chunk, state

        with pytest.raises(TypeError):
            IncompleteEngine2()

    def test_tier2_exception_hierarchy_inheritance(self):
        """All specialized engine exceptions must inherit from EngineError."""
        assert issubclass(EngineNotFoundError, EngineError)
        assert issubclass(EngineInitializationError, EngineError)
        assert issubclass(EngineProcessingError, EngineError)
        assert issubclass(EngineValidationError, EngineError)

        # EngineNotFoundError should also inherit from KeyError for mapping semantics
        assert issubclass(EngineNotFoundError, KeyError)
        # EngineValidationError should inherit from ValueError
        assert issubclass(EngineValidationError, ValueError)


@pytest.mark.skipif(not SRC_AVAILABLE, reason="src.engine_interface not yet implemented (TDD pending implementation)")
class TestTier3PairwiseCombinations:
    """Tier 3: Pairwise Combinations for Registry Configuration & Instantiation."""

    @pytest.mark.parametrize("cache_flag", [True, False])
    @pytest.mark.parametrize("engine_key", ["dummy_key_a", "dummy_key_b"])
    def test_tier3_cache_flag_and_key_combinations(self, cache_flag, engine_key):
        """Test matrix of cache_instance combinations across multiple registered engines."""
        EngineRegistry.register(engine_key)(ConcreteDummyEngine)
        inst1 = EngineRegistry.get_engine(engine_key, cache_instance=cache_flag)
        inst2 = EngineRegistry.get_engine(engine_key, cache_instance=cache_flag)

        if cache_flag:
            assert inst1 is inst2
        else:
            assert inst1 is not inst2


@pytest.mark.skipif(not SRC_AVAILABLE, reason="src.engine_interface not yet implemented (TDD pending implementation)")
class TestTier4RealWorldScenarios:
    """Tier 4: Real-World Scenarios (Concurrency, Context Management)."""

    def test_tier4_concurrent_multithreaded_get_engine(self):
        """Verify thread-safe engine retrieval under 10 concurrent threads."""
        EngineRegistry.register("concurrent_engine")(ConcreteDummyEngine)
        results = [None] * 10
        exceptions = []

        def worker(idx: int):
            try:
                results[idx] = EngineRegistry.get_engine("concurrent_engine", cache_instance=True)
            except Exception as e:
                exceptions.append(e)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(exceptions) == 0
        first_inst = results[0]
        assert all(res is first_inst for res in results)

    def test_tier4_context_manager_lifecycle(self):
        """Engines used as context managers must enter, initialize, and exit cleanly."""
        engine = ConcreteDummyEngine()
        with engine as e:
            assert e is engine
            assert e.is_initialized
