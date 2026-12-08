"""
tests/test_challenger_m1_2.py - Empirical Adversarial Challenge Suite.

Commissioned for challenger_m1_2:
1. Stream state continuity test (100 small chunks vs batch, max absolute error < 1e-5, click/pop audit).
2. Multi-threaded concurrency test (10 simultaneous Gradio users, state isolation, EngineRegistry race condition check).
3. State mutation resilience (corrupted and foreign state objects, graceful reset or descriptive exceptions).
"""

import concurrent.futures
import threading
import time
from typing import List, Tuple

import numpy as np
import pytest

from src.engine_interface import (
    AudioDenoiseEngine,
    EngineError,
    EngineNotFoundError,
    EngineRegistry,
    EngineValidationError,
    get_engine,
)
from models.mock_engine import MockDenoiseEngine, MockStreamState


# ==============================================================================
# CHALLENGE 1: STREAM STATE CONTINUITY & BOUNDARY CLICK AUDIT
# ==============================================================================

class TestChallengerStreamContinuity:
    """Empirical verification of streaming state continuity across 100+ chunks."""

    @pytest.fixture
    def engine(self) -> MockDenoiseEngine:
        return MockDenoiseEngine(mode="dsp")

    @pytest.fixture
    def complex_audio(self) -> Tuple[np.ndarray, int]:
        """Generate 2 seconds of multi-harmonic speech-like signal with Gaussian noise."""
        sr = 48000
        duration = 2.0
        t = np.linspace(0, duration, int(sr * duration), endpoint=False, dtype=np.float32)
        rng = np.random.default_rng(seed=42)
        # Multi-tone + noise
        signal = (
            0.4 * np.sin(2 * np.pi * 220 * t)
            + 0.3 * np.sin(2 * np.pi * 880 * t)
            + 0.15 * np.sin(2 * np.pi * 2500 * t)
            + 0.05 * np.sin(2 * np.pi * 6000 * t)
            + 0.1 * rng.standard_normal(len(t)).astype(np.float32)
        )
        signal = np.clip(signal, -0.95, 0.95).astype(np.float32)
        return signal, sr

    def test_challenge_stream_100_chunks_vs_batch_max_error(
        self, engine: MockDenoiseEngine, complex_audio: Tuple[np.ndarray, int]
    ) -> None:
        """
        Adversarial Test 1A:
        Process audio in exactly 100 small chunks with state passing vs single batch.
        Verify max absolute error |y_stream - y_batch| < 1e-5.
        """
        signal, sr = complex_audio
        # 1. Batch processing
        y_batch = engine._filter_batch(signal, sr)
        y_batch = np.clip(y_batch, -1.0, 1.0).astype(np.float32)

        # 2. Stream 100 chunks
        chunks = np.array_split(signal, 100)
        assert len(chunks) == 100, f"Expected 100 chunks, got {len(chunks)}"

        streamed_chunks: List[np.ndarray] = []
        state = None
        for chunk in chunks:
            cleaned_chunk, state = engine.process_stream_chunk(chunk, sr, state)
            streamed_chunks.append(cleaned_chunk)

        y_stream = np.concatenate(streamed_chunks)

        # 3. Compute error metrics
        assert len(y_stream) == len(y_batch), "Streamed length does not match batch length"
        abs_diff = np.abs(y_stream - y_batch)
        max_abs_error = float(np.max(abs_diff))
        mean_abs_error = float(np.mean(abs_diff))

        print(f"\n[Adversarial 1A] Max Absolute Error: {max_abs_error:.12e}")
        print(f"[Adversarial 1A] Mean Absolute Error: {mean_abs_error:.12e}")

        # Strict requirement: error must be strictly below 1e-5
        assert max_abs_error < 1e-5, f"Max error {max_abs_error} exceeds 1e-5 threshold"

    def test_challenge_boundary_click_and_pop_artifacts(
        self, engine: MockDenoiseEngine, complex_audio: Tuple[np.ndarray, int]
    ) -> None:
        """
        Adversarial Test 1B:
        Inspect waveform 1st derivatives at all 99 chunk boundaries.
        Verify that stateful streaming introduces ZERO artificial boundary jumps
        compared to ground-truth batch filtering, whereas stateless processing creates clicks.
        """
        signal, sr = complex_audio
        y_batch = engine._filter_batch(signal, sr)

        chunks = np.array_split(signal, 100)
        boundary_indices = np.cumsum([len(c) for c in chunks])[:-1]

        # 1. Stateful stream
        state = None
        streamed_stateful = []
        for c in chunks:
            out, state = engine.process_stream_chunk(c, sr, state)
            streamed_stateful.append(out)
        y_stateful = np.concatenate(streamed_stateful)

        # 2. Stateless stream (intentional defect for contrast)
        streamed_stateless = []
        for c in chunks:
            out, _ = engine.process_stream_chunk(c, sr, None)
            streamed_stateless.append(out)
        y_stateless = np.concatenate(streamed_stateless)

        # 3. Compute boundary derivative jumps
        batch_jumps = np.array([abs(y_batch[idx] - y_batch[idx - 1]) for idx in boundary_indices])
        stateful_jumps = np.array([abs(y_stateful[idx] - y_stateful[idx - 1]) for idx in boundary_indices])
        stateless_jumps = np.array([abs(y_stateless[idx] - y_stateless[idx - 1]) for idx in boundary_indices])

        # Stateful must match batch jumps perfectly (|stateful_jump - batch_jump| < 1e-5)
        boundary_jump_discrepancy = np.max(np.abs(stateful_jumps - batch_jumps))
        print(f"\n[Adversarial 1B] Max Boundary Jump Discrepancy vs Batch: {boundary_jump_discrepancy:.12e}")
        assert boundary_jump_discrepancy < 1e-5

        # Confirm that stateless chunking DOES exhibit audible clicks
        stateless_click_magnitude = np.max(np.abs(stateless_jumps - batch_jumps))
        print(f"[Adversarial 1B] Stateless Artifact Click Magnitude: {stateless_click_magnitude:.6f}")
        assert stateless_click_magnitude > 0.05, "Stateless processing should manifest click artifacts"

    def test_challenge_irregular_and_micro_chunk_continuity(
        self, engine: MockDenoiseEngine
    ) -> None:
        """
        Adversarial Test 1C:
        Stress test continuity with 150 randomized micro-chunk sizes (from 16 to 1024 samples).
        """
        sr = 48000
        rng = np.random.default_rng(seed=123)
        chunk_sizes = rng.integers(16, 1024, size=150)
        total_samples = int(np.sum(chunk_sizes))
        t = np.linspace(0, total_samples / sr, total_samples, endpoint=False, dtype=np.float32)
        signal = 0.7 * np.sin(2 * np.pi * 500 * t) + 0.2 * np.cos(2 * np.pi * 1800 * t)

        y_batch = engine._filter_batch(signal, sr)

        y_stream_list = []
        state = None
        offset = 0
        for sz in chunk_sizes:
            chunk = signal[offset : offset + sz]
            offset += sz
            out, state = engine.process_stream_chunk(chunk, sr, state)
            y_stream_list.append(out)

        y_stream = np.concatenate(y_stream_list)
        max_err = float(np.max(np.abs(y_stream - y_batch)))
        print(f"\n[Adversarial 1C] Irregular Micro-Chunk Max Error: {max_err:.12e}")
        assert max_err < 1e-5


# ==============================================================================
# CHALLENGE 2: MULTI-THREADED CONCURRENCY & REGISTRY INTEGRITY
# ==============================================================================

class TestChallengerMultiThreadedConcurrency:
    """Adversarial stress-testing of parallel Gradio user streaming and engine registry."""

    def test_challenge_10_simultaneous_gradio_users_streaming(self) -> None:
        """
        Adversarial Test 2A:
        Simulate 10 simultaneous Gradio users requesting get_engine('mock')
        and streaming independent audio streams concurrently in separate threads.
        Verify:
        - States are 100% isolated.
        - Zero cross-talk between user streams.
        - Each user's max absolute error is < 1e-5.
        """
        num_users = 10
        num_chunks_per_user = 60
        chunk_size = 480  # 10ms at 48kHz
        sr = 48000

        def simulate_user(user_id: int) -> Tuple[int, float, int]:
            # Generate unique frequency per user
            freq = 150.0 * (user_id + 1)
            total_samples = num_chunks_per_user * chunk_size
            t = np.linspace(0, total_samples / sr, total_samples, endpoint=False, dtype=np.float32)
            sig = (0.5 + 0.04 * user_id) * np.sin(2 * np.pi * freq * t)

            # Retrieve engine via factory
            engine = get_engine("mock")

            # Reference batch output for this user's unique signal
            y_batch_expected = engine._filter_batch(sig, sr)
            y_batch_expected = np.clip(y_batch_expected, -1.0, 1.0).astype(np.float32)

            chunks = [sig[i * chunk_size : (i + 1) * chunk_size] for i in range(num_chunks_per_user)]
            streamed = []
            state = None

            for c in chunks:
                out, state = engine.process_stream_chunk(c, sr, state)
                streamed.append(out)
                # Introduce small random sleep to maximize thread interleaving
                time.sleep(0.0001)

            y_stream = np.concatenate(streamed)
            max_err = float(np.max(np.abs(y_stream - y_batch_expected)))
            return user_id, max_err, id(engine)

        with concurrent.futures.ThreadPoolExecutor(max_workers=num_users) as executor:
            futures = [executor.submit(simulate_user, i) for i in range(num_users)]
            results = [f.result() for f in futures]

        for uid, err, eng_id in results:
            print(f"[Adversarial 2A] User {uid:02d} (eng_id={eng_id}): max_err = {err:.12e}")
            assert err < 1e-5, f"User {uid} stream corrupted! Error: {err}"

    def test_challenge_engine_registry_race_condition(self) -> None:
        """
        Adversarial Test 2B:
        High-contention stress test of EngineRegistry across 20 threads:
        10 threads reading/fetching engines while 10 threads register/unregister classes.
        Verify zero race conditions, deadlocks, or uncaught exceptions.
        """
        errors: List[Exception] = []

        def reader_task() -> None:
            for _ in range(80):
                try:
                    eng = EngineRegistry.get_engine("mock")
                    assert eng is not None
                    cls_ = EngineRegistry.get_engine_class("mock")
                    assert cls_ is not None
                    avail = EngineRegistry.list_available_engines()
                    assert "mock" in avail
                except Exception as exc:
                    errors.append(exc)

        def writer_task(worker_id: int) -> None:
            name = f"dyn_stress_{worker_id}"

            class DummyStressEngine(AudioDenoiseEngine):
                @property
                def name(self) -> str:
                    return name

                def process_file(self, i: str, o: str):
                    return {}

                def process_stream_chunk(self, c, sr, s=None):
                    return c, s

            for _ in range(40):
                try:
                    EngineRegistry.register_class(name, DummyStressEngine, force=True)
                    avail = EngineRegistry.list_available_engines()
                    _ = EngineRegistry.get_engine_class(name)
                    EngineRegistry.unregister(name)
                except Exception as exc:
                    errors.append(exc)

        with concurrent.futures.ThreadPoolExecutor(max_workers=20) as executor:
            readers = [executor.submit(reader_task) for _ in range(10)]
            writers = [executor.submit(writer_task, i) for i in range(10)]
            concurrent.futures.wait(readers + writers)

        print(f"\n[Adversarial 2B] Concurrent Registry Errors: {len(errors)}")
        assert len(errors) == 0, f"Registry race condition detected: {errors[:3]}"


# ==============================================================================
# CHALLENGE 3: STATE MUTATION RESILIENCE & INPUT CORRUPTION
# ==============================================================================

class TestChallengerStateMutationResilience:
    """Empirical verification of resilience against foreign and corrupted state objects."""

    @pytest.fixture
    def engine(self) -> MockDenoiseEngine:
        return MockDenoiseEngine(mode="dsp")

    @pytest.fixture
    def nominal_chunk(self) -> np.ndarray:
        return np.sin(np.linspace(0, 0.1, 480, dtype=np.float32))

    @pytest.mark.parametrize(
        "foreign_state",
        [
            None,
            "corrupted_string_state",
            123456,
            {"filter_state": [1, 2, 3]},
            [1, 2, 3, 4],
            (1, 2),
            object(),
        ],
    )
    def test_challenge_foreign_state_gracefully_resets(
        self, engine: MockDenoiseEngine, nominal_chunk: np.ndarray, foreign_state: object
    ) -> None:
        """
        Adversarial Test 3A:
        Passing any foreign or uninitialized state into process_stream_chunk
        MUST gracefully reset to a valid MockStreamState without crashing.
        """
        out_chunk, new_state = engine.process_stream_chunk(nominal_chunk, 48000, foreign_state)

        assert isinstance(out_chunk, np.ndarray)
        assert out_chunk.shape == nominal_chunk.shape
        assert out_chunk.dtype == np.float32
        assert isinstance(new_state, MockStreamState)
        assert new_state.chunk_count == 1
        assert new_state.filter_state is not None
        assert not np.isnan(out_chunk).any()

    def test_challenge_corrupted_stream_state_subfields(
        self, engine: MockDenoiseEngine, nominal_chunk: np.ndarray
    ) -> None:
        """
        Adversarial Test 3B:
        Test state objects where internal attributes are intentionally mutated or malformed.
        Verify that either:
        - The engine handles it and resets/normalizes, OR
        - It raises a descriptive exception (ValueError) without crashing the process.
        """
        # 1. State with filter_state set to None -> engine auto-initializes zi to zeros
        st_none_zi = MockStreamState(filter_state=None)
        out1, st1 = engine.process_stream_chunk(nominal_chunk, 48000, st_none_zi)
        assert isinstance(out1, np.ndarray) and out1.shape == nominal_chunk.shape

        # 2. State with wrong filter_state dimensions -> raises descriptive ValueError
        st_wrong_shape = MockStreamState(filter_state=np.zeros((1, 1), dtype=np.float32))
        with pytest.raises(ValueError) as excinfo:
            engine.process_stream_chunk(nominal_chunk, 48000, st_wrong_shape)
        assert "zi" in str(excinfo.value).lower() or "shape" in str(excinfo.value).lower()

        # 3. State with corrupted sos matrix -> raises descriptive ValueError
        st_wrong_sos = MockStreamState(sos=np.zeros((2, 2)))
        with pytest.raises(ValueError) as excinfo:
            engine.process_stream_chunk(nominal_chunk, 48000, st_wrong_sos)
        assert "sos" in str(excinfo.value).lower()

        # 4. State with sample_rate mismatch -> engine auto-resets SOS and zi
        st_mismatch_sr = MockStreamState(sample_rate=16000)
        out4, st4 = engine.process_stream_chunk(nominal_chunk, 48000, st_mismatch_sr)
        assert st4.sample_rate == 48000
        assert st4.filter_state.shape == (st4.sos.shape[0], 2)

    def test_challenge_malformed_chunk_inputs(
        self, engine: MockDenoiseEngine
    ) -> None:
        """
        Adversarial Test 3C:
        Test passing None, empty, extreme, and integer audio chunks.
        """
        # None chunk must raise EngineValidationError
        with pytest.raises(EngineValidationError):
            engine.process_stream_chunk(None, 48000, None)

        # Empty chunk must return empty array without crashing
        empty_chunk = np.array([], dtype=np.float32)
        out_empty, st_empty = engine.process_stream_chunk(empty_chunk, 48000, None)
        assert len(out_empty) == 0

        # Giant amplitude must be clipped safely into [-1.0, 1.0]
        huge_chunk = np.full(480, 1e6, dtype=np.float32)
        out_huge, _ = engine.process_stream_chunk(huge_chunk, 48000, None)
        assert np.max(out_huge) <= 1.0
        assert np.min(out_huge) >= -1.0
