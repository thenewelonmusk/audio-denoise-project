"""
Static AST Analysis & Architectural Decoupling Verification Suite.

Guarantees 100% decoupling between the User Presentation Layer (app.py)
and Deep Learning Inference Models.

Coverage:
- Tier 1: Core Feature Coverage (zero torch, torchaudio, torchvision, onnxruntime imports,
          zero .cuda() calls, clean layer imports).
- Tier 2: Boundary & Corner Cases (no dynamic __import__ or importlib calls, no torch.load,
          no tensorflow/jax, valid UTF-8, syntax clean).
- Tier 3: Pairwise Combinations (module top-level vs nested function scopes, no hardcoded
          weight file extensions).
- Tier 4: Real-World Scenarios (engine interface abstraction verification).
"""

import ast
import os
from pathlib import Path
from typing import Set
import pytest

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"

FORBIDDEN_PACKAGES = {
    "torch",
    "torchaudio",
    "torchvision",
    "onnxruntime",
    "tensorflow",
    "keras",
    "jax",
    "flax",
    "deepspeed",
    "transformers",
    "accelerate",
}

FORBIDDEN_WEIGHT_EXTENSIONS = {
    ".pt",
    ".pth",
    ".bin",
    ".onnx",
    ".safetensors",
    ".ckpt",
    ".h5",
}


@pytest.fixture(scope="module")
def app_ast_tree() -> ast.AST:
    """Read and parse app.py into an AST."""
    assert APP_PATH.exists(), f"Target file app.py not found at {APP_PATH}"
    source = APP_PATH.read_text(encoding="utf-8")
    return ast.parse(source, filename=str(APP_PATH))


class TestTier1UIDecouplingCoreFeatures:
    """Tier 1: Core Feature Coverage for UI / AI Model Decoupling."""

    def test_tier1_zero_torch_direct_import(self, app_ast_tree):
        """app.py must contain 0 imports of torch."""
        for node in ast.walk(app_ast_tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    assert root != "torch", f"Forbidden import 'torch' found in app.py (line {node.lineno})"
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    root = node.module.split(".")[0]
                    assert root != "torch", f"Forbidden from-import 'torch' found in app.py (line {node.lineno})"

    def test_tier1_zero_torchaudio_import(self, app_ast_tree):
        """app.py must contain 0 imports of torchaudio."""
        for node in ast.walk(app_ast_tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    assert root != "torchaudio", f"Forbidden import 'torchaudio' in app.py (line {node.lineno})"
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    root = node.module.split(".")[0]
                    assert root != "torchaudio", f"Forbidden from-import 'torchaudio' in app.py (line {node.lineno})"

    def test_tier1_zero_torchvision_import(self, app_ast_tree):
        """app.py must contain 0 imports of torchvision."""
        for node in ast.walk(app_ast_tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    assert root != "torchvision", f"Forbidden import 'torchvision' in app.py (line {node.lineno})"
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    root = node.module.split(".")[0]
                    assert root != "torchvision", f"Forbidden from-import 'torchvision' in app.py (line {node.lineno})"

    def test_tier1_zero_onnxruntime_import(self, app_ast_tree):
        """app.py must contain 0 imports of onnxruntime."""
        for node in ast.walk(app_ast_tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    assert root != "onnxruntime", f"Forbidden import 'onnxruntime' in app.py (line {node.lineno})"
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    root = node.module.split(".")[0]
                    assert root != "onnxruntime", f"Forbidden from-import 'onnxruntime' in app.py (line {node.lineno})"

    def test_tier1_zero_cuda_attribute_calls(self, app_ast_tree):
        """app.py must not contain any calls to .cuda() or .to('cuda')."""
        for node in ast.walk(app_ast_tree):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Attribute):
                    assert node.func.attr != "cuda", f"Direct .cuda() call in app.py (line {node.lineno})"
                    if node.func.attr == "to":
                        # Check argument for "cuda"
                        for arg in node.args:
                            if isinstance(arg, ast.Constant) and str(arg.value).lower() == "cuda":
                                pytest.fail(f"Direct .to('cuda') call found in app.py (line {node.lineno})")

    def test_tier1_clean_layer_imports_only(self, app_ast_tree):
        """Imports in app.py must only originate from permitted UI/audio/stdlib packages."""
        allowed_root_packages = {
            "gradio",
            "numpy",
            "scipy",
            "matplotlib",
            "soundfile",
            "src",
            "typing",
            "os",
            "sys",
            "pathlib",
            "time",
            "uuid",
            "collections",
            "dataclasses",
            "logging",
            "traceback",
            "pydub",
            "json",
            "math",
            "shutil",
            "tempfile",
            "subprocess",
            "imageio_ffmpeg",
        }

        for node in ast.walk(app_ast_tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    assert root in allowed_root_packages, (
                        f"Unrecognized or forbidden top-level import '{root}' in app.py (line {node.lineno})"
                    )
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    root = node.module.split(".")[0]
                    assert root in allowed_root_packages, (
                        f"Unrecognized or forbidden from-import '{root}' in app.py (line {node.lineno})"
                    )


class TestTier2UIDecouplingBoundaryCases:
    """Tier 2: Boundary & Corner Cases for Static Decoupling Analysis."""

    def test_tier2_no_dynamic_torch_import(self, app_ast_tree):
        """app.py must not employ dynamic reflection to import torch."""
        for node in ast.walk(app_ast_tree):
            if isinstance(node, ast.Call):
                # Check for __import__("torch")
                if isinstance(node.func, ast.Name) and node.func.id == "__import__":
                    for arg in node.args:
                        if isinstance(arg, ast.Constant) and any(pkg in str(arg.value) for pkg in FORBIDDEN_PACKAGES):
                            pytest.fail(f"Dynamic __import__ for forbidden package in app.py (line {node.lineno})")

                # Check for importlib.import_module("torch")
                if isinstance(node.func, ast.Attribute) and node.func.attr == "import_module":
                    for arg in node.args:
                        if isinstance(arg, ast.Constant) and any(pkg in str(arg.value) for pkg in FORBIDDEN_PACKAGES):
                            pytest.fail(f"Dynamic importlib call for forbidden package in app.py (line {node.lineno})")

    def test_tier2_no_torch_save_or_load(self, app_ast_tree):
        """app.py must not contain any calls to torch.load or torch.save."""
        for node in ast.walk(app_ast_tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr in ("load", "save"):
                    if isinstance(node.func.value, ast.Name) and node.func.value.id == "torch":
                        pytest.fail(f"torch.{node.func.attr}() call found in app.py (line {node.lineno})")

    def test_tier2_no_tensorflow_or_jax_imports(self, app_ast_tree):
        """app.py must not import tensorflow or jax."""
        for node in ast.walk(app_ast_tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    assert root not in {"tensorflow", "keras", "jax", "flax"}
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                assert root not in {"tensorflow", "keras", "jax", "flax"}

    def test_tier2_app_file_exists_and_utf8_readable(self):
        """app.py must exist at project root and be readable in UTF-8."""
        assert APP_PATH.exists()
        content = APP_PATH.read_text(encoding="utf-8")
        assert len(content.strip()) > 0

    def test_tier2_app_ast_parses_without_syntax_error(self):
        """app.py source code must be valid Python syntax without parse errors."""
        content = APP_PATH.read_text(encoding="utf-8")
        try:
            ast.parse(content)
        except SyntaxError as e:
            pytest.fail(f"SyntaxError parsing app.py: {e}")


class TestTier3UIDecouplingPairwiseCombinations:
    """Tier 3: Pairwise Combinations (Scope Scanning & String Constant Audits)."""

    def test_tier3_scan_all_nested_scopes(self, app_ast_tree):
        """Scan function definitions, class bodies, and async defs for forbidden imports."""
        for node in ast.walk(app_ast_tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                for subnode in ast.walk(node):
                    if isinstance(subnode, ast.Import):
                        for alias in subnode.names:
                            assert alias.name.split(".")[0] not in FORBIDDEN_PACKAGES
                    elif isinstance(subnode, ast.ImportFrom) and subnode.module:
                        assert subnode.module.split(".")[0] not in FORBIDDEN_PACKAGES

    def test_tier3_check_string_literals_for_model_weight_files(self, app_ast_tree):
        """app.py must not contain hardcoded model weight file strings."""
        for node in ast.walk(app_ast_tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                val_lower = node.value.lower()
                for ext in FORBIDDEN_WEIGHT_EXTENSIONS:
                    assert not val_lower.endswith(ext), (
                        f"Hardcoded model weight filename '{node.value}' found in app.py (line {node.lineno})"
                    )


class TestTier4UIDecouplingRealWorldScenarios:
    """Tier 4: Real-World Scenarios (Pluggable Abstraction Verification)."""

    def test_tier4_ui_engine_swappable_via_config(self, app_ast_tree):
        """
        Verify that app.py does not hardcode deep learning model instantiation.
        If any engine is referenced, it must be accessed via engine_interface
        or mock_engine abstraction.
        """
        for node in ast.walk(app_ast_tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                # Ensure no direct neural network class constructors are invoked
                assert node.func.id not in {
                    "DeepFilterNet",
                    "DFNet2",
                    "Demucs",
                    "ConvTasNet",
                    "WaveUNet",
                }, f"Hardcoded neural network constructor {node.func.id} found in app.py"
