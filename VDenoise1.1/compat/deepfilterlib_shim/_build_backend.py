"""Minimal pure-stdlib PEP 517 backend for the local deepfilterlib==0.5.6 shim."""

from __future__ import annotations

import base64
import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional
import zipfile

DIST_NAME = "deepfilterlib"
VERSION = "0.5.6"
DIST_INFO = f"{DIST_NAME}-{VERSION}.dist-info"
WHEEL_NAME = f"{DIST_NAME}-{VERSION}-py3-none-any.whl"

METADATA_CONTENT = (
    "Metadata-Version: 2.1\n"
    f"Name: {DIST_NAME}\n"
    f"Version: {VERSION}\n"
    "Summary: Pure-Python NumPy/SciPy compatibility shim for DeepFilterLib 0.5.6\n"
    "Requires-Python: >=3.9\n"
    "Requires-Dist: numpy>=1.26.0,<2.0.0\n"
    "Requires-Dist: scipy>=1.10.0\n"
)

WHEEL_CONTENT = (
    "Wheel-Version: 1.0\n"
    "Generator: deepfilterlib-shim\n"
    "Root-Is-Purelib: true\n"
    "Tag: py3-none-any\n"
)

TOP_LEVEL_CONTENT = "libdf\n"


def _locate_compat_source() -> Path:
    """Locate src/_libdf_compat.py relative to the repo root or current working dir."""
    repo_candidate = Path(__file__).resolve().parents[2] / "src" / "_libdf_compat.py"
    if repo_candidate.is_file():
        return repo_candidate
    cwd_candidate = Path.cwd() / "src" / "_libdf_compat.py"
    if cwd_candidate.is_file():
        return cwd_candidate
    raise FileNotFoundError(
        f"Could not locate '_libdf_compat.py' at '{repo_candidate}' or '{cwd_candidate}'."
    )


def _record_entry(archive_path: str, data: bytes) -> str:
    """Format a PEP 427 RECORD entry with unpadded URL-safe base64 SHA-256."""
    digest = hashlib.sha256(data).digest()
    encoded = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return f"{archive_path},sha256={encoded},{len(data)}\n"


def get_requires_for_build_wheel(
    config_settings: Optional[Dict[str, Any]] = None,
) -> List[str]:
    """Return zero external build-time requirements."""
    return []


def prepare_metadata_for_build_wheel(
    metadata_directory: str,
    config_settings: Optional[Dict[str, Any]] = None,
) -> str:
    """Write dist-info metadata files required by PEP 517 frontends."""
    dist_info_dir = Path(metadata_directory) / DIST_INFO
    dist_info_dir.mkdir(parents=True, exist_ok=True)
    (dist_info_dir / "METADATA").write_text(METADATA_CONTENT, encoding="utf-8")
    (dist_info_dir / "WHEEL").write_text(WHEEL_CONTENT, encoding="utf-8")
    (dist_info_dir / "top_level.txt").write_text(TOP_LEVEL_CONTENT, encoding="utf-8")
    return DIST_INFO


def build_wheel(
    wheel_directory: str,
    config_settings: Optional[Dict[str, Any]] = None,
    metadata_directory: Optional[str] = None,
) -> str:
    """Build a pure-Python wheel exposing src/_libdf_compat.py as module libdf."""
    compat_bytes = _locate_compat_source().read_bytes()
    out_dir = Path(wheel_directory)
    out_dir.mkdir(parents=True, exist_ok=True)
    wheel_path = out_dir / WHEEL_NAME

    entries: List[tuple[str, bytes]] = [
        ("libdf.py", compat_bytes),
        (f"{DIST_INFO}/METADATA", METADATA_CONTENT.encode("utf-8")),
        (f"{DIST_INFO}/WHEEL", WHEEL_CONTENT.encode("utf-8")),
        (f"{DIST_INFO}/top_level.txt", TOP_LEVEL_CONTENT.encode("utf-8")),
    ]

    record_lines = [_record_entry(arc_path, payload) for arc_path, payload in entries]
    record_lines.append(f"{DIST_INFO}/RECORD,,\n")
    record_bytes = "".join(record_lines).encode("utf-8")

    with zipfile.ZipFile(wheel_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for arc_path, payload in entries:
            zf.writestr(arc_path, payload)
        zf.writestr(f"{DIST_INFO}/RECORD", record_bytes)

    return WHEEL_NAME
