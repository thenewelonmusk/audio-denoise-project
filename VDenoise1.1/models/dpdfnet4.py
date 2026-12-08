"""
models/dpdfnet4.py - DPDFNet-4 (High Quality 16 kHz) ONNX Engine.

Activate with:
    $env:DENOISE_ENGINE="dpdfnet4"; python app.py
"""

from __future__ import annotations

from models._dpdfnet_base import DPDFNetBaseEngine
from src.engine_interface import EngineRegistry


@EngineRegistry.register("dpdfnet4", aliases=["dpdf4"])
class DPDFNet4Engine(DPDFNetBaseEngine):
    """DPDFNet-4 (16 kHz, 4 DPRNN blocks, 2.84M params) ONNX speech enhancement engine."""

    VARIANT_KEY = "dpdfnet4"
    ENGINE_ID = "dpdfnet4"
    DISPLAY_NAME = "DPDFNet-4 (High Quality 16kHz)"
    ENGINE_TYPE = "Mạng Dual-Path DeepFilterNet2 ONNX (16kHz Native · 2.84M)"
    SAMPLE_RATE_LABEL = "16 kHz (Resample 48 kHz)"
    STATUS_LABEL = "Hoạt động (Active / ONNX)"
    DESCRIPTION = (
        "Mô hình DPDFNet-4 (4 khối DPRNN, 2.84M tham số, 2.36G MACs, 16kHz native) của Ceva-IP. "
        "Khả năng lọc tạp âm môi trường phức tạp vượt trội cho hội thoại 16kHz."
    )
