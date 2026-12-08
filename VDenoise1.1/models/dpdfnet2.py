"""
models/dpdfnet2.py - DPDFNet-2 (Balanced 16 kHz) ONNX Engine.

Activate with:
    $env:DENOISE_ENGINE="dpdfnet2"; python app.py
"""

from __future__ import annotations

from models._dpdfnet_base import DPDFNetBaseEngine
from src.engine_interface import EngineRegistry


@EngineRegistry.register("dpdfnet2", aliases=["dpdf2", "dpdfnet"])
class DPDFNet2Engine(DPDFNetBaseEngine):
    """DPDFNet-2 (16 kHz, 2 DPRNN blocks, 2.49M params) ONNX speech enhancement engine."""

    VARIANT_KEY = "dpdfnet2"
    ENGINE_ID = "dpdfnet2"
    DISPLAY_NAME = "DPDFNet-2 (Balanced 16kHz)"
    ENGINE_TYPE = "Mạng Dual-Path DeepFilterNet2 ONNX (16kHz Native · 2.49M)"
    SAMPLE_RATE_LABEL = "16 kHz (Resample 48 kHz)"
    STATUS_LABEL = "Hoạt động (Active / ONNX)"
    DESCRIPTION = (
        "Mô hình DPDFNet-2 (2 khối DPRNN, 2.49M tham số, 1.35G MACs, 16kHz native) của Ceva-IP. "
        "Cân bằng tốt giữa tốc độ suy luận CPU theo thời gian thực và chất lượng khử nhiễu."
    )
