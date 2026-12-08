"""
models/dpdfnet8_8khz.py - DPDFNet-8 (8 kHz Narrowband Max) ONNX Engine.

Activate with:
    $env:DENOISE_ENGINE="dpdfnet8_8khz"; python app.py
"""

from __future__ import annotations

from models._dpdfnet_base import DPDFNetBaseEngine
from src.engine_interface import EngineRegistry


@EngineRegistry.register("dpdfnet8_8khz", aliases=["dpdf8_8k"])
class DPDFNet8_8kHzEngine(DPDFNetBaseEngine):
    """DPDFNet-8 (8 kHz, 8 DPRNN blocks, 3.56M params) ONNX speech enhancement engine."""

    VARIANT_KEY = "dpdfnet8_8khz"
    ENGINE_ID = "dpdfnet8_8khz"
    DISPLAY_NAME = "DPDFNet-8 (8kHz Narrowband Max)"
    ENGINE_TYPE = "Mạng Dual-Path DeepFilterNet2 ONNX (8kHz Narrowband · 3.56M)"
    SAMPLE_RATE_LABEL = "8 kHz (Resample 48 kHz)"
    STATUS_LABEL = "Hoạt động (Active / ONNX)"
    DESCRIPTION = (
        "Mô hình DPDFNet-8 băng hẹp 8kHz (8 khối DPRNN, 3.56M tham số, 3.99G MACs) của Ceva-IP. "
        "Đạt chất lượng phục hồi giọng nói băng hẹp tối đa cho bản ghi 8kHz."
    )
