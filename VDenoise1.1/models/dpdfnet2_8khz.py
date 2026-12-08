"""
models/dpdfnet2_8khz.py - DPDFNet-2 (8 kHz Narrowband) ONNX Engine.

Activate with:
    $env:DENOISE_ENGINE="dpdfnet2_8khz"; python app.py
"""

from __future__ import annotations

from models._dpdfnet_base import DPDFNetBaseEngine
from src.engine_interface import EngineRegistry


@EngineRegistry.register("dpdfnet2_8khz", aliases=["dpdf2_8k"])
class DPDFNet2_8kHzEngine(DPDFNetBaseEngine):
    """DPDFNet-2 (8 kHz, 2 DPRNN blocks, 2.51M params) ONNX speech enhancement engine."""

    VARIANT_KEY = "dpdfnet2_8khz"
    ENGINE_ID = "dpdfnet2_8khz"
    DISPLAY_NAME = "DPDFNet-2 (8kHz Narrowband)"
    ENGINE_TYPE = "Mạng Dual-Path DeepFilterNet2 ONNX (8kHz Narrowband · 2.51M)"
    SAMPLE_RATE_LABEL = "8 kHz (Resample 48 kHz)"
    STATUS_LABEL = "Hoạt động (Active / ONNX)"
    DESCRIPTION = (
        "Mô hình DPDFNet-2 băng hẹp 8kHz (2 khối DPRNN, 2.51M tham số, 1.29G MACs) của Ceva-IP. "
        "Tối ưu cho tín hiệu điện thoại, tổng đài và âm thanh băng thông thấp."
    )
