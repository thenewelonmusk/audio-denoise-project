"""
models/dpdfnet8_48khz_hr.py - DPDFNet-8 48 kHz High-Resolution ONNX Engine.

Activate with:
    $env:DENOISE_ENGINE="dpdfnet8_48khz_hr"; python app.py
"""

from __future__ import annotations

from models._dpdfnet_base import DPDFNetBaseEngine
from src.engine_interface import EngineRegistry


@EngineRegistry.register("dpdfnet8_48khz_hr", aliases=["dpdf8_48k"])
class DPDFNet8_48kHzHREngine(DPDFNetBaseEngine):
    """DPDFNet-8 High-Resolution (48 kHz, 8 DPRNN blocks, 3.63M params) ONNX engine."""

    VARIANT_KEY = "dpdfnet8_48khz_hr"
    ENGINE_ID = "dpdfnet8_48khz_hr"
    DISPLAY_NAME = "DPDFNet-8 48kHz HR (Full-Band Max Quality)"
    ENGINE_TYPE = "Mạng Dual-Path DeepFilterNet2 HR ONNX (Full-Band 48kHz · 3.63M)"
    SAMPLE_RATE_LABEL = "48 kHz HR (Khuyên dùng)"
    STATUS_LABEL = "Hoạt động (Active / ONNX)"
    DESCRIPTION = (
        "Mô hình DPDFNet-8 phân giải cao toàn dải 48kHz (8 khối DPRNN, 3.63M tham số, 7.17G MACs). "
        "Chất lượng khử nhiễu toàn dải cao nhất họ DPDFNet, loại bỏ tạp âm tần số cao trên 4.8kHz."
    )
