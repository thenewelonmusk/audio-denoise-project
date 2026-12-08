"""
models/dpdfnet2_48khz_hr.py - DPDFNet-2 48 kHz High-Resolution ONNX Engine.

Activate with:
    $env:DENOISE_ENGINE="dpdfnet2_48khz_hr"; python app.py
"""

from __future__ import annotations

from models._dpdfnet_base import DPDFNetBaseEngine
from src.engine_interface import EngineRegistry


@EngineRegistry.register("dpdfnet2_48khz_hr", aliases=["dpdf2_48k", "dpdfnet_48k"])
class DPDFNet2_48kHzHREngine(DPDFNetBaseEngine):
    """DPDFNet-2 High-Resolution (48 kHz, 2 DPRNN blocks, 2.58M params) ONNX engine."""

    VARIANT_KEY = "dpdfnet2_48khz_hr"
    ENGINE_ID = "dpdfnet2_48khz_hr"
    DISPLAY_NAME = "DPDFNet-2 48kHz HR (Full-Band Realtime)"
    ENGINE_TYPE = "Mạng Dual-Path DeepFilterNet2 HR ONNX (Full-Band 48kHz · 2.58M)"
    SAMPLE_RATE_LABEL = "48 kHz HR (Khuyên dùng)"
    STATUS_LABEL = "Hoạt động (Active / ONNX)"
    DESCRIPTION = (
        "Mô hình DPDFNet-2 phân giải cao toàn dải 48kHz (2 khối DPRNN, 2.58M tham số, 2.42G MACs). "
        "Xử lý trực tiếp ở 48kHz với phổ biên độ đầy đủ, tối ưu cho WebRTC thời gian thực và thu âm chất lượng cao."
    )
