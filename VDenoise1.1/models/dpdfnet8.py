"""
models/dpdfnet8.py - DPDFNet-8 (Max Quality 16 kHz) ONNX Engine.

Activate with:
    $env:DENOISE_ENGINE="dpdfnet8"; python app.py
"""

from __future__ import annotations

from models._dpdfnet_base import DPDFNetBaseEngine
from src.engine_interface import EngineRegistry


@EngineRegistry.register("dpdfnet8", aliases=["dpdf8"])
class DPDFNet8Engine(DPDFNetBaseEngine):
    """DPDFNet-8 (16 kHz, 8 DPRNN blocks, 3.54M params) ONNX speech enhancement engine."""

    VARIANT_KEY = "dpdfnet8"
    ENGINE_ID = "dpdfnet8"
    DISPLAY_NAME = "DPDFNet-8 (Max Quality 16kHz)"
    ENGINE_TYPE = "Mạng Dual-Path DeepFilterNet2 ONNX (16kHz Native · 3.54M)"
    SAMPLE_RATE_LABEL = "16 kHz (Resample 48 kHz)"
    STATUS_LABEL = "Hoạt động (Active / ONNX)"
    DESCRIPTION = (
        "Mô hình DPDFNet-8 (8 khối DPRNN, 3.54M tham số, 4.37G MACs, 16kHz native) của Ceva-IP. "
        "Chất lượng khử nhiễu băng rộng 16kHz cao nhất, xử lý tốt môi trường SNR rất thấp."
    )
