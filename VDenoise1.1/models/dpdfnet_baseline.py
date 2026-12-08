"""
models/dpdfnet_baseline.py - DPDFNet Baseline (DFN2-Style 16 kHz) ONNX Engine.

Activate with:
    $env:DENOISE_ENGINE="dpdfnet_baseline"; python app.py
"""

from __future__ import annotations

from models._dpdfnet_base import DPDFNetBaseEngine
from src.engine_interface import EngineRegistry


@EngineRegistry.register("dpdfnet_baseline", aliases=["dpdf_baseline"])
class DPDFNetBaselineEngine(DPDFNetBaseEngine):
    """DPDFNet Baseline (16 kHz, 0 DPRNN blocks, 2.31M params) ONNX speech enhancement engine."""

    VARIANT_KEY = "dpdfnet_baseline"
    ENGINE_ID = "dpdfnet_baseline"
    DISPLAY_NAME = "DPDFNet Baseline (DFN2-Style 16kHz)"
    ENGINE_TYPE = "Mạng DeepFilterNet2 Nhân Quả ONNX (16kHz Native · 2.31M)"
    SAMPLE_RATE_LABEL = "16 kHz (Resample 48 kHz)"
    STATUS_LABEL = "Hoạt động (Active / ONNX)"
    DESCRIPTION = (
        "Mô hình nền tảng DPDFNet Baseline của Ceva-IP (2.31M tham số, 0.36G MACs, 16kHz native, "
        "tệp baseline.onnx). Nhẹ và nhanh nhất họ DPDFNet trên CPU."
    )
