"""Pydantic schemas for VisionGuard FastAPI backend."""

from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field

InspectionStatus = Literal["PASS", "DEFECT", "UNCERTAIN"]


class InspectionRecord(BaseModel):
    inspection_id: str
    product_id: str
    device_id: str
    timestamp: str
    status: InspectionStatus
    is_defective: bool
    anomaly_score: float
    threshold: float
    uncertain_low: float
    uncertain_high: float
    confidence: float
    inference_ms: float
    total_latency_ms: float
    source: str
    model_runtime: str
    image_filename: str
    original_url: str
    heatmap_url: str
    label_hint: Optional[str] = None


class DeviceTelemetryIn(BaseModel):
    device_id: str = "LAPTOP-EDGE-01"
    device_name: str = "Local Laptop Edge Simulator"
    status: str = "online"
    cpu_percent: float = Field(..., ge=0.0, le=100.0)
    memory_percent: float = Field(..., ge=0.0, le=100.0)
    memory_used_mb: float = Field(0.0, ge=0.0)
    temperature_c: Optional[float] = None
    fps: float = Field(0.0, ge=0.0)
    hardware_info: Optional[str] = None
    timestamp: Optional[str] = None


class RuntimeSwitchRequest(BaseModel):
    runtime: Literal["fp32", "int8"]


class SampleDetectRequest(BaseModel):
    sample_path: str
    product_id: str = "PRODUCT-001"
    device_id: str = "LAPTOP-EDGE-01"


class ProductSelectRequest(BaseModel):
    category: str
