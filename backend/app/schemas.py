"""Pydantic schemas for AgroGuard FastAPI endpoints."""

from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class PredictionItem(BaseModel):
    rank: int
    class_id: int
    label: str
    crop: str
    condition: str
    is_healthy: bool
    probability: float
    confidence_pct: float


class UncertaintyInfo(BaseModel):
    calibrated_confidence: float
    normalized_entropy: float
    top2_margin: float
    temperature: float
    confidence_threshold: float
    entropy_threshold: float
    abstained: bool
    status: str = Field(description="'confident' or 'uncertain'")
    reason: Optional[str] = None
    guidance: str


class GradCAMInfo(BaseModel):
    enabled: bool
    overlay_data_url: Optional[str] = None
    heatmap_data_url: Optional[str] = None
    center_to_border_ratio: Optional[float] = None


class PredictResponse(BaseModel):
    filename: str
    image_width: int
    image_height: int
    prediction: Optional[PredictionItem] = None
    top_3: List[PredictionItem]
    uncertainty: UncertaintyInfo
    gradcam: GradCAMInfo
    latency_ms: Dict[str, float]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    device: str
    source_experiment: str
    num_classes: int


class ModelInfoResponse(BaseModel):
    name: str
    backbone: str
    source_experiment: str
    norm_mode: str
    temperature: float
    default_confidence_threshold: float
    default_entropy_threshold: float
    num_classes: int
    classes: List[str]
