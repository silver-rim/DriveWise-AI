"""Pydantic request/response models for all API routes."""
from __future__ import annotations

from pydantic import BaseModel, Field

from app.ml.risk_model import FACTOR_ORDER


class DriverOut(BaseModel):
    driver_id: str
    trip_count: int
    last_trip_date: str | None = None


class TripOut(BaseModel):
    trip_id: str
    driver_id: str
    trip_date: str
    distance_km: float
    duration_min: float
    avg_speed_kmh: float
    max_speed_kmh: float
    fuel_economy_l_per_100km: float
    harsh_brake_events_per_100km: float
    harsh_accel_events_per_100km: float
    harsh_cornering_events_per_100km: float
    speeding_pct_of_trip: float
    night_driving: int
    phone_distraction_pct: float


class EventOut(BaseModel):
    event_type: str
    timestamp_offset_sec: float
    distance_marker_km: float
    severity: float


class BehaviorsIn(BaseModel):
    """What-if behavior intensities from the frontend sliders. Each is a
    normalized 0-1 value per factor (0 = least risky seen in the population,
    1 = worst). Any subset may be supplied; a factor left as null falls back to
    the selected driver's real (baseline) behavior for that factor. The whole
    object may be omitted to score the driver exactly as their telematics read.
    """

    harsh_brake_events_per_100km: float | None = Field(default=None, ge=0, le=1)
    harsh_accel_events_per_100km: float | None = Field(default=None, ge=0, le=1)
    harsh_cornering_events_per_100km: float | None = Field(default=None, ge=0, le=1)
    speeding_pct_of_trip: float | None = Field(default=None, ge=0, le=1)
    night_driving: float | None = Field(default=None, ge=0, le=1)
    phone_distraction_pct: float | None = Field(default=None, ge=0, le=1)

    def overrides(self) -> dict:
        """Only the factors the caller actually set (non-null)."""
        return {factor: v for factor in FACTOR_ORDER if (v := getattr(self, factor)) is not None}


class ScoreRequest(BaseModel):
    driver_id: str
    behaviors: BehaviorsIn | None = None


class EventSummary(BaseModel):
    counts: dict[str, int]


class WeightedContributionOut(BaseModel):
    factor: str
    current_value: float
    contribution: float


class ScoreResponse(BaseModel):
    driver_id: str
    weighted_score: float  # safety score, higher = safer
    ml_predicted_risk: float
    fuel_economy_l_per_100km: float
    event_summary: dict[str, int]
    weighted_contributions: list[WeightedContributionOut]
    # The driver's real telematics as 0-1 behavior intensities -- the frontend
    # seeds the sliders with these when a driver is selected.
    baseline_behaviors: dict[str, float]
    # The behaviors actually scored (baseline with any slider overrides applied).
    applied_behaviors: dict[str, float]


class ExplainRequest(BaseModel):
    driver_id: str


class FactorContributionOut(BaseModel):
    factor: str
    current_value: float
    shap_value: float


class CounterfactualOut(BaseModel):
    factor: str
    current_value: float
    target_value: float
    predicted_risk_before: float
    predicted_risk_after: float
    risk_reduction: float


class ExplainResponse(BaseModel):
    driver_id: str
    ml_predicted_risk: float
    contributions: list[FactorContributionOut]
    counterfactuals: list[CounterfactualOut]


class RecommendationsRequest(BaseModel):
    # Coaching is always grounded in the driver's real telematics, not the
    # what-if sliders, so no behavior overrides are accepted here.
    driver_id: str


class RecommendationItemOut(BaseModel):
    factor: str
    factor_label: str
    current: float
    target: float | None
    context: str
    priority: int


class RecommendationsResponse(BaseModel):
    driver_id: str
    tier: str
    weighted_score: float
    items: list[RecommendationItemOut]
    notes: list[str]


class CoachRequest(BaseModel):
    driver_id: str


class CoachResponse(BaseModel):
    driver_id: str
    message: str
    source: str  # "llm" | "template"
    recommendations: RecommendationsResponse


class RuntimeInfoResponse(BaseModel):
    gpu_active: bool
    dataframe_backend: str
    array_backend: str
