"""FastAPI app: startup seeding/training + all API routes."""
from __future__ import annotations

import logging
from collections import Counter
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app import db
from app.llm.coach import generate_coaching_message
from app.ml.explainer import RiskExplainer
from app.ml.gpu_utils import runtime_info
from app.ml.recommendations import build_recommendations
from app.ml.risk_model import (
    RiskModel,
    aggregate_driver_features,
    compute_behavior_contributions,
    compute_population_stats,
    compute_safety_score,
    normalized_behaviors,
)
from app.schemas import (
    CoachRequest,
    CoachResponse,
    CounterfactualOut,
    DriverOut,
    EventOut,
    ExplainRequest,
    ExplainResponse,
    FactorContributionOut,
    RecommendationItemOut,
    RecommendationsRequest,
    RecommendationsResponse,
    RuntimeInfoResponse,
    ScoreRequest,
    ScoreResponse,
    TripOut,
    WeightedContributionOut,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("drivewise.main")

# Populated at startup, read-only afterwards.
_state: dict = {
    "population_stats": None,
    "model": None,
    "explainer": None,
    "driver_features": {},  # driver_id -> aggregated feature dict
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("starting up: initializing DB and seeding synthetic population if empty")
    db.init_db()
    db.seed_if_empty()

    trips = db.get_all_trips_for_training()
    features = aggregate_driver_features(trips)
    stats = compute_population_stats(features)

    model = RiskModel()
    model.train(features, stats)
    explainer = RiskExplainer(model, stats)

    _state["population_stats"] = stats
    _state["model"] = model
    _state["explainer"] = explainer
    _state["driver_features"] = {f["driver_id"]: f for f in features}

    info = runtime_info()
    logger.info(
        "startup complete: %d drivers trained, gpu_active=%s, dataframe_backend=%s",
        len(features),
        info["gpu_active"],
        info["dataframe_backend"],
    )
    yield


app = FastAPI(title="DriveWise AI API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _get_driver_features(driver_id: str) -> dict:
    features = _state["driver_features"].get(driver_id)
    if features is None:
        raise HTTPException(status_code=404, detail=f"driver '{driver_id}' not found")
    return features


def _event_counts_for_driver(driver_id: str, max_trips: int = 10) -> dict:
    events = db.get_driver_events(driver_id, max_trips=max_trips)
    counts = Counter(e["event_type"] for e in events)
    return dict(counts)


@app.get("/api/drivers", response_model=list[DriverOut])
def list_drivers():
    return db.list_drivers()


@app.get("/api/drivers/{driver_id}/trips", response_model=list[TripOut])
def get_driver_trips(driver_id: str):
    if not db.get_driver_exists(driver_id):
        raise HTTPException(status_code=404, detail=f"driver '{driver_id}' not found")
    return db.get_driver_trips(driver_id)


@app.get("/api/trips/{trip_id}/events", response_model=list[EventOut])
def get_trip_events(trip_id: str):
    trip = db.get_trip(trip_id)
    if trip is None:
        raise HTTPException(status_code=404, detail=f"trip '{trip_id}' not found")
    return db.get_trip_events(trip_id)


@app.post("/api/score", response_model=ScoreResponse)
def score(req: ScoreRequest):
    features = _get_driver_features(req.driver_id)
    stats = _state["population_stats"]
    model: RiskModel = _state["model"]

    # Start from the driver's real telematics (as 0-1 behavior intensities),
    # then apply any what-if slider overrides the caller sent on top.
    baseline = normalized_behaviors(features, stats)
    overrides = req.behaviors.overrides() if req.behaviors is not None else {}
    applied = {**baseline, **overrides}

    weighted_score = compute_safety_score(applied)
    ml_predicted_risk = model.predict_one(features)
    event_summary = _event_counts_for_driver(req.driver_id)
    weighted_contributions = compute_behavior_contributions(applied)

    return ScoreResponse(
        driver_id=req.driver_id,
        weighted_score=weighted_score,
        ml_predicted_risk=ml_predicted_risk,
        fuel_economy_l_per_100km=round(features.get("fuel_economy_l_per_100km", 0.0), 2),
        event_summary=event_summary,
        weighted_contributions=[WeightedContributionOut(**c) for c in weighted_contributions],
        baseline_behaviors=baseline,
        applied_behaviors=applied,
    )


@app.post("/api/explain", response_model=ExplainResponse)
def explain(req: ExplainRequest):
    features = _get_driver_features(req.driver_id)
    model: RiskModel = _state["model"]
    explainer: RiskExplainer = _state["explainer"]

    contributions = explainer.explain_driver(features)
    counterfactuals = explainer.top_counterfactuals(features, n=3)

    return ExplainResponse(
        driver_id=req.driver_id,
        ml_predicted_risk=model.predict_one(features),
        contributions=[FactorContributionOut(**c.to_dict()) for c in contributions],
        counterfactuals=[CounterfactualOut(**cf.to_dict()) for cf in counterfactuals],
    )


@app.post("/api/recommendations", response_model=RecommendationsResponse)
def recommendations(req: RecommendationsRequest):
    features = _get_driver_features(req.driver_id)
    stats = _state["population_stats"]
    explainer: RiskExplainer = _state["explainer"]

    # Recommendation tier is driven by the driver's real safety score (their
    # actual telematics), independent of any what-if slider exploration.
    weighted_score = compute_safety_score(normalized_behaviors(features, stats))
    events = db.get_driver_events(req.driver_id, max_trips=10)
    rec = build_recommendations(features, weighted_score, explainer, events)

    return RecommendationsResponse(
        driver_id=req.driver_id,
        tier=rec["tier"],
        weighted_score=rec["weighted_score"],
        items=[RecommendationItemOut(**item) for item in rec["items"]],
        notes=rec["notes"],
    )


@app.post("/api/coach", response_model=CoachResponse)
def coach(req: CoachRequest):
    rec_response = recommendations(RecommendationsRequest(driver_id=req.driver_id))
    message, source = generate_coaching_message(rec_response.model_dump())

    return CoachResponse(
        driver_id=req.driver_id,
        message=message,
        source=source,
        recommendations=rec_response,
    )


@app.get("/api/runtime-info", response_model=RuntimeInfoResponse)
def get_runtime_info():
    return runtime_info()
