"""
Rule-based tiered recommendation engine.

Deterministic and rule-driven: this module decides WHAT to recommend and
WHY, based on the weighted_score tier, SHAP-ranked factor contributions,
and counterfactual targets. It never phrases anything in natural language
-- that phrasing (and only that) happens in llm/coach.py, which is
instructed to reference nothing beyond the structured object this module
produces.

Tiers (by weighted_score, higher = safer -- see risk_model.py):
  80-100  reinforcement only    -- cite the driver's best factor
  60-79   targeted tips (1-2)   -- the single biggest SHAP-ranked contributor
  <60     structured plan       -- top 3 factors by SHAP + counterfactual impact
"""
from __future__ import annotations

from dataclasses import dataclass

from app.ml.explainer import RiskExplainer

FACTOR_LABELS = {
    "harsh_brake_events_per_100km": "harsh braking",
    "harsh_accel_events_per_100km": "harsh acceleration",
    "harsh_cornering_events_per_100km": "harsh cornering",
    "speeding_pct_of_trip": "speeding",
    "night_driving": "night driving",
    "phone_distraction_pct": "phone distraction",
}

TIER_HIGH = "reinforcement"
TIER_MID = "targeted_tips"
TIER_LOW = "structured_plan"


def score_tier(weighted_score: float) -> str:
    if weighted_score >= 80:
        return TIER_HIGH
    if weighted_score >= 60:
        return TIER_MID
    return TIER_LOW


@dataclass
class RecommendationItem:
    factor: str
    current: float
    target: float | None
    context: str
    priority: int  # 1 = highest priority

    def to_dict(self) -> dict:
        return {
            "factor": self.factor,
            "factor_label": FACTOR_LABELS.get(self.factor, self.factor),
            "current": round(self.current, 3),
            "target": round(self.target, 3) if self.target is not None else None,
            "context": self.context,
            "priority": self.priority,
        }


def _event_context(factor: str, events: list[dict]) -> str:
    """Derive a short factual context string from a driver's recent event
    log for the given factor. Returns "" when there isn't enough signal.
    Every number quoted here comes directly from the event log -- this is
    the only place recommendations.py touches raw events, and it is the
    ONLY source of "context" strings the LLM layer is allowed to repeat."""
    if not events:
        return ""

    if factor == "harsh_brake_events_per_100km":
        brakes = [e for e in events if e["event_type"] == "harsh_braking"]
        after_turn = [e for e in events if e["event_type"] == "brake_after_turn"]
        if brakes and len(after_turn) / max(1, len(brakes)) >= 0.3:
            pct = round(100 * len(after_turn) / len(brakes))
            return (
                f"{pct}% of harsh braking events cluster right after turns, not on "
                "straightaways -- entry speed into turns is often too high."
            )
        if brakes:
            return f"{len(brakes)} harsh braking events recorded, spread across the trip rather than concentrated after turns."
        return ""

    if factor == "harsh_accel_events_per_100km":
        accels = [e for e in events if e["event_type"] == "harsh_acceleration"]
        before_turn = [e for e in events if e["event_type"] == "accel_before_turn"]
        if accels and len(before_turn) / max(1, len(accels)) >= 0.3:
            pct = round(100 * len(before_turn) / len(accels))
            return (
                f"{pct}% of harsh acceleration events happen immediately before a turn "
                "-- accelerating into the turn rather than through it."
            )
        if accels:
            return f"{len(accels)} harsh acceleration events recorded across recent trips."
        return ""

    if factor == "harsh_cornering_events_per_100km":
        corners = [e for e in events if e["event_type"] == "harsh_turn"]
        if corners:
            return f"{len(corners)} harsh cornering events recorded on turn segments."
        return ""

    if factor == "speeding_pct_of_trip":
        speeds = [e for e in events if e["event_type"] == "over_speed_limit"]
        if speeds:
            return f"{len(speeds)} over-speed-limit events recorded across recent trips."
        return ""

    return ""


def _frequent_accel_brake_note(events: list[dict]) -> str | None:
    jerky = [e for e in events if e["event_type"] == "frequent_accel_brake"]
    if jerky:
        return (
            f"{len(jerky)} instances of rapid alternating acceleration/braking detected -- "
            "a jerky driving pattern independent of any single event type."
        )
    return None


def build_recommendations(
    features: dict,
    weighted_score: float,
    explainer: RiskExplainer,
    events: list[dict],
) -> dict:
    """
    Returns a structured object (no natural language beyond factual event
    counts/percentages lifted directly from the event log):
    {
      "tier": "reinforcement" | "targeted_tips" | "structured_plan",
      "weighted_score": float,
      "items": [RecommendationItem.to_dict(), ...],
      "notes": [str, ...]   # non-factor-specific observations (e.g. jerky driving)
    }
    """
    contributions = explainer.explain_driver(features)
    tier = score_tier(weighted_score)

    items: list[RecommendationItem] = []
    notes: list[str] = []

    if tier == TIER_HIGH:
        # cite the driver's best factor: the one with the most negative
        # (risk-reducing) SHAP contribution.
        best = min(contributions, key=lambda c: c.shap_value)
        items.append(
            RecommendationItem(
                factor=best.factor,
                current=best.current_value,
                target=None,
                context=_event_context(best.factor, events)
                or "This is your strongest factor relative to other drivers -- keep it up.",
                priority=1,
            )
        )

    elif tier == TIER_MID:
        risk_increasing = [c for c in contributions if c.shap_value > 0]
        top = risk_increasing[:2] if risk_increasing else contributions[:1]
        for i, c in enumerate(top, start=1):
            cf = explainer.find_counterfactual(features, c.factor)
            items.append(
                RecommendationItem(
                    factor=c.factor,
                    current=c.current_value,
                    target=cf.target_value,
                    context=_event_context(c.factor, events),
                    priority=i,
                )
            )

    else:  # TIER_LOW
        risk_increasing = [c for c in contributions if c.shap_value > 0][:3]
        if not risk_increasing:
            risk_increasing = contributions[:3]
        for i, c in enumerate(risk_increasing, start=1):
            cf = explainer.find_counterfactual(features, c.factor)
            items.append(
                RecommendationItem(
                    factor=c.factor,
                    current=c.current_value,
                    target=cf.target_value,
                    context=_event_context(c.factor, events),
                    priority=i,
                )
            )
        jerky_note = _frequent_accel_brake_note(events)
        if jerky_note:
            notes.append(jerky_note)

    return {
        "tier": tier,
        "weighted_score": weighted_score,
        "items": [item.to_dict() for item in items],
        "notes": notes,
    }


if __name__ == "__main__":
    from app.data.event_simulator import generate_event_log
    from app.data.synthetic_data import generate_driver_population, generate_trip_summaries
    from app.ml.risk_model import (
        DEFAULT_UI_WEIGHTS,
        RiskModel,
        aggregate_driver_features,
        compute_population_stats,
        compute_weighted_score,
    )

    drivers = generate_driver_population(n_drivers=30, seed=1)
    trips = generate_trip_summaries(drivers, trips_per_driver=10, seed=1)
    feats = aggregate_driver_features(trips)
    stats = compute_population_stats(feats)

    model = RiskModel()
    model.train(feats, stats)
    explainer = RiskExplainer(model, stats)

    scored = [(f, compute_weighted_score(f, DEFAULT_UI_WEIGHTS, stats)) for f in feats]
    scored.sort(key=lambda pair: pair[1])

    low = scored[0]
    mid = next((p for p in scored if 60 <= p[1] < 80), scored[len(scored) // 2])
    high = scored[-1]

    driver_trips = {}
    for t in trips:
        driver_trips.setdefault(t["driver_id"], []).append(t)

    for label, (feat, wscore) in [("LOW", low), ("MID", mid), ("HIGH", high)]:
        events = []
        for t in driver_trips[feat["driver_id"]][:5]:
            events.extend(generate_event_log(t))
        rec = build_recommendations(feat, wscore, explainer, events)
        print(f"\n=== {label} tier -- driver {feat['driver_id']} weighted_score={wscore} ===")
        print("tier:", rec["tier"])
        for item in rec["items"]:
            print(" ", item)
        for note in rec["notes"]:
            print("  note:", note)
