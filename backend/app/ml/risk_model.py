"""
Feature aggregation + the two-score risk engine.

Two independent scores are produced for every driver:

1. weighted_score -- a fully transparent, user-adjustable arithmetic score,
   0-100, HIGHER = SAFER. Computed as 100 - Σ(weight_i * normalized_factor_i)
   over the six UI-controllable factors, where weights are supplied
   per-request (e.g. from frontend sliders), normalized server-side to sum
   to 1. Normalization of each factor uses population min-max stats computed
   once at startup (see `PopulationStats`). This recomputes on every call --
   no model retraining involved, it's pure arithmetic driven entirely by
   whatever weights the caller passes in. This is the "safety score"
   convention (like a driver scorecard), chosen so the recommendation tiers
   in recommendations.py read naturally (80-100 = doing great).

2. ml_predicted_risk -- an XGBoost regression prediction, 0-100, HIGHER =
   RISKIER (the opposite convention from weighted_score -- this is a true
   risk read, and SHAP contributions in explainer.py are signed so that
   positive = increases risk). It is trained
   once (at startup / seed time) on a synthetic target built from FIXED
   "true" latent weights (deliberately different from the default UI
   weights) plus noise, standing in for the kind of real historical
   claims/incident correlation an insurer or fleet would have. This score
   NEVER changes in response to slider input -- it's the model's fixed,
   independent read on a driver, and is what explainer.py explains via SHAP.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from app.ml.gpu_utils import GPU_ACTIVE, to_host, xdf, xgboost_device_params, xp

import xgboost as xgb

# The six UI-controllable factors, in a fixed canonical order used
# everywhere weights/features are represented as vectors.
FACTOR_ORDER = [
    "harsh_brake_events_per_100km",
    "harsh_accel_events_per_100km",
    "harsh_cornering_events_per_100km",
    "speeding_pct_of_trip",
    "night_driving",
    "phone_distraction_pct",
]

DEFAULT_UI_WEIGHTS = {
    "harsh_brake_events_per_100km": 1 / 6,
    "harsh_accel_events_per_100km": 1 / 6,
    "harsh_cornering_events_per_100km": 1 / 6,
    "speeding_pct_of_trip": 1 / 6,
    "night_driving": 1 / 6,
    "phone_distraction_pct": 1 / 6,
}

# The FIXED "true" latent weights used only to build the synthetic ML
# training target -- deliberately different from DEFAULT_UI_WEIGHTS so the
# two scores are genuinely independent reads, not the same math twice.
# These stand in for weights a real model would learn from historical
# claims/incident data; here they are asserted directly since we have no
# such history.
TRUE_LATENT_WEIGHTS = {
    "harsh_brake_events_per_100km": 0.28,
    "harsh_accel_events_per_100km": 0.16,
    "harsh_cornering_events_per_100km": 0.12,
    "speeding_pct_of_trip": 0.24,
    "night_driving": 0.08,
    "phone_distraction_pct": 0.12,
}

# The realistic per-factor weights used to combine behavior values into the
# safety score. Same fixed relative importances as TRUE_LATENT_WEIGHTS
# (braking/speeding matter more than night driving) and they sum to 1, so the
# safety score is a straight weighted average of the six normalized behaviors,
# inverted. Because these are fixed and every behavior is normalized to [0, 1],
# raising ANY behavior slider monotonically lowers the safety score.
SAFETY_SCORE_WEIGHTS = dict(TRUE_LATENT_WEIGHTS)


@dataclass
class PopulationStats:
    """Min/max per factor across the whole synthetic driver population,
    computed once at startup and used to normalize every score request."""

    mins: dict = field(default_factory=dict)
    maxs: dict = field(default_factory=dict)

    def normalize(self, factor: str, value: float) -> float:
        lo = self.mins.get(factor, 0.0)
        hi = self.maxs.get(factor, 1.0)
        if hi <= lo:
            return 0.0
        return max(0.0, min(1.0, (value - lo) / (hi - lo)))


def compute_population_stats(driver_features: list[dict]) -> PopulationStats:
    """driver_features: list of per-driver aggregated feature dicts (see
    aggregate_driver_features). Computes population-wide min/max per factor."""
    df = xdf.DataFrame(driver_features)
    stats = PopulationStats()
    for factor in FACTOR_ORDER:
        col = df[factor]
        stats.mins[factor] = float(to_host(col.min()))
        stats.maxs[factor] = float(to_host(col.max()))
    return stats


def aggregate_driver_features(trip_rows: list[dict]) -> list[dict]:
    """
    Aggregate raw per-trip rows into one feature row per driver (mean of
    each factor across that driver's trips). Uses the xdf abstraction so
    this runs on cudf when a GPU is present, pandas otherwise.
    """
    df = xdf.DataFrame(trip_rows)
    agg_cols = FACTOR_ORDER + ["fuel_economy_l_per_100km"]
    grouped = df.groupby("driver_id")[agg_cols].mean().reset_index()
    grouped_host = to_host(grouped)
    # to_host no-ops on pandas; on cudf it converts -- either way this is
    # now a pandas.DataFrame we can safely convert to plain dicts.
    import pandas as _pd  # local import solely for isinstance/to_dict convenience

    if not isinstance(grouped_host, _pd.DataFrame):
        grouped_host = grouped_host.to_pandas()
    return grouped_host.to_dict(orient="records")


def compute_weighted_score(features: dict, weights: dict, stats: PopulationStats) -> float:
    """
    0-100 driver safety score, higher = SAFER (lower risk). This is the
    inverse convention from ml_predicted_risk (higher = riskier) -- chosen
    deliberately so the recommendation tiers read naturally: 80-100 is the
    "doing great" band, <60 is the "needs a plan" band. See
    recommendations.py for the tier thresholds this score is designed for.

    Computed as 100 - Σ(weight_i × normalized_factor_i) * 100, with weights
    normalized to sum to 1 server-side.
    """
    total_weight = sum(max(0.0, w) for w in weights.values()) or 1.0
    normalized_weights = {k: max(0.0, v) / total_weight for k, v in weights.items()}

    risk_fraction = 0.0
    for factor in FACTOR_ORDER:
        w = normalized_weights.get(factor, 0.0)
        raw_value = features.get(factor, 0.0)
        norm_value = stats.normalize(factor, raw_value)
        risk_fraction += w * norm_value
    return round((1.0 - risk_fraction) * 100, 2)


def compute_weighted_contributions(features: dict, weights: dict, stats: PopulationStats) -> list[dict]:
    """
    Per-factor breakdown of weighted_score, reactive to slider weights --
    the counterpart to explainer.py's SHAP breakdown, which explains the
    fixed ml_predicted_risk instead. Each entry is how many points of the
    100-point safety score that factor is currently costing you, given the
    current weights: weight_i * normalized_factor_i * 100. Signed the same
    way as SHAP (positive = increases risk), so the two breakdowns read
    consistently. Σ(contribution) == 100 - weighted_score by construction.
    """
    total_weight = sum(max(0.0, w) for w in weights.values()) or 1.0
    normalized_weights = {k: max(0.0, v) / total_weight for k, v in weights.items()}

    contributions = []
    for factor in FACTOR_ORDER:
        w = normalized_weights.get(factor, 0.0)
        raw_value = features.get(factor, 0.0)
        norm_value = stats.normalize(factor, raw_value)
        contributions.append(
            {
                "factor": factor,
                "current_value": round(raw_value, 3),
                "contribution": round(w * norm_value * 100, 2),
            }
        )
    contributions.sort(key=lambda c: c["contribution"], reverse=True)
    return contributions


def normalized_behaviors(features: dict, stats: PopulationStats) -> dict:
    """
    A driver's real telematics translated into 0-1 "behavior intensity" per
    factor (0 = best/least-risky seen in the population, 1 = worst). These are
    the values the frontend sliders are seeded with when a driver is selected,
    so the sliders start out reflecting that driver's actual behavior and the
    user can then explore "what if this driver braked harder / used their phone
    more" from a real starting point.
    """
    return {factor: round(stats.normalize(factor, features.get(factor, 0.0)), 4) for factor in FACTOR_ORDER}


def compute_safety_score(behaviors: dict) -> float:
    """
    0-100 driver safety score, HIGHER = SAFER, computed directly from behavior
    intensities (each 0-1, already normalized -- these come straight from the
    sliders / normalized_behaviors()):

        safety = 100 - Σ(SAFETY_SCORE_WEIGHTS_i × behavior_i) × 100

    Since the weights are fixed and sum to 1, this is a weighted average of the
    six behaviors, inverted to a safety convention. Raising any single behavior
    can only lower the score -- so "more phone use / harder braking → lower
    safety" always holds, which is the whole point of the what-if sliders.
    """
    risk_fraction = 0.0
    for factor in FACTOR_ORDER:
        w = SAFETY_SCORE_WEIGHTS[factor]
        value = max(0.0, min(1.0, behaviors.get(factor, 0.0)))
        risk_fraction += w * value
    return round((1.0 - risk_fraction) * 100, 2)


def compute_behavior_contributions(behaviors: dict) -> list[dict]:
    """
    Per-factor breakdown of the safety score, reactive to the sliders. Each
    entry is how many points of the 100-point safety score that behavior is
    currently costing: SAFETY_SCORE_WEIGHTS_i × behavior_i × 100. Signed the
    same way as SHAP (positive = increases risk), so this reads consistently
    with explainer.py's breakdown. Σ(contribution) == 100 - safety_score.
    """
    contributions = []
    for factor in FACTOR_ORDER:
        w = SAFETY_SCORE_WEIGHTS[factor]
        value = max(0.0, min(1.0, behaviors.get(factor, 0.0)))
        contributions.append(
            {
                "factor": factor,
                "current_value": round(value, 4),
                "contribution": round(w * value * 100, 2),
            }
        )
    contributions.sort(key=lambda c: c["contribution"], reverse=True)
    return contributions


def _build_synthetic_ml_target(features: dict, rng_seed: int, stats: PopulationStats) -> float:
    """Deterministic-but-noisy synthetic target from TRUE_LATENT_WEIGHTS,
    used only to train the XGBoost model. Not exposed via any API."""
    import random

    rng = random.Random(rng_seed)
    base = 0.0
    for factor in FACTOR_ORDER:
        norm_value = stats.normalize(factor, features.get(factor, 0.0))
        base += TRUE_LATENT_WEIGHTS[factor] * norm_value
    noisy = base + rng.gauss(0, 0.05)
    return max(0.0, min(1.0, noisy)) * 100


class RiskModel:
    """Wraps a trained XGBoost regressor predicting ml_predicted_risk (0-100)
    from the six FACTOR_ORDER features. Independent of slider weights."""

    def __init__(self):
        self.booster: xgb.Booster | None = None
        self.feature_names = FACTOR_ORDER

    def train(self, driver_features: list[dict], stats: PopulationStats, seed: int = 123) -> None:
        import numpy as np

        X = np.array(
            [[f.get(factor, 0.0) for factor in FACTOR_ORDER] for f in driver_features],
            dtype=float,
        )
        y = np.array(
            [
                _build_synthetic_ml_target(f, rng_seed=seed + i, stats=stats)
                for i, f in enumerate(driver_features)
            ],
            dtype=float,
        )

        dtrain = xgb.DMatrix(X, label=y, feature_names=self.feature_names)
        params = {
            "objective": "reg:squarederror",
            "max_depth": 4,
            "eta": 0.1,
            "seed": seed,
            **xgboost_device_params(),
        }
        self.booster = xgb.train(params, dtrain, num_boost_round=80)

    def predict_one(self, features: dict) -> float:
        if self.booster is None:
            raise RuntimeError("RiskModel.train() must be called before predict_one()")
        import numpy as np

        X = np.array([[features.get(factor, 0.0) for factor in FACTOR_ORDER]], dtype=float)
        dmat = xgb.DMatrix(X, feature_names=self.feature_names)
        pred = self.booster.predict(dmat)[0]
        return round(float(max(0.0, min(100.0, pred))), 2)


if __name__ == "__main__":
    from app.data.synthetic_data import generate_driver_population, generate_trip_summaries

    drivers = generate_driver_population(n_drivers=20, seed=1)
    trips = generate_trip_summaries(drivers, trips_per_driver=10, seed=1)
    feats = aggregate_driver_features(trips)
    stats = compute_population_stats(feats)
    print("population stats:", stats.mins, stats.maxs)

    model = RiskModel()
    model.train(feats, stats)

    sample = feats[0]
    weighted = compute_weighted_score(sample, DEFAULT_UI_WEIGHTS, stats)
    ml_risk = model.predict_one(sample)
    print("sample driver:", sample["driver_id"])
    print("weighted_score:", weighted)
    print("ml_predicted_risk:", ml_risk)
