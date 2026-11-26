"""
SHAP attributions + counterfactual search for the ml_predicted_risk model.

- explain_driver(): runs a SHAP TreeExplainer over the trained XGBoost
  booster for one driver's feature row, returning a signed per-factor
  contribution list (positive = increases predicted risk).
- find_counterfactual(): a direct, from-scratch counterfactual search
  (DiCE-style in spirit, no DiCE dependency). For a given factor, it
  perturbs that factor's value down toward the population minimum in small
  steps, re-scoring the model each step, until predicted risk drops by a
  target amount or the population floor is reached. This answers "what
  value would this factor need to reach to meaningfully reduce your risk?"
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import shap

from app.ml.risk_model import FACTOR_ORDER, PopulationStats, RiskModel


@dataclass
class FactorContribution:
    factor: str
    current_value: float
    shap_value: float  # signed: positive increases predicted risk

    def to_dict(self) -> dict:
        return {
            "factor": self.factor,
            "current_value": round(self.current_value, 3),
            "shap_value": round(self.shap_value, 4),
        }


@dataclass
class Counterfactual:
    factor: str
    current_value: float
    target_value: float
    predicted_risk_before: float
    predicted_risk_after: float

    def to_dict(self) -> dict:
        return {
            "factor": self.factor,
            "current_value": round(self.current_value, 3),
            "target_value": round(self.target_value, 3),
            "predicted_risk_before": round(self.predicted_risk_before, 2),
            "predicted_risk_after": round(self.predicted_risk_after, 2),
            "risk_reduction": round(self.predicted_risk_before - self.predicted_risk_after, 2),
        }


class RiskExplainer:
    def __init__(self, model: RiskModel, stats: PopulationStats):
        self.model = model
        self.stats = stats
        self._shap_explainer = shap.TreeExplainer(model.booster)

    def explain_driver(self, features: dict) -> list[FactorContribution]:
        x = np.array([[features.get(f, 0.0) for f in FACTOR_ORDER]], dtype=float)
        shap_values = self._shap_explainer.shap_values(x)[0]
        contributions = [
            FactorContribution(
                factor=factor,
                current_value=features.get(factor, 0.0),
                shap_value=float(shap_values[i]),
            )
            for i, factor in enumerate(FACTOR_ORDER)
        ]
        contributions.sort(key=lambda c: abs(c.shap_value), reverse=True)
        return contributions

    def find_counterfactual(
        self,
        features: dict,
        factor: str,
        target_reduction: float = 8.0,
        n_steps: int = 25,
    ) -> Counterfactual:
        """
        Perturb `factor` downward from its current value toward the
        population minimum in `n_steps` increments, re-scoring the model at
        each step, and return the first value that reduces predicted risk
        by at least `target_reduction` points (or the population floor, if
        the target is never reached).
        """
        baseline_risk = self.model.predict_one(features)
        current_value = features.get(factor, 0.0)
        floor = self.stats.mins.get(factor, 0.0)

        if current_value <= floor:
            return Counterfactual(factor, current_value, current_value, baseline_risk, baseline_risk)

        best_value = current_value
        best_risk = baseline_risk
        for step in range(1, n_steps + 1):
            candidate_value = current_value - (current_value - floor) * (step / n_steps)
            candidate_features = dict(features)
            candidate_features[factor] = candidate_value
            candidate_risk = self.model.predict_one(candidate_features)

            best_value, best_risk = candidate_value, candidate_risk
            if baseline_risk - candidate_risk >= target_reduction:
                break

        return Counterfactual(
            factor=factor,
            current_value=current_value,
            target_value=best_value,
            predicted_risk_before=baseline_risk,
            predicted_risk_after=best_risk,
        )

    def top_counterfactuals(self, features: dict, n: int = 3) -> list[Counterfactual]:
        contributions = self.explain_driver(features)
        # only counterfactual-search factors that are actually pushing risk up
        risk_increasing = [c for c in contributions if c.shap_value > 0][:n]
        return [self.find_counterfactual(features, c.factor) for c in risk_increasing]


if __name__ == "__main__":
    from app.data.synthetic_data import generate_driver_population, generate_trip_summaries
    from app.ml.risk_model import aggregate_driver_features, compute_population_stats

    drivers = generate_driver_population(n_drivers=20, seed=1)
    trips = generate_trip_summaries(drivers, trips_per_driver=10, seed=1)
    feats = aggregate_driver_features(trips)
    stats = compute_population_stats(feats)

    model = RiskModel()
    model.train(feats, stats)

    explainer = RiskExplainer(model, stats)

    # pick the highest-risk driver in the sample for a meaningful demo
    scored = sorted(feats, key=lambda f: model.predict_one(f), reverse=True)
    sample = scored[0]
    print("driver:", sample["driver_id"], "ml_predicted_risk:", model.predict_one(sample))

    contributions = explainer.explain_driver(sample)
    print("\nSHAP contributions:")
    for c in contributions:
        print(" ", c.to_dict())

    print("\nTop counterfactuals:")
    for cf in explainer.top_counterfactuals(sample):
        print(" ", cf.to_dict())
