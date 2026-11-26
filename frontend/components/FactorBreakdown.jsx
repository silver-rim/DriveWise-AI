"use client";

import { FACTORS } from "../lib/constants";

const factorLabel = (key) => FACTORS.find((f) => f.key === key)?.label || key;

function SignedBarRow({ label, value, maxAbs }) {
  const pct = (Math.abs(value) / maxAbs) * 50; // half-width max, since bar can go either direction
  const positive = value >= 0;
  return (
    <div>
      <div className="flex justify-between text-xs mb-1">
        <span className="text-slate-300">{label}</span>
        <span className={`readout ${positive ? "text-danger-400" : "text-teal-400"}`}>
          {positive ? "+" : ""}
          {value.toFixed(2)}
        </span>
      </div>
      <div className="relative h-3 rounded bg-asphalt-700 overflow-hidden">
        <div className="absolute left-1/2 top-0 bottom-0 w-px bg-asphalt-500" />
        <div
          className={`absolute top-0 bottom-0 rounded transition-all duration-500 ${
            positive ? "bg-danger-500 left-1/2" : "bg-teal-500 right-1/2"
          }`}
          style={{ width: `${pct}%` }}
        />
      </div>
    </div>
  );
}

/**
 * Two synchronized breakdowns, both signed the same way (positive = increases
 * risk), so they read consistently despite explaining two different scores:
 *
 * - "Your Adjustable View" (weightedContributions, from /api/score) reacts
 *   live to the ControlPanel sliders -- how many points of the safety score
 *   each factor is currently costing you at the current behavior levels.
 * - "Model's Independent Read" (contributions, from /api/explain, SHAP) is
 *   fixed -- it explains ml_predicted_risk, which by design never changes
 *   with the sliders (see risk_model.py). This is what shows the gap
 *   between the simulated behaviors and what the model reads on real data.
 */
export default function FactorBreakdown({ contributions = [], weightedContributions = [] }) {
  const hasWeighted = weightedContributions.length > 0;
  const hasShap = contributions.length > 0;

  if (!hasWeighted && !hasShap) {
    return (
      <div className="panel p-5">
        <h2 className="font-display text-sm uppercase tracking-widest text-teal-400 mb-4">Factor Breakdown</h2>
        <p className="text-sm text-slate-500">No explanation data yet.</p>
      </div>
    );
  }

  const weightedMaxAbs = Math.max(...weightedContributions.map((c) => Math.abs(c.contribution)), 0.01);
  const shapMaxAbs = Math.max(...contributions.map((c) => Math.abs(c.shap_value)), 0.01);

  return (
    <div className="panel p-5">
      <h2 className="font-display text-sm uppercase tracking-widest text-teal-400 mb-4">Factor Breakdown</h2>

      {hasWeighted && (
        <div className="mb-5">
          <div className="flex items-center gap-2 mb-1">
            <span className="inline-block h-1.5 w-1.5 rounded-full bg-amber-400 animate-pulse" />
            <span className="text-xs font-semibold text-amber-300">Your Adjustable View</span>
          </div>
          <p className="text-[11px] text-slate-500 mb-3">
            Points of your safety score each factor costs at the current behavior levels -- updates live
          </p>
          <div className="space-y-2.5">
            {weightedContributions.map((c) => (
              <SignedBarRow key={c.factor} label={factorLabel(c.factor)} value={c.contribution} maxAbs={weightedMaxAbs} />
            ))}
          </div>
        </div>
      )}

      {hasShap && (
        <div className={hasWeighted ? "pt-4 border-t border-asphalt-700" : ""}>
          <div className="flex items-center gap-2 mb-1">
            <span className="inline-block h-1.5 w-1.5 rounded-full bg-slate-500" />
            <span className="text-xs font-semibold text-slate-400">Model&apos;s Independent Read</span>
          </div>
          <p className="text-[11px] text-slate-500 mb-3">
            SHAP contribution to ml_predicted_risk -- fixed, doesn&apos;t change with the sliders
          </p>
          <div className="space-y-2.5">
            {contributions.map((c) => (
              <SignedBarRow key={c.factor} label={factorLabel(c.factor)} value={c.shap_value} maxAbs={shapMaxAbs} />
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
