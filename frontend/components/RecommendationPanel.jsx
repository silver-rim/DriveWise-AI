"use client";

import { tierLabel } from "../lib/constants";

const TIER_STYLES = {
  reinforcement: {
    border: "border-teal-600/50",
    badge: "bg-teal-500/15 text-teal-300 border-teal-500/40",
  },
  targeted_tips: {
    border: "border-amber-600/50",
    badge: "bg-amber-500/15 text-amber-300 border-amber-500/40",
  },
  structured_plan: {
    border: "border-danger-600/60",
    badge: "bg-danger-500/15 text-danger-300 border-danger-500/40",
  },
};

/**
 * Renders the tiered plan (structured, from recommendations.py) alongside
 * the LLM-phrased coaching text (from coach.py) that was grounded in it.
 * Visually more prominent when the tier is structured_plan (score < 60).
 */
export default function RecommendationPanel({ coach, loading = false }) {
  if (loading) {
    return (
      <div className="panel p-5">
        <h2 className="font-display text-sm uppercase tracking-widest text-teal-400 mb-4">Coaching</h2>
        <p className="text-sm text-slate-500">Generating coaching guidance…</p>
      </div>
    );
  }

  if (!coach) return null;

  const { recommendations, message, source } = coach;
  const tier = recommendations.tier;
  const style = TIER_STYLES[tier] || TIER_STYLES.targeted_tips;
  const emphasized = tier === "structured_plan";

  return (
    <div className={`panel p-6 border-2 ${style.border} ${emphasized ? "shadow-glow-danger" : ""}`}>
      <div className="flex items-center justify-between mb-4">
        <h2 className="font-display text-sm uppercase tracking-widest text-teal-400">Coaching</h2>
        <span className={`text-[11px] uppercase tracking-wide px-2.5 py-1 rounded-full border ${style.badge}`}>
          {tierLabel(tier)}
        </span>
      </div>

      <p className={`text-slate-100 leading-relaxed ${emphasized ? "text-base" : "text-sm"}`}>{message}</p>
      <div className="mt-2 text-[11px] text-slate-500">
        {source === "llm" ? "Phrased by Claude, grounded in the plan below" : "Deterministic template (no LLM configured)"}
      </div>

      {recommendations.items.length > 0 && (
        <div className="mt-5 space-y-3">
          {recommendations.items.map((item) => (
            <div key={item.factor} className="rounded-lg border border-asphalt-700 bg-asphalt-800/60 p-3">
              <div className="flex justify-between items-baseline">
                <span className="text-sm text-slate-200">
                  {item.priority}. {item.factor_label}
                </span>
                <span className="readout text-xs text-slate-400">
                  {item.current}
                  {item.target != null && <> → <span className="text-teal-400">{item.target}</span></>}
                </span>
              </div>
              {item.context && <p className="text-xs text-slate-500 mt-1">{item.context}</p>}
            </div>
          ))}
        </div>
      )}

      {recommendations.notes.length > 0 && (
        <ul className="mt-3 space-y-1">
          {recommendations.notes.map((note, i) => (
            <li key={i} className="text-xs text-amber-300/90">
              ⚠ {note}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
