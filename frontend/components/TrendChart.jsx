"use client";

import { useMemo } from "react";
import { Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { FACTORS, FACTOR_WEIGHTS } from "../lib/constants";

// Trip-relative score: same fixed-weight-sum-of-normalized-behaviors shape as
// the backend's compute_safety_score, but normalized against this driver's own
// trip history (min/max across their trips) rather than the full population
// stats /api/score uses. That makes it a *relative* trend within one driver's
// history, not directly comparable across drivers -- good enough for "am I
// trending better or worse," which is what a trend sparkline is for. Uses the
// same fixed FACTOR_WEIGHTS as the safety score (not the what-if sliders), so
// the trend reflects real per-trip behavior, not the simulator.
function computeTripRelativeScores(trips) {
  if (!trips.length) return [];

  const bounds = {};
  for (const f of FACTORS) {
    const values = trips.map((t) => t[f.key] ?? 0);
    bounds[f.key] = { min: Math.min(...values), max: Math.max(...values) };
  }

  return trips
    .slice()
    .sort((a, b) => new Date(a.trip_date) - new Date(b.trip_date))
    .map((trip) => {
      let riskFraction = 0;
      for (const f of FACTORS) {
        const { min, max } = bounds[f.key];
        const norm = max > min ? (trip[f.key] - min) / (max - min) : 0;
        riskFraction += (FACTOR_WEIGHTS[f.key] ?? 0) * norm;
      }
      return {
        date: new Date(trip.trip_date).toLocaleDateString(undefined, { month: "short", day: "numeric" }),
        score: Math.round((1 - riskFraction) * 100),
      };
    });
}

export default function TrendChart({ trips = [] }) {
  const data = useMemo(() => computeTripRelativeScores(trips), [trips]);

  return (
    <div className="panel p-5">
      <h2 className="font-display text-sm uppercase tracking-widest text-teal-400 mb-1">Score Trend</h2>
      <p className="text-xs text-slate-500 mb-3">Trip-relative safety score, recent trips</p>

      {data.length < 2 ? (
        <p className="text-sm text-slate-500">Not enough trips to chart a trend.</p>
      ) : (
        <div className="h-40">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={data} margin={{ top: 8, right: 8, bottom: 0, left: -20 }}>
              <XAxis dataKey="date" stroke="#374761" fontSize={10} tickLine={false} />
              <YAxis domain={[0, 100]} stroke="#374761" fontSize={10} tickLine={false} width={30} />
              <Tooltip
                contentStyle={{
                  background: "#0d1220",
                  border: "1px solid #26324a",
                  borderRadius: 8,
                  fontSize: 12,
                }}
                labelStyle={{ color: "#94a3b8" }}
              />
              <Line
                type="monotone"
                dataKey="score"
                stroke="#2dd4bf"
                strokeWidth={2}
                dot={{ r: 2, fill: "#2dd4bf" }}
                activeDot={{ r: 4 }}
                isAnimationActive={true}
              />
            </LineChart>
          </ResponsiveContainer>
        </div>
      )}
    </div>
  );
}
