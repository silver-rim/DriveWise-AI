"use client";

import { useEffect, useState } from "react";

const WIDTH = 320;
const HEIGHT = 210;
const CX = WIDTH / 2;
const CY = 190;
const RADIUS = 150;
const STROKE = 22;

// value 0-100 -> point on the semicircle arc (0 = left, 100 = right, through the top)
function pointForValue(value, radius = RADIUS) {
  const angle = Math.PI * (1 - value / 100);
  return {
    x: CX + radius * Math.cos(angle),
    y: CY - radius * Math.sin(angle),
  };
}

function arcPath(fromValue, toValue, radius = RADIUS) {
  const start = pointForValue(fromValue, radius);
  const end = pointForValue(toValue, radius);
  const largeArc = toValue - fromValue > 100 ? 1 : 0;
  // sweep=1 draws clockwise from `start` to `end`, which for our left->right
  // arc orientation traces the correct band along the top of the semicircle.
  return `M ${start.x} ${start.y} A ${radius} ${radius} 0 ${largeArc} 1 ${end.x} ${end.y}`;
}

// needle rotation: -90deg at value=0 (pointing left), 0deg at 50 (up), +90deg at 100 (right)
function needleRotation(value) {
  return -90 + (Math.max(0, Math.min(100, value)) / 100) * 180;
}

/**
 * Custom animated SVG radial gauge (0-100), color-banded red/amber/green.
 * weighted_score drives the primary needle (higher = safer, per risk_model.py
 * convention). ml_predicted_risk is shown as a secondary marker plotted at
 * (100 - ml_predicted_risk) so it lands on the same visual scale -- a low
 * independent risk read appears toward the same "good" end as a high
 * weighted_score.
 */
export default function RiskGauge({ weightedScore = 0, mlPredictedRisk = null }) {
  const [animatedScore, setAnimatedScore] = useState(weightedScore);

  useEffect(() => {
    // allow the CSS transition to animate from the previous value
    const raf = requestAnimationFrame(() => setAnimatedScore(weightedScore));
    return () => cancelAnimationFrame(raf);
  }, [weightedScore]);

  const rotation = needleRotation(animatedScore);
  const secondaryPosition = mlPredictedRisk != null ? 100 - mlPredictedRisk : null;
  const secondaryPoint = secondaryPosition != null ? pointForValue(secondaryPosition, RADIUS) : null;

  const bandColor =
    weightedScore >= 80 ? "text-teal-400" : weightedScore >= 60 ? "text-amber-400" : "text-danger-500";
  const glow = weightedScore >= 80 ? "shadow-glow" : weightedScore >= 60 ? "shadow-glow-amber" : "shadow-glow-danger";

  return (
    <div className={`panel ${glow} p-6 flex flex-col items-center`}>
      <svg
        viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
        width="100%"
        role="img"
        aria-label={`Driver safety score ${weightedScore} out of 100`}
      >
        {/* band backgrounds */}
        <path d={arcPath(0, 60)} fill="none" stroke="#3f1d1d" strokeWidth={STROKE} strokeLinecap="round" />
        <path d={arcPath(60, 80)} fill="none" stroke="#3f321a" strokeWidth={STROKE} strokeLinecap="round" />
        <path d={arcPath(80, 100)} fill="none" stroke="#123b36" strokeWidth={STROKE} strokeLinecap="round" />

        {/* active color bands (bright) */}
        <path d={arcPath(0, 60)} fill="none" stroke="#ef4444" strokeOpacity="0.85" strokeWidth={STROKE - 12} strokeLinecap="round" />
        <path d={arcPath(60, 80)} fill="none" stroke="#f59e0b" strokeOpacity="0.85" strokeWidth={STROKE - 12} strokeLinecap="round" />
        <path d={arcPath(80, 100)} fill="none" stroke="#2dd4bf" strokeOpacity="0.85" strokeWidth={STROKE - 12} strokeLinecap="round" />

        {/* tick marks every 10 */}
        {Array.from({ length: 11 }, (_, i) => i * 10).map((v) => {
          const inner = pointForValue(v, RADIUS - STROKE / 2 - 4);
          const outer = pointForValue(v, RADIUS - STROKE / 2 + 4);
          return (
            <line
              key={v}
              x1={inner.x}
              y1={inner.y}
              x2={outer.x}
              y2={outer.y}
              stroke="#374761"
              strokeWidth="2"
            />
          );
        })}

        {/* secondary marker: independent ml_predicted_risk read */}
        {secondaryPoint && (
          <g style={{ transition: "transform 0.7s cubic-bezier(0.22, 1, 0.36, 1)" }}>
            <circle
              cx={secondaryPoint.x}
              cy={secondaryPoint.y}
              r="7"
              fill="#0a0e17"
              stroke="#f8fafc"
              strokeWidth="2.5"
            />
          </g>
        )}

        {/* needle */}
        <g
          style={{
            transform: `rotate(${rotation}deg)`,
            transformOrigin: `${CX}px ${CY}px`,
            transition: "transform 0.8s cubic-bezier(0.22, 1, 0.36, 1)",
          }}
        >
          <line x1={CX} y1={CY} x2={CX} y2={CY - RADIUS + 34} stroke="#f8fafc" strokeWidth="4" strokeLinecap="round" />
          <circle cx={CX} cy={CY} r="9" fill="#f8fafc" />
        </g>
      </svg>

      <div className="text-center -mt-4">
        <div className={`readout text-5xl font-bold ${bandColor}`}>{Math.round(weightedScore)}</div>
        <div className="text-xs uppercase tracking-widest text-slate-400 mt-1">Safety Score</div>
        {mlPredictedRisk != null && (
          <div className="mt-3 flex items-center justify-center gap-2 text-xs text-slate-400">
            <span className="inline-block h-2.5 w-2.5 rounded-full border-2 border-slate-100 bg-asphalt-950" />
            <span>
              Independent model risk read:{" "}
              <span className="readout text-slate-200">{mlPredictedRisk.toFixed(1)}</span>/100
            </span>
          </div>
        )}
      </div>
    </div>
  );
}
