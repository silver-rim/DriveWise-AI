"use client";

import { useEffect, useRef, useState } from "react";
import { FACTORS } from "../lib/constants";

const DEBOUNCE_MS = 200;

/**
 * "Remote controls" -- one slider per driving behavior. Each slider is a 0-100%
 * behavior intensity (0 = least risky seen in the population, 100% = worst) and
 * is seeded from the selected driver's real telematics. Dragging a slider up
 * simulates "what if this driver did more of this behavior" and always lowers
 * the safety score (see compute_safety_score in backend/app/ml/risk_model.py).
 * Each slider is independent and reads its own value directly.
 */
export default function ControlPanel({ behaviors, baseline, onChange }) {
  const [localBehaviors, setLocalBehaviors] = useState(behaviors);
  const debounceRef = useRef(null);

  useEffect(() => {
    setLocalBehaviors(behaviors);
  }, [behaviors]);

  function handleSlide(key, value) {
    const next = { ...localBehaviors, [key]: value };
    setLocalBehaviors(next);

    if (debounceRef.current) clearTimeout(debounceRef.current);
    debounceRef.current = setTimeout(() => {
      onChange(next);
    }, DEBOUNCE_MS);
  }

  function handleReset() {
    if (debounceRef.current) clearTimeout(debounceRef.current);
    setLocalBehaviors(baseline);
    onChange(baseline);
  }

  return (
    <div className="panel p-5">
      <div className="flex items-center justify-between mb-4">
        <div>
          <h2 className="font-display text-sm uppercase tracking-widest text-teal-400">Remote Controls</h2>
          <p className="text-[11px] text-slate-500 mt-0.5">
            What-if behavior simulator &mdash; seeded from this driver&apos;s real trips
          </p>
        </div>
        <button
          type="button"
          onClick={handleReset}
          className="text-xs uppercase tracking-wide px-3 py-1.5 rounded-md border border-asphalt-600 text-slate-300 hover:border-teal-500 hover:text-teal-300 transition-colors"
        >
          Reset to actual
        </button>
      </div>

      <div className="space-y-5">
        {FACTORS.map((factor) => {
          const raw = localBehaviors[factor.key] ?? 0;
          const pct = Math.round(Math.min(1, Math.max(0, raw)) * 100);
          return (
            <div key={factor.key}>
              <div className="flex justify-between items-baseline mb-1.5">
                <label htmlFor={`slider-${factor.key}`} className="text-sm text-slate-200">
                  {factor.label}
                </label>
                <span className="readout text-xs text-teal-400">{pct}%</span>
              </div>
              <input
                id={`slider-${factor.key}`}
                type="range"
                min="0"
                max="1"
                step="0.01"
                value={raw}
                onChange={(e) => handleSlide(factor.key, parseFloat(e.target.value))}
                className="w-full accent-teal-500 cursor-pointer"
                aria-valuetext={`${pct}% intensity`}
              />
            </div>
          );
        })}
      </div>
    </div>
  );
}
