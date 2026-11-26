"use client";

// Population-typical fuel economy baseline for a rough "vs average" framing.
const POPULATION_BASELINE_L_PER_100KM = 7.5;

/**
 * Small stat card linking smoothness to fuel savings -- fuel_economy_l_per_100km
 * is itself generated as a function of harsh-event frequency and speed
 * variance in synthetic_data.py, so a lower number here is a direct
 * consequence of smoother driving.
 */
export default function FuelEconomyBadge({ fuelEconomy = null }) {
  const delta = fuelEconomy != null ? fuelEconomy - POPULATION_BASELINE_L_PER_100KM : null;
  const better = delta != null && delta < 0;

  return (
    <div className="panel p-5 flex items-center gap-4">
      <div className="text-3xl" aria-hidden="true">
        ⛽
      </div>
      <div className="flex-1">
        <div className="text-xs uppercase tracking-widest text-slate-400">Fuel Economy</div>
        <div className="readout text-2xl font-bold text-slate-100">
          {fuelEconomy != null ? fuelEconomy.toFixed(2) : "—"}{" "}
          <span className="text-sm font-normal text-slate-400">L/100km</span>
        </div>
        {delta != null && (
          <div className={`text-xs mt-0.5 ${better ? "text-teal-400" : "text-amber-400"}`}>
            {better ? "▼" : "▲"} {Math.abs(delta).toFixed(2)} L/100km {better ? "better" : "worse"} than typical
          </div>
        )}
      </div>
    </div>
  );
}
