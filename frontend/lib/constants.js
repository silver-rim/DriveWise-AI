export const FACTORS = [
  { key: "harsh_brake_events_per_100km", label: "Harsh Braking", unit: "/100km" },
  { key: "harsh_accel_events_per_100km", label: "Harsh Acceleration", unit: "/100km" },
  { key: "harsh_cornering_events_per_100km", label: "Harsh Cornering", unit: "/100km" },
  { key: "speeding_pct_of_trip", label: "Speeding", unit: "% of trip" },
  { key: "night_driving", label: "Night Driving", unit: "" },
  { key: "phone_distraction_pct", label: "Phone Distraction", unit: "% of trip" },
];

// Fixed per-factor weights used to combine behaviors into the safety score.
// Mirrors SAFETY_SCORE_WEIGHTS in backend/app/ml/risk_model.py -- keep in sync.
// Used by TrendChart for the trip-relative sparkline so its shape matches the
// backend's safety score.
export const FACTOR_WEIGHTS = {
  harsh_brake_events_per_100km: 0.28,
  harsh_accel_events_per_100km: 0.16,
  harsh_cornering_events_per_100km: 0.12,
  speeding_pct_of_trip: 0.24,
  night_driving: 0.08,
  phone_distraction_pct: 0.12,
};

// Neutral fallback behaviors (all mid-range) used only before a driver's real
// baseline has loaded. Once a driver is selected the sliders are seeded from
// that driver's actual telematics (score response's baseline_behaviors).
export const EMPTY_BEHAVIORS = FACTORS.reduce((acc, f) => {
  acc[f.key] = 0;
  return acc;
}, {});

export const EVENT_META = {
  over_speed_limit: { label: "Over Speed Limit", icon: "⚡" },
  harsh_acceleration: { label: "Harsh Acceleration", icon: "▲" },
  harsh_braking: { label: "Harsh Braking", icon: "▼" },
  harsh_turn: { label: "Harsh Turn", icon: "↻" },
  accel_before_turn: { label: "Accel Before Turn", icon: "❗" },
  brake_after_turn: { label: "Brake After Turn", icon: "❗" },
  frequent_accel_brake: { label: "Jerky Driving", icon: "↔" },
};

export function tierLabel(tier) {
  if (tier === "reinforcement") return "Reinforcement";
  if (tier === "targeted_tips") return "Targeted Tips";
  return "Structured Plan";
}
