"""
Synthetic trip-summary generator.

Produces per-trip aggregate telematics rows for a population of synthetic
drivers, each assigned a hidden "archetype" that biases their base rates.
The archetype is an internal simulation knob only -- it is never exposed
to the API or the frontend, which only ever see the numeric factors below.

This is a deliberate stand-in for a real telematics feed. A production
system would compute these same aggregate columns (harsh_brake_events_per_100km,
speeding_pct_of_trip, etc.) from raw OBD-II / phone-sensor streams; nothing
downstream of this module needs to know whether the numbers came from a
simulator or a real device.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

ARCHETYPES = [
    "steady_commuter",
    "urban_aggressive",
    "night_owl",
    "highway_speeder",
    "distracted",
]

# Base rates per archetype. Each factor is (mean, std) for a per-driver
# gaussian draw that stays fixed across that driver's trips (their "true"
# skill level), with additional per-trip noise layered on top in
# generate_trip_summaries().
ARCHETYPE_BASE_RATES = {
    "steady_commuter": {
        "harsh_brake_events_per_100km": (2.0, 0.6),
        "harsh_accel_events_per_100km": (1.8, 0.5),
        "harsh_cornering_events_per_100km": (1.2, 0.4),
        "speeding_pct_of_trip": (4.0, 2.0),
        "night_driving_prob": 0.08,
        "phone_distraction_pct": (1.0, 0.6),
        "avg_speed_kmh": (42.0, 6.0),
    },
    "urban_aggressive": {
        "harsh_brake_events_per_100km": (9.5, 2.2),
        "harsh_accel_events_per_100km": (9.0, 2.0),
        "harsh_cornering_events_per_100km": (6.5, 1.8),
        "speeding_pct_of_trip": (18.0, 6.0),
        "night_driving_prob": 0.18,
        "phone_distraction_pct": (5.0, 2.5),
        "avg_speed_kmh": (38.0, 8.0),
    },
    "night_owl": {
        "harsh_brake_events_per_100km": (4.5, 1.4),
        "harsh_accel_events_per_100km": (4.0, 1.2),
        "harsh_cornering_events_per_100km": (3.0, 1.0),
        "speeding_pct_of_trip": (12.0, 5.0),
        "night_driving_prob": 0.72,
        "phone_distraction_pct": (2.5, 1.2),
        "avg_speed_kmh": (55.0, 10.0),
    },
    "highway_speeder": {
        "harsh_brake_events_per_100km": (3.0, 1.0),
        "harsh_accel_events_per_100km": (3.5, 1.1),
        "harsh_cornering_events_per_100km": (1.5, 0.6),
        "speeding_pct_of_trip": (32.0, 8.0),
        "night_driving_prob": 0.15,
        "phone_distraction_pct": (1.5, 0.8),
        "avg_speed_kmh": (95.0, 15.0),
    },
    "distracted": {
        "harsh_brake_events_per_100km": (7.0, 2.0),
        "harsh_accel_events_per_100km": (6.0, 1.8),
        "harsh_cornering_events_per_100km": (4.5, 1.5),
        "speeding_pct_of_trip": (10.0, 4.0),
        "night_driving_prob": 0.20,
        "phone_distraction_pct": (18.0, 6.0),
        "avg_speed_kmh": (40.0, 7.0),
    },
}

FACTOR_KEYS = [
    "harsh_brake_events_per_100km",
    "harsh_accel_events_per_100km",
    "harsh_cornering_events_per_100km",
    "speeding_pct_of_trip",
    "phone_distraction_pct",
]


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


@dataclass
class DriverProfile:
    driver_id: str
    archetype: str
    # per-driver fixed drift multipliers, one per factor, drawn once so a
    # driver's trips cluster around a personal baseline rather than the
    # raw archetype mean every time.
    drift: dict = field(default_factory=dict)


def generate_driver_population(n_drivers: int = 40, seed: int = 42) -> list[DriverProfile]:
    rng = random.Random(seed)
    drivers = []
    for i in range(n_drivers):
        archetype = ARCHETYPES[i % len(ARCHETYPES)]
        # shuffle which archetype after the round-robin seed so population
        # isn't perfectly uniform; still deterministic given `seed`.
        if rng.random() < 0.3:
            archetype = rng.choice(ARCHETYPES)
        drift = {k: rng.gauss(1.0, 0.12) for k in FACTOR_KEYS}
        drivers.append(
            DriverProfile(
                driver_id=f"drv_{i:03d}",
                archetype=archetype,
                drift=drift,
            )
        )
    return drivers


def generate_trip_summaries(
    drivers: list[DriverProfile],
    trips_per_driver: int = 30,
    seed: int = 7,
    start_date: datetime | None = None,
) -> list[dict]:
    """Generate flat trip-summary rows (dicts) for the given driver population."""
    rng = random.Random(seed)
    start_date = start_date or (datetime.now(timezone.utc) - timedelta(days=trips_per_driver * 2))

    rows: list[dict] = []
    trip_counter = 0
    for driver in drivers:
        rates = ARCHETYPE_BASE_RATES[driver.archetype]
        trip_date = start_date
        for _ in range(trips_per_driver):
            trip_counter += 1
            trip_date = trip_date + timedelta(hours=rng.uniform(18, 54))

            distance_km = max(1.5, rng.gauss(14.0, 8.0))
            duration_min = max(3.0, distance_km / max(15.0, rng.gauss(*rates["avg_speed_kmh"])) * 60.0)

            def factor(key: str, lo: float = 0.0, hi: float = 1e9) -> float:
                mean, std = rates[key]
                base = rng.gauss(mean, std) * driver.drift[key]
                # small independent per-trip noise on top of the driver drift
                noisy = base * rng.gauss(1.0, 0.10)
                return _clamp(noisy, lo, hi)

            harsh_brake = factor("harsh_brake_events_per_100km", 0)
            harsh_accel = factor("harsh_accel_events_per_100km", 0)
            harsh_corner = factor("harsh_cornering_events_per_100km", 0)
            speeding_pct = factor("speeding_pct_of_trip", 0, 100)
            phone_pct = factor("phone_distraction_pct", 0, 100)

            night_driving = 1 if rng.random() < rates["night_driving_prob"] else 0
            avg_speed = max(8.0, rng.gauss(*rates["avg_speed_kmh"]))
            max_speed = avg_speed * rng.uniform(1.25, 1.9)

            # Fuel economy: smoother driving (fewer harsh events, lower speed
            # variance) yields better economy. Baseline ~7 L/100km, penalized
            # by harsh-event density and speed spread, plus gaussian noise.
            speed_variance_penalty = (max_speed - avg_speed) / max(avg_speed, 1.0)
            harshness = harsh_brake + harsh_accel + harsh_corner
            fuel_economy = (
                6.5
                + 0.10 * harshness
                + 2.5 * speed_variance_penalty
                + 0.015 * speeding_pct
                + rng.gauss(0, 0.4)
            )
            fuel_economy = _clamp(fuel_economy, 4.0, 20.0)

            rows.append(
                {
                    "driver_id": driver.driver_id,
                    "trip_id": f"trip_{trip_counter:05d}",
                    "trip_date": trip_date.isoformat(),
                    "archetype": driver.archetype,
                    "distance_km": round(distance_km, 2),
                    "duration_min": round(duration_min, 2),
                    "avg_speed_kmh": round(avg_speed, 2),
                    "max_speed_kmh": round(max_speed, 2),
                    "fuel_economy_l_per_100km": round(fuel_economy, 2),
                    "harsh_brake_events_per_100km": round(harsh_brake, 2),
                    "harsh_accel_events_per_100km": round(harsh_accel, 2),
                    "harsh_cornering_events_per_100km": round(harsh_corner, 2),
                    "speeding_pct_of_trip": round(speeding_pct, 2),
                    "night_driving": night_driving,
                    "phone_distraction_pct": round(phone_pct, 2),
                }
            )
    return rows


if __name__ == "__main__":
    drivers = generate_driver_population(n_drivers=5, seed=1)
    trips = generate_trip_summaries(drivers, trips_per_driver=3, seed=1)
    for row in trips[:6]:
        print(row)
