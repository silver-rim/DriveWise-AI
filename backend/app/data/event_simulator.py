"""
Per-trip event log generator.

A real telematics feed would give us a continuous stream of GPS + IMU
samples; a map-matching step would then bucket that stream into road
segments (straight / turn / intersection) and detect discrete events on
top of it. We don't have GPS here, so we simulate the *output* of that
pipeline directly: an abstract sequence of segments, and events emitted
while "inside" each segment. This is a deliberate simplification, called
out explicitly so it's obvious where a real map-matcher would plug in.

Event types:
  - over_speed_limit
  - harsh_acceleration
  - harsh_braking
  - harsh_turn
  - accel_before_turn      (harsh accel immediately preceding a turn segment)
  - brake_after_turn       (harsh brake immediately following a turn segment)
  - frequent_accel_brake   (oscillating accel/brake within a short rolling window)
"""
from __future__ import annotations

import random

SEGMENT_TYPES = ["straight", "turn", "intersection"]

# rough weights: mostly straights, some turns, fewer intersections
SEGMENT_WEIGHTS = [0.62, 0.26, 0.12]


def _build_segment_sequence(rng: random.Random, n_segments: int) -> list[str]:
    return rng.choices(SEGMENT_TYPES, weights=SEGMENT_WEIGHTS, k=n_segments)


def generate_event_log(
    trip_row: dict,
    seed: int | None = None,
) -> list[dict]:
    """
    Build a timestamped, distance-marked event log consistent with the
    trip's aggregate rates (harsh_brake_events_per_100km etc.). The
    aggregate rates drive expected event *counts*; this function places
    those events in time/space and additionally tags technique-specific
    patterns (accel-before-turn, brake-after-turn, frequent accel/brake).
    """
    rng = random.Random(seed if seed is not None else hash(trip_row["trip_id"]) & 0xFFFFFFFF)

    distance_km = trip_row["distance_km"]
    duration_min = trip_row["duration_min"]
    duration_sec = duration_min * 60.0

    # roughly one segment every ~350m of driving
    n_segments = max(4, int(distance_km / 0.35))
    segments = _build_segment_sequence(rng, n_segments)

    # assign each segment a fractional position along the trip (time + distance)
    seg_positions = sorted(rng.uniform(0, 1) for _ in range(n_segments))

    events: list[dict] = []

    def emit(event_type: str, frac: float, severity: float):
        ts = round(frac * duration_sec, 1)
        dist = round(frac * distance_km, 3)
        events.append(
            {
                "event_type": event_type,
                "timestamp_offset_sec": ts,
                "distance_marker_km": dist,
                "severity": round(severity, 2),
            }
        )

    expected_counts = {
        "harsh_braking": trip_row["harsh_brake_events_per_100km"] / 100.0 * distance_km,
        "harsh_acceleration": trip_row["harsh_accel_events_per_100km"] / 100.0 * distance_km,
        "harsh_turn": trip_row["harsh_cornering_events_per_100km"] / 100.0 * distance_km,
        "over_speed_limit": trip_row["speeding_pct_of_trip"] / 100.0 * max(3.0, distance_km / 3.0),
    }

    def poisson_like_count(expected: float) -> int:
        # cheap poisson-ish draw without numpy: sum of bernoulli-ish steps
        base = int(expected)
        frac = expected - base
        return base + (1 if rng.random() < frac else 0)

    turn_indices = [i for i, s in enumerate(segments) if s == "turn"]

    # --- harsh_turn events: attach preferentially to turn segments ---
    n_turn_events = poisson_like_count(expected_counts["harsh_turn"])
    for _ in range(n_turn_events):
        if turn_indices:
            idx = rng.choice(turn_indices)
            frac = seg_positions[idx]
        else:
            frac = rng.uniform(0, 1)
        emit("harsh_turn", frac, severity=rng.uniform(0.4, 1.0))

    # --- harsh_acceleration events, some deliberately placed just before a turn ---
    n_accel_events = poisson_like_count(expected_counts["harsh_acceleration"])
    accel_before_turn_target = max(0, int(n_accel_events * 0.25)) if turn_indices else 0
    placed_before_turn = 0
    for i in range(n_accel_events):
        if placed_before_turn < accel_before_turn_target and turn_indices:
            idx = rng.choice(turn_indices)
            frac = max(0.0, seg_positions[idx] - rng.uniform(0.003, 0.015))
            emit("harsh_acceleration", frac, severity=rng.uniform(0.4, 1.0))
            emit("accel_before_turn", frac, severity=rng.uniform(0.5, 1.0))
            placed_before_turn += 1
        else:
            frac = rng.uniform(0, 1)
            emit("harsh_acceleration", frac, severity=rng.uniform(0.3, 0.9))

    # --- harsh_braking events, some deliberately placed just after a turn ---
    n_brake_events = poisson_like_count(expected_counts["harsh_braking"])
    brake_after_turn_target = max(0, int(n_brake_events * 0.3)) if turn_indices else 0
    placed_after_turn = 0
    for i in range(n_brake_events):
        if placed_after_turn < brake_after_turn_target and turn_indices:
            idx = rng.choice(turn_indices)
            frac = min(1.0, seg_positions[idx] + rng.uniform(0.003, 0.015))
            emit("harsh_braking", frac, severity=rng.uniform(0.4, 1.0))
            emit("brake_after_turn", frac, severity=rng.uniform(0.5, 1.0))
            placed_after_turn += 1
        else:
            frac = rng.uniform(0, 1)
            emit("harsh_braking", frac, severity=rng.uniform(0.3, 0.9))

    # --- over_speed_limit events, mostly on straights/highways ---
    n_speed_events = poisson_like_count(expected_counts["over_speed_limit"])
    for _ in range(n_speed_events):
        frac = rng.uniform(0, 1)
        emit("over_speed_limit", frac, severity=rng.uniform(0.2, 1.0))

    # --- frequent_accel_brake: detect oscillating accel/brake within a
    # rolling 20s window from what we've already placed, then tag it ---
    accel_brake_events = sorted(
        (e for e in events if e["event_type"] in ("harsh_acceleration", "harsh_braking")),
        key=lambda e: e["timestamp_offset_sec"],
    )
    window_sec = 20.0
    i = 0
    flagged_windows = []
    while i < len(accel_brake_events):
        window = [accel_brake_events[i]]
        j = i + 1
        while j < len(accel_brake_events) and accel_brake_events[j]["timestamp_offset_sec"] - window[0]["timestamp_offset_sec"] <= window_sec:
            window.append(accel_brake_events[j])
            j += 1
        types_in_window = {e["event_type"] for e in window}
        if len(window) >= 3 and len(types_in_window) == 2:
            mid = window[len(window) // 2]
            flagged_windows.append(mid)
            i = j
        else:
            i += 1
    for mid_event in flagged_windows:
        frac = mid_event["timestamp_offset_sec"] / duration_sec if duration_sec else 0
        emit("frequent_accel_brake", frac, severity=rng.uniform(0.5, 1.0))

    events.sort(key=lambda e: e["timestamp_offset_sec"])
    return events


if __name__ == "__main__":
    sample_trip = {
        "trip_id": "trip_00001",
        "distance_km": 18.3,
        "duration_min": 27.0,
        "harsh_brake_events_per_100km": 8.0,
        "harsh_accel_events_per_100km": 7.0,
        "harsh_cornering_events_per_100km": 5.0,
        "speeding_pct_of_trip": 15.0,
    }
    log = generate_event_log(sample_trip, seed=1)
    print(f"generated {len(log)} events")
    for e in log[:15]:
        print(e)
