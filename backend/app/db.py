"""
SQLite persistence for generated drivers/trips/events.

Deliberately plain sqlite3 (no ORM) -- the schema is small and stable.
Swapping to Postgres later means swapping the connection factory and, if
needed, the handful of raw SQL statements below; nothing else in the app
touches SQL directly except this module.

On first run (empty DB) we generate the full synthetic population and
event logs and insert them once. On subsequent runs/restarts we just read
what's already there, so trip history is stable across requests instead of
being regenerated every time the process starts.
"""
from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path

DB_PATH = Path(os.environ.get("DRIVEWISE_DB_PATH", Path(__file__).resolve().parent.parent / "drivewise.db"))

N_DRIVERS = int(os.environ.get("DRIVEWISE_N_DRIVERS", "40"))
TRIPS_PER_DRIVER = int(os.environ.get("DRIVEWISE_TRIPS_PER_DRIVER", "30"))
SEED = int(os.environ.get("DRIVEWISE_SEED", "42"))

SCHEMA = """
CREATE TABLE IF NOT EXISTS drivers (
    driver_id TEXT PRIMARY KEY,
    archetype TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS trips (
    trip_id TEXT PRIMARY KEY,
    driver_id TEXT NOT NULL REFERENCES drivers(driver_id),
    trip_date TEXT NOT NULL,
    distance_km REAL NOT NULL,
    duration_min REAL NOT NULL,
    avg_speed_kmh REAL NOT NULL,
    max_speed_kmh REAL NOT NULL,
    fuel_economy_l_per_100km REAL NOT NULL,
    harsh_brake_events_per_100km REAL NOT NULL,
    harsh_accel_events_per_100km REAL NOT NULL,
    harsh_cornering_events_per_100km REAL NOT NULL,
    speeding_pct_of_trip REAL NOT NULL,
    night_driving INTEGER NOT NULL,
    phone_distraction_pct REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_trips_driver ON trips(driver_id);

CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    trip_id TEXT NOT NULL REFERENCES trips(trip_id),
    event_type TEXT NOT NULL,
    timestamp_offset_sec REAL NOT NULL,
    distance_marker_km REAL NOT NULL,
    severity REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_events_trip ON events(trip_id);
"""


@contextmanager
def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    with get_connection() as conn:
        conn.executescript(SCHEMA)


def is_seeded() -> bool:
    with get_connection() as conn:
        row = conn.execute("SELECT COUNT(*) AS c FROM drivers").fetchone()
        return row["c"] > 0


def seed_if_empty() -> None:
    if is_seeded():
        return

    # local imports to avoid a hard import-order dependency at module load time
    from app.data.event_simulator import generate_event_log
    from app.data.synthetic_data import generate_driver_population, generate_trip_summaries

    drivers = generate_driver_population(n_drivers=N_DRIVERS, seed=SEED)
    trips = generate_trip_summaries(drivers, trips_per_driver=TRIPS_PER_DRIVER, seed=SEED)

    with get_connection() as conn:
        conn.executemany(
            "INSERT INTO drivers (driver_id, archetype) VALUES (?, ?)",
            [(d.driver_id, d.archetype) for d in drivers],
        )
        conn.executemany(
            """INSERT INTO trips (
                trip_id, driver_id, trip_date, distance_km, duration_min,
                avg_speed_kmh, max_speed_kmh, fuel_economy_l_per_100km,
                harsh_brake_events_per_100km, harsh_accel_events_per_100km,
                harsh_cornering_events_per_100km, speeding_pct_of_trip,
                night_driving, phone_distraction_pct
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            [
                (
                    t["trip_id"], t["driver_id"], t["trip_date"], t["distance_km"], t["duration_min"],
                    t["avg_speed_kmh"], t["max_speed_kmh"], t["fuel_economy_l_per_100km"],
                    t["harsh_brake_events_per_100km"], t["harsh_accel_events_per_100km"],
                    t["harsh_cornering_events_per_100km"], t["speeding_pct_of_trip"],
                    t["night_driving"], t["phone_distraction_pct"],
                )
                for t in trips
            ],
        )

        event_rows = []
        for t in trips:
            for e in generate_event_log(t, seed=hash(t["trip_id"]) & 0xFFFFFFFF):
                event_rows.append(
                    (t["trip_id"], e["event_type"], e["timestamp_offset_sec"], e["distance_marker_km"], e["severity"])
                )
        conn.executemany(
            """INSERT INTO events (trip_id, event_type, timestamp_offset_sec, distance_marker_km, severity)
               VALUES (?, ?, ?, ?, ?)""",
            event_rows,
        )


def list_drivers() -> list[dict]:
    with get_connection() as conn:
        rows = conn.execute(
            """SELECT d.driver_id,
                      COUNT(t.trip_id) AS trip_count,
                      MAX(t.trip_date) AS last_trip_date
               FROM drivers d
               LEFT JOIN trips t ON t.driver_id = d.driver_id
               GROUP BY d.driver_id
               ORDER BY d.driver_id"""
        ).fetchall()
        return [dict(r) for r in rows]


def get_driver_trips(driver_id: str) -> list[dict]:
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM trips WHERE driver_id = ? ORDER BY trip_date DESC", (driver_id,)
        ).fetchall()
        return [dict(r) for r in rows]


def get_trip(trip_id: str) -> dict | None:
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM trips WHERE trip_id = ?", (trip_id,)).fetchone()
        return dict(row) if row else None


def get_trip_events(trip_id: str) -> list[dict]:
    with get_connection() as conn:
        rows = conn.execute(
            """SELECT event_type, timestamp_offset_sec, distance_marker_km, severity
               FROM events WHERE trip_id = ? ORDER BY timestamp_offset_sec""",
            (trip_id,),
        ).fetchall()
        return [dict(r) for r in rows]


def get_driver_events(driver_id: str, max_trips: int = 10) -> list[dict]:
    """Recent events across a driver's most recent trips, used as grounding
    context for the recommendation engine."""
    with get_connection() as conn:
        rows = conn.execute(
            """SELECT e.event_type, e.timestamp_offset_sec, e.distance_marker_km, e.severity
               FROM events e
               JOIN (
                   SELECT trip_id FROM trips WHERE driver_id = ?
                   ORDER BY trip_date DESC LIMIT ?
               ) recent ON recent.trip_id = e.trip_id""",
            (driver_id, max_trips),
        ).fetchall()
        return [dict(r) for r in rows]


def get_driver_exists(driver_id: str) -> bool:
    with get_connection() as conn:
        row = conn.execute("SELECT 1 FROM drivers WHERE driver_id = ?", (driver_id,)).fetchone()
        return row is not None


def get_all_trips_for_training() -> list[dict]:
    with get_connection() as conn:
        rows = conn.execute("SELECT * FROM trips").fetchall()
        return [dict(r) for r in rows]
