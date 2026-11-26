# DriveWise AI — Driving Behavior Explainer

A full-stack ML + LLM system that turns synthetic telematics data into a driver risk score
and personalized, grounded coaching advice. FastAPI backend, Next.js frontend, XGBoost +
SHAP for the ML/explainability layer, Claude for natural-language coaching.

No real telematics hardware is used — all data is synthetically generated but designed to
be structurally identical to what a real OBD-II/phone-sensor feed would provide, so the
downstream ML/LLM pipeline doesn't change when you plug in a real data source.

## Architecture

```
                    ┌─────────────────────────────────────────────┐
                    │              Next.js frontend                │
                    │  RiskGauge · ControlPanel · FactorBreakdown  │
                    │  EventTimeline · RecommendationPanel · etc.  │
                    └───────────────────┬───────────────────────────┘
                                        │ REST (JSON)
                    ┌───────────────────▼───────────────────────────┐
                    │                FastAPI backend                 │
                    │                                                │
                    │  data/  synthetic_data.py, event_simulator.py  │
                    │         → generates drivers/trips/events once, │
                    │           persisted in SQLite (db.py)          │
                    │                                                │
                    │  ml/    gpu_utils.py   — single RAPIDS/CPU     │
                    │                           abstraction point    │
                    │         risk_model.py  — weighted_score +      │
                    │                           XGBoost training     │
                    │         explainer.py   — SHAP + counterfactuals│
                    │         recommendations.py — tiered rule engine│
                    │                                                │
                    │  llm/   coach.py — phrases recommendations.py's│
                    │         structured output via Claude; template │
                    │         fallback if no ANTHROPIC_API_KEY       │
                    └────────────────────────────────────────────────┘
```

Every layer is deterministic and rule-driven except the final phrasing step. The LLM
**never decides** what to recommend — it only rephrases a structured JSON object that
`recommendations.py` already produced from SHAP + counterfactual + event-log data. The
system prompt in `llm/coach.py` explicitly forbids introducing any factor, number, or
cause that isn't in that JSON.

## The two-score design

The app computes driver risk **two independent ways** and always returns both together:

1. **`weighted_score`** (0-100, **higher = safer**) — a fully transparent, user-adjustable
   score. `Σ(weight_i × normalized_factor_i)`, inverted so it reads as a safety score, where
   weights come straight from the frontend sliders and are normalized server-side to sum to
   1. Normalization uses population min/max stats computed once at startup. This recomputes
   on every request — it's pure arithmetic, no model involved. It exists so a driver (or an
   insurer) can ask "what if I cared more about speeding and less about phone use?" and get
   an instant, explainable answer.

2. **`ml_predicted_risk`** (0-100, **higher = riskier**) — an XGBoost regression trained on
   a synthetic target built from a *different, fixed* set of "true" latent weights (plus
   noise), standing in for the kind of correlation a real insurer/fleet would learn from
   historical claims or incident data. This score **never changes** in response to slider
   input — it's the model's independent read on a driver, and it's what SHAP explains.

These two scores intentionally use **opposite directional conventions** (documented in
`risk_model.py`): `weighted_score` is a familiar "driver scorecard" (100 = doing great,
matching the recommendation tiers below), while `ml_predicted_risk` is a literal risk
probability-style score where higher really does mean riskier — which is also the
convention SHAP contributions use (`FactorBreakdown.jsx`: positive = increases risk). The
gauge's secondary marker plots `ml_predicted_risk` at position `100 - ml_predicted_risk` so
both markers land on the same visual "good end / bad end" of the dial despite the different
underlying conventions.

`FactorBreakdown.jsx` makes this split explicit with two synchronized bar breakdowns, both
signed the same way (positive = increases risk) so they read consistently:

- **"Your Adjustable View"** — `weighted_contributions` from `/api/score`
  (`risk_model.py::compute_weighted_contributions`), reactive to the sliders: how many
  points of `weighted_score` each factor is currently costing you at the current weights.
  `Σ(contribution) == 100 - weighted_score` by construction.
- **"Model's Independent Read"** — the SHAP `contributions` from `/api/explain`, fixed,
  explaining `ml_predicted_risk`.

The **recommendation tiers** are driven entirely by `weighted_score`:

| Score  | Tier               | Behavior                                                        |
|--------|--------------------|-------------------------------------------------------------------|
| 80-100 | Reinforcement      | Cite the driver's best factor only                               |
| 60-79  | Targeted tips      | 1-2 tips on the single biggest SHAP-ranked contributing factor    |
| <60    | Structured plan    | Top 3 SHAP+counterfactual-ranked factors, each with a target value and event-log context |

## Synthetic data → real telematics mapping

| This app generates | A real feed would give you |
|---|---|
| `harsh_brake_events_per_100km`, `harsh_accel_events_per_100km`, `harsh_cornering_events_per_100km` | Computed from accelerometer/gyroscope thresholds on raw IMU samples |
| `speeding_pct_of_trip` | GPS speed vs. a map-matched speed-limit layer |
| `night_driving`, `phone_distraction_pct` | Timestamp + phone motion/screen-state sensors |
| `fuel_economy_l_per_100km` | OBD-II fuel-flow / CAN-bus data (here, modeled as a function of harshness + speed variance) |
| Event log (`straight`/`turn`/`intersection` segments + discrete events) | A real pipeline would map-match raw GPS to road segments; we simulate the *output* of that step directly and call this out explicitly as a simplification (see `app/data/event_simulator.py` docstring) |

Because `synthetic_data.py` and `event_simulator.py` are the only two files that "know"
data is synthetic, swapping in a real feed means replacing those two modules with adapters
that emit the same row/event shape — nothing in `ml/`, `llm/`, or the API layer changes.

## Running locally

### Backend (CPU-only, works everywhere)

```bash
cd backend
python -m venv .venv && source .venv/bin/activate   # or .venv\Scripts\activate on Windows
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

On first startup the backend generates ~40 drivers × 30 trips (configurable — see below),
trains the XGBoost model, and persists everything to `backend/drivewise.db` (SQLite).
Subsequent restarts reuse that data instead of regenerating it.

Configuration via environment variables (all optional):

| Variable | Default | Purpose |
|---|---|---|
| `ANTHROPIC_API_KEY` | unset | Enables real Claude coaching messages. Without it, `/api/coach` falls back to a deterministic template that still only uses real computed values. |
| `DRIVEWISE_N_DRIVERS` | 40 | Synthetic driver population size |
| `DRIVEWISE_TRIPS_PER_DRIVER` | 30 | Trips generated per driver |
| `DRIVEWISE_SEED` | 42 | RNG seed for reproducible generation |
| `DRIVEWISE_DB_PATH` | `backend/drivewise.db` | SQLite file location |

### Frontend

```bash
cd frontend
npm install
cp .env.local.example .env.local   # points NEXT_PUBLIC_API_BASE_URL at localhost:8000
npm run dev
```

Visit `http://localhost:3000` (redirects to `/dashboard`).

### Docker Compose (both services)

```bash
docker compose up --build
```

Backend on `:8000`, frontend on `:3000`. Set `ANTHROPIC_API_KEY` in your shell before
running to enable live Claude coaching in the container. *(Docker wasn't available in the
environment this project was built in, so the Compose file and Dockerfiles are written to
standard patterns but not build-tested end-to-end — run `docker compose build` once to
confirm before relying on it.)*

## Running with GPU acceleration (optional)

The app runs fully on CPU out of the box. If you have a CUDA GPU and want cuDF/cuML/cuPy
acceleration, install the RAPIDS stack separately via conda (RAPIDS is not pip-installable):

```bash
conda create -n drivewise-gpu -c rapidsai -c conda-forge -c nvidia \
    cudf=24.10 cuml=24.10 cupy python=3.11 cuda-version=12.5
conda activate drivewise-gpu
pip install -r backend/requirements.txt   # everything except cudf/cuml/cupy, already present
```

`app/ml/gpu_utils.py` is the **only** module in the codebase that imports `cudf`/`cupy`/
`cuml`/`pandas`/`numpy` directly. It tries the RAPIDS stack first, confirms a CUDA device is
actually visible (not just importable), and falls back to pandas/numpy transparently if
anything in that chain fails — logging which mode is active. Everything else in the
codebase imports `xdf`/`xp` from this module and never touches cudf/pandas/cupy/numpy by
name. Check which mode is active via `GET /api/runtime-info` or the "Engine: CPU/GPU" badge
in the dashboard header.

This project was built and tested in a CPU-only environment (confirmed via `nvidia-smi` at
build time), so the GPU path is implemented per the RAPIDS API but has not been exercised
against real hardware — the fallback path is what's actually been verified end-to-end.

## API reference

| Method | Path | Body | Returns |
|---|---|---|---|
| GET | `/api/drivers` | — | List of demo drivers |
| GET | `/api/drivers/{driver_id}/trips` | — | Trip history for a driver |
| GET | `/api/trips/{trip_id}/events` | — | Event timeline for one trip |
| POST | `/api/score` | `{driver_id, weights}` | `weighted_score`, `ml_predicted_risk`, `fuel_economy`, `event_summary`, `weighted_contributions` (per-factor, weight-reactive breakdown of `weighted_score` -- see below) |
| POST | `/api/explain` | `{driver_id}` | SHAP factor breakdown + counterfactuals |
| POST | `/api/recommendations` | `{driver_id, weights}` | Tiered structured recommendation plan |
| POST | `/api/coach` | `{driver_id, weights}` | Natural-language coaching message + the plan it was grounded in |
| GET | `/api/runtime-info` | — | `{gpu_active, dataframe_backend, array_backend}` |

## Project layout

```
backend/
  app/
    main.py            FastAPI app + all routes
    schemas.py          Pydantic request/response models
    db.py                SQLite setup, seeding, session management
    data/
      synthetic_data.py     trip summary generator (5 driver archetypes)
      event_simulator.py    per-trip event log + fuel economy generator
    ml/
      gpu_utils.py           RAPIDS detection + fallback (single source of truth)
      risk_model.py          feature aggregation, weighted score, XGBoost training
      explainer.py           SHAP attributions + counterfactual search
      recommendations.py     rule-based tiered recommendation engine
    llm/
      coach.py                grounded prompt -> Claude -> natural language, template fallback
  requirements.txt
  Dockerfile
frontend/
  app/dashboard/page.jsx   main screen
  components/              RiskGauge, ControlPanel, FactorBreakdown, EventTimeline,
                            EventSummaryCard, RecommendationPanel, FuelEconomyBadge, TrendChart
  lib/api.js               fetch wrappers
  lib/constants.js          shared factor/event metadata
  Dockerfile
docker-compose.yml
```
