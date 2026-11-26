# DriveWise AI — Backend

FastAPI + XGBoost + SHAP + Anthropic. See the [root README](../README.md) for full
architecture, the two-score design, and the synthetic-data-to-real-telematics mapping.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate   # .venv\Scripts\activate on Windows
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

First run seeds ~40 drivers × 30 trips into `drivewise.db` (SQLite) and trains the XGBoost
model; restarts reuse the persisted data instead of regenerating it.

## Optional: GPU acceleration (RAPIDS)

`requirements.txt` installs everything needed to run **entirely on CPU** — this is the
default and requires no GPU or CUDA toolkit. `cudf`, `cuml`, and `cupy` are **not** in
`requirements.txt` because they are not reliably pip-installable; they require a matching
CUDA toolkit and are normally installed via conda:

```bash
conda create -n drivewise-gpu -c rapidsai -c conda-forge -c nvidia \
    cudf=24.10 cuml=24.10 cupy python=3.11 cuda-version=12.5
conda activate drivewise-gpu
pip install -r requirements.txt
```

`app/ml/gpu_utils.py` detects RAPIDS availability at import time (try/except, plus an
actual device-count check, not just an import check) and transparently falls back to
pandas/numpy if anything fails. No other module imports cudf/cupy/cuml/pandas/numpy
directly — everything else imports `xdf`/`xp` from `gpu_utils.py`. Check which backend is
active via `GET /api/runtime-info`.

## Verifying each layer standalone

Every module under `app/data/` and `app/ml/` has a `if __name__ == "__main__":` block that
exercises it against a small synthetic sample, independent of the API:

```bash
python -m app.data.synthetic_data
python -m app.data.event_simulator
python -m app.ml.risk_model
python -m app.ml.explainer
python -m app.ml.recommendations
python -m app.llm.coach
```

## Environment variables

See the [root README](../README.md#running-locally) for the full list
(`ANTHROPIC_API_KEY`, `DRIVEWISE_N_DRIVERS`, `DRIVEWISE_TRIPS_PER_DRIVER`,
`DRIVEWISE_SEED`, `DRIVEWISE_DB_PATH`).
