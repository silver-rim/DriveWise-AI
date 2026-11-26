"""
Single source of truth for NVIDIA RAPIDS acceleration + CPU fallback.

No other module in this codebase may `import cudf`, `import cupy`,
`import cuml`, `import pandas`, or `import numpy` directly. Everything
downstream imports `xdf` (dataframe module), `xp` (array module), the
`GPU_ACTIVE` flag, `xgboost_device_params()`, and `to_host()` from here.

Detection strategy: try to import the RAPIDS stack and confirm a CUDA
device is actually visible to it (import succeeding is not sufficient --
RAPIDS can be pip-installed on a machine with no GPU). If anything in that
chain fails, we fall back to pandas/numpy/scikit-learn transparently and
log which mode is active.
"""
from __future__ import annotations

import logging

logger = logging.getLogger("drivewise.gpu_utils")

GPU_ACTIVE = False
_gpu_init_error: str | None = None

try:
    import cudf as _cudf
    import cupy as _cupy
    import cuml  # noqa: F401  -- imported to confirm the full RAPIDS stack is present

    # cupy raises at first device access if no CUDA device is visible
    _cupy.cuda.runtime.getDeviceCount()
    if _cupy.cuda.runtime.getDeviceCount() < 1:
        raise RuntimeError("cupy reports 0 visible CUDA devices")

    xdf = _cudf
    xp = _cupy
    GPU_ACTIVE = True
except Exception as exc:  # noqa: BLE001 -- any failure in the RAPIDS chain means CPU fallback
    _gpu_init_error = str(exc)
    import numpy as _numpy
    import pandas as _pandas

    xdf = _pandas
    xp = _numpy
    GPU_ACTIVE = False

if GPU_ACTIVE:
    logger.info("gpu_utils: RAPIDS stack detected, GPU acceleration ACTIVE (cudf/cupy)")
else:
    logger.info(
        "gpu_utils: RAPIDS not available (%s) -- falling back to pandas/numpy on CPU",
        _gpu_init_error,
    )


def dataframe_backend_name() -> str:
    return "cudf" if GPU_ACTIVE else "pandas"


def array_backend_name() -> str:
    return "cupy" if GPU_ACTIVE else "numpy"


def xgboost_device_params() -> dict:
    """Single helper for XGBoost's device-selection params."""
    if GPU_ACTIVE:
        return {"tree_method": "hist", "device": "cuda"}
    return {"tree_method": "hist", "device": "cpu"}


def to_host(obj):
    """
    Convert a cudf.DataFrame/Series or cupy.ndarray to its host (pandas/numpy)
    equivalent. No-op when already running on the CPU backend.
    """
    if not GPU_ACTIVE:
        return obj
    if hasattr(obj, "to_pandas"):
        return obj.to_pandas()
    if hasattr(obj, "get"):
        return obj.get()
    return obj


def runtime_info() -> dict:
    return {
        "gpu_active": GPU_ACTIVE,
        "dataframe_backend": dataframe_backend_name(),
        "array_backend": array_backend_name(),
    }
