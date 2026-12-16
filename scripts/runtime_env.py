"""Runtime environment guards executed before importing NumPy/OpenBLAS."""

import os

DEFAULT_BLAS_THREADS = "2"
BLAS_THREAD_ENV_VARS = (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
)


def _parse_positive_int(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    if not stripped:
        return None
    try:
        parsed = int(stripped)
    except ValueError:
        return None
    if parsed <= 0:
        return None
    return str(parsed)


def configure_blas_threads(default_threads: str | None = None) -> dict[str, str]:
    """Cap BLAS/OpenMP thread pools before NumPy loads unless explicitly set."""
    target = (
        _parse_positive_int(os.environ.get("LOCAL_MEMORY_BLAS_THREADS"))
        or _parse_positive_int(default_threads)
        or DEFAULT_BLAS_THREADS
    )
    for var in BLAS_THREAD_ENV_VARS:
        os.environ.setdefault(var, target)
    return {var: os.environ[var] for var in BLAS_THREAD_ENV_VARS}
