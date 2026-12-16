"""Tests verifying OpenBLAS/OMP/MKL thread caps are applied before NumPy loads."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parent
BLAS_ENV_VARS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
ENTRY_MODULES = (
    "embeddings",
    "search",
    "server",
    "sync_local_agents",
    "ingest",
    "ingest_har",
)


def _clean_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    for key in (*BLAS_ENV_VARS, "LOCAL_MEMORY_BLAS_THREADS"):
        env.pop(key, None)
    env["PYTHONPATH"] = str(SCRIPTS_DIR)
    if extra:
        env.update(extra)
    return env


def _run_import_probe(module_name: str, env: dict[str, str]) -> dict[str, object]:
    probe_code = """
import builtins
import importlib
import json
import os
import sys
from pathlib import Path

vars_to_track = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
pre_numpy_env = None
orig_import = builtins.__import__

def tracked_import(name, globals=None, locals=None, fromlist=(), level=0):
    global pre_numpy_env
    if pre_numpy_env is None and (name == "numpy" or name.startswith("numpy.")):
        pre_numpy_env = {var: os.environ.get(var) for var in vars_to_track}
    return orig_import(name, globals, locals, fromlist, level)

builtins.__import__ = tracked_import
try:
    mod = importlib.import_module(sys.argv[1])
finally:
    builtins.__import__ = orig_import

payload = {
    "module_file": str(Path(mod.__file__).resolve()),
    "numpy_imported": pre_numpy_env is not None,
    "pre_numpy_env": pre_numpy_env,
    "final_env": {var: os.environ.get(var) for var in vars_to_track},
}
print(json.dumps(payload))
""".strip()

    proc = subprocess.run(
        [sys.executable, "-c", probe_code, module_name],
        cwd=str(SCRIPTS_DIR),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Subprocess failed for {module_name} (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    assert lines, f"No output produced when importing {module_name}"
    return json.loads(lines[-1])


@pytest.mark.parametrize("module_name", ENTRY_MODULES)
def test_importing_entry_modules_sets_blas_thread_defaults_before_numpy(
    module_name: str,
) -> None:
    result = _run_import_probe(module_name, _clean_env())

    assert Path(str(result["module_file"])).resolve().parent == SCRIPTS_DIR
    assert result["numpy_imported"] is True
    expected = {var: "2" for var in BLAS_ENV_VARS}
    assert result["pre_numpy_env"] == expected
    assert result["final_env"] == expected


def test_explicit_user_env_overrides_are_preserved() -> None:
    overrides = {
        "OPENBLAS_NUM_THREADS": "6",
        "OMP_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "3",
    }
    result = _run_import_probe("search", _clean_env(overrides))

    assert Path(str(result["module_file"])).resolve().parent == SCRIPTS_DIR
    assert result["numpy_imported"] is True
    assert result["pre_numpy_env"] == overrides
    assert result["final_env"] == overrides


@pytest.mark.parametrize(
    ("raw_override", "expected_threads"),
    [
        ("3", "3"),
        ("0", "2"),
        ("-2", "2"),
        ("abc", "2"),
    ],
)
def test_local_memory_blas_threads_override(
    raw_override: str, expected_threads: str
) -> None:
    result = _run_import_probe(
        "embeddings",
        _clean_env({"LOCAL_MEMORY_BLAS_THREADS": raw_override}),
    )

    assert Path(str(result["module_file"])).resolve().parent == SCRIPTS_DIR
    assert result["numpy_imported"] is True
    expected = {var: expected_threads for var in BLAS_ENV_VARS}
    assert result["pre_numpy_env"] == expected
    assert result["final_env"] == expected


def test_runtime_env_does_not_import_numpy() -> None:
    code = """
import json
import sys
from pathlib import Path
import runtime_env

applied = runtime_env.configure_blas_threads()
print(json.dumps({
    "module_file": str(Path(runtime_env.__file__).resolve()),
    "numpy_loaded": "numpy" in sys.modules,
    "applied": applied,
}))
""".strip()

    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(SCRIPTS_DIR),
        env=_clean_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    assert Path(data["module_file"]).resolve().parent == SCRIPTS_DIR
    assert data["numpy_loaded"] is False
    assert data["applied"] == {var: "2" for var in BLAS_ENV_VARS}


def test_matmul_accuracy_under_default_blas_cap() -> None:
    code = """
import json
import os
from pathlib import Path
import search
import numpy as np

rng = np.random.default_rng(42)
matrix = rng.standard_normal((2000, 64), dtype=np.float32)
query = rng.standard_normal(64, dtype=np.float32)

actual = matrix @ query
expected = np.sum(matrix.astype(np.float64) * query.astype(np.float64), axis=1).astype(np.float32)

assert actual.shape == (2000,)
assert np.all(np.isfinite(actual))
assert np.allclose(actual, expected, rtol=1e-4, atol=1e-4)

print(json.dumps({
    "search_file": str(Path(search.__file__).resolve()),
    "env": {
        "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
    },
    "max_abs_diff": float(np.max(np.abs(actual - expected))),
}))
""".strip()

    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(SCRIPTS_DIR),
        env=_clean_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    assert Path(data["search_file"]).resolve().parent == SCRIPTS_DIR
    assert data["env"] == {var: "2" for var in BLAS_ENV_VARS}
    assert data["max_abs_diff"] < 1e-4
