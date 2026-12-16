"""Create a separate ONNX Runtime GPU environment.

Example: uv run --no-project scripts/install_gpu.py cuda C:/dev/memory-cuda
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from inference_providers import gpu_vendors

SCRIPTS_DIR = Path(__file__).resolve().parent
RUNTIMES = {
    "cuda": "onnxruntime-gpu[cuda,cudnn]==1.23.2",
    "directml": "onnxruntime-directml==1.23.0",
}


def runtime_package(provider: str) -> str:
    try:
        return RUNTIMES[provider]
    except KeyError as exc:
        raise ValueError(f"Unknown provider: {provider}") from exc


def auto_backend(platform: str, vendors: set[str]) -> str | None:
    if platform == "win32" and vendors & {"amd", "intel", "nvidia"}:
        return "directml"
    if platform == "linux" and "nvidia" in vendors:
        return "cuda"
    return None


def validate_destination(destination: Path, project: Path = SCRIPTS_DIR.parent) -> Path:
    destination = destination.expanduser().resolve()
    project = project.resolve()
    if destination != SCRIPTS_DIR / ".venv-gpu" and (destination == project or project in destination.parents):
        raise ValueError("The GPU environment must be outside the checkout")
    if destination.exists():
        raise ValueError(f"Destination already exists: {destination}")
    return destination


def install(provider: str, destination: Path, python: str) -> None:
    if provider == "auto":
        detected = auto_backend(sys.platform, gpu_vendors())
        if not detected:
            print("No supported GPU package detected. Keeping the default runtime.")
            return
        provider = detected
    destination = validate_destination(destination)
    package = runtime_package(provider)
    subprocess.run(["uv", "venv", str(destination), "--python", python], check=True)
    executable = destination / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    pip = ["uv", "pip"]
    target = ["--python", str(executable)]
    subprocess.run(pip + ["install", *target, "-r", str(SCRIPTS_DIR / "pyproject.toml")], check=True)
    subprocess.run(pip + ["uninstall", *target, "onnxruntime"], check=True)
    subprocess.run(pip + ["install", *target, package], check=True)
    check = (
        "import importlib.metadata as m, onnxruntime as ort; "
        "names={d.metadata['Name'].lower() for d in m.distributions()}; "
        "found=names & {'onnxruntime','onnxruntime-gpu','onnxruntime-directml'}; "
        f"assert found == {{{'onnxruntime-gpu' if provider == 'cuda' else 'onnxruntime-directml'!r}}}, found; "
        f"assert {'CUDAExecutionProvider' if provider == 'cuda' else 'DmlExecutionProvider'!r} in ort.get_available_providers(); "
        "print('ONNX Runtime', ort.__version__, ort.get_available_providers())"
    )
    subprocess.run([str(executable), "-c", check], check=True)
    (destination / ".ready").write_text(provider, encoding="utf-8")
    print(f"Ready: {executable}")
    print("Do not run uv sync or pip install -r pyproject.toml in this venv afterward; rerun this installer in a fresh venv instead.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("provider", choices=["auto", *RUNTIMES], nargs="?", default="auto")
    parser.add_argument("destination", type=Path, nargs="?", default=SCRIPTS_DIR / ".venv-gpu")
    parser.add_argument("--python", default="3.12")
    args = parser.parse_args()
    install(args.provider, args.destination, args.python)
