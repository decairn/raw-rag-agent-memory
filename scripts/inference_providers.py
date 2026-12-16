"""Select installed ONNX Runtime providers compatible with local GPU hardware.

This module does not load model files or preload CUDA libraries.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from config import DEFAULT_PROVIDERS, DEFAULT_USE_GPU


CPU = "CPUExecutionProvider"
_DEFAULT_ORDER = (
    "CUDAExecutionProvider",
    "TensorrtExecutionProvider",
    "ROCMExecutionProvider",
    "MIGraphXExecutionProvider",
    "DmlExecutionProvider",
    "CoreMLExecutionProvider",
)
_DRM_ROOT = Path("/sys/class/drm")
_PROBE_TIMEOUT_SECONDS = 4


def _available_providers() -> list[str]:
    try:
        import onnxruntime as ort

        return ort.get_available_providers()
    except (ImportError, OSError):
        return []


def _run_probe(command: list[str]) -> str:
    """Run a local hardware query without a visible Windows console."""
    kwargs: dict[str, object] = {
        "capture_output": True,
        "text": True,
        "check": False,
        "timeout": _PROBE_TIMEOUT_SECONDS,
    }
    if sys.platform == "win32":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    try:
        result = subprocess.run(command, **kwargs)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return result.stdout[:16384] if result.returncode == 0 else ""


def _vendors_from_text(value: str) -> set[str]:
    value = value.lower()
    vendors = set()
    for vendor, markers in (
        ("nvidia", ("ven_10de", "0x10de", "nvidia")),
        ("amd", ("ven_1002", "0x1002", "amd", "radeon")),
        ("intel", ("ven_8086", "0x8086", "intel")),
        ("apple", ("ven_106b", "0x106b", "apple")),
    ):
        if any(marker in value for marker in markers):
            vendors.add(vendor)
    return vendors


def _windows_gpu_vendors() -> set[str]:
    output = _run_probe([
        "powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
        "Get-CimInstance Win32_VideoController | ForEach-Object { $_.PNPDeviceID; $_.Name }",
    ])
    return _vendors_from_text(output)


def _linux_gpu_vendors() -> set[str]:
    vendors: set[str] = set()
    try:
        for card in _DRM_ROOT.glob("card[0-9]*"):
            try:
                vendors.update(_vendors_from_text((card / "device" / "vendor").read_text()))
            except (OSError, UnicodeError):
                continue
    except OSError:
        pass
    # WSL and some container mounts expose CUDA without exposing DRM sysfs.
    if not vendors and _run_probe(["nvidia-smi", "-L"]):
        vendors.add("nvidia")
    return vendors


def _mac_gpu_vendors() -> set[str]:
    return _vendors_from_text(_run_probe(["system_profiler", "SPDisplaysDataType", "-json"]))


def gpu_vendors() -> set[str]:
    if sys.platform == "win32":
        return _windows_gpu_vendors()
    if sys.platform == "linux":
        return _linux_gpu_vendors()
    if sys.platform == "darwin":
        return _mac_gpu_vendors()
    return set()


def _compatible(provider: str, vendors: set[str]) -> bool:
    if provider in ("CUDAExecutionProvider", "TensorrtExecutionProvider"):
        return "nvidia" in vendors and sys.platform in ("win32", "linux")
    if provider in ("ROCMExecutionProvider", "MIGraphXExecutionProvider"):
        return "amd" in vendors and sys.platform == "linux"
    if provider == "DmlExecutionProvider":
        return sys.platform == "win32" and bool(vendors & {"nvidia", "amd", "intel"})
    if provider == "CoreMLExecutionProvider":
        return sys.platform == "darwin" and bool(vendors & {"apple", "amd", "intel"})
    return False


def resolve_providers() -> list[str]:
    """Return compatible installed ORT providers in preference order, ending in CPU.

    ``LOCAL_MEMORY_USE_GPU=false`` skips all probes. A comma-delimited
    ``LOCAL_MEMORY_PROVIDERS`` overrides GPU ordering but cannot bypass hardware
    compatibility or installed ORT availability. Unknown names are ignored.
    """
    setting = os.environ.get("LOCAL_MEMORY_USE_GPU", DEFAULT_USE_GPU).strip().lower()
    if setting in ("0", "false", "no", "off"):
        return [CPU]

    installed = set(_available_providers())
    raw = os.environ.get("LOCAL_MEMORY_PROVIDERS", DEFAULT_PROVIDERS)
    requested = (
        tuple(part.strip() for part in raw.split(",") if part.strip())
        if raw.strip()
        else _DEFAULT_ORDER
    )
    if not installed.intersection(requested).difference({CPU}):
        return [CPU]
    vendors = gpu_vendors()
    selected: list[str] = []
    for provider in requested:
        if provider != CPU and provider not in selected and provider in installed and _compatible(provider, vendors):
            selected.append(provider)
    return [*selected, CPU]
