"""Provider selection must match installed ORT support and real GPU hardware."""

from __future__ import annotations

import subprocess

import pytest

import inference_providers as providers


CPU = "CPUExecutionProvider"
CUDA = "CUDAExecutionProvider"
DML = "DmlExecutionProvider"
ROCM = "ROCMExecutionProvider"
COREML = "CoreMLExecutionProvider"


def test_gpu_disabled_skips_all_probes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOCAL_MEMORY_USE_GPU", "false")
    monkeypatch.setenv("LOCAL_MEMORY_PROVIDERS", CUDA)
    monkeypatch.setattr(providers, "_available_providers", lambda: pytest.fail("ORT probed"))
    monkeypatch.setattr(providers, "gpu_vendors", lambda: pytest.fail("hardware probed"))
    assert providers.resolve_providers() == [CPU]


@pytest.mark.parametrize("platform,vendors,available,expected", [
    ("win32", {"amd"}, [CUDA, DML, CPU], [DML, CPU]),
    ("win32", {"intel"}, [DML, CPU], [DML, CPU]),
    ("win32", {"nvidia"}, [CUDA, DML, CPU], [CUDA, DML, CPU]),
    ("linux", {"nvidia"}, [CUDA, DML, CPU], [CUDA, CPU]),
    ("linux", {"amd"}, [ROCM, CUDA, CPU], [ROCM, CPU]),
    ("darwin", {"apple"}, [COREML, CPU], [COREML, CPU]),
    ("linux", set(), [CUDA, CPU], [CPU]),
    ("linux", {"nvidia"}, [CPU], [CPU]),
])
def test_auto_filters_by_hardware_platform_and_ort(
    monkeypatch: pytest.MonkeyPatch,
    platform: str,
    vendors: set[str],
    available: list[str],
    expected: list[str],
) -> None:
    monkeypatch.delenv("LOCAL_MEMORY_USE_GPU", raising=False)
    monkeypatch.delenv("LOCAL_MEMORY_PROVIDERS", raising=False)
    monkeypatch.setattr(providers.sys, "platform", platform)
    monkeypatch.setattr(providers, "gpu_vendors", lambda: vendors)
    monkeypatch.setattr(providers, "_available_providers", lambda: available)
    assert providers.resolve_providers() == expected


def test_explicit_order_is_preserved_but_incompatible_and_duplicates_removed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LOCAL_MEMORY_USE_GPU", "true")
    monkeypatch.setenv(
        "LOCAL_MEMORY_PROVIDERS", f" {DML}, {CUDA}, {DML}, BogusProvider, {CPU} "
    )
    monkeypatch.setattr(providers.sys, "platform", "win32")
    monkeypatch.setattr(providers, "gpu_vendors", lambda: {"nvidia"})
    monkeypatch.setattr(providers, "_available_providers", lambda: [CUDA, DML, CPU])
    assert providers.resolve_providers() == [DML, CUDA, CPU]


def test_explicit_override_cannot_force_incompatible_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LOCAL_MEMORY_USE_GPU", "true")
    monkeypatch.setenv("LOCAL_MEMORY_PROVIDERS", CUDA)
    monkeypatch.setattr(providers.sys, "platform", "win32")
    monkeypatch.setattr(providers, "gpu_vendors", lambda: {"amd"})
    monkeypatch.setattr(providers, "_available_providers", lambda: [CUDA, DML, CPU])
    assert providers.resolve_providers() == [CPU]


def test_missing_ort_falls_back_to_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOCAL_MEMORY_USE_GPU", "true")
    monkeypatch.delenv("LOCAL_MEMORY_PROVIDERS", raising=False)
    monkeypatch.setattr(providers.sys, "platform", "linux")
    monkeypatch.setattr(providers, "gpu_vendors", lambda: {"nvidia"})
    monkeypatch.setattr(providers, "_available_providers", lambda: [])
    assert providers.resolve_providers() == [CPU]


def test_linux_vendor_ids_are_read_from_sysfs(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    drm = tmp_path / "drm"
    for card, vendor in (("card0", "0x1002"), ("card1", "0x8086")):
        path = drm / card / "device"
        path.mkdir(parents=True)
        (path / "vendor").write_text(vendor)
    monkeypatch.setattr(providers, "_DRM_ROOT", drm)
    assert providers._linux_gpu_vendors() == {"amd", "intel"}


def test_windows_probe_is_bounded_and_hides_console(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = {}

    def fake_run(*args, **kwargs):
        seen.update(kwargs)
        return subprocess.CompletedProcess(args, 0, "PCI\\VEN_1002\nAMD Radeon", "")

    monkeypatch.setattr(providers.subprocess, "run", fake_run)
    monkeypatch.setattr(providers.sys, "platform", "win32")
    assert providers._windows_gpu_vendors() == {"amd"}
    assert seen["timeout"] <= 5
    assert seen["creationflags"] == getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
