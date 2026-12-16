"""Contract checks for the isolated provider installer."""

import pytest

from install_gpu import auto_backend, runtime_package, validate_destination


def test_auto_backend():
    for vendor in ("intel", "amd", "nvidia"):
        assert auto_backend("win32", {vendor}) == "directml"
    assert auto_backend("linux", {"nvidia"}) == "cuda"
    assert auto_backend("linux", {"amd"}) is None
    assert auto_backend("win32", set()) is None


def test_runtime_package_selects_one_distribution():
    assert runtime_package("cuda") == "onnxruntime-gpu[cuda,cudnn]==1.23.2"
    assert runtime_package("directml") == "onnxruntime-directml==1.23.0"


def test_runtime_package_rejects_unknown_provider():
    with pytest.raises(ValueError):
        runtime_package("cpu")


def test_destination_must_be_outside_checkout(tmp_path):
    project = tmp_path / "repo"
    project.mkdir()
    with pytest.raises(ValueError):
        validate_destination(project / "venv", project)
    assert validate_destination(tmp_path / "gpu", project) == tmp_path / "gpu"
