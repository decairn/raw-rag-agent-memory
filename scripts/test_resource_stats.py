"""Focused tests for disk and current-process RAM measurements."""

import os
from pathlib import Path

import pytest

import resource_stats


def _write(path: Path, size: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x" * size)


def test_storage_counts_logical_bytes_and_absent_sidecars(tmp_path):
    data = tmp_path / "data"
    cache = data / "models"
    runtime = tmp_path / "runtime"
    db = data / "memory.db"
    _write(db, 11)
    _write(cache / "embedding.bin", 17)
    _write(data / "capture.json", 23)
    _write(runtime / ".venv" / "python.exe", 31)

    assert resource_stats.get_storage_stats(db, cache, data, runtime) == {
        "database_bytes": 11, "wal_bytes": 0, "shm_bytes": 0,
        "model_cache_bytes": 17, "other_data_bytes": 23,
        "total_data_bytes": 51, "runtime_bytes": 31,
        "total_install_bytes": 82,
    }


def test_storage_deduplicates_overlapping_roots_and_hard_links(tmp_path):
    data = tmp_path / "data"
    db = data / "memory.db"
    cache = data / "models"
    runtime = tmp_path
    _write(db, 7)
    _write(data / "memory.db-wal", 3)
    _write(data / "memory.db-shm", 2)
    _write(cache / "model.bin", 13)
    _write(data / "other.bin", 5)
    try:
        os.link(cache / "model.bin", data / "model-hardlink.bin")
    except OSError:
        pytest.skip("hard links unavailable")
    _write(tmp_path / "runtime.txt", 19)

    stats = resource_stats.get_storage_stats(db, cache, data, runtime)
    assert [stats[name] for name in (
        "database_bytes", "wal_bytes", "shm_bytes", "model_cache_bytes",
        "other_data_bytes", "total_data_bytes", "runtime_bytes",
        "total_install_bytes",
    )] == [7, 3, 2, 13, 5, 30, 19, 49]


def test_storage_does_not_follow_directory_symlinks(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    outside = tmp_path / "outside"
    _write(outside / "large.bin", 100)
    try:
        (data / "linked").symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks unavailable")
    stats = resource_stats.get_storage_stats(data / "missing.db", data / "models", data, None)
    assert stats["other_data_bytes"] == 0
    assert stats["total_data_bytes"] == 0
    assert stats["runtime_bytes"] is None
    assert stats["total_install_bytes"] is None


def test_storage_separates_nested_runtime_and_external_database(tmp_path):
    data = tmp_path / "data"
    runtime = data / "runtime"
    cache = tmp_path / "cache"
    db = tmp_path / "database" / "memory.db"
    _write(db, 7)
    _write(cache / "model.bin", 11)
    _write(runtime / ".venv" / "python.exe", 13)
    _write(data / "log.txt", 17)

    stats = resource_stats.get_storage_stats(db, cache, data, runtime)
    assert stats["database_bytes"] == 7
    assert stats["model_cache_bytes"] == 11
    assert stats["other_data_bytes"] == 17
    assert stats["total_data_bytes"] == 35
    assert stats["runtime_bytes"] == 13
    assert stats["total_install_bytes"] == 48


def test_shared_runtime_root_keeps_data_total(tmp_path):
    db = tmp_path / "memory.db"
    _write(db, 7)
    _write(tmp_path / "other.log", 5)
    stats = resource_stats.get_storage_stats(db, tmp_path / "models", tmp_path, tmp_path)
    assert stats["total_data_bytes"] == 12
    assert stats["runtime_bytes"] is None
    assert stats["total_install_bytes"] is None


def test_storage_unreadable_path_propagates_unknown_total(tmp_path, monkeypatch):
    data = tmp_path / "data"
    cache = data / "models"
    _write(data / "other.bin", 5)
    cache.mkdir()
    real_scandir = resource_stats.os.scandir

    def denied(path):
        if Path(path) == cache:
            raise PermissionError("denied")
        return real_scandir(path)

    monkeypatch.setattr(resource_stats.os, "scandir", denied)
    stats = resource_stats.get_storage_stats(data / "missing.db", cache, data, None)
    assert stats["model_cache_bytes"] is None
    assert stats["other_data_bytes"] == 5
    assert stats["total_data_bytes"] is None
    assert stats["total_install_bytes"] is None


def test_memory_reports_live_process_and_unsupported_metric(monkeypatch):
    stats = resource_stats.get_memory_stats()
    assert set(stats) == {"rss_bytes", "private_commit_bytes"}
    assert stats["rss_bytes"] is None or stats["rss_bytes"] > 0
    assert stats["private_commit_bytes"] is None or stats["private_commit_bytes"] > 0
    if os.name == "nt":
        assert stats["rss_bytes"] is not None
        assert stats["private_commit_bytes"] is not None
    elif Path("/proc/self/statm").exists():
        assert stats["rss_bytes"] is not None
        assert stats["private_commit_bytes"] is None

    monkeypatch.setattr(resource_stats, "_read_process_memory", lambda: None)
    assert resource_stats.get_memory_stats() == {
        "rss_bytes": None, "private_commit_bytes": None,
    }
