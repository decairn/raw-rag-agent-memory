"""Logical disk use and current server-process RAM snapshots."""

from __future__ import annotations

import os
import stat
from pathlib import Path


def _path_key(path: Path) -> str:
    return os.path.normcase(os.path.abspath(path))


def _contains(parent: str, child: str) -> bool:
    try:
        return os.path.commonpath((parent, child)) == parent
    except ValueError:  # Paths on different Windows drives cannot share a root.
        return False


def _measure(path: Path, seen: set[tuple[int, int] | str],
             excluded: set[str] | None = None) -> int | None:
    """Count regular files once; never descend into directory links."""
    identities: set[tuple[int, int] | str] = set()
    total = 0
    try:
        def walk(current: Path) -> None:
            nonlocal total
            if excluded and _path_key(current) in excluded:
                return
            try:
                info = current.lstat()
            except FileNotFoundError:
                return
            if stat.S_ISLNK(info.st_mode) or getattr(info, "st_reparse_tag", 0) == getattr(
                stat, "IO_REPARSE_TAG_MOUNT_POINT", -1
            ):
                return
            if stat.S_ISDIR(info.st_mode):
                with os.scandir(current) as entries:
                    for entry in entries:
                        walk(Path(entry.path))
            elif stat.S_ISREG(info.st_mode):
                identity: tuple[int, int] | str = (
                    (info.st_dev, info.st_ino) if info.st_ino else _path_key(current)
                )
                if identity not in seen and identity not in identities:
                    identities.add(identity)
                    total += info.st_size

        walk(path)
    except (OSError, RecursionError):
        return None
    seen.update(identities)
    return total


def get_storage_stats(db_path: Path, model_cache_dir: Path, data_dir: Path,
                      runtime_dir: Path | None) -> dict:
    """Measure unique logical files across configured storage locations."""
    db_path = Path(db_path)
    model_cache_dir = Path(model_cache_dir)
    data_dir = Path(data_dir)
    runtime_dir = Path(runtime_dir) if runtime_dir is not None else None
    seen: set[tuple[int, int] | str] = set()
    db_parts = {
        "database_bytes": db_path,
        "wal_bytes": Path(f"{db_path}-wal"),
        "shm_bytes": Path(f"{db_path}-shm"),
    }
    stats = {name: _measure(path, seen) for name, path in db_parts.items()}
    stats["model_cache_bytes"] = _measure(model_cache_dir, seen)

    data_key = _path_key(data_dir)
    runtime_key = _path_key(runtime_dir) if runtime_dir is not None else None
    if runtime_key is None or runtime_key == data_key:
        runtime_bytes = None
    else:
        # A runtime containing the data tree is measurable without rescanning data.
        runtime_excluded = {data_key} if _contains(runtime_key, data_key) else set()
        runtime_bytes = _measure(runtime_dir, seen, runtime_excluded)

    excluded = {_path_key(path) for path in db_parts.values()}
    cache_key = _path_key(model_cache_dir)
    if _contains(data_key, cache_key):
        excluded.add(cache_key)
    if runtime_key and runtime_key != data_key and _contains(data_key, runtime_key):
        excluded.add(runtime_key)
    stats["other_data_bytes"] = _measure(data_dir, seen, excluded)
    stats["total_data_bytes"] = (
        sum(stats.values()) if all(value is not None for value in stats.values()) else None
    )
    stats["runtime_bytes"] = runtime_bytes
    stats["total_install_bytes"] = (
        stats["total_data_bytes"] + runtime_bytes
        if stats["total_data_bytes"] is not None and runtime_bytes is not None else None
    )
    return stats


def _read_process_memory() -> tuple[int | None, int | None] | None:
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class ProcessMemoryCountersEx(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
                ("PrivateUsage", ctypes.c_size_t),
            ]

        try:
            counters = ProcessMemoryCountersEx()
            counters.cb = ctypes.sizeof(counters)
            get_current_process = ctypes.windll.kernel32.GetCurrentProcess
            get_current_process.restype = wintypes.HANDLE
            get_process_memory_info = ctypes.windll.psapi.GetProcessMemoryInfo
            get_process_memory_info.argtypes = [
                wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD
            ]
            get_process_memory_info.restype = wintypes.BOOL
            if not get_process_memory_info(
                get_current_process(), ctypes.byref(counters), counters.cb
            ):
                return None
            return int(counters.WorkingSetSize), int(counters.PrivateUsage)
        except (AttributeError, OSError):
            return None
    try:
        pages = int(Path("/proc/self/statm").read_text().split()[1])
        return pages * os.sysconf("SC_PAGE_SIZE"), None
    except (OSError, ValueError, IndexError, AttributeError):
        return None


def get_memory_stats() -> dict:
    """Return resident and private committed bytes for this process only."""
    values = _read_process_memory()
    rss, private = values if values is not None else (None, None)
    return {"rss_bytes": rss, "private_commit_bytes": private}
