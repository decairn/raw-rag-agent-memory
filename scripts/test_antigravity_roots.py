"""Tests for configurable and Orca-hosted Antigravity transcript roots (#32)."""

from __future__ import annotations

import base64
import errno
import json
import os
import plistlib
import shlex
import sqlite3
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import config as config_module
import install_scheduler as scheduler
import sync_local_agents as sync_module
from ingest import build_database


class StubEmbedder:
    def __init__(self, **kwargs):
        pass

    def embed_passages(self, passages, **kwargs):
        return np.tile(np.array([1.0, 0.0], dtype=np.float32), (len(passages), 1))


def _init_db(tmp_path: Path) -> Path:
    db_path = tmp_path / "memory.db"
    build_database(db_path=db_path, init_empty=True, skip_embeddings=True)
    return db_path


def _write_agy_conv(
    brain_dir: Path,
    conv_id: str,
    turns: list[str],
    *,
    filename: str = "transcript.jsonl",
    mtime_ns: int | None = None,
) -> tuple[Path, Path]:
    conv_dir = brain_dir / conv_id
    logs_dir = conv_dir / ".system_generated" / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    tpath = logs_dir / filename
    with tpath.open("w", encoding="utf-8") as stream:
        for idx, text in enumerate(turns):
            if idx % 2 == 0:
                rec = {
                    "type": "USER_INPUT",
                    "source": "USER_EXPLICIT",
                    "created_at": f"2026-04-12T10:{idx:02d}:00Z",
                    "content": text,
                }
            else:
                rec = {
                    "type": "PLANNER_RESPONSE",
                    "created_at": f"2026-04-12T10:{idx:02d}:00Z",
                    "content": text,
                }
            stream.write(json.dumps(rec) + "\n")
    if mtime_ns is not None:
        os.utime(tpath, ns=(mtime_ns, mtime_ns))
    return conv_dir, tpath


def _write_summaries_db(
    agy_root: Path,
    rows: list[tuple[str, str, str, str, str, str, int]],
) -> Path:
    agy_root.mkdir(parents=True, exist_ok=True)
    db_path = agy_root / "conversation_summaries.db"
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS conversation_summaries (
                conversation_id TEXT PRIMARY KEY,
                title TEXT,
                workspace_uris TEXT,
                project_id TEXT,
                agent_name TEXT,
                parent_conversation_id TEXT,
                nesting_depth INTEGER
            )
            """
        )
        conn.executemany(
            """
            INSERT OR REPLACE INTO conversation_summaries (
                conversation_id, title, workspace_uris, project_id,
                agent_name, parent_conversation_id, nesting_depth
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        conn.commit()
    finally:
        conn.close()
    return db_path


def _patch_hermetic_home(
    monkeypatch: pytest.MonkeyPatch,
    fake_home: Path,
) -> Path:
    """Redirect Path.home() and platform Orca session env vars under fake_home."""
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))
    monkeypatch.delenv("LOCAL_MEMORY_ANTIGRAVITY_DIRS", raising=False)
    if sys.platform == "win32":
        appdata = fake_home / "AppData" / "Roaming"
        monkeypatch.setenv("APPDATA", str(appdata))
        return appdata / "orca" / "agy-sessions"
    if sys.platform == "darwin":
        return fake_home / "Library" / "Application Support" / "orca" / "agy-sessions"
    xdg = fake_home / ".config"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg))
    return xdg / "orca" / "agy-sessions"


# ======================================================================
# 1. parse_antigravity_dirs
# ======================================================================


def test_parse_antigravity_dirs_empty_and_whitespace(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LOCAL_MEMORY_ANTIGRAVITY_DIRS", raising=False)
    assert config_module.parse_antigravity_dirs() == ()
    assert config_module.parse_antigravity_dirs("") == ()
    assert config_module.parse_antigravity_dirs(f"  {os.pathsep}   {os.pathsep} ") == ()


def test_parse_antigravity_dirs_splits_trims_and_expands_user(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake_home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("USERPROFILE", str(fake_home))
    dir_a = tmp_path / "alpha"
    dir_b = tmp_path / "beta with spaces"
    raw = f"  {dir_a} {os.pathsep}{os.pathsep} {dir_b} {os.pathsep} ~/custom-agy  "

    parsed = config_module.parse_antigravity_dirs(raw)
    assert parsed == (dir_a, dir_b, fake_home / "custom-agy")

    monkeypatch.setenv("LOCAL_MEMORY_ANTIGRAVITY_DIRS", raw)
    assert config_module.parse_antigravity_dirs() == parsed


# ======================================================================
# 2. default_orca_antigravity_sessions_dir
# ======================================================================


def test_default_orca_sessions_dir_windows_appdata_and_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake_home = tmp_path / "win-home"
    monkeypatch.setattr(config_module.sys, "platform", "win32")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))

    custom_appdata = tmp_path / "CustomRoaming"
    monkeypatch.setenv("APPDATA", str(custom_appdata))
    assert (
        config_module.default_orca_antigravity_sessions_dir()
        == custom_appdata / "orca" / "agy-sessions"
    )

    monkeypatch.setenv("APPDATA", "   ")
    assert (
        config_module.default_orca_antigravity_sessions_dir()
        == fake_home / "AppData" / "Roaming" / "orca" / "agy-sessions"
    )

    monkeypatch.delenv("APPDATA", raising=False)
    assert (
        config_module.default_orca_antigravity_sessions_dir()
        == fake_home / "AppData" / "Roaming" / "orca" / "agy-sessions"
    )


def test_default_orca_sessions_dir_macos(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake_home = tmp_path / "mac-home"
    monkeypatch.setattr(config_module.sys, "platform", "darwin")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))

    assert (
        config_module.default_orca_antigravity_sessions_dir()
        == fake_home / "Library" / "Application Support" / "orca" / "agy-sessions"
    )


def test_default_orca_sessions_dir_linux_xdg_and_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake_home = tmp_path / "linux-home"
    monkeypatch.setattr(config_module.sys, "platform", "linux")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))

    custom_xdg = tmp_path / "xdg-cfg"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(custom_xdg))
    assert (
        config_module.default_orca_antigravity_sessions_dir()
        == custom_xdg / "orca" / "agy-sessions"
    )

    monkeypatch.setenv("XDG_CONFIG_HOME", "  ")
    assert (
        config_module.default_orca_antigravity_sessions_dir()
        == fake_home / ".config" / "orca" / "agy-sessions"
    )

    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    assert (
        config_module.default_orca_antigravity_sessions_dir()
        == fake_home / ".config" / "orca" / "agy-sessions"
    )


# ======================================================================
# 3. Default discovery (classic + Orca auto-discovery + summaries safety)
# ======================================================================


def test_default_discovery_scans_classic_and_orca_sessions_and_skips_subagents(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home = tmp_path / "home"
    orca_sessions = _patch_hermetic_home(monkeypatch, fake_home)

    # Classic Antigravity root
    classic_root = fake_home / ".gemini" / "antigravity"
    cid_classic = "11111111-1111-1111-1111-111111111111"
    _write_agy_conv(classic_root / "brain", cid_classic, ["Classic prompt", "Classic reply"])
    _write_summaries_db(
        classic_root,
        [(cid_classic, "Classic Chat", '["file:///work/classic-repo"]', "", "", "", 0)],
    )

    # Orca session A: main conversation + subagent (must be skipped via per-session DB)
    orca_a = orca_sessions / "session-aaa"
    cid_orca_main = "22222222-2222-2222-2222-222222222222"
    cid_orca_sub = "33333333-3333-3333-3333-333333333333"
    _write_agy_conv(orca_a / "brain", cid_orca_main, ["Orca prompt", "Orca reply"])
    _write_agy_conv(orca_a / "brain", cid_orca_sub, ["Subagent prompt", "Subagent reply"])
    _write_summaries_db(
        orca_a,
        [
            (cid_orca_main, "Orca Main", '["file:///work/orca-repo"]', "", "", "", 0),
            (cid_orca_sub, "Orca Sub", '["file:///work/orca-repo"]', "", "research", cid_orca_main, 1),
        ],
    )

    # Orca session B: missing summaries DB (must still discover conversation)
    orca_b = orca_sessions / "session-bbb"
    cid_no_db = "44444444-4444-4444-4444-444444444444"
    _write_agy_conv(orca_b / "brain", cid_no_db, ["No DB prompt", "No DB reply"])

    # Orca session C: schema-empty summaries DB (must tolerate and close SQLite handle cleanly)
    orca_c = orca_sessions / "session-ccc with space #1"
    cid_empty_db = "55555555-5555-5555-5555-555555555555"
    _write_agy_conv(orca_c / "brain", cid_empty_db, ["Empty DB prompt", "Empty DB reply"])
    empty_db = orca_c / "conversation_summaries.db"
    conn = sqlite3.connect(str(empty_db))
    conn.close()

    errors: list[dict[str, str]] = []
    items = sync_module.discover_antigravity_chats(errors=errors)

    assert errors == []
    by_id = {item["conv_id"]: item for item in items}
    assert set(by_id.keys()) == {cid_classic, cid_orca_main, cid_no_db, cid_empty_db}
    assert cid_orca_sub not in by_id
    assert by_id[cid_classic]["title"] == "Classic Chat"
    assert by_id[cid_classic]["workspace"] == "classic-repo"
    assert by_id[cid_orca_main]["title"] == "Orca Main"
    assert by_id[cid_orca_main]["workspace"] == "orca-repo"

    # Verify schema-empty DB handle was closed (unlinking succeeds even on Windows)
    empty_db.unlink()
    assert not empty_db.exists()


def test_load_antigravity_summaries_handles_spaces_and_special_uri_chars(tmp_path: Path) -> None:
    special_root = tmp_path / "dir with space #frag"
    cid = "66666666-6666-6666-6666-666666666666"
    db_path = _write_summaries_db(
        special_root,
        [(cid, "URI Safe Title", '["file:///work/proj"]', "", "", "", 0)],
    )

    summaries = sync_module._load_antigravity_summaries(special_root)
    assert cid in summaries
    assert summaries[cid]["title"] == "URI Safe Title"

    # Handle must be closed so file removal works on Windows.
    db_path.unlink()
    assert not db_path.exists()


# ======================================================================
# 4. LOCAL_MEMORY_ANTIGRAVITY_DIRS override, expansion & deduplication
# ======================================================================


def test_env_override_scans_direct_root_direct_brain_and_container_without_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home = tmp_path / "home"
    orca_sessions = _patch_hermetic_home(monkeypatch, fake_home)

    # Populate defaults that MUST NOT be included when env override is set
    cid_default_classic = "aaaaaaaa-0000-0000-0000-000000000001"
    cid_default_orca = "aaaaaaaa-0000-0000-0000-000000000002"
    _write_agy_conv(fake_home / ".gemini" / "antigravity" / "brain", cid_default_classic, ["Q", "A"])
    _write_agy_conv(orca_sessions / "default-sess" / "brain", cid_default_orca, ["Q", "A"])

    # Configured root 1: standard Antigravity root
    root_standard = tmp_path / "custom-standard"
    cid_std = "bbbbbbbb-0000-0000-0000-000000000001"
    _write_agy_conv(root_standard / "brain", cid_std, ["Std Q", "Std A"])

    # Configured root 2: direct brain directory with sibling summaries DB
    root_direct_parent = tmp_path / "custom-direct"
    root_direct_brain = root_direct_parent / "brain"
    cid_direct = "bbbbbbbb-0000-0000-0000-000000000002"
    cid_direct_sub = "bbbbbbbb-0000-0000-0000-000000000003"
    _write_agy_conv(root_direct_brain, cid_direct, ["Direct Q", "Direct A"])
    _write_agy_conv(root_direct_brain, cid_direct_sub, ["Sub Q", "Sub A"])
    _write_summaries_db(
        root_direct_parent,
        [
            (cid_direct, "Direct Title", '["file:///work/direct-ws"]', "", "", "", 0),
            (cid_direct_sub, "Direct Sub", "", "", "", cid_direct, 1),
        ],
    )

    # Configured root 3: Orca-style session container
    root_container = tmp_path / "custom-container"
    cid_container = "bbbbbbbb-0000-0000-0000-000000000004"
    _write_agy_conv(root_container / "sess-1" / "brain", cid_container, ["Container Q", "Container A"])

    # Missing directory + overlapping entries (both standard root and its brain subdir)
    missing_dir = tmp_path / "does-not-exist"
    env_val = os.pathsep.join(
        [
            str(root_standard),
            str(root_standard / "brain"),
            str(root_direct_brain),
            str(root_container),
            str(root_container / "sess-1"),
            str(missing_dir),
        ]
    )
    monkeypatch.setenv("LOCAL_MEMORY_ANTIGRAVITY_DIRS", env_val)

    errors: list[dict[str, str]] = []
    items = sync_module.discover_antigravity_chats(errors=errors)

    assert errors == []
    conv_ids = [item["conv_id"] for item in items]
    assert len(conv_ids) == 3
    by_id = {item["conv_id"]: item for item in items}
    assert set(by_id.keys()) == {cid_std, cid_direct, cid_container}
    assert cid_default_classic not in by_id
    assert cid_default_orca not in by_id
    assert cid_direct_sub not in by_id
    assert by_id[cid_direct]["title"] == "Direct Title"
    assert by_id[cid_direct]["workspace"] == "direct-ws"


def test_cross_root_duplicate_conv_id_resolution_is_deterministic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_hermetic_home(monkeypatch, tmp_path / "home")

    root1 = tmp_path / "root1"
    root2 = tmp_path / "root2"

    # Case 1: Higher mtime_ns wins
    cid_mtime = "cccccccc-0000-0000-0000-000000000001"
    _write_agy_conv(root1 / "brain", cid_mtime, ["Older", "Reply"], mtime_ns=1_700_000_000_000_000_000)
    _, newer_path = _write_agy_conv(
        root2 / "brain", cid_mtime, ["Newer", "Reply"], mtime_ns=1_800_000_000_000_000_000
    )

    # Case 2: Equal mtime_ns -> transcript_full.jsonl beats transcript.jsonl
    cid_full = "cccccccc-0000-0000-0000-000000000002"
    same_ts = 1_750_000_000_000_000_000
    _write_agy_conv(root1 / "brain", cid_full, ["Short", "Reply"], filename="transcript.jsonl", mtime_ns=same_ts)
    _, full_path = _write_agy_conv(
        root2 / "brain", cid_full, ["Short", "Reply"], filename="transcript_full.jsonl", mtime_ns=same_ts
    )

    # Case 3: Equal mtime_ns & filename -> larger size wins
    cid_size = "cccccccc-0000-0000-0000-000000000003"
    _write_agy_conv(root1 / "brain", cid_size, ["A", "B"], mtime_ns=same_ts)
    _, larger_path = _write_agy_conv(
        root2 / "brain", cid_size, ["A much longer message", "B much longer reply"], mtime_ns=same_ts
    )

    # Case 4: Exact tie -> earlier root wins
    cid_tie = "cccccccc-0000-0000-0000-000000000004"
    _, earlier_path = _write_agy_conv(root1 / "brain", cid_tie, ["Same", "Same"], mtime_ns=same_ts)
    _write_agy_conv(root2 / "brain", cid_tie, ["Same", "Same"], mtime_ns=same_ts)

    monkeypatch.setenv("LOCAL_MEMORY_ANTIGRAVITY_DIRS", os.pathsep.join([str(root1), str(root2)]))
    items = sync_module.discover_antigravity_chats()
    by_id = {item["conv_id"]: item for item in items}

    assert by_id[cid_mtime]["path"] == newer_path
    assert by_id[cid_full]["path"] == full_path
    assert by_id[cid_size]["path"] == larger_path
    assert by_id[cid_tie]["path"] == earlier_path


# ======================================================================
# 5. Explicit antigravity_dir isolation
# ======================================================================


def test_explicit_antigravity_dir_single_and_sequence_ignore_env_and_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home = tmp_path / "home"
    orca_sessions = _patch_hermetic_home(monkeypatch, fake_home)

    # Populate classic, Orca default, and env var root
    cid_classic = "dddddddd-0000-0000-0000-000000000001"
    cid_orca = "dddddddd-0000-0000-0000-000000000002"
    cid_env = "dddddddd-0000-0000-0000-000000000003"
    _write_agy_conv(fake_home / ".gemini" / "antigravity" / "brain", cid_classic, ["Q", "A"])
    _write_agy_conv(orca_sessions / "sess-x" / "brain", cid_orca, ["Q", "A"])

    env_root = tmp_path / "env-root"
    _write_agy_conv(env_root / "brain", cid_env, ["Q", "A"])
    monkeypatch.setenv("LOCAL_MEMORY_ANTIGRAVITY_DIRS", str(env_root))

    # Explicit roots
    explicit_a = tmp_path / "explicit-a"
    explicit_b = tmp_path / "explicit-b"
    cid_a = "dddddddd-0000-0000-0000-000000000004"
    cid_b = "dddddddd-0000-0000-0000-000000000005"
    _write_agy_conv(explicit_a / "brain", cid_a, ["Explicit A Q", "Explicit A A"])
    _write_agy_conv(explicit_b / "brain", cid_b, ["Explicit B Q", "Explicit B A"])

    # Single Path argument
    single_items = sync_module.discover_antigravity_chats(explicit_a)
    assert [i["conv_id"] for i in single_items] == [cid_a]

    # Sequence of Paths via sync_local_agents
    db_path = _init_db(tmp_path)
    monkeypatch.setattr(sync_module, "EmbeddingEngine", StubEmbedder)
    res = sync_module.sync_local_agents(
        db_path=db_path,
        platforms="antigravity",
        antigravity_dir=[explicit_a, explicit_b],
        quiet=True,
    )
    assert res["status"] == "ok"
    assert res["synced_count"] == 2
    assert {s["conversation_id"] for s in res["synced"]} == {cid_a, cid_b}


def test_explicit_blank_string_antigravity_dir_does_not_scan_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_hermetic_home(monkeypatch, tmp_path / "home")

    cwd_dir = tmp_path / "working-dir"
    cid_cwd = "dddddddd-0000-0000-0000-000000000099"
    _write_agy_conv(cwd_dir / "brain", cid_cwd, ["CWD prompt", "CWD reply"])
    monkeypatch.chdir(cwd_dir)

    real_root = tmp_path / "real-root"
    cid_real = "dddddddd-0000-0000-0000-000000000098"
    _write_agy_conv(real_root / "brain", cid_real, ["Real prompt", "Real reply"])

    assert sync_module._resolve_antigravity_roots("") == []
    assert sync_module._resolve_antigravity_roots("   ") == []
    assert sync_module._resolve_antigravity_roots(["", "   ", f"  {real_root}  "]) == [real_root]

    assert sync_module.discover_antigravity_chats("") == []
    assert sync_module.discover_antigravity_chats("   ") == []
    seq_items = sync_module.discover_antigravity_chats(["  ", f"  {real_root}  "])
    assert [i["conv_id"] for i in seq_items] == [cid_real]


# ======================================================================
# 6. Error resilience
# ======================================================================


def test_unreadable_root_and_session_subdir_record_errors_while_healthy_roots_sync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_hermetic_home(monkeypatch, tmp_path / "home")
    db_path = _init_db(tmp_path)
    monkeypatch.setattr(sync_module, "EmbeddingEngine", StubEmbedder)

    bad_root = tmp_path / "unreadable-root"
    bad_root.mkdir()

    container = tmp_path / "orca-container"
    bad_session = container / "sess-locked"
    bad_session.mkdir(parents=True)
    good_session = container / "sess-healthy"
    cid_good = "eeeeeeee-0000-0000-0000-000000000001"
    _write_agy_conv(good_session / "brain", cid_good, ["Healthy prompt", "Healthy reply"])

    orig_stat = Path.stat

    def flaky_stat(self: Path, *args, **kwargs):
        low = str(self).lower()
        if low == str(bad_root).lower() or low == str(bad_session).lower():
            raise PermissionError(errno.EACCES, "Access denied", str(self))
        return orig_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", flaky_stat)
    monkeypatch.setenv("LOCAL_MEMORY_ANTIGRAVITY_DIRS", os.pathsep.join([str(bad_root), str(container)]))

    res = sync_module.sync_local_agents(db_path=db_path, platforms="antigravity", quiet=True)

    assert res["status"] == "ok"
    assert res["synced_count"] == 1
    assert res["synced"][0]["conversation_id"] == cid_good
    assert res["skipped_errors"] == 2
    assert len(res["errors"]) == 2
    err_paths = {e["path"].lower() for e in res["errors"]}
    assert str(bad_root).lower() in err_paths
    assert str(bad_session).lower() in err_paths
    assert all(e["platform"] == "antigravity" for e in res["errors"])


# ======================================================================
# 7. Scheduler forwarding
# ======================================================================


def test_linux_cron_forwards_antigravity_dirs_only_when_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "memory"
    scripts = home / "scripts"
    monkeypatch.setattr(scheduler, "MEMORY_HOME", home)
    monkeypatch.setattr(scheduler, "DB_PATH", home / "data" / "memory.db")
    monkeypatch.setattr(scheduler, "MODEL_CACHE_DIR", home / "models")
    monkeypatch.setattr(scheduler, "DATA_DIR", home / "data")
    monkeypatch.setattr(scheduler, "SCRIPTS_DIR", scripts)

    def fake_run(args, **kwargs):
        return subprocess.CompletedProcess(args, 1 if args[-1] == "-l" else 0, "", "")

    monkeypatch.setattr(scheduler.subprocess, "run", fake_run)

    # Unset -> omitted
    monkeypatch.delenv("LOCAL_MEMORY_ANTIGRAVITY_DIRS", raising=False)
    line_unset = scheduler.install_linux_cron(900, "auto", "default")
    assert "LOCAL_MEMORY_ANTIGRAVITY_DIRS" not in line_unset

    # Set -> forwarded and cron-quoted (including % escaping)
    dirs_val = "/opt/agy one:/var/100%/agy-sessions"
    monkeypatch.setenv("LOCAL_MEMORY_ANTIGRAVITY_DIRS", dirs_val)
    line_set = scheduler.install_linux_cron(900, "auto", "default")
    assert "LOCAL_MEMORY_ANTIGRAVITY_DIRS=" in line_set
    assert r"\%" in line_set
    shell_words = shlex.split(
        line_set.split(" * * * * ", 1)[1].split(" >> ", 1)[0].replace(r"\%", "%")
    )
    assert f"LOCAL_MEMORY_ANTIGRAVITY_DIRS={dirs_val}" in shell_words


def test_macos_launchd_forwards_antigravity_dirs_only_when_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home = tmp_path / "mac-home"
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))
    monkeypatch.setattr(scheduler, "MEMORY_HOME", tmp_path / "mem")
    monkeypatch.setattr(scheduler, "DB_PATH", tmp_path / "mem" / "data" / "memory.db")
    monkeypatch.setattr(scheduler, "MODEL_CACHE_DIR", tmp_path / "mem" / "models")
    monkeypatch.setattr(scheduler, "DATA_DIR", tmp_path / "mem" / "data")
    monkeypatch.setattr(scheduler, "SCRIPTS_DIR", tmp_path / "mem" / "scripts")
    monkeypatch.setattr(os, "getuid", lambda: 501, raising=False)
    monkeypatch.setattr(
        scheduler.subprocess,
        "run",
        lambda args, **kwargs: subprocess.CompletedProcess(args, 0, "", ""),
    )

    # Unset -> omitted
    monkeypatch.delenv("LOCAL_MEMORY_ANTIGRAVITY_DIRS", raising=False)
    _, plist_unset = scheduler.install_macos_launchd(900, "auto", "default")
    data_unset = plistlib.loads(plist_unset.read_bytes())
    assert "LOCAL_MEMORY_ANTIGRAVITY_DIRS" not in data_unset["EnvironmentVariables"]

    # Set with XML-sensitive characters -> forwarded and valid XML
    dirs_val = "/Users/me/A & B:/Users/me/<orca>/agy-sessions"
    monkeypatch.setenv("LOCAL_MEMORY_ANTIGRAVITY_DIRS", dirs_val)
    _, plist_set = scheduler.install_macos_launchd(900, "auto", "default")
    data_set = plistlib.loads(plist_set.read_bytes())
    assert data_set["EnvironmentVariables"]["LOCAL_MEMORY_ANTIGRAVITY_DIRS"] == dirs_val


def test_windows_sync_arguments_forwards_antigravity_dirs_only_when_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LOCAL_MEMORY_ANTIGRAVITY_DIRS", raising=False)
    args_unset = scheduler._windows_sync_arguments("auto", "default")
    env_unset, _ = json.loads(base64.b64decode(args_unset[1]).decode("ascii"))
    assert "LOCAL_MEMORY_ANTIGRAVITY_DIRS" not in env_unset

    dirs_val = r"C:\Users\alice\.gemini\antigravity;C:\Users\alice\AppData\Roaming\orca\agy-sessions"
    monkeypatch.setenv("LOCAL_MEMORY_ANTIGRAVITY_DIRS", dirs_val)
    args_set = scheduler._windows_sync_arguments("auto", "default")
    env_set, _ = json.loads(base64.b64decode(args_set[1]).decode("ascii"))
    assert env_set["LOCAL_MEMORY_ANTIGRAVITY_DIRS"] == dirs_val
