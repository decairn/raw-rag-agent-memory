"""Resilience tests for isolating per-file filesystem errors during local agent sync (#33)."""

from __future__ import annotations

import errno
import json
import os
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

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


def _read_sync_state(db_path: Path) -> dict:
    with sqlite3.connect(db_path) as conn:
        row = conn.execute(
            "SELECT value FROM meta WHERE key = ?", (sync_module.SYNC_STATE_KEY,)
        ).fetchone()
    return json.loads(row[0]) if row else {}


def _write_codex_session(codex_dir: Path, rel_path: str, turns: list[str]) -> Path:
    path = codex_dir / "sessions" / rel_path
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for idx, text in enumerate(turns):
            role = "user" if idx % 2 == 0 else "assistant"
            stream.write(
                json.dumps(
                    {
                        "role": role,
                        "content": text,
                        "timestamp": f"2026-04-10T10:{idx:02d}:00Z",
                    }
                )
                + "\n"
            )
    return path


def _write_claude_session(
    claude_dir: Path, project_name: str, session_name: str, turns: list[str]
) -> Path:
    path = claude_dir / "projects" / project_name / f"{session_name}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for idx, text in enumerate(turns):
            rtype = "user" if idx % 2 == 0 else "assistant"
            stream.write(
                json.dumps(
                    {
                        "type": rtype,
                        "timestamp": f"2026-04-10T11:{idx:02d}:00Z",
                        "message": {"content": text},
                    }
                )
                + "\n"
            )
    return path


def _write_antigravity_conv(
    agy_dir: Path,
    conv_id: str,
    turns: list[str],
    artifacts: dict[str, str] | None = None,
) -> tuple[Path, Path]:
    conv_dir = agy_dir / "brain" / conv_id
    logs_dir = conv_dir / ".system_generated" / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    tpath = logs_dir / "transcript.jsonl"
    with tpath.open("w", encoding="utf-8") as stream:
        for idx, text in enumerate(turns):
            if idx % 2 == 0:
                rec = {
                    "type": "USER_INPUT",
                    "source": "USER_EXPLICIT",
                    "created_at": f"2026-04-10T12:{idx:02d}:00Z",
                    "content": text,
                }
            else:
                rec = {
                    "type": "PLANNER_RESPONSE",
                    "created_at": f"2026-04-10T12:{idx:02d}:00Z",
                    "content": text,
                }
            stream.write(json.dumps(rec) + "\n")
    for name, body in (artifacts or {}).items():
        (conv_dir / name).write_text(body, encoding="utf-8")
    return conv_dir, tpath


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    db_path = _init_db(tmp_path)
    monkeypatch.setattr(sync_module, "EmbeddingEngine", StubEmbedder)
    return db_path, tmp_path


def test_codex_discovery_skips_vanished_file_and_syncs_healthy_sibling(
    env: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path, tmp_path = env
    codex_dir = tmp_path / "codex"
    vanished = _write_codex_session(
        codex_dir, "2026/04/10/a-vanished.jsonl", ["Vanished question", "Vanished reply"]
    )
    healthy = _write_codex_session(
        codex_dir, "2026/04/10/b-healthy.jsonl", ["Healthy question", "Healthy reply"]
    )

    orig_stat = Path.stat

    def flaky_stat(self: Path, *args, **kwargs):
        if str(self).lower() == str(vanished).lower():
            raise FileNotFoundError(errno.ENOENT, "No such file or directory", str(self))
        return orig_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", flaky_stat)

    res = sync_module.sync_local_agents(
        db_path=db_path, platforms="codex", codex_dir=codex_dir, quiet=True
    )

    healthy_cid = sync_module._stable_uuid("cdx", healthy.stem)
    vanished_cid = sync_module._stable_uuid("cdx", vanished.stem)
    state = _read_sync_state(db_path)

    assert res["status"] == "ok"
    assert res["synced_count"] == 1
    assert res["skipped_errors"] == 1
    assert len(res["errors"]) == 1
    assert res["errors"][0]["platform"] == "codex"
    assert "FileNotFoundError" in res["errors"][0]["error"]
    assert list(state.keys()) == [healthy_cid]
    assert vanished_cid not in state
    with sqlite3.connect(db_path) as conn:
        conv_ids = [r[0] for r in conn.execute("SELECT uuid FROM conversations").fetchall()]
    assert conv_ids == [healthy_cid]


def test_claude_parse_skips_permission_error_without_advancing_sync_state(
    env: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path, tmp_path = env
    claude_dir = tmp_path / "claude"
    locked = _write_claude_session(
        claude_dir, "proj-alpha", "a-locked", ["Locked question", "Locked answer"]
    )
    healthy = _write_claude_session(
        claude_dir, "proj-alpha", "b-healthy", ["Healthy question", "Healthy answer"]
    )

    orig_open = Path.open
    fail_locked = True

    def flaky_open(self: Path, *args, **kwargs):
        if fail_locked and str(self).lower() == str(locked).lower():
            raise PermissionError(errno.EACCES, "Permission denied", str(self))
        return orig_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", flaky_open)

    res1 = sync_module.sync_local_agents(
        db_path=db_path, platforms="claude-code", claude_dir=claude_dir, quiet=True
    )

    locked_cid = sync_module._stable_uuid("cc", locked.stem)
    healthy_cid = sync_module._stable_uuid("cc", healthy.stem)
    state1 = _read_sync_state(db_path)

    assert res1["status"] == "ok"
    assert res1["synced_count"] == 1
    assert res1["skipped_errors"] == 1
    assert len(res1["errors"]) == 1
    assert res1["errors"][0]["platform"] == "claude-code"
    assert "PermissionError" in res1["errors"][0]["error"]
    assert healthy_cid in state1
    assert locked_cid not in state1

    # Remove fault and verify the next sync picks up the previously blocked conversation.
    fail_locked = False
    res2 = sync_module.sync_local_agents(
        db_path=db_path, platforms="claude-code", claude_dir=claude_dir, quiet=True
    )
    state2 = _read_sync_state(db_path)

    assert res2["status"] == "ok"
    assert res2["synced_count"] == 1
    assert res2["skipped_unchanged"] == 1
    assert res2["skipped_errors"] == 0
    assert res2["errors"] == []
    assert set(state2.keys()) == {healthy_cid, locked_cid}
    with sqlite3.connect(db_path) as conn:
        conv_ids = {r[0] for r in conn.execute("SELECT uuid FROM conversations").fetchall()}
    assert conv_ids == {healthy_cid, locked_cid}


def test_antigravity_skips_unreadable_artifact_without_dropping_existing_data(
    env: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path, tmp_path = env
    agy_dir = tmp_path / "antigravity"
    cid_a = "11111111-1111-1111-1111-111111111111"
    cid_b = "22222222-2222-2222-2222-222222222222"
    original_artifact = "Original artifact content preserved across failed re-sync. " * 3

    conv_a_dir, _ = _write_antigravity_conv(
        agy_dir,
        cid_a,
        ["First prompt A", "First reply A"],
        artifacts={"notes.md": original_artifact},
    )
    _write_antigravity_conv(
        agy_dir,
        cid_b,
        ["First prompt B", "First reply B"],
    )

    initial_res = sync_module.sync_local_agents(
        db_path=db_path, platforms="antigravity", antigravity_dir=agy_dir, quiet=True
    )
    assert initial_res["synced_count"] == 2
    initial_state = _read_sync_state(db_path)
    initial_sig_a = initial_state[cid_a]

    # Update both conversations so both are dirty for the next sync.
    notes_path = conv_a_dir / "notes.md"
    notes_path.write_text(
        original_artifact + "Updated artifact tail that will be locked during read. " * 2,
        encoding="utf-8",
    )
    _write_antigravity_conv(
        agy_dir,
        cid_b,
        ["First prompt B", "First reply B", "Followup prompt B", "Followup reply B"],
    )

    orig_open = Path.open

    def flaky_open(self: Path, *args, **kwargs):
        if str(self).lower() == str(notes_path).lower():
            raise PermissionError(errno.EACCES, "Artifact locked by writer", str(self))
        return orig_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", flaky_open)

    res = sync_module.sync_local_agents(
        db_path=db_path, platforms="antigravity", antigravity_dir=agy_dir, quiet=True
    )

    assert res["status"] == "ok"
    assert res["synced_count"] == 1
    assert res["synced"][0]["conversation_id"] == cid_b
    assert res["skipped_errors"] == 1
    assert len(res["errors"]) == 1
    assert res["errors"][0]["platform"] == "antigravity"
    assert res["errors"][0]["conv_id"] == cid_a
    assert "PermissionError" in res["errors"][0]["error"]

    after_state = _read_sync_state(db_path)
    assert after_state[cid_a] == initial_sig_a

    with sqlite3.connect(db_path) as conn:
        arts_a = conn.execute(
            "SELECT title, content FROM extracted_artifacts WHERE conversation_uuid = ?",
            (cid_a,),
        ).fetchall()
        msgs_b = conn.execute(
            "SELECT COUNT(*) FROM messages WHERE conversation_uuid = ?",
            (cid_b,),
        ).fetchone()[0]

    assert arts_a == [("notes.md", original_artifact.strip())]
    assert msgs_b == 4


def test_codex_discovery_skips_unreadable_subdirectory(
    env: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path, tmp_path = env
    codex_dir = tmp_path / "codex"
    bad_dir = codex_dir / "sessions" / "2026" / "04" / "09-locked"
    bad_dir.mkdir(parents=True, exist_ok=True)
    healthy = _write_codex_session(
        codex_dir, "2026/04/10/healthy.jsonl", ["Healthy prompt", "Healthy reply"]
    )

    orig_scandir = os.scandir

    def flaky_scandir(path="."):
        if str(os.fspath(path)).lower() == str(bad_dir).lower():
            raise PermissionError(errno.EACCES, "Access is denied", str(bad_dir))
        return orig_scandir(path)

    monkeypatch.setattr(os, "scandir", flaky_scandir)

    res = sync_module.sync_local_agents(
        db_path=db_path, platforms="codex", codex_dir=codex_dir, quiet=True
    )

    healthy_cid = sync_module._stable_uuid("cdx", healthy.stem)
    assert res["status"] == "ok"
    assert res["synced_count"] == 1
    assert res["skipped_errors"] == 1
    assert len(res["errors"]) == 1
    assert res["errors"][0]["platform"] == "codex"
    assert "PermissionError" in res["errors"][0]["error"]
    assert res["errors"][0]["path"].lower() == str(bad_dir).lower()
    with sqlite3.connect(db_path) as conn:
        conv_ids = [r[0] for r in conn.execute("SELECT uuid FROM conversations").fetchall()]
    assert conv_ids == [healthy_cid]


def test_antigravity_discovery_skips_unstatable_artifact_without_dropping_existing_data(
    env: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path, tmp_path = env
    agy_dir = tmp_path / "antigravity"
    cid_a = "33333333-3333-3333-3333-333333333333"
    cid_b = "44444444-4444-4444-4444-444444444444"
    original_artifact = "Discovery artifact content that must not be dropped on stat error. " * 3

    conv_a_dir, _ = _write_antigravity_conv(
        agy_dir,
        cid_a,
        ["Prompt A", "Reply A"],
        artifacts={"plan.md": original_artifact},
    )
    _write_antigravity_conv(agy_dir, cid_b, ["Prompt B", "Reply B"])

    initial_res = sync_module.sync_local_agents(
        db_path=db_path, platforms="antigravity", antigravity_dir=agy_dir, quiet=True
    )
    assert initial_res["synced_count"] == 2
    initial_sig_a = _read_sync_state(db_path)[cid_a]

    # Update sibling B and inject PermissionError when stating A's artifact during discovery.
    _write_antigravity_conv(
        agy_dir,
        cid_b,
        ["Prompt B", "Reply B", "Second prompt B", "Second reply B"],
    )
    plan_path = conv_a_dir / "plan.md"
    orig_stat = Path.stat

    def flaky_stat(self: Path, *args, **kwargs):
        if str(self).lower() == str(plan_path).lower():
            raise PermissionError(errno.EACCES, "Stat denied on artifact", str(self))
        return orig_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", flaky_stat)

    res = sync_module.sync_local_agents(
        db_path=db_path, platforms="antigravity", antigravity_dir=agy_dir, quiet=True
    )

    assert res["status"] == "ok"
    assert res["synced_count"] == 1
    assert res["synced"][0]["conversation_id"] == cid_b
    assert res["skipped_errors"] == 1
    assert res["errors"][0]["platform"] == "antigravity"
    assert res["errors"][0]["conv_id"] == cid_a
    assert "PermissionError" in res["errors"][0]["error"]
    assert _read_sync_state(db_path)[cid_a] == initial_sig_a
    with sqlite3.connect(db_path) as conn:
        arts_a = conn.execute(
            "SELECT title, content FROM extracted_artifacts WHERE conversation_uuid = ?",
            (cid_a,),
        ).fetchall()
    assert arts_a == [("plan.md", original_artifact.strip())]


def test_main_prints_errors_even_under_quiet_and_warns_to_stderr(
    env: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    db_path, tmp_path = env
    codex_dir = tmp_path / "codex"
    locked = _write_codex_session(
        codex_dir, "2026/04/10/locked.jsonl", ["Secret prompt body", "Secret reply body"]
    )

    orig_open = Path.open

    def flaky_open(self: Path, *args, **kwargs):
        if str(self).lower() == str(locked).lower():
            raise PermissionError(errno.EACCES, "Locked", str(self))
        return orig_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", flaky_open)

    # Non-quiet sync writes concise warning to stderr without raw transcript contents.
    res = sync_module.sync_local_agents(
        db_path=db_path, platforms="codex", codex_dir=codex_dir, quiet=False
    )
    captured = capsys.readouterr()
    assert res["skipped_errors"] == 1
    assert "warning: skipped codex" in captured.err
    assert "Secret prompt body" not in captured.err

    # CLI main() prints summary with errors=1 even when --quiet is passed and synced_count == 0.
    monkeypatch.setattr(
        sync_module,
        "sync_local_agents",
        lambda **kwargs: {
            "status": "ok",
            "synced_count": 0,
            "skipped_unchanged": 2,
            "skipped_errors": 1,
            "elapsed_seconds": 0.05,
        },
    )
    monkeypatch.setattr(sys, "argv", ["sync_local_agents.py", "--db", str(db_path), "--quiet"])
    sync_module.main()
    cli_out = capsys.readouterr().out
    assert "status=ok synced=0 unchanged=2" in cli_out
    assert "errors=1" in cli_out

