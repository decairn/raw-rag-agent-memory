"""Regression tests for private HAR storage and generated cron entries."""

import os
import shlex
import stat
import subprocess
from pathlib import Path

import pytest

import ingest_har
import install_scheduler as scheduler
from ingest import build_database


def test_har_rejects_malformed_identifier_before_creating_sidecar(tmp_path):
    db = tmp_path / "memory.db"
    transcript = tmp_path / "transcript.txt"
    transcript.write_text("Recovered text", encoding="utf-8")
    with pytest.raises(ValueError, match="UUID"):
        ingest_har.merge_supplement_chat(db, "../unsafe", "Rescue", [], [transcript])
    assert not (tmp_path / "supplement_normalized").exists()
    assert not db.exists()


@pytest.mark.skipif(os.name == "nt", reason="O_NOFOLLOW is POSIX-specific")
def test_har_does_not_follow_existing_sidecar_symlink(tmp_path):
    sidecar_dir = tmp_path / "supplement_normalized"
    sidecar_dir.mkdir()
    target = tmp_path / "unrelated.txt"
    target.write_text("Do not change", encoding="utf-8")
    (sidecar_dir / "12345678_Rescue.json").symlink_to(target)
    transcript = tmp_path / "transcript.txt"
    transcript.write_text("Recovered text", encoding="utf-8")
    with pytest.raises(OSError):
        ingest_har.merge_supplement_chat(
            tmp_path / "memory.db", "12345678-1234-4234-8234-123456789abc",
            "Rescue", [], [transcript],
        )
    assert target.read_text(encoding="utf-8") == "Do not change"


@pytest.mark.skipif(os.name == "nt", reason="POSIX file mode semantics")
def test_database_and_sidecar_are_owner_only(tmp_path, monkeypatch):
    db = tmp_path / "memory.db"
    old_umask = os.umask(0)
    try:
        build_database(db_path=db, init_empty=True, skip_embeddings=True)
        assert stat.S_IMODE(db.stat().st_mode) == 0o600
        transcript = tmp_path / "transcript.txt"
        transcript.write_text("Recovered text", encoding="utf-8")
        class StubEmbedder:
            def __init__(self, **kwargs):
                pass
            def embed_passages(self, passages, **kwargs):
                import numpy as np
                return np.ones((len(passages), 2), dtype=np.float32)
        monkeypatch.setattr(ingest_har, "EmbeddingEngine", StubEmbedder)
        result = ingest_har.merge_supplement_chat(
            db, "12345678-1234-4234-8234-123456789abc", "Rescue", [], [transcript]
        )
        assert stat.S_IMODE(Path(result["normalized_backup"]).stat().st_mode) == 0o600
        assert stat.S_IMODE(db.stat().st_mode) == 0o600
    finally:
        os.umask(old_umask)


def test_cron_quotes_apostrophes_and_escapes_percent_without_installing(tmp_path, monkeypatch):
    monkeypatch.delenv("LOCAL_MEMORY_ANTIGRAVITY_DIRS", raising=False)
    home = tmp_path / "O'Brien 100% memory"
    scripts = home / "scripts"
    monkeypatch.setattr(scheduler, "MEMORY_HOME", home)
    monkeypatch.setattr(scheduler, "DB_PATH", home / "data" / "memory.db")
    monkeypatch.setattr(scheduler, "MODEL_CACHE_DIR", home / "models")
    monkeypatch.setattr(scheduler, "DATA_DIR", home / "data")
    monkeypatch.setattr(scheduler, "SCRIPTS_DIR", scripts)
    calls = []
    def fake_run(args, **kwargs):
        calls.append((args, kwargs))
        return subprocess.CompletedProcess(args, 1 if args[-1] == "-l" else 0, "", "")
    monkeypatch.setattr(scheduler.subprocess, "run", fake_run)
    line = scheduler.install_linux_cron(900, "codex,claude-code", "work")
    assert calls[-1][0] == ["crontab", "-"]
    assert calls[-1][1]["input"] == line + "\n"
    assert r"\%" in line
    shell_words = shlex.split(line.split(" * * * * ", 1)[1].split(" >> ", 1)[0].replace(r"\%", "%"))
    assert shell_words[1] == f"LOCAL_MEMORY_HOME={home}"
    assert shell_words[2] == f"LOCAL_MEMORY_DB_PATH={home / 'data' / 'memory.db'}"
    assert shell_words[5] == str(scripts / ".venv" / "bin" / "python")
    assert shell_words[6] == str(scripts / "sync_local_agents.py")
