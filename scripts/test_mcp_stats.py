"""MCP search accounting and diagnostics integration tests."""

import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

import server
from ingest import SCHEMA_SQL, VECTOR_CACHE_SCHEMA_SQL


class StubStore:
    def __init__(self, outcomes):
        self.outcomes = iter(outcomes)

    def search_memory(self, **kwargs):
        outcome = next(self.outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return {"results": outcome}

    def get_meta(self):
        return {"embedding_model": "fixture", "embedding_dim": "4", "stats_json": '{"conversations": 3}'}

    def list_memory_notes(self, **kwargs):
        return {"count": 0}


@pytest.fixture
def isolated_server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_path = tmp_path / "memory.db"
    sqlite3.connect(db_path).close()
    monkeypatch.setattr(server, "DB_PATH", db_path)
    monkeypatch.setattr(server, "DATA_DIR", tmp_path)
    monkeypatch.setattr(server, "MODEL_CACHE_DIR", tmp_path / "models")
    monkeypatch.setattr(server, "SCRIPTS_DIR", tmp_path / "runtime")
    return db_path


def test_completed_hit_miss_and_error_count_once(isolated_server, monkeypatch):
    monkeypatch.setattr(server, "store", StubStore([[{"id": 1}, {"id": 2}], [], ValueError("bad query")]))
    monkeypatch.setattr(server, "check_global_rule_guard", lambda: {
        "path": "fixture-rules.md", "bytes": 8, "limit_bytes": 24_000,
        "warning": "fixture warning",
    })

    assert len(json.loads(server.search_memory("hit"))["results"]) == 2
    assert json.loads(server.search_memory("miss"))["results"] == []
    with pytest.raises(ValueError, match="bad query"):
        server.search_memory("error")

    stats = json.loads(server.get_memory_stats())
    assert set(stats["inference"]) == {"embedder", "reranker"}
    usage = stats["usage"]
    assert (usage["searches_total"], usage["searches_with_results"], usage["searches_without_results"]) == (2, 1, 1)
    assert usage["last_retrieval_at"] is not None
    assert usage["last_search_at"] >= usage["last_retrieval_at"]
    assert len(usage["daily_searches"]) == 30
    assert stats["as_of_utc"].endswith("Z")
    assert set(stats["storage"]) == {"database_bytes", "wal_bytes", "shm_bytes", "model_cache_bytes", "other_data_bytes", "total_data_bytes", "runtime_bytes", "total_install_bytes"}
    assert set(stats["memory"]) == {"rss_bytes", "private_commit_bytes"}
    assert stats["stats"] == {"conversations": 3}
    assert stats["live_notes_count"] == 0
    assert stats["embedding_model"] == "fixture"
    assert stats["embedding_dim"] == 4
    assert stats["global_rule_path"] == "fixture-rules.md"
    assert stats["global_rule_bytes"] == 8
    assert stats["global_memory_warning"] == "fixture warning"
    assert json.loads(server.get_memory_stats())["usage"] == usage


def test_telemetry_write_failure_does_not_break_search(isolated_server, monkeypatch):
    monkeypatch.setattr(server, "store", StubStore([[{"id": 1}]]))
    def fail(*args, **kwargs):
        raise sqlite3.OperationalError("read-only database")
    monkeypatch.setattr(server, "record_search", fail)

    assert json.loads(server.search_memory("hit"))["results"] == [{"id": 1}]


def test_serialization_failure_is_not_counted(isolated_server, monkeypatch):
    monkeypatch.setattr(server, "store", StubStore([[object()]]))
    with pytest.raises(TypeError):
        server.search_memory("bad result")
    monkeypatch.setattr(server, "store", StubStore([]))
    assert json.loads(server.get_memory_stats())["usage"]["searches_total"] == 0


def test_mcp_stdio_empty_search_survives_restart(tmp_path: Path):
    db_path = tmp_path / "memory.db"
    with sqlite3.connect(db_path) as conn:
        conn.executescript(SCHEMA_SQL + VECTOR_CACHE_SCHEMA_SQL)
    env = os.environ.copy()
    env.update({
        "LOCAL_MEMORY_DB_PATH": str(db_path),
        "LOCAL_MEMORY_DATA_DIR": str(tmp_path),
        "LOCAL_MEMORY_MODEL_CACHE": str(tmp_path / "models"),
        "HF_HUB_OFFLINE": "1",
    })

    def session(search: bool):
        proc = subprocess.Popen(
            [sys.executable, str(Path(server.__file__))],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, env=env,
        )
        assert proc.stdin and proc.stdout

        def request(message):
            proc.stdin.write(json.dumps(message) + "\n")
            proc.stdin.flush()
            line = proc.stdout.readline()
            assert line, proc.stderr.read() if proc.stderr else "server exited"
            return json.loads(line)

        try:
            assert "result" in request({
                "jsonrpc": "2.0", "id": 1, "method": "initialize",
                "params": {"protocolVersion": "2024-11-05", "capabilities": {},
                           "clientInfo": {"name": "stats-test", "version": "1.0"}},
            })
            proc.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")
            proc.stdin.flush()
            if search:
                response = request({
                    "jsonrpc": "2.0", "id": 2, "method": "tools/call",
                    "params": {"name": "search_memory", "arguments": {"query": "absent", "mode": "keyword"}},
                })
                assert json.loads(response["result"]["content"][0]["text"])["results"] == []
            response = request({
                "jsonrpc": "2.0", "id": 3, "method": "tools/call",
                "params": {"name": "get_memory_stats", "arguments": {}},
            })
            return json.loads(response["result"]["content"][0]["text"])
        finally:
            proc.terminate()
            proc.wait(timeout=5)

    first = session(search=True)
    second = session(search=False)
    assert first["usage"]["searches_total"] == second["usage"]["searches_total"] == 1
    assert second["usage"]["searches_without_results"] == 1
    assert second["storage"]["database_bytes"] > 0
