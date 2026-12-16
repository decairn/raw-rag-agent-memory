"""Tests for shared local MCP daemon, stdio proxy, bounded rerank queue, and daemon-assisted sync (#22)."""

from __future__ import annotations

import ctypes
import json
import os
import signal
import sqlite3
import stat
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import anyio
import numpy as np
import pytest
from mcp.client.session import ClientSession
from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

from ingest import build_database
from search import MemoryStore


def test_proxy_gpu_environment_is_local_and_optional(tmp_path, monkeypatch):
    import daemon

    script = tmp_path / "server.py"
    monkeypatch.setattr(sys, "prefix", str(tmp_path / ".venv"))
    monkeypatch.delenv("LOCAL_MEMORY_USE_GPU", raising=False)
    assert daemon._daemon_python(script) == sys.executable
    gpu = tmp_path / ".venv-gpu" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    gpu.parent.mkdir(parents=True)
    gpu.touch()
    assert daemon._daemon_python(script) == sys.executable
    (tmp_path / ".venv-gpu" / ".ready").touch()
    assert daemon._daemon_python(script) == str(gpu)
    assert daemon._daemon_python(tmp_path / "other" / "server.py") == sys.executable
    monkeypatch.setenv("LOCAL_MEMORY_USE_GPU", "off")
    assert daemon._daemon_python(script) == sys.executable


EXPECTED_TOOLS = {
    "search_memory",
    "list_conversations",
    "get_conversation_outline",
    "get_conversation",
    "get_message_context",
    "get_attachment",
    "list_exports_and_artifacts",
    "get_extracted_artifact",
    "add_memory_note",
    "list_memory_notes",
    "delete_memory_note",
    "sync_local_conversations",
    "get_memory_stats",
}


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if sys.platform == "win32":
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        handle = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            if ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return code.value == STILL_ACTIVE
            return False
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _terminate_pid(pid: int, timeout: float = 5.0) -> None:
    if pid <= 0 or not _pid_alive(pid):
        return
    if sys.platform == "win32":
        PROCESS_TERMINATE = 0x0001
        handle = ctypes.windll.kernel32.OpenProcess(PROCESS_TERMINATE, False, pid)
        if handle:
            try:
                ctypes.windll.kernel32.TerminateProcess(handle, 1)
            finally:
                ctypes.windll.kernel32.CloseHandle(handle)
    else:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            return
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and _pid_alive(pid):
        time.sleep(0.05)
    if _pid_alive(pid) and sys.platform != "win32":
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def _terminate_proc(proc: subprocess.Popen[Any] | None, timeout: float = 5.0) -> None:
    if proc is None:
        return
    try:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=timeout)
    finally:
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass


def _cleanup_state_daemon(state_file: Path) -> None:
    if not state_file.exists():
        return
    try:
        data = json.loads(state_file.read_text(encoding="utf-8"))
        pid = int(data.get("pid") or 0)
    except (OSError, ValueError, json.JSONDecodeError):
        pid = 0
    if pid > 0:
        _terminate_pid(pid)


def _http_request(
    url: str,
    *,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    body: bytes | None = None,
    timeout: float = 5.0,
) -> tuple[int, dict[str, str], bytes]:
    req = urllib.request.Request(url, data=body, headers=headers or {}, method=method)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=timeout) as resp:
            return resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read()
    except urllib.error.HTTPError as err:
        return err.code, {k.lower(): v for k, v in err.headers.items()}, err.read()


def _wait_for_daemon_state(state_file: Path, proc: subprocess.Popen[Any] | None = None, timeout: float = 15.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            stderr_text = ""
            if proc.stderr is not None:
                stderr_text = proc.stderr.read()
            raise AssertionError(f"Daemon exited prematurely (rc={proc.returncode}): {stderr_text}")
        if state_file.exists():
            try:
                data = json.loads(state_file.read_text(encoding="utf-8"))
                if isinstance(data, dict) and data.get("port") and data.get("pid"):
                    return data
            except (OSError, json.JSONDecodeError):
                pass
        time.sleep(0.05)
    raise TimeoutError(f"Timed out waiting for daemon state file: {state_file}")


def _base_isolated_env(tmp_path: Path, db_path: Path, instance: str = "testdaemon") -> dict[str, str]:
    empty_home = tmp_path / "isolated_home"
    empty_home.mkdir(parents=True, exist_ok=True)
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SCRIPTS_DIR)
    env["HF_HUB_OFFLINE"] = "1"
    env["HOME"] = str(empty_home)
    env["USERPROFILE"] = str(empty_home)
    env["LOCAL_MEMORY_HOME"] = str(tmp_path)
    env["LOCAL_MEMORY_DATA_DIR"] = str(data_dir)
    env["LOCAL_MEMORY_DB_PATH"] = str(db_path)
    env["LOCAL_MEMORY_MODEL_CACHE"] = str(data_dir / "models")
    env["LOCAL_MEMORY_GLOBAL_RULE_PATH"] = str(tmp_path / "RULES.md")
    env["LOCAL_MEMORY_INSTANCE"] = instance
    env.pop("LOCAL_MEMORY_DAEMON_TOKEN", None)
    env.pop("LOCAL_MEMORY_TRANSPORT", None)
    return env


def test_rerank_engine_enforces_max_queue_timeout_and_stats(tmp_path: Path) -> None:
    from embeddings import RerankEngine, RerankQueueFullError, RerankQueueTimeoutError

    entered = threading.Event()
    release = threading.Event()

    class BlockingCrossEncoder:
        def rerank(self, query: str, passages: list[str], batch_size: int = 8):
            entered.set()
            assert release.wait(timeout=5.0), "Test did not release blocking reranker"
            for idx, _ in enumerate(passages):
                yield float(len(passages) - idx)

    engine = RerankEngine(
        model_name="rerank-test",
        cache_dir=tmp_path / "models",
        threads=2,
        max_queue=2,
        queue_timeout=0.12,
    )
    engine._model = BlockingCrossEncoder()

    results: dict[str, Any] = {}

    def run_first() -> None:
        results["first"] = engine.rerank("q", ["alpha", "beta"])

    def run_second() -> None:
        try:
            engine.rerank("q", ["gamma"])
        except BaseException as exc:
            results["second_err"] = exc

    t1 = threading.Thread(target=run_first)
    t1.start()
    assert entered.wait(timeout=5.0), "First rerank call did not start inference"

    t2 = threading.Thread(target=run_second)
    t2.start()

    # Wait until t2 is queued behind t1
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        st = engine.queue_stats()
        if st["active"] == 1 and st["queued"] == 1:
            break
        time.sleep(0.01)
    st_mid = engine.queue_stats()
    assert st_mid["active"] == 1
    assert st_mid["queued"] == 1

    # 3rd concurrent caller exceeds max_queue=2 -> immediate rejection
    with pytest.raises(RerankQueueFullError):
        engine.rerank("q", ["delta"])

    # Wait for t2 to time out waiting for _infer_lock
    t2.join(timeout=5.0)
    assert not t2.is_alive()
    assert isinstance(results.get("second_err"), RerankQueueTimeoutError)

    # Release t1 and verify stats
    release.set()
    t1.join(timeout=5.0)
    assert not t1.is_alive()
    assert results["first"] == [2.0, 1.0]

    final_stats = engine.queue_stats()
    assert final_stats == {
        "threads": 2,
        "max_queue": 2,
        "queue_timeout": 0.12,
        "active": 0,
        "queued": 0,
        "completed": 1,
        "rejected": 1,
        "timed_out": 1,
    }

    # Verify MemoryStore.search_memory falls back gracefully on RerankQueueFullError
    db_path = tmp_path / "fallback.db"
    build_database(db_path=db_path, init_empty=True, skip_embeddings=True)
    store = MemoryStore(db_path=db_path, model_cache_dir=tmp_path / "models")
    store.add_memory_note("Queue Fallback A", "obsidian_cobalt_token first entry")
    store.add_memory_note("Queue Fallback B", "obsidian_cobalt_token second entry")

    class AlwaysFullReranker:
        def rerank(self, query: str, passages: list[str], batch_size: int = 8) -> list[float]:
            raise RerankQueueFullError("full")

    store._reranker = AlwaysFullReranker()  # type: ignore[assignment]
    res = store.search_memory(
        "obsidian_cobalt_token",
        mode="keyword",
        rerank=True,
        expand_turns=False,
    )
    assert res["reranked"] is False
    assert len(res["results"]) == 2


def test_non_loopback_host_rejected_unless_explicitly_allowed(tmp_path: Path) -> None:
    from daemon import is_loopback_host, validate_bind_host

    assert is_loopback_host("127.0.0.1") is True
    assert is_loopback_host("localhost") is True
    assert is_loopback_host("::1") is True
    assert is_loopback_host("[::1]") is True
    assert is_loopback_host("0.0.0.0") is False
    assert is_loopback_host("192.168.1.50") is False

    assert validate_bind_host("127.0.0.1") == "127.0.0.1"
    with pytest.raises(ValueError):
        validate_bind_host("0.0.0.0")
    assert validate_bind_host("0.0.0.0", allow_non_loopback=True) == "0.0.0.0"
    with pytest.raises(ValueError):
        validate_bind_host("0.0.0.0", allow_non_loopback=True, no_auth=True)

    # CLI must also refuse non-loopback without --allow-non-loopback
    db_path = tmp_path / "memory.db"
    build_database(db_path=db_path, init_empty=True, skip_embeddings=True)
    env = _base_isolated_env(tmp_path, db_path, instance="hostcheck")

    bad_host = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "server.py"),
            "--transport",
            "streamable-http",
            "--host",
            "0.0.0.0",
            "--port",
            "0",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert bad_host.returncode != 0

    bad_no_auth = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "server.py"),
            "--transport",
            "streamable-http",
            "--host",
            "0.0.0.0",
            "--port",
            "0",
            "--allow-non-loopback",
            "--no-auth",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert bad_no_auth.returncode != 0


def test_daemon_auth_health_and_streamable_http_tools(tmp_path: Path) -> None:
    db_path = tmp_path / "memory.db"
    build_database(db_path=db_path, init_empty=True, skip_embeddings=True)
    env = _base_isolated_env(tmp_path, db_path, instance="httpdaemon")
    state_file = tmp_path / "data" / "daemon_httpdaemon.json"

    proc = subprocess.Popen(
        [
            sys.executable,
            str(SCRIPTS_DIR / "server.py"),
            "--transport",
            "streamable-http",
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--state-file",
            str(state_file),
        ],
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        state = _wait_for_daemon_state(state_file, proc=proc, timeout=15.0)
        daemon_pid = int(state["pid"])
        assert daemon_pid > 0
        assert _pid_alive(daemon_pid)
        assert int(state["port"]) > 0
        token = state["token"]
        assert isinstance(token, str) and len(token) >= 16
        if os.name != "nt":
            mode = stat.S_IMODE(state_file.stat().st_mode)
            assert mode == 0o600

        base_url = f"http://127.0.0.1:{state['port']}"
        health_url = f"{base_url}/health"
        mcp_url = state["url"]

        # Unauthenticated requests must be rejected with 401
        code, headers, _ = _http_request(health_url)
        assert code == 401
        assert "bearer" in headers.get("www-authenticate", "").lower()

        code_wrong, _, _ = _http_request(
            health_url, headers={"Authorization": "Bearer wrong-token"}
        )
        assert code_wrong == 401

        code_mcp, _, _ = _http_request(mcp_url, method="POST", body=b"{}")
        assert code_mcp == 401

        # Authenticated /health returns 200 with metadata & rerank_queue
        code_ok, _, raw_ok = _http_request(
            health_url, headers={"Authorization": f"Bearer {token}"}
        )
        assert code_ok == 200
        health = json.loads(raw_ok.decode("utf-8"))
        assert health["status"] == "ok"
        assert health["pid"] == daemon_pid
        assert Path(health["db_path"]).resolve() == db_path.resolve()
        assert "rerank_queue" in health
        assert health["rerank_queue"]["active"] == 0

        # Full Streamable HTTP MCP tool round-trip
        async def _exercise_mcp() -> None:
            async with create_mcp_http_client(
                headers={"Authorization": f"Bearer {token}"}
            ) as http_client:
                async with streamable_http_client(mcp_url, http_client=http_client) as (
                    read_stream,
                    write_stream,
                ):
                    async with ClientSession(read_stream, write_stream) as session:
                        init = await session.initialize()
                        assert init.server_info.name == "local-memory"

                        tools_result = await session.list_tools()
                        tool_names = {t.name for t in tools_result.tools}
                        assert EXPECTED_TOOLS.issubset(tool_names)
                        assert len(tool_names) == 13

                        add_res = await session.call_tool(
                            "add_memory_note",
                            {
                                "title": "Daemon HTTP Note",
                                "content": "Verified shared daemon endpoint for quartz_falcon_42.",
                                "category": "architecture",
                            },
                        )
                        add_payload = json.loads(add_res.content[0].text)
                        assert add_payload["note_id"] >= 1

                        search_res = await session.call_tool(
                            "search_memory",
                            {
                                "query": "quartz_falcon_42",
                                "mode": "keyword",
                                "rerank": False,
                            },
                        )
                        search_payload = json.loads(search_res.content[0].text)
                        assert any(
                            "quartz_falcon_42" in item["text"]
                            for item in search_payload["results"]
                        )

                        stats_res = await session.call_tool("get_memory_stats", {})
                        stats_payload = json.loads(stats_res.content[0].text)
                        assert stats_payload["live_notes_count"] == 1
                        assert "rerank_queue" in stats_payload
                        assert stats_payload["rerank_queue"]["max_queue"] >= 1

        anyio.run(_exercise_mcp)
    finally:
        _terminate_proc(proc)
        _cleanup_state_daemon(state_file)


def test_two_stdio_proxies_share_one_auto_started_daemon_and_skip_numpy(tmp_path: Path) -> None:
    db_path = tmp_path / "memory.db"
    build_database(db_path=db_path, init_empty=True, skip_embeddings=True)
    env = _base_isolated_env(tmp_path, db_path, instance="sharedproxy")
    state_file = tmp_path / "data" / "daemon_sharedproxy.json"

    # 1. Verify server.py proxy fast-path does not import numpy
    numpy_check = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import runpy, sys\n"
                "sys.argv = ['server.py', '--transport', 'proxy', '--help']\n"
                "try:\n"
                f"    runpy.run_path({str(SCRIPTS_DIR / 'server.py')!r}, run_name='__main__')\n"
                "except SystemExit as exc:\n"
                "    assert exc.code == 0, exc.code\n"
                "import daemon\n"
                "from mcp.client import streamable_http\n"
                "from mcp.server import stdio\n"
                "assert 'numpy' not in sys.modules, 'numpy imported on proxy path'\n"
                "assert 'search' not in sys.modules, 'search imported on proxy path'\n"
                "print('NO_NUMPY_OK')\n"
            ),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert numpy_check.returncode == 0, numpy_check.stderr
    assert "NO_NUMPY_OK" in numpy_check.stdout

    # 2. Spawn two concurrent stdio proxies sharing the same DB/state_file
    proxy_cmd = [
        sys.executable,
        str(SCRIPTS_DIR / "server.py"),
        "--transport",
        "proxy",
        "--idle-timeout",
        "20",
        "--state-file",
        str(state_file),
    ]

    def _rpc(proc: subprocess.Popen[str], msg: dict[str, Any]) -> dict[str, Any]:
        assert proc.stdin and proc.stdout
        proc.stdin.write(json.dumps(msg) + "\n")
        proc.stdin.flush()
        line = proc.stdout.readline()
        assert line, f"Proxy exited prematurely; stderr={proc.stderr.read() if proc.stderr else ''}"
        return json.loads(line)

    def _init_proxy(proc: subprocess.Popen[str]) -> None:
        init = _rpc(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "proxy-test", "version": "1.0"},
                },
            },
        )
        assert "result" in init
        assert proc.stdin
        proc.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")
        proc.stdin.flush()

    proc1: subprocess.Popen[str] | None = None
    proc2: subprocess.Popen[str] | None = None
    try:
        # Launch both proxies simultaneously to exercise startup lock coordination
        proc1 = subprocess.Popen(
            proxy_cmd,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        proc2 = subprocess.Popen(
            proxy_cmd,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

        errors: list[BaseException] = []
        recorded: dict[str, Any] = {}
        note_written = threading.Event()

        def drive_one() -> None:
            try:
                assert proc1 is not None
                _init_proxy(proc1)
                add_resp = _rpc(
                    proc1,
                    {
                        "jsonrpc": "2.0",
                        "id": 2,
                        "method": "tools/call",
                        "params": {
                            "name": "add_memory_note",
                            "arguments": {
                                "title": "Proxy One Note",
                                "content": "Shared daemon marker emerald_lynx_8821.",
                                "category": "general",
                            },
                        },
                    },
                )
                recorded["p1_add"] = json.loads(add_resp["result"]["content"][0]["text"])
                recorded["p1_daemon_pid"] = json.loads(state_file.read_text(encoding="utf-8"))["pid"]
                # Close Proxy 1 stdin to verify clean proxy exit does NOT kill shared daemon
                assert proc1.stdin is not None
                proc1.stdin.close()
                proc1.wait(timeout=10)
                recorded["p1_rc"] = proc1.returncode
            except BaseException as exc:
                errors.append(exc)
            finally:
                note_written.set()

        def drive_two() -> None:
            try:
                assert proc2 is not None
                _init_proxy(proc2)
                assert note_written.wait(timeout=15.0)
                search_resp = _rpc(
                    proc2,
                    {
                        "jsonrpc": "2.0",
                        "id": 2,
                        "method": "tools/call",
                        "params": {
                            "name": "search_memory",
                            "arguments": {
                                "query": "emerald_lynx_8821",
                                "mode": "keyword",
                                "rerank": False,
                            },
                        },
                    },
                )
                recorded["p2_search"] = json.loads(search_resp["result"]["content"][0]["text"])
                stats_resp = _rpc(
                    proc2,
                    {
                        "jsonrpc": "2.0",
                        "id": 3,
                        "method": "tools/call",
                        "params": {"name": "get_memory_stats", "arguments": {}},
                    },
                )
                recorded["p2_stats"] = json.loads(stats_resp["result"]["content"][0]["text"])
                recorded["p2_daemon_pid"] = json.loads(state_file.read_text(encoding="utf-8"))["pid"]
                assert proc2.stdin is not None
                proc2.stdin.close()
                proc2.wait(timeout=10)
                recorded["p2_rc"] = proc2.returncode
            except BaseException as exc:
                errors.append(exc)

        t1 = threading.Thread(target=drive_one)
        t2 = threading.Thread(target=drive_two)
        t1.start()
        t2.start()
        t1.join(timeout=25)
        t2.join(timeout=25)
        assert not t1.is_alive() and not t2.is_alive(), "Proxy threads timed out"
        if errors:
            raise errors[0]

        assert recorded["p1_rc"] == 0
        assert recorded["p2_rc"] == 0
        assert recorded["p1_add"]["note_id"] >= 1
        assert any(
            "emerald_lynx_8821" in item["text"]
            for item in recorded["p2_search"]["results"]
        )
        assert recorded["p2_stats"]["live_notes_count"] == 1
        assert recorded["p1_daemon_pid"] == recorded["p2_daemon_pid"]
        daemon_pid = int(recorded["p1_daemon_pid"])
        assert daemon_pid > 0
        # Shared daemon must remain alive after both proxies exit cleanly
        assert _pid_alive(daemon_pid)
    finally:
        _terminate_proc(proc1)
        _terminate_proc(proc2)
        _cleanup_state_daemon(state_file)


def test_sync_via_daemon_reuses_warm_embedder_and_falls_back(tmp_path: Path) -> None:
    from daemon import try_sync_via_daemon
    from sync_local_agents import sync_local_agents

    # Part A: embedder_factory reuse in sync_local_agents
    db_path = tmp_path / "unit_sync.db"
    build_database(db_path=db_path, init_empty=True, skip_embeddings=True)

    codex_dir = tmp_path / "codex"
    sess_dir = codex_dir / "sessions" / "2026" / "04" / "01"
    sess_dir.mkdir(parents=True)
    lines = [
        {"type": "session_meta", "timestamp": "2026-04-01T10:00:00Z", "payload": {"cwd": "/work/demo"}},
        {
            "type": "response_item",
            "timestamp": "2026-04-01T10:01:00Z",
            "payload": {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "Warm embedder factory test prompt."}],
            },
        },
        {
            "type": "response_item",
            "timestamp": "2026-04-01T10:02:00Z",
            "payload": {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Confirmed warm embedder reuse."}],
            },
        },
    ]
    (sess_dir / "rollout-2026-04-01.jsonl").write_text(
        "\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8"
    )

    factory_calls: list[str] = []
    embed_calls = 0

    class WarmEmbedder:
        def embed_passages(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
            nonlocal embed_calls
            embed_calls += 1
            return np.tile(np.array([1.0, 0.0], dtype=np.float32), (len(texts), 1))

    warm = WarmEmbedder()

    def embedder_factory(model_name: str) -> WarmEmbedder:
        factory_calls.append(model_name)
        return warm

    sync_res = sync_local_agents(
        db_path=db_path,
        platforms="codex",
        quiet=True,
        codex_dir=codex_dir,
        embedder_factory=embedder_factory,
    )
    assert sync_res["status"] == "ok"
    assert sync_res["synced_count"] == 1
    assert len(factory_calls) == 1
    assert embed_calls >= 1

    # Part B: POST /internal/sync via try_sync_via_daemon against live daemon + offline fallback
    daemon_db = tmp_path / "daemon_sync.db"
    build_database(db_path=daemon_db, init_empty=True, skip_embeddings=True)
    env = _base_isolated_env(tmp_path, daemon_db, instance="syncdaemon")
    state_file = tmp_path / "data" / "daemon_syncdaemon.json"

    proc = subprocess.Popen(
        [
            sys.executable,
            str(SCRIPTS_DIR / "server.py"),
            "--transport",
            "streamable-http",
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--state-file",
            str(state_file),
        ],
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        state = _wait_for_daemon_state(state_file, proc=proc, timeout=15.0)
        sync_url = f"http://127.0.0.1:{state['port']}/internal/sync"
        unauth_code, _, _ = _http_request(
            sync_url,
            method="POST",
            headers={"Content-Type": "application/json"},
            body=json.dumps({"platforms": "codex", "force": False}).encode("utf-8"),
        )
        assert unauth_code == 401

        via_res = try_sync_via_daemon(
            db_path=daemon_db,
            data_dir=tmp_path / "data",
            instance="syncdaemon",
            platforms="codex",
            force=False,
            state_file=state_file,
        )
        assert via_res is not None
        assert via_res["status"] == "ok"
        assert via_res["platforms"] == ["codex"]
    finally:
        _terminate_proc(proc)
        _cleanup_state_daemon(state_file)

    # After daemon stops, try_sync_via_daemon must cleanly return None for local fallback
    offline_res = try_sync_via_daemon(
        db_path=daemon_db,
        data_dir=tmp_path / "data",
        instance="syncdaemon",
        platforms="codex",
        force=False,
        state_file=state_file,
    )
    assert offline_res is None


def test_daemon_idle_timeout_exits_cleanly_and_removes_state_file(tmp_path: Path) -> None:
    db_path = tmp_path / "idle.db"
    build_database(db_path=db_path, init_empty=True, skip_embeddings=True)
    env = _base_isolated_env(tmp_path, db_path, instance="idledaemon")
    state_file = tmp_path / "data" / "daemon_idledaemon.json"

    proc = subprocess.Popen(
        [
            sys.executable,
            str(SCRIPTS_DIR / "server.py"),
            "--transport",
            "streamable-http",
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--idle-timeout",
            "0.6",
            "--state-file",
            str(state_file),
        ],
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    daemon_pid = 0
    try:
        state = _wait_for_daemon_state(state_file, proc=proc, timeout=15.0)
        daemon_pid = int(state["pid"])
        assert daemon_pid > 0
        proc.wait(timeout=10.0)
        assert proc.returncode == 0
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and (_pid_alive(daemon_pid) or state_file.exists()):
            time.sleep(0.05)
        assert not _pid_alive(daemon_pid)
        assert not state_file.exists()
    finally:
        _terminate_proc(proc)
        if daemon_pid > 0:
            _terminate_pid(daemon_pid)
        _cleanup_state_daemon(state_file)


def test_proxy_cli_defaults_idle_timeout_to_1800_and_honors_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import server

    captured: list[float] = []

    def fake_run_stdio_proxy(**kwargs):
        captured.append(kwargs["idle_timeout"])
        return 0

    monkeypatch.setattr("daemon.run_stdio_proxy", fake_run_stdio_proxy)
    monkeypatch.delenv("LOCAL_MEMORY_DAEMON_IDLE_TIMEOUT", raising=False)

    assert server._run_proxy_cli(["--transport", "proxy"]) == 0
    assert server._run_proxy_cli(["--transport", "proxy", "--idle-timeout", "0"]) == 0

    monkeypatch.setattr(server, "DAEMON_IDLE_TIMEOUT", 42.0)
    monkeypatch.setenv("LOCAL_MEMORY_DAEMON_IDLE_TIMEOUT", "42")
    assert server._run_proxy_cli(["--transport", "proxy"]) == 0
    assert captured == [1800.0, 0.0, 42.0]


def test_try_sync_via_daemon_skips_stale_candidate_for_healthy_fallback(tmp_path: Path) -> None:
    from daemon import daemon_state_path, try_sync_via_daemon, write_state_file

    data_dir = tmp_path / "data"
    db_dir = tmp_path / "other"
    db_path = db_dir / "memory.db"
    build_database(db_path=db_path, init_empty=True, skip_embeddings=True)

    # First candidate (data_dir) holds a stale/unreachable state file
    write_state_file(
        daemon_state_path(data_dir, "default"),
        {
            "pid": 999999,
            "host": "127.0.0.1",
            "port": 1,
            "token": "stale-token",
            "db_path": str(db_path),
        },
    )

    # Second candidate (db_dir) points to a live daemon
    env = _base_isolated_env(tmp_path, db_path, instance="default")
    env["LOCAL_MEMORY_DATA_DIR"] = str(db_dir)
    second_state = daemon_state_path(db_dir, "default")
    proc = subprocess.Popen(
        [
            sys.executable,
            str(SCRIPTS_DIR / "server.py"),
            "--transport",
            "streamable-http",
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--state-file",
            str(second_state),
        ],
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        _wait_for_daemon_state(second_state, proc=proc, timeout=15.0)
        res = try_sync_via_daemon(
            db_path=db_path,
            data_dir=data_dir,
            instance="default",
            platforms="codex",
            force=False,
        )
        assert res is not None
        assert res["status"] == "ok"
        assert res["platforms"] == ["codex"]
    finally:
        _terminate_proc(proc)
        _cleanup_state_daemon(second_state)


def test_spawn_detached_daemon_helpers_and_wmi_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import daemon

    env_list = daemon._build_windows_wmi_env_list(
        {"=C:": "C:\\temp", "": "skip", "A": "1", "B": "x=y"}
    )
    assert sorted(env_list) == ["A=1", "B=x=y"]

    monkeypatch.setattr(daemon.sys, "platform", "win32")

    captured_wmi: dict[str, Any] = {}

    def fake_wmi(cmd: list[str], child_env: dict[str, str], cwd: Path) -> int | None:
        captured_wmi["cmd"] = cmd
        captured_wmi["env"] = child_env
        captured_wmi["cwd"] = cwd
        return 42424

    monkeypatch.setattr(daemon, "_spawn_windows_detached_wmi", fake_wmi)
    proc, pid = daemon._spawn_detached_daemon(["py", "server.py"], {"A": "1"}, cwd=tmp_path)
    assert proc is None
    assert pid == 42424
    assert captured_wmi["cwd"] == tmp_path.resolve()

    captured_popen: dict[str, Any] = {}

    class FakeProc:
        pid = 51515

    def fake_popen(cmd: list[str], **kwargs: Any) -> FakeProc:
        captured_popen["cmd"] = cmd
        captured_popen["kwargs"] = kwargs
        return FakeProc()

    monkeypatch.setattr(daemon, "_spawn_windows_detached_wmi", lambda cmd, child_env, cwd: None)
    monkeypatch.setattr(daemon.subprocess, "Popen", fake_popen)
    proc2, pid2 = daemon._spawn_detached_daemon(["py", "server.py"], {"A": "1"}, cwd=tmp_path)
    assert isinstance(proc2, FakeProc)
    assert pid2 == 51515
    assert captured_popen["kwargs"]["cwd"] == str(tmp_path.resolve())


@pytest.mark.skipif(sys.platform != "win32", reason="Windows Job Object detachment test")
def test_windows_auto_started_daemon_survives_stdio_client_job_close(tmp_path: Path) -> None:
    import daemon
    from mcp.client.stdio import StdioServerParameters, stdio_client

    db_path = tmp_path / "memory.db"
    build_database(db_path=db_path, init_empty=True, skip_embeddings=True)
    env = _base_isolated_env(tmp_path, db_path, instance="winjob")
    env["LOCAL_MEMORY_TRANSPORT"] = "proxy"
    state_file = tmp_path / "data" / "daemon_winjob.json"
    params = StdioServerParameters(
        command=sys.executable,
        args=[
            str(SCRIPTS_DIR / "server.py"),
            "--transport",
            "proxy",
            "--idle-timeout",
            "30",
            "--state-file",
            str(state_file),
        ],
        env=env,
    )

    recorded: dict[str, Any] = {}

    async def _exercise() -> None:
        async with stdio_client(params) as (r1, w1):
            async with ClientSession(r1, w1) as s1:
                await s1.initialize()
                stats1 = await s1.call_tool("get_memory_stats", {})
                payload1 = json.loads(stats1.content[0].text)
                assert payload1["instance"] == "winjob"
                state1 = json.loads(state_file.read_text(encoding="utf-8"))
                recorded["daemon_pid"] = int(state1["pid"])
                health1 = daemon.check_daemon_health(
                    state1["host"],
                    int(state1["port"]),
                    token=state1.get("token", ""),
                    expected_db_path=db_path,
                )
                assert health1 is not None and health1["status"] == "ok"

        # Client 1's stdio_client has exited and closed its KILL_ON_JOB_CLOSE Job Object.
        await anyio.sleep(0.5)
        state_mid = json.loads(state_file.read_text(encoding="utf-8"))
        health_mid = daemon.check_daemon_health(
            state_mid["host"],
            int(state_mid["port"]),
            token=state_mid.get("token", ""),
            expected_db_path=db_path,
        )
        assert health_mid is not None and health_mid["status"] == "ok"
        assert int(health_mid["pid"]) == recorded["daemon_pid"]

        async with stdio_client(params) as (r2, w2):
            async with ClientSession(r2, w2) as s2:
                await s2.initialize()
                stats2 = await s2.call_tool("get_memory_stats", {})
                payload2 = json.loads(stats2.content[0].text)
                assert payload2["instance"] == "winjob"
                state2 = json.loads(state_file.read_text(encoding="utf-8"))
                assert int(state2["pid"]) == recorded["daemon_pid"]

    try:
        anyio.run(_exercise)
    finally:
        _cleanup_state_daemon(state_file)

