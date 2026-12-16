"""Shared local MCP Streamable HTTP daemon, lightweight stdio proxy, and daemon-assisted sync.

IMPORTANT: This module must stay free of heavy ML/data dependencies (`numpy`, `fastembed`,
`jieba`, `search`, `embeddings`) so `--transport proxy` and `--via-daemon` processes start
quickly with minimal memory footprint.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import ctypes
import errno
import functools
import hmac
import json
import os
import re
import secrets
import socket
import subprocess
import sys
import time
import traceback
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import anyio

if sys.platform == "win32":
    import msvcrt
else:
    import fcntl


# ======================================================================
# Host & Path Helpers
# ======================================================================


def _strip_brackets(host: str) -> str:
    cleaned = (host or "").strip()
    if cleaned.startswith("[") and cleaned.endswith("]"):
        return cleaned[1:-1]
    return cleaned


def is_loopback_host(host: str) -> bool:
    """Return True if *host* refers to a local loopback interface."""
    return _strip_brackets(host).lower() in ("127.0.0.1", "localhost", "::1")


def validate_bind_host(
    host: str,
    *,
    allow_non_loopback: bool = False,
    no_auth: bool = False,
) -> str:
    """Validate daemon bind host and authentication policy."""
    cleaned = (host or "").strip()
    if not cleaned:
        raise ValueError("Daemon host must not be empty")
    loopback = is_loopback_host(cleaned)
    if not loopback and not allow_non_loopback:
        raise ValueError(
            f"Refusing to bind daemon to non-loopback host {cleaned!r} without --allow-non-loopback"
        )
    if not loopback and no_auth:
        raise ValueError(
            f"Refusing to disable authentication (--no-auth) on non-loopback host {cleaned!r}"
        )
    return cleaned


def _connect_host(host: str) -> str:
    bare = _strip_brackets(host)
    if bare == "0.0.0.0":
        return "127.0.0.1"
    if bare == "::":
        return "[::1]"
    if ":" in bare:
        return f"[{bare}]"
    return bare


def _normalize_mcp_path(path: str) -> str:
    cleaned = (path or "/mcp").strip()
    if not cleaned:
        return "/mcp"
    if not cleaned.startswith("/"):
        cleaned = "/" + cleaned
    return cleaned


def _build_base_url(host: str, port: int) -> str:
    return f"http://{_connect_host(host)}:{int(port)}"


def _safe_instance(instance: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", (instance or "default").strip()).strip("._")
    return cleaned or "default"


# ======================================================================
# Owner-Only State File & Cross-Platform Startup Lock
# ======================================================================


def daemon_state_path(
    data_dir: Path,
    instance: str = "default",
    state_file: Path | None = None,
) -> Path:
    if state_file is not None:
        return Path(state_file).expanduser().resolve()
    return Path(data_dir).expanduser().resolve() / f"daemon_{_safe_instance(instance)}.json"


def daemon_lock_path(
    data_dir: Path,
    instance: str = "default",
    state_file: Path | None = None,
) -> Path:
    if state_file is not None:
        resolved = Path(state_file).expanduser().resolve()
        return resolved.with_suffix(".lock")
    return Path(data_dir).expanduser().resolve() / f"daemon_{_safe_instance(instance)}.lock"


def write_state_file(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write daemon connection state with owner-only (0600) permissions."""
    target = Path(path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.parent / f".{target.name}.{os.getpid()}.{secrets.token_hex(6)}.tmp"
    encoded = (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(str(tmp_path), flags, 0o600)
    try:
        if hasattr(os, "fchmod"):
            os.fchmod(fd, 0o600)
        view = memoryview(encoded)
        written = 0
        while written < len(view):
            written += os.write(fd, view[written:])
        try:
            os.fsync(fd)
        except OSError:
            pass
    except BaseException:
        os.close(fd)
        try:
            tmp_path.unlink()
        except OSError:
            pass
        raise
    else:
        os.close(fd)
    if os.name != "nt":
        try:
            os.chmod(tmp_path, 0o600)
        except OSError:
            pass
    os.replace(tmp_path, target)


def read_state_file(path: Path) -> dict[str, Any] | None:
    try:
        raw = Path(path).read_text(encoding="utf-8")
        data = json.loads(raw)
        return data if isinstance(data, dict) else None
    except (OSError, ValueError, json.JSONDecodeError):
        return None


def remove_state_file_if_owned(path: Path, pid: int, token: str) -> None:
    state = read_state_file(path)
    if not state:
        return
    if state.get("pid") == pid and str(state.get("token") or "") == token:
        try:
            Path(path).unlink()
        except OSError:
            pass


@contextlib.contextmanager
def _startup_lock(lock_path: Path, timeout: float = 30.0):
    lock_path = Path(lock_path).expanduser().resolve()
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + max(0.5, float(timeout))
    with lock_path.open("a+b") as lf:
        locked = False
        while True:
            try:
                if sys.platform == "win32":
                    lf.seek(0)
                    msvcrt.locking(lf.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    fcntl.flock(lf.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                locked = True
                break
            except OSError as exc:
                contention = (
                    exc.errno in (errno.EACCES, errno.EDEADLK)
                    if sys.platform == "win32"
                    else isinstance(exc, BlockingIOError) or exc.errno in (errno.EAGAIN, errno.EACCES)
                )
                if not contention:
                    raise
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Timed out acquiring daemon startup lock: {lock_path}") from exc
                time.sleep(0.05)
        try:
            yield
        finally:
            if locked:
                try:
                    if sys.platform == "win32":
                        lf.seek(0)
                        msvcrt.locking(lf.fileno(), msvcrt.LK_UNLCK, 1)
                    else:
                        fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
                except OSError:
                    pass


# ======================================================================
# Pure ASGI Daemon Wrapper (SSE-safe, Constant-Time Auth, Lifespan)
# ======================================================================


async def _send_json(
    send: Callable[..., Any],
    status: int,
    payload: dict[str, Any],
    extra_headers: list[tuple[bytes, bytes]] | None = None,
) -> None:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers: list[tuple[bytes, bytes]] = [
        (b"content-type", b"application/json; charset=utf-8"),
        (b"content-length", str(len(body)).encode("ascii")),
    ]
    if extra_headers:
        headers.extend(extra_headers)
    await send({"type": "http.response.start", "status": status, "headers": headers})
    await send({"type": "http.response.body", "body": body, "more_body": False})


async def _read_request_body(receive: Callable[..., Any], max_bytes: int = 1024 * 1024) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while True:
        message = await receive()
        if message.get("type") == "http.disconnect":
            break
        chunk = message.get("body", b"")
        if chunk:
            total += len(chunk)
            if total > max_bytes:
                raise ValueError("Request body too large")
            chunks.append(chunk)
        if not message.get("more_body", False):
            break
    return b"".join(chunks)


async def _drain_small_body(scope: dict[str, Any], receive: Callable[..., Any], max_bytes: int = 65536) -> None:
    """Drain a small request body before early 401/405 responses to avoid TCP RST on Windows."""
    content_length = 0
    for name, value in scope.get("headers", ()):
        if name.lower() == b"content-length":
            try:
                content_length = int(value.decode("ascii").strip())
            except (UnicodeDecodeError, ValueError):
                return
            break
    if content_length <= 0 or content_length > max_bytes:
        return
    try:
        await _read_request_body(receive, max_bytes=max_bytes)
    except Exception:
        pass


def _check_bearer_auth(scope: dict[str, Any], expected_token: str) -> bool:
    if not expected_token:
        return True
    expected = f"Bearer {expected_token}".encode("utf-8")
    auth_values = [
        value for name, value in scope.get("headers", ()) if name.lower() == b"authorization"
    ]
    if len(auth_values) != 1:
        return False
    return hmac.compare_digest(auth_values[0], expected)


def build_daemon_asgi_app(
    *,
    inner_app: Any,
    token: str,
    instance: str,
    db_path: Path,
    host: str,
    port: int,
    path: str,
    state_path: Path,
    state_payload: dict[str, Any],
    sync_handler: Callable[..., dict[str, Any]],
    get_queue_stats: Callable[[], dict[str, Any]],
    idle_timeout: float = 0.0,
    on_idle_timeout: Callable[[], None] | None = None,
) -> Callable[..., Any]:
    """Build a pure ASGI wrapper around the MCP Streamable HTTP Starlette app.

    Avoids Starlette BaseHTTPMiddleware so SSE responses stream unbuffered.
    """
    started_monotonic = time.monotonic()
    resolved_db_str = str(Path(db_path).expanduser().resolve())
    pid = os.getpid()
    in_flight = 0
    last_activity = started_monotonic

    async def _idle_watchdog() -> None:
        assert on_idle_timeout is not None
        interval = max(0.05, min(1.0, idle_timeout / 4.0))
        while True:
            await asyncio.sleep(interval)
            if in_flight == 0 and (time.monotonic() - last_activity) >= idle_timeout:
                on_idle_timeout()
                return

    async def app(scope: dict[str, Any], receive: Callable[..., Any], send: Callable[..., Any]) -> None:
        nonlocal in_flight, last_activity
        scope_type = scope.get("type")

        if scope_type == "lifespan":
            exit_stack = contextlib.AsyncExitStack()
            watchdog_task: asyncio.Task[None] | None = None
            while True:
                message = await receive()
                mtype = message.get("type")
                if mtype == "lifespan.startup":
                    try:
                        lifespan_ctx = getattr(getattr(inner_app, "router", None), "lifespan_context", None)
                        if lifespan_ctx is not None:
                            await exit_stack.enter_async_context(lifespan_ctx(inner_app))
                        write_state_file(state_path, state_payload)
                        if idle_timeout > 0 and on_idle_timeout is not None:
                            watchdog_task = asyncio.create_task(_idle_watchdog())
                    except BaseException:
                        if watchdog_task is not None:
                            watchdog_task.cancel()
                        remove_state_file_if_owned(state_path, pid, token)
                        await exit_stack.aclose()
                        await send({"type": "lifespan.startup.failed", "message": traceback.format_exc()})
                        return
                    await send({"type": "lifespan.startup.complete"})
                elif mtype == "lifespan.shutdown":
                    try:
                        if watchdog_task is not None:
                            watchdog_task.cancel()
                            with contextlib.suppress(asyncio.CancelledError):
                                await watchdog_task
                        remove_state_file_if_owned(state_path, pid, token)
                        await exit_stack.aclose()
                    except BaseException:
                        await send({"type": "lifespan.shutdown.failed", "message": traceback.format_exc()})
                        return
                    await send({"type": "lifespan.shutdown.complete"})
                    return
            return

        if scope_type != "http":
            await inner_app(scope, receive, send)
            return

        if not _check_bearer_auth(scope, token):
            await _drain_small_body(scope, receive)
            await _send_json(
                send,
                401,
                {"error": "unauthorized"},
                extra_headers=[(b"www-authenticate", b"Bearer")],
            )
            return

        in_flight += 1
        last_activity = time.monotonic()
        try:
            req_path = scope.get("path", "")
            method = str(scope.get("method", "GET")).upper()

            if req_path == "/health":
                if method != "GET":
                    await _send_json(send, 405, {"error": "method_not_allowed"})
                    return
                await _send_json(
                    send,
                    200,
                    {
                        "status": "ok",
                        "pid": pid,
                        "instance": instance,
                        "db_path": resolved_db_str,
                        "host": host,
                        "port": port,
                        "path": path,
                        "uptime_seconds": round(time.monotonic() - started_monotonic, 3),
                        "rerank_queue": get_queue_stats(),
                    },
                )
                return

            if req_path == "/internal/sync":
                if method != "POST":
                    await _send_json(send, 405, {"error": "method_not_allowed"})
                    return
                try:
                    raw_body = await _read_request_body(receive)
                    if raw_body.strip():
                        parsed = json.loads(raw_body.decode("utf-8"))
                        if not isinstance(parsed, dict):
                            raise ValueError("JSON body must be an object")
                    else:
                        parsed = {}
                except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                    await _send_json(send, 400, {"error": "invalid_json", "detail": str(exc)})
                    return

                platforms = parsed.get("platforms")
                force = bool(parsed.get("force", False))
                try:
                    result = await anyio.to_thread.run_sync(
                        functools.partial(sync_handler, platforms=platforms, force=force)
                    )
                except Exception as exc:
                    await _send_json(
                        send,
                        500,
                        {"error": "sync_failed", "detail": f"{type(exc).__name__}: {exc}"},
                    )
                    return
                await _send_json(send, 200, result)
                return

            await inner_app(scope, receive, send)
        finally:
            in_flight -= 1
            last_activity = time.monotonic()

    return app


# ======================================================================
# HTTP Daemon Runner
# ======================================================================


def _bind_tcp_socket(host: str, port: int) -> tuple[socket.socket, int]:
    bare = _strip_brackets(host)
    infos = socket.getaddrinfo(bare, int(port), type=socket.SOCK_STREAM)
    last_err: OSError | None = None
    for family, socktype, proto, _, sockaddr in infos:
        sock = socket.socket(family, socktype, proto)
        try:
            if sys.platform != "win32":
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(sockaddr)
            sock.listen(128)
            sock.setblocking(False)
            return sock, int(sock.getsockname()[1])
        except OSError as exc:
            last_err = exc
            sock.close()
    assert last_err is not None
    raise last_err


def run_http_daemon(
    *,
    mcp_server: Any,
    db_path: Path,
    data_dir: Path,
    instance: str = "default",
    host: str = "127.0.0.1",
    port: int = 0,
    path: str = "/mcp",
    idle_timeout: float = 0.0,
    token: str = "",
    no_auth: bool = False,
    allow_non_loopback: bool = False,
    state_file: Path | None = None,
    sync_handler: Callable[..., dict[str, Any]],
    get_queue_stats: Callable[[], dict[str, Any]],
) -> None:
    """Bind, start, and serve the shared local Streamable HTTP MCP daemon."""
    import uvicorn

    validated_host = validate_bind_host(
        host,
        allow_non_loopback=allow_non_loopback,
        no_auth=no_auth,
    )
    mcp_path = _normalize_mcp_path(path)
    effective_token = (token or "").strip() or ("" if no_auth else secrets.token_urlsafe(32))
    state_path = daemon_state_path(data_dir, instance, state_file)
    resolved_db = Path(db_path).expanduser().resolve()

    sock, actual_port = _bind_tcp_socket(validated_host, port)
    pid = os.getpid()
    base_url = _build_base_url(validated_host, actual_port)
    state_payload: dict[str, Any] = {
        "pid": pid,
        "instance": instance,
        "db_path": str(resolved_db),
        "host": validated_host,
        "port": actual_port,
        "path": mcp_path,
        "url": f"{base_url}{mcp_path}",
        "health_url": f"{base_url}/health",
        "sync_url": f"{base_url}/internal/sync",
        "token": effective_token,
        "started_at": datetime.now(timezone.utc).isoformat(),
    }

    inner_app = mcp_server.streamable_http_app(
        host=_strip_brackets(validated_host),
        streamable_http_path=mcp_path,
    )

    server_ref: list[Any] = []

    def _request_shutdown() -> None:
        if server_ref:
            server_ref[0].should_exit = True

    asgi_app = build_daemon_asgi_app(
        inner_app=inner_app,
        token=effective_token,
        instance=instance,
        db_path=resolved_db,
        host=validated_host,
        port=actual_port,
        path=mcp_path,
        state_path=state_path,
        state_payload=state_payload,
        sync_handler=sync_handler,
        get_queue_stats=get_queue_stats,
        idle_timeout=max(0.0, float(idle_timeout)),
        on_idle_timeout=_request_shutdown,
    )

    config = uvicorn.Config(
        asgi_app,
        host=validated_host,
        port=actual_port,
        log_level="warning",
        access_log=False,
    )
    server = uvicorn.Server(config)
    server_ref.append(server)

    try:
        asyncio.run(server.serve(sockets=[sock]))
    finally:
        try:
            sock.close()
        except OSError:
            pass
        remove_state_file_if_owned(state_path, pid, effective_token)


# ======================================================================
# Health Probe, Daemon Auto-Start, Stdio Proxy, & Daemon-Assisted Sync
# ======================================================================


def check_daemon_health(
    host: str,
    port: int,
    *,
    token: str = "",
    expected_db_path: Path | None = None,
    timeout: float = 2.0,
) -> dict[str, Any] | None:
    """Probe GET /health on a candidate daemon and verify status & db_path."""
    if not host or int(port) <= 0:
        return None
    url = f"{_build_base_url(host, int(port))}/health"
    headers = {"Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers, method="GET")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=timeout) as resp:
            if resp.status != 200:
                return None
            data = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, OSError, ValueError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict) or data.get("status") != "ok":
        return None
    if expected_db_path is not None:
        reported = data.get("db_path")
        if not reported:
            return None
        try:
            if Path(str(reported)).expanduser().resolve() != Path(expected_db_path).expanduser().resolve():
                return None
        except OSError:
            return None
    return data


def _reuse_healthy_daemon(
    state_path: Path,
    *,
    db_path: Path,
    requested_port: int,
    requested_host: str,
    requested_path: str,
    requested_token: str,
) -> dict[str, Any] | None:
    state = read_state_file(state_path)
    if state:
        s_host = str(state.get("host") or "").strip()
        s_port = int(state.get("port") or 0)
        s_path = _normalize_mcp_path(str(state.get("path") or requested_path))
        s_token = str(state.get("token") or "")
        port_ok = requested_port == 0 or s_port == requested_port
        if s_host and s_port > 0 and port_ok:
            health = check_daemon_health(
                s_host,
                s_port,
                token=s_token,
                expected_db_path=db_path,
                timeout=1.5,
            )
            if health is not None:
                base_url = _build_base_url(s_host, s_port)
                return {
                    **state,
                    "host": s_host,
                    "port": s_port,
                    "path": s_path,
                    "token": s_token,
                    "url": str(state.get("url") or f"{base_url}{s_path}"),
                }

    if requested_port > 0:
        health = check_daemon_health(
            requested_host,
            requested_port,
            token=requested_token,
            expected_db_path=db_path,
            timeout=1.5,
        )
        if health is not None:
            mcp_path = _normalize_mcp_path(str(health.get("path") or requested_path))
            base_url = _build_base_url(requested_host, requested_port)
            return {
                "pid": health.get("pid"),
                "instance": health.get("instance"),
                "db_path": health.get("db_path"),
                "host": requested_host,
                "port": requested_port,
                "path": mcp_path,
                "token": requested_token,
                "url": f"{base_url}{mcp_path}",
            }

    return None


_WINDOWS_WMI_LAUNCH_PS = """
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
[Console]::InputEncoding = [System.Text.UTF8Encoding]::new($false)
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$req = [Console]::In.ReadToEnd() | ConvertFrom-Json
$si = New-CimInstance -ClassName Win32_ProcessStartup -Property @{
    ShowWindow = [uint16]0
    CreateFlags = [uint32]0x00000200
    EnvironmentVariables = [string[]]$req.env
} -ClientOnly
$res = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
    CommandLine = [string]$req.cmdline
    CurrentDirectory = [string]$req.cwd
    ProcessStartupInformation = $si
}
@{ return_value = [int]$res.ReturnValue; pid = [int]$res.ProcessId } | ConvertTo-Json -Compress
""".strip()


def _build_windows_wmi_env_list(env: dict[str, str]) -> list[str]:
    """Serialize *env* into valid Windows ``KEY=VALUE`` pairs for WMI process creation."""
    return [f"{key}={value}" for key, value in env.items() if key and "=" not in key]


def _windows_pid_alive(pid: int) -> bool:
    """Return True if Windows process *pid* is still active."""
    if sys.platform != "win32" or pid <= 0:
        return False
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    STILL_ACTIVE = 259
    kernel32 = ctypes.windll.kernel32
    handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
    if not handle:
        return False
    try:
        exit_code = ctypes.c_ulong()
        if kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
            return exit_code.value == STILL_ACTIVE
        return False
    finally:
        kernel32.CloseHandle(handle)


def _terminate_windows_pid(pid: int) -> None:
    """Best-effort terminate a detached Windows process by PID."""
    if sys.platform != "win32" or pid <= 0:
        return
    PROCESS_TERMINATE = 0x0001
    kernel32 = ctypes.windll.kernel32
    handle = kernel32.OpenProcess(PROCESS_TERMINATE, False, int(pid))
    if handle:
        try:
            kernel32.TerminateProcess(handle, 1)
        finally:
            kernel32.CloseHandle(handle)


def _spawn_windows_detached_wmi(
    cmd: list[str],
    child_env: dict[str, str],
    cwd: Path,
) -> int | None:
    """Spawn *cmd* via WMI ``Win32_Process.Create`` outside the caller's Job Object."""
    system_root = os.environ.get("SystemRoot", r"C:\Windows")
    powershell = Path(system_root) / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe"
    if not powershell.is_file():
        return None
    encoded_ps = base64.b64encode(_WINDOWS_WMI_LAUNCH_PS.encode("utf-16-le")).decode("ascii")
    payload = json.dumps(
        {
            "cmdline": subprocess.list2cmdline(cmd),
            "cwd": str(cwd),
            "env": _build_windows_wmi_env_list(child_env),
        },
        ensure_ascii=False,
    )
    try:
        result = subprocess.run(
            [str(powershell), "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded_ps],
            input=payload,
            capture_output=True,
            encoding="utf-8",
            timeout=15,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if result.returncode != 0:
            return None
        data = json.loads((result.stdout or "").strip())
        if int(data.get("return_value", -1)) == 0 and int(data.get("pid", 0)) > 0:
            return int(data["pid"])
    except (OSError, subprocess.SubprocessError, ValueError, json.JSONDecodeError):
        return None
    return None


def _spawn_detached_daemon(
    cmd: list[str],
    child_env: dict[str, str],
    cwd: Path,
) -> tuple[subprocess.Popen[Any] | None, int]:
    """Start the background daemon detached from the caller session and Job Object."""
    cwd_path = Path(cwd).resolve()
    cwd_str = str(cwd_path)
    popen_kwargs: dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "env": child_env,
        "cwd": cwd_str,
        "close_fds": True,
    }
    if sys.platform == "win32":
        wmi_pid = _spawn_windows_detached_wmi(cmd, child_env, cwd_path)
        if wmi_pid:
            return None, wmi_pid
        base_flags = (
            getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
            | getattr(subprocess, "CREATE_NO_WINDOW", 0)
        )
        breakaway = getattr(subprocess, "CREATE_BREAKAWAY_FROM_JOB", 0x01000000)
        try:
            proc = subprocess.Popen(cmd, creationflags=base_flags | breakaway, **popen_kwargs)
        except PermissionError:
            proc = subprocess.Popen(cmd, creationflags=base_flags, **popen_kwargs)
        return proc, int(proc.pid)

    proc = subprocess.Popen(cmd, start_new_session=True, **popen_kwargs)
    return proc, int(proc.pid)


def _daemon_python(server_script: Path) -> str:
    """Keep proxy dependencies separate from an optional managed GPU runtime."""
    root = server_script.resolve().parent
    disabled = os.getenv("LOCAL_MEMORY_USE_GPU", "").strip().lower() in {"0", "off", "no", "false"}
    if Path(sys.prefix) == root / ".venv" and not disabled:
        gpu = root / ".venv-gpu" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        if gpu.is_file() and (root / ".venv-gpu" / ".ready").is_file():
            return str(gpu)
    return sys.executable


def ensure_daemon_running(
    *,
    server_script: Path,
    db_path: Path,
    data_dir: Path,
    instance: str = "default",
    host: str = "127.0.0.1",
    port: int = 0,
    path: str = "/mcp",
    idle_timeout: float = 0.0,
    token: str = "",
    no_auth: bool = False,
    allow_non_loopback: bool = False,
    state_file: Path | None = None,
    startup_timeout: float = 20.0,
    extra_env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Return connection info for a healthy shared daemon, auto-starting one under a lock if needed."""
    validated_host = validate_bind_host(
        host,
        allow_non_loopback=allow_non_loopback,
        no_auth=no_auth,
    )
    mcp_path = _normalize_mcp_path(path)
    resolved_db = Path(db_path).expanduser().resolve()
    resolved_data_dir = Path(data_dir).expanduser().resolve()
    state_path = daemon_state_path(resolved_data_dir, instance, state_file)
    lock_path = daemon_lock_path(resolved_data_dir, instance, state_file)

    existing = _reuse_healthy_daemon(
        state_path,
        db_path=resolved_db,
        requested_port=port,
        requested_host=validated_host,
        requested_path=mcp_path,
        requested_token=token,
    )
    if existing is not None:
        return existing

    with _startup_lock(lock_path, timeout=startup_timeout):
        existing = _reuse_healthy_daemon(
            state_path,
            db_path=resolved_db,
            requested_port=port,
            requested_host=validated_host,
            requested_path=mcp_path,
            requested_token=token,
        )
        if existing is not None:
            return existing

        # Remove stale state file before spawning so polling waits for the new daemon
        try:
            state_path.unlink()
        except OSError:
            pass

        cmd = [
            _daemon_python(server_script),
            str(Path(server_script).resolve()),
            "--transport",
            "streamable-http",
            "--host",
            validated_host,
            "--port",
            str(int(port)),
            "--path",
            mcp_path,
            "--idle-timeout",
            str(float(idle_timeout)),
            "--state-file",
            str(state_path),
        ]
        if allow_non_loopback:
            cmd.append("--allow-non-loopback")
        if no_auth:
            cmd.append("--no-auth")

        child_env = os.environ.copy()
        child_env["LOCAL_MEMORY_DATA_DIR"] = str(resolved_data_dir)
        child_env["LOCAL_MEMORY_DB_PATH"] = str(resolved_db)
        child_env["LOCAL_MEMORY_INSTANCE"] = instance
        child_env["LOCAL_MEMORY_TRANSPORT"] = "streamable-http"
        if token:
            child_env["LOCAL_MEMORY_DAEMON_TOKEN"] = token
        else:
            child_env.pop("LOCAL_MEMORY_DAEMON_TOKEN", None)
        if extra_env:
            child_env.update(extra_env)

        proc, spawned_pid = _spawn_detached_daemon(
            cmd,
            child_env,
            cwd=Path(server_script).resolve().parent,
        )
        deadline = time.monotonic() + max(1.0, float(startup_timeout))
        while time.monotonic() < deadline:
            if proc is not None:
                if proc.poll() is not None:
                    raise RuntimeError(
                        f"Shared local-memory daemon exited prematurely with code {proc.returncode}"
                    )
            elif spawned_pid > 0 and not _windows_pid_alive(spawned_pid):
                raise RuntimeError("Shared local-memory daemon exited prematurely during startup")
            state = read_state_file(state_path)
            if state and int(state.get("pid") or 0) > 0:
                s_host = str(state.get("host") or validated_host)
                s_port = int(state.get("port") or 0)
                s_token = str(state.get("token") or "")
                health = check_daemon_health(
                    s_host,
                    s_port,
                    token=s_token,
                    expected_db_path=resolved_db,
                    timeout=1.5,
                )
                if health is not None:
                    base_url = _build_base_url(s_host, s_port)
                    s_path = _normalize_mcp_path(str(state.get("path") or mcp_path))
                    return {
                        **state,
                        "host": s_host,
                        "port": s_port,
                        "path": s_path,
                        "token": s_token,
                        "url": str(state.get("url") or f"{base_url}{s_path}"),
                    }
            time.sleep(0.05)

        if proc is not None:
            try:
                proc.terminate()
                proc.wait(timeout=3)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        elif spawned_pid > 0:
            _terminate_windows_pid(spawned_pid)
        raise TimeoutError(
            f"Timed out after {startup_timeout:.1f}s waiting for local-memory daemon to become healthy"
        )


async def _bridge_stdio_to_http(url: str, token: str) -> None:
    from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client
    from mcp.server.stdio import stdio_server

    headers: dict[str, str] = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    async with create_mcp_http_client(headers=headers) as http_client:
        async with streamable_http_client(
            url,
            http_client=http_client,
            terminate_on_close=True,
        ) as (http_read, http_write):
            async with stdio_server() as (stdio_read, stdio_write):
                async with stdio_read, stdio_write, http_read, http_write:
                    async with anyio.create_task_group() as tg:

                        async def forward_stdio_to_http() -> None:
                            try:
                                async for msg in stdio_read:
                                    if isinstance(msg, Exception):
                                        continue
                                    await http_write.send(msg)
                            finally:
                                tg.cancel_scope.cancel()

                        async def forward_http_to_stdio() -> None:
                            try:
                                async for msg in http_read:
                                    if isinstance(msg, Exception):
                                        raise msg
                                    await stdio_write.send(msg)
                            finally:
                                tg.cancel_scope.cancel()

                        tg.start_soon(forward_stdio_to_http)
                        tg.start_soon(forward_http_to_stdio)


def run_stdio_proxy(
    *,
    server_script: Path,
    db_path: Path,
    data_dir: Path,
    instance: str = "default",
    host: str = "127.0.0.1",
    port: int = 0,
    path: str = "/mcp",
    idle_timeout: float = 0.0,
    token: str = "",
    no_auth: bool = False,
    allow_non_loopback: bool = False,
    state_file: Path | None = None,
    startup_timeout: float = 20.0,
    extra_env: dict[str, str] | None = None,
) -> int:
    """Ensure the shared daemon is running and bridge stdio JSON-RPC to its Streamable HTTP endpoint."""
    info = ensure_daemon_running(
        server_script=server_script,
        db_path=db_path,
        data_dir=data_dir,
        instance=instance,
        host=host,
        port=port,
        path=path,
        idle_timeout=idle_timeout,
        token=token,
        no_auth=no_auth,
        allow_non_loopback=allow_non_loopback,
        state_file=state_file,
        startup_timeout=startup_timeout,
        extra_env=extra_env,
    )
    anyio.run(_bridge_stdio_to_http, str(info["url"]), str(info.get("token") or ""))
    return 0


def try_sync_via_daemon(
    *,
    db_path: Path,
    data_dir: Path | None = None,
    instance: str = "default",
    platforms: str = "auto",
    force: bool = False,
    state_file: Path | None = None,
    timeout: float = 300.0,
) -> dict[str, Any] | None:
    """Attempt to trigger sync on an already-running daemon; return None if unreachable or mismatched."""
    resolved_db = Path(db_path).expanduser().resolve()
    candidates: list[Path] = []
    if state_file is not None:
        candidates.append(daemon_state_path(resolved_db.parent, instance, state_file))
    else:
        if data_dir is not None:
            candidates.append(daemon_state_path(Path(data_dir), instance))
        db_dir_candidate = daemon_state_path(resolved_db.parent, instance)
        if db_dir_candidate not in candidates:
            candidates.append(db_dir_candidate)

    for candidate in candidates:
        state = read_state_file(candidate)
        if not state:
            continue

        host = str(state.get("host") or "").strip()
        port = int(state.get("port") or 0)
        token = str(state.get("token") or "")
        if not host or port <= 0:
            continue

        health = check_daemon_health(
            host,
            port,
            token=token,
            expected_db_path=resolved_db,
            timeout=min(2.0, timeout),
        )
        if health is None:
            continue

        url = f"{_build_base_url(host, port)}/internal/sync"
        body = json.dumps({"platforms": platforms, "force": bool(force)}).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if token:
            headers["Authorization"] = f"Bearer {token}"
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(req, timeout=timeout) as resp:
                if resp.status != 200:
                    return None
                parsed = json.loads(resp.read().decode("utf-8"))
                return parsed if isinstance(parsed, dict) else None
        except (urllib.error.URLError, TimeoutError, OSError, ValueError, json.JSONDecodeError):
            return None

    return None
