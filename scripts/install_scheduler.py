"""Install isolated background sync with LaunchAgent, cron, or Windows Task Scheduler."""

from __future__ import annotations

import argparse
import base64
import json
import os
import platform
import re
import shlex
import subprocess
import sys
from pathlib import Path
from xml.sax.saxutils import escape as xml_escape

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import (
    DATA_DIR,
    DB_PATH,
    DEFAULT_SYNC_PLATFORMS,
    EXPORT_DIR,
    INSTANCE_NAME,
    MEMORY_HOME,
    MODEL_CACHE_DIR,
    SCRIPTS_DIR,
)

BASE_LAUNCHD_LABEL = "com.local.raw-rag-agent-memory.sync"
BASE_CRON_MARKER = "# raw-rag-agent-memory-sync"
WINDOWS_TASK_PREFIX = "raw-rag-agent-memory-sync"
WINDOWS_SYNC_LAUNCHER = "run_windows_sync.py"
WINDOWS_MIN_INTERVAL = 60
WINDOWS_MAX_INTERVAL = 31 * 24 * 60 * 60

# Use the Task Scheduler COM API for second-resolution repetition and for
# distinguishing a missing task from other removal errors by HRESULT.
WINDOWS_SCHEDULER_COMMAND = r"""
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
try {
    $request = ConvertFrom-Json -InputObject ([Console]::In.ReadToEnd())
    $sid = [Security.Principal.WindowsIdentity]::GetCurrent().User.Value
    $taskName = $request.task_prefix + '-' + $sid
    $service = New-Object -ComObject 'Schedule.Service'
    $service.Connect()
    $folder = $service.GetFolder('\')

    if ($request.uninstall) {
        try {
            $folder.DeleteTask($taskName, 0)
        } catch {
            # HRESULT_FROM_WIN32(ERROR_FILE_NOT_FOUND)
            if ($_.Exception.GetBaseException().HResult -ne -2147024894) { throw }
        }
    } else {
        $task = $service.NewTask(0)
        $task.Principal.UserId = $sid
        $task.Principal.LogonType = 3  # TASK_LOGON_INTERACTIVE_TOKEN
        $task.Principal.RunLevel = 0   # TASK_RUNLEVEL_LUA
        $task.Settings.MultipleInstances = 2  # TASK_INSTANCES_IGNORE_NEW
        $task.Settings.DisallowStartIfOnBatteries = $false
        $task.Settings.StopIfGoingOnBatteries = $false

        $trigger = $task.Triggers.Create(1)  # TASK_TRIGGER_TIME
        $interval = [TimeSpan]::FromSeconds($request.interval_seconds)
        $firstRun = [DateTime]::UtcNow.Add($interval)
        $trigger.StartBoundary = $firstRun.ToString("yyyy-MM-ddTHH:mm:ss'Z'", [Globalization.CultureInfo]::InvariantCulture)
        $trigger.Repetition.Interval = [Xml.XmlConvert]::ToString($interval)

        $action = $task.Actions.Create(0)  # TASK_ACTION_EXEC
        $action.Path = $request.executable
        $action.Arguments = $request.arguments
        $action.WorkingDirectory = $request.working_directory

        # TASK_CREATE_OR_UPDATE = 6, TASK_LOGON_INTERACTIVE_TOKEN = 3
        $null = $folder.RegisterTaskDefinition($taskName, $task, 6, $sid, $null, 3, $null)
    }
    [Console]::WriteLine($taskName)
} catch {
    [Console]::Error.WriteLine($_.Exception.Message)
    exit 1
}
"""


def sanitize_instance_name(instance: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", (instance or "").strip()).strip("-")
    return slug or "default"


def scheduler_identifiers(instance: str = "default") -> tuple[str, str, str]:
    """Return (launchd_label, cron_marker, log_filename) unique to this instance."""
    slug = sanitize_instance_name(instance)
    if slug == "default":
        return BASE_LAUNCHD_LABEL, BASE_CRON_MARKER, "sync_local_agents.log"
    return (
        f"com.local.raw-rag-agent-memory.{slug}.sync",
        f"{BASE_CRON_MARKER}:{slug}",
        f"sync_local_agents_{slug}.log",
    )


def install_macos_launchd(
    interval: int,
    platforms: str,
    instance: str = INSTANCE_NAME,
) -> tuple[str, Path]:
    label, _, log_name = scheduler_identifiers(instance)
    slug = sanitize_instance_name(instance)
    plist_path = Path.home() / "Library" / "LaunchAgents" / f"{label}.plist"
    plist_path.parent.mkdir(parents=True, exist_ok=True)
    python_bin = SCRIPTS_DIR / ".venv" / "bin" / "python"
    sync_script = SCRIPTS_DIR / "sync_local_agents.py"
    log_path = DATA_DIR / log_name
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    antigravity_dirs = os.environ.get("LOCAL_MEMORY_ANTIGRAVITY_DIRS", "").strip()
    antigravity_env_xml = (
        f"\n        <key>LOCAL_MEMORY_ANTIGRAVITY_DIRS</key>\n"
        f"        <string>{xml_escape(antigravity_dirs)}</string>"
        if antigravity_dirs
        else ""
    )

    plist_xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>{label}</string>
    <key>ProgramArguments</key>
    <array>
        <string>{python_bin}</string>
        <string>{sync_script}</string>
        <string>--platforms</string>
        <string>{platforms}</string>
        <string>--quiet</string>
    </array>
    <key>EnvironmentVariables</key>
    <dict>
        <key>LOCAL_MEMORY_HOME</key>
        <string>{MEMORY_HOME}</string>
        <key>LOCAL_MEMORY_DB_PATH</key>
        <string>{DB_PATH}</string>
        <key>LOCAL_MEMORY_MODEL_CACHE</key>
        <string>{MODEL_CACHE_DIR}</string>
        <key>LOCAL_MEMORY_INSTANCE</key>
        <string>{slug}</string>
        <key>HF_HUB_OFFLINE</key>
        <string>1</string>{antigravity_env_xml}
    </dict>
    <key>StartInterval</key>
    <integer>{interval}</integer>
    <key>RunAtLoad</key>
    <true/>
    <key>StandardOutPath</key>
    <string>{log_path}</string>
    <key>StandardErrorPath</key>
    <string>{log_path}</string>
</dict>
</plist>
"""
    plist_path.write_text(plist_xml, encoding="utf-8")
    uid = str(os.getuid())
    subprocess.run(
        ["launchctl", "bootout", f"gui/{uid}/{label}"],
        stderr=subprocess.DEVNULL,
        check=False,
    )
    subprocess.run(["launchctl", "bootstrap", f"gui/{uid}", str(plist_path)], check=True)
    return label, plist_path


def uninstall_macos_launchd(instance: str = INSTANCE_NAME) -> str:
    label, _, _ = scheduler_identifiers(instance)
    plist_path = Path.home() / "Library" / "LaunchAgents" / f"{label}.plist"
    uid = str(os.getuid())
    subprocess.run(
        ["launchctl", "bootout", f"gui/{uid}/{label}"],
        stderr=subprocess.DEVNULL,
        check=False,
    )
    if plist_path.exists():
        plist_path.unlink()
    return label


def install_linux_cron(
    interval_seconds: int,
    platforms: str,
    instance: str = INSTANCE_NAME,
) -> str:
    _, marker, log_name = scheduler_identifiers(instance)
    slug = sanitize_instance_name(instance)
    mins = max(1, interval_seconds // 60)
    python_bin = SCRIPTS_DIR / ".venv" / "bin" / "python"
    sync_script = SCRIPTS_DIR / "sync_local_agents.py"
    log_path = DATA_DIR / log_name
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    def cron_quote(value: object) -> str:
        text = str(value)
        if "\n" in text or "\r" in text:
            raise ValueError("Cron values cannot contain newlines")
        # Cron processes percent signs before passing the command to the shell.
        return shlex.quote(text).replace("%", r"\%")

    antigravity_dirs = os.environ.get("LOCAL_MEMORY_ANTIGRAVITY_DIRS", "").strip()
    antigravity_env_cron = (
        f"LOCAL_MEMORY_ANTIGRAVITY_DIRS={cron_quote(antigravity_dirs)} "
        if antigravity_dirs
        else ""
    )

    line = (
        f"*/{mins} * * * * HF_HUB_OFFLINE=1 "
        f"LOCAL_MEMORY_HOME={cron_quote(MEMORY_HOME)} "
        f"LOCAL_MEMORY_DB_PATH={cron_quote(DB_PATH)} "
        f"LOCAL_MEMORY_MODEL_CACHE={cron_quote(MODEL_CACHE_DIR)} "
        f"LOCAL_MEMORY_INSTANCE={cron_quote(slug)} "
        f"{antigravity_env_cron}"
        f"{cron_quote(python_bin)} {cron_quote(sync_script)} --platforms {cron_quote(platforms)} "
        f"--quiet >> {cron_quote(log_path)} 2>&1 {marker}"
    )
    existing = subprocess.run(["crontab", "-l"], capture_output=True, text=True, check=False)
    lines = [
        l for l in (existing.stdout.splitlines() if existing.returncode == 0 else [])
        if not l.rstrip().endswith(marker)
    ]
    lines.append(line)
    subprocess.run(["crontab", "-"], input="\n".join(lines) + "\n", text=True, check=True)
    return line


def uninstall_linux_cron(instance: str = INSTANCE_NAME) -> str:
    _, marker, _ = scheduler_identifiers(instance)
    existing = subprocess.run(["crontab", "-l"], capture_output=True, text=True, check=False)
    if existing.returncode != 0:
        return marker
    lines = [l for l in existing.stdout.splitlines() if not l.rstrip().endswith(marker)]
    subprocess.run(["crontab", "-"], input="\n".join(lines) + ("\n" if lines else ""), text=True, check=True)
    return marker


def _windows_sync_arguments(platforms: str, slug: str) -> list[str]:
    environment = {key: value for key, value in os.environ.items() if key.startswith("LOCAL_MEMORY_")}
    environment.update(
        LOCAL_MEMORY_HOME=str(MEMORY_HOME),
        LOCAL_MEMORY_EXPORT_DIR=str(EXPORT_DIR),
        LOCAL_MEMORY_DATA_DIR=str(DATA_DIR),
        LOCAL_MEMORY_DB_PATH=str(DB_PATH),
        LOCAL_MEMORY_MODEL_CACHE=str(MODEL_CACHE_DIR),
        LOCAL_MEMORY_INSTANCE=slug,
        HF_HUB_OFFLINE="1",
    )
    # Encode the environment so Scheduler's %VAR% substitution and Windows
    # command-line quoting cannot alter its values.
    _, _, log_name = scheduler_identifiers(slug)
    payload = json.dumps([environment, str(DATA_DIR / log_name)])
    encoded = base64.b64encode(payload.encode("ascii")).decode("ascii")
    return [WINDOWS_SYNC_LAUNCHER, encoded, "sync_local_agents.py", "--platforms", platforms, "--quiet"]


def _run_windows_scheduler(slug: str, **request: bool | int | str) -> str:
    task_prefix = WINDOWS_TASK_PREFIX if slug == "default" else f"{WINDOWS_TASK_PREFIX}-{slug}"
    powershell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    command = base64.b64encode(WINDOWS_SCHEDULER_COMMAND.encode("utf-16-le")).decode("ascii")
    result = subprocess.run(
        [str(powershell), "-NoProfile", "-NonInteractive", "-EncodedCommand", command],
        input=json.dumps({"task_prefix": task_prefix, **request}),
        capture_output=True,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode:
        detail = result.stderr.strip() or result.stdout.strip() or "no diagnostic output"
        raise RuntimeError(f"Task Scheduler exited with status {result.returncode}: {detail}")
    return result.stdout.strip()


def install_windows_task(interval: int, platforms: str, instance: str = INSTANCE_NAME) -> str:
    python_bin = SCRIPTS_DIR / ".venv" / "Scripts" / "pythonw.exe"
    if not python_bin.is_file():
        raise FileNotFoundError(f"Bundled Python not found at {python_bin}. Run uv sync in {SCRIPTS_DIR} first.")
    launcher = SCRIPTS_DIR / WINDOWS_SYNC_LAUNCHER
    if not launcher.is_file():
        raise FileNotFoundError(f"Scheduled sync launcher not found at {launcher}. Copy the updated runtime scripts first.")
    slug = sanitize_instance_name(instance)
    return _run_windows_scheduler(
        slug,
        interval_seconds=interval,
        executable=str(python_bin),
        arguments=subprocess.list2cmdline(_windows_sync_arguments(platforms, slug)),
        working_directory=str(SCRIPTS_DIR),
    )


def uninstall_windows_task(instance: str = INSTANCE_NAME) -> str:
    return _run_windows_scheduler(sanitize_instance_name(instance), uninstall=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Install or remove OS-native periodic local-agent memory sync (supports isolated instances)."
    )
    parser.add_argument("--interval", type=int, default=900, help="Sync interval in seconds (default 900 = 15 min)")
    parser.add_argument(
        "--platforms",
        type=str,
        default=DEFAULT_SYNC_PLATFORMS,
        help="auto or comma-separated platforms (e.g. antigravity, claude-code, codex)",
    )
    parser.add_argument(
        "--instance",
        type=str,
        default=INSTANCE_NAME,
        help="Instance name for isolated coexistence (default 'default'; e.g. 'codex', 'work')",
    )
    parser.add_argument("--uninstall", action="store_true")
    args = parser.parse_args()

    sysname = platform.system()
    if sysname == "Darwin":
        if args.uninstall:
            label = uninstall_macos_launchd(args.instance)
            print(f"[scheduler] Removed macOS LaunchAgent {label}")
        else:
            label, p = install_macos_launchd(args.interval, args.platforms, args.instance)
            print(f"[scheduler] Installed & loaded macOS LaunchAgent {label} ({args.interval}s): {p}")
    elif sysname == "Linux":
        if args.uninstall:
            marker = uninstall_linux_cron(args.instance)
            print(f"[scheduler] Removed Linux cron entry ({marker})")
        else:
            line = install_linux_cron(args.interval, args.platforms, args.instance)
            print(f"[scheduler] Installed Linux cron entry: {line}")
    elif sysname == "Windows":
        if not args.uninstall and not WINDOWS_MIN_INTERVAL <= args.interval <= WINDOWS_MAX_INTERVAL:
            parser.error(f"Windows --interval must be between {WINDOWS_MIN_INTERVAL} and {WINDOWS_MAX_INTERVAL} seconds")
        try:
            if args.uninstall:
                task = uninstall_windows_task(args.instance)
                print(f"[scheduler] Removed Windows scheduled task if present: {task}")
            else:
                task = install_windows_task(args.interval, args.platforms, args.instance)
                print(f"[scheduler] Installed or updated Windows scheduled task ({args.interval}s): {task}")
        except (OSError, RuntimeError) as exc:
            operation = "remove" if args.uninstall else "install or update"
            parser.exit(1, f"[scheduler] Could not {operation} Windows scheduled task: {exc}\n")
    else:
        parser.exit(1, f"[scheduler] Unsupported operating system: {sysname}\n")


if __name__ == "__main__":
    main()
