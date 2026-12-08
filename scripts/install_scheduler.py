"""Cross-platform zero-token background scheduler installer (macOS LaunchAgent / Linux cron) with isolated-instance support."""

from __future__ import annotations

import argparse
import os
import platform
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import (
    DATA_DIR,
    DB_PATH,
    DEFAULT_SYNC_PLATFORMS,
    INSTANCE_NAME,
    MEMORY_HOME,
    MODEL_CACHE_DIR,
    SCRIPTS_DIR,
)

BASE_LAUNCHD_LABEL = "com.local.raw-rag-agent-memory.sync"
BASE_CRON_MARKER = "# raw-rag-agent-memory-sync"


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
        <string>1</string>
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
    line = (
        f"*/{mins} * * * * HF_HUB_OFFLINE=1 "
        f"LOCAL_MEMORY_HOME='{MEMORY_HOME}' "
        f"LOCAL_MEMORY_DB_PATH='{DB_PATH}' "
        f"LOCAL_MEMORY_MODEL_CACHE='{MODEL_CACHE_DIR}' "
        f"LOCAL_MEMORY_INSTANCE='{slug}' "
        f"'{python_bin}' '{sync_script}' --platforms '{platforms}' --quiet >> '{log_path}' 2>&1 {marker}"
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
    else:
        print(
            "[scheduler] On Windows, register a Task Scheduler job running:\n"
            f'  "{SCRIPTS_DIR / ".venv/Scripts/python.exe"}" "{SCRIPTS_DIR / "sync_local_agents.py"}" '
            f"--platforms {args.platforms} --quiet",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
