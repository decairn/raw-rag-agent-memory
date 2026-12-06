"""Cross-platform zero-token background scheduler installer (macOS LaunchAgent / Linux cron)."""

from __future__ import annotations

import argparse
import os
import platform
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import DATA_DIR, DB_PATH, MEMORY_HOME, MODEL_CACHE_DIR, SCRIPTS_DIR

LAUNCHD_LABEL = "com.local.raw-rag-agent-memory.sync"
CRON_MARKER = "# raw-rag-agent-memory-sync"


def install_macos_launchd(interval: int, platforms: str) -> Path:
    plist_path = Path.home() / "Library" / "LaunchAgents" / f"{LAUNCHD_LABEL}.plist"
    plist_path.parent.mkdir(parents=True, exist_ok=True)
    python_bin = SCRIPTS_DIR / ".venv" / "bin" / "python"
    sync_script = SCRIPTS_DIR / "sync_local_agents.py"
    log_path = DATA_DIR / "sync_local_agents.log"
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    plist_xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>{LAUNCHD_LABEL}</string>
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
        ["launchctl", "bootout", f"gui/{uid}/{LAUNCHD_LABEL}"],
        stderr=subprocess.DEVNULL,
        check=False,
    )
    subprocess.run(["launchctl", "bootstrap", f"gui/{uid}", str(plist_path)], check=True)
    return plist_path


def uninstall_macos_launchd() -> None:
    plist_path = Path.home() / "Library" / "LaunchAgents" / f"{LAUNCHD_LABEL}.plist"
    uid = str(os.getuid())
    subprocess.run(
        ["launchctl", "bootout", f"gui/{uid}/{LAUNCHD_LABEL}"],
        stderr=subprocess.DEVNULL,
        check=False,
    )
    if plist_path.exists():
        plist_path.unlink()


def install_linux_cron(interval_seconds: int, platforms: str) -> str:
    mins = max(1, interval_seconds // 60)
    python_bin = SCRIPTS_DIR / ".venv" / "bin" / "python"
    sync_script = SCRIPTS_DIR / "sync_local_agents.py"
    log_path = DATA_DIR / "sync_local_agents.log"
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    line = (
        f"*/{mins} * * * * HF_HUB_OFFLINE=1 LOCAL_MEMORY_HOME='{MEMORY_HOME}' "
        f"'{python_bin}' '{sync_script}' --platforms '{platforms}' --quiet >> '{log_path}' 2>&1 {CRON_MARKER}"
    )
    existing = subprocess.run(["crontab", "-l"], capture_output=True, text=True, check=False)
    lines = [
        l for l in (existing.stdout.splitlines() if existing.returncode == 0 else [])
        if CRON_MARKER not in l
    ]
    lines.append(line)
    subprocess.run(["crontab", "-"], input="\n".join(lines) + "\n", text=True, check=True)
    return line


def uninstall_linux_cron() -> None:
    existing = subprocess.run(["crontab", "-l"], capture_output=True, text=True, check=False)
    if existing.returncode != 0:
        return
    lines = [l for l in existing.stdout.splitlines() if CRON_MARKER not in l]
    subprocess.run(["crontab", "-"], input="\n".join(lines) + ("\n" if lines else ""), text=True, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Install or remove OS-native periodic local-agent memory sync.")
    parser.add_argument("--interval", type=int, default=900, help="Sync interval in seconds (default 900 = 15 min)")
    parser.add_argument("--platforms", type=str, default="auto", help="auto or comma-separated platforms")
    parser.add_argument("--uninstall", action="store_true")
    args = parser.parse_args()

    sysname = platform.system()
    if sysname == "Darwin":
        if args.uninstall:
            uninstall_macos_launchd()
            print(f"[scheduler] Removed macOS LaunchAgent {LAUNCHD_LABEL}")
        else:
            p = install_macos_launchd(args.interval, args.platforms)
            print(f"[scheduler] Installed & loaded macOS LaunchAgent ({args.interval}s): {p}")
    elif sysname == "Linux":
        if args.uninstall:
            uninstall_linux_cron()
            print("[scheduler] Removed Linux cron entry")
        else:
            line = install_linux_cron(args.interval, args.platforms)
            print(f"[scheduler] Installed Linux cron entry: {line}")
    else:
        print(
            "[scheduler] On Windows, register a Task Scheduler job running:\n"
            f'  "{SCRIPTS_DIR / ".venv/Scripts/python.exe"}" "{SCRIPTS_DIR / "sync_local_agents.py"}" --platforms {args.platforms} --quiet',
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
