"""Tests for the Windows background sync installer."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

import install_scheduler as scheduler


@pytest.fixture
def windows_cli(monkeypatch, tmp_path):
    scripts_dir = tmp_path / "scripts with spaces"
    bundled_python = scripts_dir / ".venv" / "Scripts" / "python.exe"
    bundled_python.parent.mkdir(parents=True)
    bundled_python.touch()
    (scripts_dir / "sync_local_agents.py").touch()
    monkeypatch.setattr(scheduler, "SCRIPTS_DIR", scripts_dir)
    monkeypatch.setattr(scheduler, "INSTANCE_NAME", "default")
    monkeypatch.setattr(scheduler, "DEFAULT_SYNC_PLATFORMS", "auto")
    monkeypatch.setattr(scheduler.platform, "system", lambda: "Windows")
    monkeypatch.setenv("SystemRoot", str(tmp_path / "Windows"))
    calls = []

    def run(command, *, input, **kwargs):
        request = json.loads(input)
        calls.append(request)
        return subprocess.CompletedProcess(command, 0, request["task_prefix"] + "-test-sid\n", "")

    monkeypatch.setattr(scheduler.subprocess, "run", run)

    def invoke(*args):
        monkeypatch.setattr(sys, "argv", ["install_scheduler.py", *args])
        scheduler.main()

    return invoke, calls, bundled_python


def test_windows_install_updates_same_task_with_new_settings(windows_cli):
    invoke, calls, bundled_python = windows_cli
    invoke()
    invoke("--interval", "95", "--platforms", "codex,claude-code")

    created, updated = calls
    assert created["task_prefix"] == updated["task_prefix"]
    assert created["interval_seconds"] == 900
    assert updated["interval_seconds"] == 95
    assert updated["executable"] == str(bundled_python)
    assert updated["working_directory"] == str(bundled_python.parents[2])
    assert created["arguments"].endswith("sync_local_agents.py --platforms auto --quiet")
    assert updated["arguments"].endswith("sync_local_agents.py --platforms codex,claude-code --quiet")


def test_windows_uninstall_needs_no_virtualenv(windows_cli):
    invoke, calls, bundled_python = windows_cli
    invoke()
    bundled_python.unlink()
    invoke("--uninstall")
    invoke("--uninstall")

    assert calls[1:] == [{"task_prefix": calls[0]["task_prefix"], "uninstall": True}] * 2


def test_windows_named_instances_use_separate_tasks_and_configured_defaults(windows_cli, monkeypatch):
    invoke, calls, _ = windows_cli
    invoke()
    monkeypatch.setattr(scheduler, "INSTANCE_NAME", "personal use")
    monkeypatch.setattr(scheduler, "DEFAULT_SYNC_PLATFORMS", "codex")
    invoke()
    invoke("--instance", "work", "--platforms", "claude-code")
    invoke("--uninstall", "--instance", "work")
    invoke("--uninstall")

    default, personal, work, remove_work, remove_personal = calls
    assert default["task_prefix"] == scheduler.WINDOWS_TASK_PREFIX
    assert personal["task_prefix"] == scheduler.WINDOWS_TASK_PREFIX + "-personal-use"
    assert personal["arguments"].endswith("sync_local_agents.py --platforms codex --quiet")
    assert work["task_prefix"] == scheduler.WINDOWS_TASK_PREFIX + "-work"
    assert remove_work["task_prefix"] == work["task_prefix"]
    assert remove_personal["task_prefix"] == personal["task_prefix"]


def test_windows_install_requires_bundled_python(windows_cli, capsys):
    invoke, calls, bundled_python = windows_cli
    bundled_python.unlink()

    with pytest.raises(SystemExit) as exc:
        invoke()

    assert exc.value.code == 1
    assert str(bundled_python) in capsys.readouterr().err
    assert calls == []


@pytest.mark.parametrize("args", [(), ("--uninstall",)])
def test_windows_scheduler_failure_is_reported(windows_cli, monkeypatch, capsys, args):
    invoke, _, _ = windows_cli

    def denied(command, **kwargs):
        return subprocess.CompletedProcess(command, 1, "", "Access is denied (0x80070005)")

    monkeypatch.setattr(scheduler.subprocess, "run", denied)
    with pytest.raises(SystemExit) as exc:
        invoke(*args)

    assert exc.value.code == 1
    assert "Access is denied (0x80070005)" in capsys.readouterr().err


def test_windows_action_passes_offline_settings_and_arguments(monkeypatch, tmp_path):
    scripts_dir = tmp_path / "scripts with spaces"
    scripts_dir.mkdir()
    (scripts_dir / "sync_local_agents.py").write_text(
        "import json, os, sys\n"
        "print(json.dumps([os.environ['HF_HUB_OFFLINE'], os.environ['LOCAL_MEMORY_HOME'], "
        "os.environ['LOCAL_MEMORY_DB_PATH'], os.environ['LOCAL_MEMORY_EMBED_MODEL'], "
        "os.environ['LOCAL_MEMORY_INSTANCE'], sys.argv]))\n",
        encoding="utf-8",
    )
    memory_home = tmp_path / "mémoire & %PATH%"
    db_path = memory_home / "custom data" / "memory.db"
    monkeypatch.setattr(scheduler, "MEMORY_HOME", memory_home)
    monkeypatch.setattr(scheduler, "DB_PATH", db_path)
    monkeypatch.setenv("LOCAL_MEMORY_EMBED_MODEL", "custom/embed model")
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")

    monkeypatch.setenv("LOCAL_MEMORY_INSTANCE", "old-instance")
    args = scheduler._windows_sync_arguments("codex,claude-code", "work-laptop")
    result = subprocess.run(
        [sys.executable, *args], cwd=scripts_dir, capture_output=True, text=True, check=True,
    )
    offline, home, database, model, instance, argv = json.loads(result.stdout)
    assert (offline, home, database, model) == ("1", str(memory_home), str(db_path), "custom/embed model")
    assert instance == "work-laptop"
    assert Path(argv[0]).name == "sync_local_agents.py"
    assert argv[1:] == ["--platforms", "codex,claude-code", "--quiet"]


def test_windows_rejects_subminute_interval_before_contacting_scheduler(windows_cli):
    invoke, calls, _ = windows_cli
    with pytest.raises(SystemExit) as exc:
        invoke("--interval", "59")
    assert exc.value.code == 2
    assert calls == []
