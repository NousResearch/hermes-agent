"""Detached ``/restart`` must fail closed when its interpreter is gone (#171859).

A Microsoft Store (MSIX) auto-update replaces the versioned ``WindowsApps`` package folder while
the gateway keeps running from the old, deleted one. The recorded interpreter then no longer
exists: spawning the restart watcher fails with ``winerror=2`` and the gateway used to stop with
nothing left to respawn it. These tests cover the live-interpreter fallback (newest sibling of the
SAME package family), the preflight that keeps the gateway serving, and the watcher spawn verdict.
"""

from __future__ import annotations

import asyncio
import ntpath
import subprocess
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

import gateway.run as gateway_run
from gateway import restart_launch
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run_shutdown import GatewayShutdownMixin
from hermes_cli._launchers import live_restart_runtime
from tests.gateway.restart_test_helpers import (
    RestartTestAdapter,
    make_restart_runner,
    make_restart_source,
)

PACKAGE = "NousResearchInc.HermesAgent"
PUBLISHER = "sznbd6dv1j3v4"
OLD = f"{PACKAGE}_2026.100.0.0_x64__{PUBLISHER}"
NEW = f"{PACKAGE}_2026.200.0.0_x64__{PUBLISHER}"
OTHER_PUBLISHER = f"{PACKAGE}_2026.300.0.0_x64__otherowner00"
OTHER_APP = f"Contoso.OtherApp_2026.300.0.0_x64__{PUBLISHER}"
APPS = r"C:\Program Files\WindowsApps"
PAYLOAD = r"app\resources\agent-payload"
PYTHON_MEMBER = PAYLOAD + r"\tools\python-3.14\python.exe"
CHECKOUT_FILES = (
    PAYLOAD + r"\hermes_cli\__init__.py",
    PAYLOAD + r"\hermes_bootstrap.py",
)
ENVIRON = {"ProgramW6432": r"C:\Program Files"}


def _norm(path) -> str:
    return ntpath.normcase(ntpath.normpath(str(path)))


def _package_path(package: str, member: str) -> str:
    return ntpath.join(APPS, package, member)


def _fake_filesystem(entries: list[str], files: list[str]):
    normalized = {_norm(path) for path in files}

    def is_file(path) -> bool:
        return _norm(path) in normalized

    def listdir(path) -> list[str]:
        assert _norm(path) == _norm(APPS)
        return list(entries)

    return is_file, listdir


def _checkout_files(package: str) -> list[str]:
    return [_package_path(package, member) for member in CHECKOUT_FILES]


def test_live_restart_runtime_maps_a_deleted_store_package_to_its_live_sibling():
    """The deleted package's interpreter resolves to the newest same-family installed copy."""
    new_python = _package_path(NEW, PYTHON_MEMBER)
    is_file, listdir = _fake_filesystem(
        [OLD, NEW, OTHER_PUBLISHER, OTHER_APP, "unrelated"],
        [new_python, *_checkout_files(NEW)],
    )

    result = live_restart_runtime(
        _package_path(OLD, PYTHON_MEMBER), _package_path(OLD, PAYLOAD),
        environ=ENVIRON, is_file=is_file, listdir=listdir,
    )

    assert result == (Path(new_python), Path(_package_path(NEW, PAYLOAD)))


def test_live_restart_runtime_skips_a_newer_sibling_without_the_checkout():
    """Only a package that actually carries a runnable payload wins; a partial newer folder loses."""
    old_python = _package_path(OLD, PYTHON_MEMBER)
    is_file, listdir = _fake_filesystem(
        [OLD, NEW],
        [old_python, *_checkout_files(OLD)],
    )

    result = live_restart_runtime(
        old_python, _package_path(OLD, PAYLOAD), environ=ENVIRON,
        is_file=is_file, listdir=listdir,
    )

    assert result == (Path(old_python), Path(_package_path(OLD, PAYLOAD)))


def test_live_restart_runtime_refuses_other_publishers_and_packages():
    """A different publisher id or an unrelated package is never a restart candidate."""
    other_python = _package_path(OTHER_PUBLISHER, PYTHON_MEMBER)
    unrelated_python = _package_path(OTHER_APP, PYTHON_MEMBER)
    is_file, listdir = _fake_filesystem(
        [OLD, OTHER_PUBLISHER, OTHER_APP, "unrelated"],
        [other_python, unrelated_python, *_checkout_files(OTHER_PUBLISHER), *_checkout_files(OTHER_APP)],
    )

    assert live_restart_runtime(
        _package_path(OLD, PYTHON_MEMBER), _package_path(OLD, PAYLOAD), environ=ENVIRON,
        is_file=is_file, listdir=listdir,
    ) is None


@pytest.mark.asyncio
async def test_restart_command_aborts_before_markers_when_no_launcher_can_be_planned(tmp_path, monkeypatch):
    """/restart must keep the gateway running (and say why) when no relaunch command exists."""
    monkeypatch.setattr(gateway_run, "_hermes_home", tmp_path)
    monkeypatch.setattr("gateway.restart.is_container_restart_context", lambda: False)
    monkeypatch.setattr("gateway.restart.is_gateway_supervisor_process", lambda: False)
    monkeypatch.setattr(restart_launch, "plan_detached_restart", lambda *_args, **_kwargs: None)

    runner, adapter = make_restart_runner()
    runner.request_restart = MagicMock(return_value=True)
    event = MessageEvent(
        text="/restart",
        message_type=MessageType.TEXT,
        source=make_restart_source(),
        message_id="m1",
    )

    result = await runner._handle_restart_command(event)

    assert "not started" in result
    assert "gateway restart" in result
    runner.request_restart.assert_not_called()
    assert runner._restart_requested is False
    assert adapter.sent == []
    assert not (tmp_path / ".restart_notify.json").exists()
    assert not (tmp_path / ".restart_last_processed.json").exists()


def _plan_for(tmp_path: Path):
    return restart_launch.DetachedRestart(
        command=("hermes.exe",),
        watcher_python=str(tmp_path / "python.exe"),
        project_root=str(tmp_path),
    )


def _patched_spawn(monkeypatch, tmp_path: Path, popen):
    monkeypatch.setattr(restart_launch, "windows_restart_plan", lambda *_args, **_kwargs: _plan_for(tmp_path))
    monkeypatch.setattr(GatewayShutdownMixin, "_restart_watcher_env", dict)
    monkeypatch.setattr(subprocess, "Popen", popen)


class _MissingInterpreter(OSError):
    winerror = 2


def test_spawn_windows_restart_watcher_returns_false_after_both_spawns_fail(monkeypatch, tmp_path):
    calls = []

    def failing_popen(argv, **kwargs):
        calls.append(argv)
        raise _MissingInterpreter(2, "The system cannot find the file specified")

    _patched_spawn(monkeypatch, tmp_path, failing_popen)

    assert GatewayShutdownMixin._spawn_windows_restart_watcher(["hermes.exe"], 7, 1.0) is False
    assert len(calls) == 2  # the run-job spawn and the no-breakaway retry


def test_spawn_windows_restart_watcher_returns_true_when_the_retry_succeeds(monkeypatch, tmp_path):
    calls = []

    def flaky_popen(argv, **kwargs):
        calls.append(argv)
        if len(calls) == 1:
            raise _MissingInterpreter(129, "The job does not allow breakaway")
        return MagicMock()

    _patched_spawn(monkeypatch, tmp_path, flaky_popen)

    assert GatewayShutdownMixin._spawn_windows_restart_watcher(["hermes.exe"], 7, 1.0) is True
    assert len(calls) == 2


def test_spawn_windows_restart_watcher_is_false_without_a_live_interpreter(monkeypatch):

    monkeypatch.setattr(restart_launch, "windows_restart_plan", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(GatewayShutdownMixin, "_restart_watcher_env", dict)

    def unexpected_popen(*_args, **_kwargs):
        raise AssertionError("no watcher may be spawned without a live interpreter")

    monkeypatch.setattr(subprocess, "Popen", unexpected_popen)

    assert GatewayShutdownMixin._spawn_windows_restart_watcher([sys.executable], 7, 1.0) is False


@pytest.mark.asyncio
async def test_launch_detached_restart_command_returns_false_without_plan(monkeypatch):

    runner, _adapter = make_restart_runner()
    monkeypatch.setattr(gateway_run, "_resolve_hermes_bin", lambda: [sys.executable])
    monkeypatch.setattr(restart_launch, "plan_detached_restart", lambda *_args, **_kwargs: None)

    assert await runner._launch_detached_restart_command() is False
    assert runner._detached_restart_helper_started is False


@pytest.mark.asyncio
async def test_a_detached_restart_that_cannot_spawn_keeps_serving():
    """No helper outlives the process, so the restart is dropped and the bot keeps receiving."""

    class PollingAdapter(RestartTestAdapter):
        polling = True

        async def settle_inbound_for_restart(self):
            self.polling = False
            return True

        async def resume_inbound_after_restart(self):
            self.polling = True

    runner, adapter = make_restart_runner(PollingAdapter())
    runner.stop = AsyncMock()
    runner._scale_to_zero_status = MagicMock()
    runner._launch_detached_restart_command = AsyncMock(return_value=False)

    assert runner.request_restart(detached=True, via_service=False) is True
    await asyncio.wait_for(runner._restart_task, timeout=5.0)

    runner.stop.assert_not_awaited()
    runner._launch_detached_restart_command.assert_awaited_once()
    assert adapter.polling  # the settled updater is polling again, so the next message lands
    assert runner._draining is False
    assert runner._restart_requested is False
    assert runner._restart_task_started is False
