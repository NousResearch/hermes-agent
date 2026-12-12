"""A dead-stalled network fetch ends `hermes update` with an error, never a hang (#93759, #95777).

`_git_run(network=True)` bounds the wait; a `TimeoutExpired` becomes a failed
CompletedProcess whose stderr names the stall, so every caller's existing
fetch-failure path prints one clear line. Local git (network=False) is unbounded.
"""

from concurrent.futures import ThreadPoolExecutor
from io import TextIOWrapper
import os
import subprocess
import sys
from unittest.mock import MagicMock, patch

import psutil
import pytest

from hermes_cli import update_cmd
from hermes_cli.main_dashboard import _UpdateOutputStream, _fetch_progress
from tests.waiting import wait_until


def _timeout(cmd, **kwargs):
    if "timeout" in kwargs:
        raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])
    return MagicMock(returncode=0, stdout="ok", stderr="")


def test_network_fetch_stall_becomes_a_failed_run_with_a_named_cause(monkeypatch):
    monkeypatch.setattr(update_cmd, "_m", lambda: MagicMock(PROJECT_ROOT="/repo"))
    with patch.object(update_cmd.subprocess, "run", side_effect=_timeout) as run:
        result = update_cmd._git_run(["git"], ["fetch", "origin", "main"], network=True)

    assert result.returncode != 0
    assert "timed out" in result.stderr and "fetch" in result.stderr
    assert run.call_args.kwargs["timeout"] == update_cmd.NETWORK_GIT_TIMEOUT_SECONDS
    # The no-prompt guard still rides along with the bound.
    assert run.call_args.kwargs["env"]["GIT_TERMINAL_PROMPT"] == "0"


def test_local_git_stays_unbounded_and_check_true_raises(monkeypatch):
    monkeypatch.setattr(update_cmd, "_m", lambda: MagicMock(PROJECT_ROOT="/repo"))
    with patch.object(update_cmd.subprocess, "run", side_effect=_timeout) as run:
        assert update_cmd._git_run(["git"], ["rev-parse", "HEAD"]).returncode == 0
        assert "timeout" not in run.call_args.kwargs

        try:
            update_cmd._git_run(["git"], ["fetch", "origin", "main"], network=True, check=True)
        except subprocess.CalledProcessError as exc:
            assert exc.returncode == 124
        else:
            raise AssertionError("check=True must raise on a timed-out fetch")


@pytest.mark.platforms("posix")
def test_full_stdout_pipe_does_not_block_fetch_timeout(tmp_path, monkeypatch):
    pidfile = tmp_path / "fetch.pid"
    child = [sys.executable, "-I", "-S", "-c",
             "import os, pathlib, sys, threading; "
             "pathlib.Path(sys.argv[1]).write_text(str(os.getpid()), encoding='utf-8'); "
             "threading.Event().wait(30)", str(pidfile)]
    monkeypatch.setattr(update_cmd, "_FETCH_PROGRESS_INTERVAL_SECONDS", 0.1)
    monkeypatch.setattr(update_cmd, "NETWORK_GIT_TIMEOUT_SECONDS", 2)

    read_fd, write_fd = os.pipe()
    with os.fdopen(read_fd, "rb", buffering=0) as reader, TextIOWrapper(
        os.fdopen(write_fd, "wb", buffering=0), encoding="utf-8", line_buffering=True,
    ) as screen:
        os.set_blocking(write_fd, False)
        for chunk in (b"x" * 512, b"x"):
            with pytest.raises(BlockingIOError):
                while True:
                    os.write(write_fd, chunk)
        os.set_blocking(write_fd, True)
        os.set_blocking(read_fd, False)
        log_path = tmp_path / "update.log"
        with log_path.open("a", encoding="utf-8", buffering=1) as log, monkeypatch.context() as m:
            m.setattr(sys, "stdout", _UpdateOutputStream(screen, log))
            with ThreadPoolExecutor(max_workers=1) as executor:
                fetch = executor.submit(update_cmd._git_run, child, ["fetch"], tmp_path,
                                        network=True, report_fetch_progress=True)
                try:
                    wait_until(lambda: pidfile.exists() and pidfile.stat().st_size,
                               what="quiet fetch to start")
                    try:
                        result = fetch.result(timeout=6)
                    except TimeoutError:
                        pytest.fail("fetch did not time out while stdout's pipe was full")
                    assert result.returncode == 124
                    assert not psutil.pid_exists(int(pidfile.read_text(encoding="utf-8-sig")))
                    assert log_path.read_text(encoding="utf-8-sig").count("Still fetching updates") >= 2
                finally:
                    if not fetch.done():
                        # Recover the old blocked implementation without hanging the test worker.
                        reader.close()
        screen.close()
        while chunk := os.read(read_fd, 64 * 1024):
            assert chunk == b"x" * len(chunk), "progress leaked to stdout after fetch returned"


def test_buffered_stdout_does_not_show_progress_before_fetch_starts(tmp_path, monkeypatch):
    screen_path = tmp_path / "screen"
    log_path = tmp_path / "update.log"
    with (
        screen_path.open("w", encoding="utf-8") as screen,
        log_path.open("a", encoding="utf-8", buffering=1) as log,
        monkeypatch.context() as patcher,
    ):
        assert not screen.line_buffering
        patcher.setattr(sys, "stdout", _UpdateOutputStream(screen, log))
        print("Fetching updates...")
        with _fetch_progress(0.05):
            wait_until(lambda: log_path.read_bytes().count(b"Still fetching updates") >= 2,
                       what="progress in the update log")
            assert screen_path.read_bytes() == b""
    assert screen_path.read_text(encoding="utf-8-sig") == "Fetching updates...\n"


@pytest.mark.platforms("windows")
def test_fetch_notice_appends_after_another_handle_writes_the_update_log(tmp_path, monkeypatch):
    log_path = tmp_path / "update.log"
    refusal = b"Another Hermes update is already running\n"

    def notices():
        return log_path.read_bytes().count(b"Still fetching updates")

    with (
        open(os.devnull, "w", encoding="utf-8") as screen,
        log_path.open("a", encoding="utf-8", buffering=1) as log,
        log_path.open("ab", buffering=0) as competitor,
        monkeypatch.context() as patcher,
    ):
        patcher.setattr(sys, "stdout", _UpdateOutputStream(screen, log))
        with _fetch_progress(0.1):
            wait_until(lambda: notices() >= 1, what="first notice")
            competitor.write(refusal)
            count = notices()
            wait_until(lambda: notices() > count, what="notice after the other updater wrote")
    assert any(line == refusal.rstrip() for line in log_path.read_bytes().splitlines())


@pytest.mark.platforms("windows")
def test_notifier_uses_no_window_for_nul():
    from hermes_cli._subprocess_compat import windows_hide_flags
    from hermes_cli.main_dashboard import _notifier_creationflags

    with open(os.devnull, "w", encoding="utf-8") as screen:
        assert _notifier_creationflags(screen.fileno()) == windows_hide_flags()
