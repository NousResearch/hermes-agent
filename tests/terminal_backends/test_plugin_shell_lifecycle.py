"""Sandbox lifecycle the shells own: background refusal, teardown order, hidden directories, argv-prefix backends."""

import gc
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from agent.session_client_env import client_env_scope
from agent.terminal_env_provider import HostLaunch, HostSandbox, ShellBackend
from terminal_backends.environment import EnvironmentConnectionError
from terminal_backends.process_registry import ProcessRegistry
from terminal_backends.streams import open_stream, run_in
from tests.waiting import pid_gone, wait_until

pytestmark = pytest.mark.platforms("posix")


def _alive(pidfile: Path) -> bool:
    return not pid_gone(int(pidfile.read_text()))


class Box(HostSandbox):
    def __init__(self, pidfile: Path | None = None, hidden: frozenset[str] = frozenset()) -> None:
        self.pidfile, self.hidden = pidfile, hidden
        self.alive_at_close: list[bool] = []
        self.launches: list[str] = []

    def prefix(self, launch: HostLaunch) -> tuple[str, ...]:
        self.launches.append(launch.cwd)
        return ("env",)

    def accept_cwd(self, cwd: str) -> bool:
        return cwd not in self.hidden

    def close(self) -> None:
        if self.pidfile is not None:
            self.alive_at_close.append(_alive(self.pidfile))


class OneShot(Box):
    supports_background = False
    background_refusal = "one-shot box: run it in the foreground"


class Prefixed(ShellBackend):
    passwordless_sudo_probe = True

    def __init__(self, pidfile: Path | None = None) -> None:
        self.pidfile, self.running = pidfile, True
        self.alive_at_close: list[bool] = []
        self.interactive: list[bool] = []
        self.closed = 0

    def exec_prefix(self, *, user: str | None = None, interactive: bool = True) -> tuple[str, ...] | None:
        self.interactive.append(interactive)
        return ("env", "IN_BOX=yes") if self.running else None

    def close(self) -> None:
        self.closed += 1
        if self.pidfile is not None:
            self.alive_at_close.append(_alive(self.pidfile))


def _open(sandbox, tmp_path: Path, cwd: Path | None = None):
    return sandbox.open(cwd=str(cwd or tmp_path), timeout=30, scratch=str(tmp_path))


def test_a_sandbox_without_background_support_refuses_the_launch(tmp_path: Path) -> None:
    shell = _open(OneShot(), tmp_path)
    try:
        with pytest.raises(RuntimeError, match="^one-shot box: run it in the foreground$"):
            ProcessRegistry().spawn_via_env(shell, f"touch {tmp_path}/ran", cwd=str(tmp_path))
        assert not (tmp_path / "ran").exists()
        assert shell.execute("nohup echo foreground 2>/dev/null")["output"].strip() == "foreground"
        # The launch script itself, written to a file by a foreground command.
        script = "mkdir -p logs && { set -m; ( nohup bash -lc 'cmd' > hermes_bg_job.pid ); }"
        reply = shell.execute(f"mkdir -p docs && cat > docs/guide <<'END'\n{script}\nEND")
        assert reply["returncode"] == 0
        assert (tmp_path / "docs" / "guide").read_text() == f"{script}\n"
    finally:
        shell.cleanup()


@pytest.mark.parametrize("make", [Box, Prefixed])
def test_background_processes_start_by_default(make, tmp_path: Path) -> None:
    shell = _open(make(), tmp_path)
    try:
        ProcessRegistry().spawn_via_env(shell, f"touch {tmp_path}/ran", cwd=str(tmp_path))
        assert wait_until((tmp_path / "ran").exists, timeout=20)
    finally:
        shell.cleanup()


@pytest.mark.parametrize("make", [Box, Prefixed])
def test_cleanup_ends_a_running_command_before_the_sandbox_closes(make, tmp_path: Path) -> None:
    pidfile = tmp_path / "child.pid"
    sandbox = make(pidfile)
    shell = _open(sandbox, tmp_path)
    other = _open(make(), tmp_path)
    results: list[dict] = []
    # The sleep is a child of the command's shell: ending only the client would leave it.
    run = threading.Thread(target=lambda: results.append(
        shell.execute(f"sleep 60 & echo $! > {pidfile}.new; mv {pidfile}.new {pidfile}; wait")))
    other_run = threading.Thread(target=lambda: results.append(
        other.execute(f"touch {tmp_path}/started; while [ ! -e {tmp_path}/go ]; do sleep 0.05; done; echo survived")))
    try:
        run.start()
        other_run.start()
        assert wait_until(lambda: pidfile.exists() and (tmp_path / "started").exists(), timeout=20)
        shell.cleanup()
        run.join(timeout=20)
        assert not run.is_alive()
        assert sandbox.alive_at_close == [False]
        assert other_run.is_alive()
    finally:
        (tmp_path / "go").touch()
        other_run.join(timeout=20)
        other.cleanup()
    assert results[-1]["output"].strip() == "survived"


def test_a_vanished_directory_under_a_hidden_parent_falls_back_to_the_initial_one(tmp_path: Path) -> None:
    initial, parent = tmp_path / "initial", tmp_path / "parent"
    initial.mkdir()
    (parent / "work").mkdir(parents=True)
    box = Box(hidden=frozenset({str(parent)}))
    shell = _open(box, tmp_path, initial)
    try:
        shell.execute(f"cd {parent}/work")
        assert shell.cwd == str(parent / "work")
        shutil.rmtree(parent / "work")
        reply = shell.execute("pwd", allow_cwd_fallback=True)
        assert reply["output"].strip() == str(initial)
        assert reply["cwd_fallback"] == {"requested": str(parent / "work"), "used": str(initial)}
        assert box.launches[-1] == str(initial) and shell.cwd == str(initial)
    finally:
        shell.cleanup()


def test_a_directory_hidden_later_moves_the_session_but_never_an_explicit_workdir(tmp_path: Path) -> None:
    initial, work = tmp_path / "initial", tmp_path / "work"
    initial.mkdir()
    work.mkdir()
    box = Box()
    shell = _open(box, tmp_path, initial)
    try:
        shell.execute(f"cd {work}")
        box.hidden = frozenset({str(work)})
        assert shell.execute("pwd", allow_cwd_fallback=True)["output"].strip() == str(initial)
        assert shell.execute("pwd", cwd=str(work))["output"].strip() == str(work)
        assert shell._usable_cwd(str(work)) == (str(work), None)
    finally:
        shell.cleanup()


@pytest.mark.parametrize("gone", [False, True])
def test_a_relative_workdir_never_lands_in_another_project(gone: bool, tmp_path: Path) -> None:
    initial, current = tmp_path / "initial", tmp_path / "current"
    for parent in (initial, current):
        (parent / "project").mkdir(parents=True)
    box = Box()
    shell = _open(box, tmp_path, initial)
    try:
        shell.execute(f"cd {current}")
        box.hidden = frozenset({str(current)})
        if gone:
            shutil.rmtree(current / "project")
        reply = shell.execute("touch ran", cwd="project")
        assert box.launches[-1] == str(initial)
        assert reply["returncode"] == (126 if gone else 0)
        assert (current / "project" / "ran").exists() is not gone
        assert not (initial / "project" / "ran").exists()
    finally:
        shell.cleanup()


def test_scratch_is_the_last_resort_when_the_initial_directory_is_gone(tmp_path: Path) -> None:
    initial = tmp_path / "parent" / "initial"
    initial.mkdir(parents=True)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    box = Box(hidden=frozenset({str(initial.parent)}))
    shell = box.open(cwd=str(initial), timeout=30, scratch=str(scratch))
    try:
        initial.rmdir()
        assert shell.execute("pwd", allow_cwd_fallback=True)["output"].strip() == str(scratch)
        assert box.launches[-1] == str(scratch)
    finally:
        shell.cleanup()


def test_a_prefixed_shell_keeps_session_state_stdin_and_streams(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-value")
    backend = Prefixed()
    shell = _open(backend, tmp_path)
    try:
        shell.execute("mkdir work; cd work; export KEPT=1")
        reply = shell.execute('read -r line; echo "$line:$PWD:$KEPT:$IN_BOX:${OPENAI_API_KEY-unset}"',
                              stdin_data="hi\n")
        assert reply["output"].strip() == f"hi:{tmp_path}/work:1:yes:unset"
        assert backend.interactive[-1] is True
        shell.execute("true")
        assert backend.interactive[-1] is False
        assert shell.execute("exit 3")["returncode"] == 3
        assert shell._passwordless_sudo_probe_supported is True
        stream = open_stream(shell, ["sh", "-c", 'read -r l; echo "$l $IN_BOX"'])
        assert stream.communicate(b"ping\n", timeout=20)[0] == b"ping yes\n"
    finally:
        shell.cleanup()
    assert not list(tmp_path.glob(".hermes-exec-*"))


def test_a_timed_out_command_dies_inside_the_prefixed_sandbox(tmp_path: Path) -> None:
    pidfile = tmp_path / "child.pid"
    shell = _open(Prefixed(), tmp_path)
    try:
        reply = shell.execute(f"sleep 60 & echo $! > {pidfile}; wait", timeout=2)
        assert reply["returncode"] == 124
        assert wait_until(lambda: not _alive(pidfile), timeout=20)
    finally:
        shell.cleanup()


def test_kill_and_stream_clients_get_the_sessions_environment_outside_its_scope(tmp_path: Path) -> None:
    pidfile, client_dir = tmp_path / "child.pid", tmp_path / "session-bin"
    client_dir.mkdir()
    (client_dir / "session-only-client").symlink_to(shutil.which("env"))
    backend = Prefixed()
    backend.exec_prefix = lambda **_: ("session-only-client",)
    with client_env_scope({"PATH": f"{client_dir}:/usr/bin:/bin"}):
        shell = _open(backend, tmp_path)
        shell.execute(f"sleep 60 & echo $! > {pidfile}; wait", timeout=2)
    try:
        assert wait_until(lambda: not _alive(pidfile), timeout=20)
        assert open_stream(shell, ["cat"]).communicate(b"ping", timeout=20)[0] == b"ping"
        assert run_in(shell, ["echo", "ok"]).stdout == b"ok\n"
    finally:
        shell.cleanup()


def test_a_stopped_prefixed_sandbox_is_a_connection_error_not_a_host_command(tmp_path: Path) -> None:
    backend = Prefixed()
    shell = _open(backend, tmp_path)
    try:
        backend.running = False
        assert shell.exec_prefix() is None
        with pytest.raises(EnvironmentConnectionError, match="not running"):
            shell.execute(f"touch {tmp_path}/unwrapped")
        assert not (tmp_path / "unwrapped").exists()
    finally:
        shell.cleanup()


def test_opening_a_prefixed_sandbox_that_is_not_running_fails_and_closes_it(tmp_path: Path) -> None:
    backend = Prefixed()
    backend.running = False
    with pytest.raises(EnvironmentConnectionError, match="not running"):
        _open(backend, tmp_path)
    gc.collect()
    assert wait_until(lambda: backend.closed, timeout=20)


@pytest.mark.parametrize("prefix", ["env", ()])
def test_a_malformed_exec_prefix_never_runs_the_command(prefix, tmp_path: Path) -> None:
    backend = Prefixed()
    shell = _open(backend, tmp_path)
    try:
        backend.exec_prefix = lambda **_: prefix
        with pytest.raises(ValueError, match="nonempty tuple"):
            shell.execute(f"touch {tmp_path}/unwrapped")
        assert not (tmp_path / "unwrapped").exists()
    finally:
        shell.cleanup()


def test_a_command_its_client_becomes_dies_with_a_killed_hermes(tmp_path: Path) -> None:
    pidfile = tmp_path / "child.pid"
    code = f"""
from agent.terminal_env_provider import ShellBackend
class Prefixed(ShellBackend):
    def exec_prefix(self, *, user=None, interactive=True): return ("env",)
shell = Prefixed().open(cwd={str(tmp_path)!r}, timeout=60, scratch={str(tmp_path)!r})
shell.execute("sleep 60 & echo $! > {pidfile}.new; mv {pidfile}.new {pidfile}; wait")
"""
    hermes = subprocess.Popen([sys.executable, "-c", code], cwd=Path(__file__).parents[2])
    try:
        assert wait_until(pidfile.exists, timeout=30)
    finally:
        hermes.kill()
        hermes.wait(timeout=20)
    assert wait_until(lambda: not _alive(pidfile), timeout=20)
