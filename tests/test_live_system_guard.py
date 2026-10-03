"""Regression tests for the conftest live-system guard's argv handling.

The guard must treat only argv[0] of a list/tuple command as the executable
(arguments are data: a file named ``skill`` is not the ``skill`` binary),
while still scanning every token of wrapper invocations like ``bash -c``.
All blocked-case commands use patterns that match no real process, so a
guard regression cannot kill anything.
"""

import os
import subprocess
import sys

import pytest


def test_argv_arguments_are_not_treated_as_executables(tmp_path):
    """A file argument whose basename is a killer name must not trip the
    guard (the path contains "hermes" via the pytest tmp root)."""
    target = tmp_path / "skill"
    target.write_text("just a filename\n")
    result = subprocess.run(["cat", str(target)], capture_output=True, text=True, check=False)
    assert result.returncode == 0
    assert "just a filename" in result.stdout


def test_direct_killer_argv_is_still_blocked():
    with pytest.raises(RuntimeError, match="live-system guard"):
        subprocess.run(["pkill", "-f", "hermes-guard-regression-nomatch"], check=False)


def test_wrapped_killer_command_is_still_blocked():
    """argv[0]-only scanning must not exempt commands hidden behind a
    shell wrapper."""
    with pytest.raises(RuntimeError, match="live-system guard"):
        subprocess.run(["bash", "-c", "pkill -f hermes-guard-regression-nomatch"], check=False)


def test_env_wrapped_killer_command_is_still_blocked():
    with pytest.raises(RuntimeError, match="live-system guard"):
        subprocess.run(["env", "GUARD_TEST=1", "pkill", "-f", "hermes-guard-regression-nomatch"], check=False)


def test_gateway_start_inside_a_container_exec_is_not_blocked():
    """``docker exec <ctr> hermes gateway start`` launches the gateway INSIDE the container,
    where it cannot reach the host's systemd unit or webhook port; tests/docker/ depends on it.
    The binary is a stub so the argv stays exact without needing a Docker daemon."""
    import os
    import stat

    stub_dir = os.path.join(os.environ["HERMES_HOME"], "stub-bin")
    os.makedirs(stub_dir, exist_ok=True)
    stub = os.path.join(stub_dir, "docker")
    with open(stub, "w") as fh:
        fh.write("#!/bin/sh\nexit 0\n")
    os.chmod(stub, os.stat(stub).st_mode | stat.S_IXUSR)
    result = subprocess.run(
        [stub, "exec", "-u", "hermes", "ctr", "sh", "-c", "hermes -p prof gateway start"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0


def test_gateway_start_on_the_host_is_still_blocked():
    with pytest.raises(RuntimeError, match="REAL.*gateway runtime"):
        subprocess.run(["python", "-m", "hermes_cli.main", "gateway", "start"], check=False)


@pytest.mark.platforms("posix")
def test_killing_an_own_group_whose_leader_is_reaped_mid_check_is_not_blocked(monkeypatch):
    """A cancelled exec quick command SIGKILLs its shell, then its group, while the command's
    reading thread reaps the shell: the leader can vanish between the guard looking it up and
    walking its ancestry. That is a group the test owns, never a foreign one."""
    import signal

    import psutil

    from tests.waiting import wait_until

    leader = subprocess.Popen(["sleep", "60"], start_new_session=True)
    os.kill(leader.pid, signal.SIGKILL)
    wait_until(lambda: psutil.Process(leader.pid).status() == psutil.STATUS_ZOMBIE,
               what="the killed leader to become a zombie")
    real_ppid = psutil.Process.ppid

    def ppid_after_the_reader_reaps(self):
        if self.pid == leader.pid and leader.returncode is None:
            leader.wait()  # the reading thread wins the race
        return real_ppid(self)

    monkeypatch.setattr(psutil.Process, "ppid", ppid_after_the_reader_reaps)
    with pytest.raises(ProcessLookupError):
        os.killpg(leader.pid, signal.SIGKILL)  # windows-footgun: ok — posix-only test


@pytest.mark.platforms("posix")
def test_a_live_foreign_pid_whose_ancestor_vanishes_mid_check_is_still_blocked(monkeypatch):
    """Only the target itself vanishing makes it stale: a live foreign PID (the test runner's
    parent) stays foreign when some ancestor exits during the walk. SIGCONT, so a guard
    regression signals nothing harmful."""
    import signal

    import psutil

    foreign = os.getppid()
    real_ppid = psutil.Process.ppid

    def ppid_of_a_vanishing_ancestor(self):
        if self.pid != foreign:
            raise psutil.NoSuchProcess(self.pid)
        return real_ppid(self)

    monkeypatch.setattr(psutil.Process, "ppid", ppid_of_a_vanishing_ancestor)
    with pytest.raises(RuntimeError, match="PID is outside the test process subtree"):
        os.kill(foreign, signal.SIGCONT)


@pytest.mark.platforms("posix")
def test_a_foreign_process_on_a_reused_pid_is_still_blocked(monkeypatch):
    """psutil reports a reused PID as the target vanishing; a process living on that PID again is
    someone else's, never the stale child the guard lets through."""
    import signal

    import psutil

    foreign = os.getppid()

    def ppid_of_a_reused_pid(self):
        raise psutil.NoSuchProcess(self.pid, msg="PID has been reused")

    monkeypatch.setattr(psutil.Process, "ppid", ppid_of_a_reused_pid)
    with pytest.raises(RuntimeError, match="PID is outside the test process subtree"):
        os.kill(foreign, signal.SIGCONT)


def test_custom_home_tmpdir_is_relocated_before_pytest_uses_it(tmp_path):
    home = tmp_path / "custom-home"
    scratch = home / "cache" / "scratch"
    scratch.mkdir(parents=True)
    env = dict(os.environ, HERMES_HOME=str(home), TMPDIR=str(scratch))
    env.pop("HERMES_SCRATCH_DIR", None)
    result = subprocess.run(
        [sys.executable, "-c", "import tempfile, tests.conftest; print(tempfile.gettempdir())"],
        env=env, capture_output=True, text=True, check=True,
    )
    assert not result.stdout.strip().startswith(str(home))


def test_default_home_unmarked_tmpdir_is_relocated_before_pytest_uses_it(tmp_path):
    # Model the operator's default root with a disposable HOME, not ~/.hermes.
    operator_home = tmp_path / "operator"
    scratch = operator_home / ".hermes" / "cache" / "scratch"
    scratch.mkdir(parents=True)
    env = dict(os.environ, HOME=str(operator_home), TMPDIR=str(scratch))
    env.pop("HERMES_HOME", None)
    env.pop("HERMES_SCRATCH_DIR", None)
    result = subprocess.run(
        [sys.executable, "-c", "import tempfile, tests.conftest; print(tempfile.gettempdir())"],
        env=env, capture_output=True, text=True, check=True,
    )
    assert not result.stdout.strip().startswith(str(operator_home / ".hermes"))


def _linux_child_subreaper_flag() -> int:
    import ctypes

    val = ctypes.c_int(0)
    assert ctypes.CDLL(None, use_errno=True).prctl(
        ctypes.c_int(37), ctypes.byref(val), ctypes.c_ulong(0), ctypes.c_ulong(0), ctypes.c_ulong(0)
    ) == 0
    return val.value


@pytest.mark.platforms("linux")
def test_classic_tmux_teardown_kills_detached_home_process_inside_guard(tmp_path, monkeypatch):
    import shutil
    import signal

    import psutil

    from tests.e2e.core.cli_tmux._classic import ClassicHome, Pane, home_pids
    from tests.waiting import wait_until

    if shutil.which("tmux") is None:
        pytest.skip("needs tmux")

    ch = ClassicHome(tmp_path / "run")
    ch.hermes_home.mkdir(parents=True)
    ch.work.mkdir(parents=True)
    stop_calls: list[tuple[str, ...]] = []
    pane_code = (
        "import signal, time; "
        "signal.signal(signal.SIGHUP, signal.SIG_IGN); "  # windows-footgun: ok — Linux-only test
        "print('TMUX_CHILD_READY', flush=True); "
        "time.sleep(60)"
    )

    def _argv(*args: str) -> list[str]:
        if args[:2] == ("gateway", "stop"):
            stop_calls.append(args)
            return [sys.executable, "-c", ""]
        return [sys.executable, "-c", pane_code]

    monkeypatch.setattr(ch, "argv", _argv)
    before_subreaper = _linux_child_subreaper_flag()
    pane = Pane(ch)
    server_pid = 0
    pane_pids: set[int] = set()
    def _gone_or_zombie(pid: int) -> bool:
        try:
            return psutil.Process(pid).status() == psutil.STATUS_ZOMBIE
        except psutil.NoSuchProcess:
            return True

    try:
        try:
            pane.launch()
            wait_until(
                lambda: "TMUX_CHILD_READY" in pane.scrollback() and bool(home_pids(ch.hermes_home)),
                timeout=15.0,
                what="tmux pane child to start",
            )
            server_pid = int(pane.tmux("display-message", "-p", "#{pid}").strip())
            pane_pids = home_pids(ch.hermes_home)
        finally:
            pane.kill()
        wait_until(
            lambda: _gone_or_zombie(server_pid),
            timeout=10.0,
            what="tmux server to exit after kill-server",
        )
        assert home_pids(ch.hermes_home), "SIGHUP-ignoring pane child should still be alive for kill_home_processes"
    finally:
        ch.reap()

    assert not home_pids(ch.hermes_home)
    assert stop_calls == [("gateway", "stop", "--yes")]
    assert _linux_child_subreaper_flag() == before_subreaper
    for pid in (*pane_pids, server_pid):
        with pytest.raises(ChildProcessError):
            os.waitpid(pid, os.WNOHANG)  # windows-footgun: ok — Linux-only test
    with pytest.raises(RuntimeError, match="PID is outside the test process subtree"):
        os.kill(os.getppid(), signal.SIGCONT)


@pytest.mark.platforms("linux")
def test_adopt_tmux_orphans_keeps_double_forked_home_process_in_subtree(tmp_path):
    import signal

    import psutil

    from tests.e2e.core.cli_tmux._classic import adopt_tmux_orphans, home_pids, kill_home_processes
    from tests.waiting import wait_until

    fake_home = tmp_path / "hermes-home"
    fake_home.mkdir()
    pid_file = tmp_path / "daemon.pid"
    launcher_code = (
        "import os, pathlib, time\n"
        "os.setsid()\n"  # windows-footgun: ok — Linux-only test
        "pid = os.fork()\n"  # windows-footgun: ok — Linux-only test
        "if pid > 0:\n"
        "    os._exit(0)\n"
        f"pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid()), encoding='utf-8')\n"
        "time.sleep(60)\n"
    )
    before_subreaper = _linux_child_subreaper_flag()

    with adopt_tmux_orphans():
        try:
            env = {**os.environ, "HERMES_HOME": str(fake_home)}
            subprocess.run([sys.executable, "-c", launcher_code], env=env, check=True, timeout=15)
            daemon_pid = wait_until(
                lambda: int(pid_file.read_text(encoding="utf-8-sig")) if pid_file.exists() and pid_file.read_text(encoding="utf-8-sig").strip().isdigit() else 0,
                timeout=10.0,
                what="double-forked daemon pid file",
            )
            wait_until(
                lambda: daemon_pid in home_pids(fake_home) and psutil.Process(daemon_pid).ppid() == os.getpid(),
                timeout=10.0,
                what="double-forked daemon to reparent to test process",
            )
        finally:
            kill_home_processes(fake_home)
        assert not home_pids(fake_home)
        with pytest.raises(RuntimeError, match="PID is outside the test process subtree"):
            os.kill(os.getppid(), signal.SIGCONT)

    assert _linux_child_subreaper_flag() == before_subreaper
    with pytest.raises(ChildProcessError):
        os.waitpid(daemon_pid, os.WNOHANG)  # windows-footgun: ok — Linux-only test


@pytest.mark.platforms("linux")
def test_adopt_tmux_orphans_preserves_outer_subreaper_when_nested():
    from tests.e2e.core.cli_tmux._classic import adopt_tmux_orphans

    before = _linux_child_subreaper_flag()
    with adopt_tmux_orphans():
        assert _linux_child_subreaper_flag() == 1
        with adopt_tmux_orphans():
            assert _linux_child_subreaper_flag() == 1
        assert _linux_child_subreaper_flag() == 1
    assert _linux_child_subreaper_flag() == before


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("fail_on", ["get", "set_on", "set_off"])
def test_adopt_tmux_orphans_raises_oserror_on_prctl_failure(monkeypatch, fail_on):
    from tests.e2e.core.cli_tmux import _classic

    calls: list[tuple[int, int]] = []
    reaped: list[set[int]] = []

    class _FakeLibc:
        def prctl(self, op, arg2, *_rest):
            op_val = op.value
            if op_val == _classic._PR_GET_CHILD_SUBREAPER:
                calls.append((op_val, 0))
                return -1 if fail_on == "get" else 0
            arg_val = arg2.value
            calls.append((op_val, arg_val))
            if fail_on == "set_on" and arg_val == 1:
                return -1
            if fail_on == "set_off" and arg_val == 0:
                return -1
            return 0

    monkeypatch.setattr(_classic.ctypes, "CDLL", lambda *_a, **_kw: _FakeLibc())
    monkeypatch.setattr(_classic, "_reap_zombie_children", lambda exclude=frozenset(): reaped.append(set(exclude)))

    entered = False
    with pytest.raises(OSError, match="prctl"):
        with _classic.adopt_tmux_orphans():
            entered = True

    if fail_on in ("get", "set_on"):
        assert not entered
        assert not reaped
    else:
        assert entered
        assert len(reaped) == 1
    if fail_on == "get":
        assert calls == [(_classic._PR_GET_CHILD_SUBREAPER, 0)]


def test_guarded_popen_survives_missing_getpgid(monkeypatch):
    """``os.getpgid`` is POSIX-only and the guard must not reference it unguarded.

    On Windows the attribute is absent, and ``AttributeError`` is not an
    ``OSError`` subclass — the pre-fix ``except (OSError, ProcessLookupError)``
    let it escape ``_GuardedPopen.__init__`` after ``super().__init__`` had
    already started the child, so every ``Popen`` in the suite died AND leaked
    its child. Mirrors the ``delattr`` probe pattern of
    ``tests/tools/test_browser_process_tree.py``.
    """
    monkeypatch.delattr(os, "getpgid")
    proc = subprocess.Popen(
        [sys.executable, "-c", "print('guarded-ok')"],
        stdout=subprocess.PIPE, text=True,
    )
    out, _ = proc.communicate(timeout=60)
    assert proc.returncode == 0
    assert out.strip() == "guarded-ok"
