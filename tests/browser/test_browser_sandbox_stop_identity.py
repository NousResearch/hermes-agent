"""The sandbox Chromium is signalled only while its pid still names the browser this process launched.

The "sandbox" here is this host through a plugin environment's ``exec_prefix`` (``env``), so the real launch,
liveness and stop scripts run in a real shell against real processes. The stand-in Chromium and the unrelated
job both block SIGTERM, so a delivered signal stays pending in ``/proc/<pid>/status`` (no timing involved).
"""

import signal
import subprocess
import sys
import textwrap

import pytest

pytestmark = pytest.mark.platforms("linux")

_SIGTERM_BIT = 1 << (signal.SIGTERM - 1)

_STUB = textwrap.dedent("""\
    #!{python}
    import os, signal, socket, sys, time
    signal.pthread_sigmask(signal.SIG_BLOCK, {{signal.SIGTERM}})
    udd = next(a.split("=", 1)[1] for a in sys.argv if a.startswith("--user-data-dir="))
    s = socket.socket(); s.bind(("127.0.0.1", 0)); s.listen(8)
    tmp = os.path.join(udd, "DevToolsActivePort.tmp")
    with open(tmp, "w") as f:
        f.write(f"{{s.getsockname()[1]}}\\n/devtools/browser/stub\\n")
    os.replace(tmp, os.path.join(udd, "DevToolsActivePort"))
    time.sleep(120)
    """)


class _LocalSandbox:
    """A plugin terminal environment whose exec prefix runs argv on this host."""

    def exec_prefix(self, *, user=None, interactive=True):
        return ["env"]


def _sigterm_pending(pid: int) -> bool:
    with open(f"/proc/{pid}/status", encoding="ascii") as fh:
        fields = dict(line.split(":", 1) for line in fh if ":" in line)
    return bool(int(fields["ShdPnd"].strip(), 16) & _SIGTERM_BIT)


@pytest.fixture
def local_sandbox(tmp_path, monkeypatch):
    from browser import session_sandbox as browser_session_sandbox
    from bots.desktop import runtime, sandbox_host
    from terminal_backends import streams

    stub = tmp_path / "chromium"
    stub.write_text(_STUB.format(python=sys.executable), encoding="utf-8")
    stub.chmod(0o755)
    env = _LocalSandbox()
    monkeypatch.setattr(browser_session_sandbox, "_launched", {})
    monkeypatch.setattr(browser_session_sandbox, "_confirmed", {})
    monkeypatch.setattr(streams, "forward_port", lambda env, port, user=None: port)
    monkeypatch.setattr(streams, "forward_failures", lambda env, port: 0)
    monkeypatch.setattr(streams, "sandbox_temp_dir", lambda env: str(tmp_path))
    monkeypatch.setattr(runtime, "_sandbox_env", lambda create=False: env)
    monkeypatch.setattr(runtime, "published_env", lambda: {"DISPLAY": ":5"})
    monkeypatch.setattr(sandbox_host, "_user_for", lambda env: None)
    monkeypatch.setattr(sandbox_host, "browser_profile_dir", lambda env: str(tmp_path / "profile"))
    monkeypatch.setattr(sandbox_host, "chromium_executable", lambda env: str(stub))
    yield browser_session_sandbox
    for entry in list(browser_session_sandbox._launched.values()):
        _kill_if_ours(entry[1], tmp_path)


def _kill_if_ours(pid: int, tmp_path) -> None:
    """SIGKILL the stand-in Chromium from inside the "sandbox" (its own ``kill``, as a crash or the sandbox's
    end would): it was started detached there, outside this test's process tree."""
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as fh:
            ours = str(tmp_path).encode() in fh.read()
    except OSError:
        return
    if ours:
        subprocess.run(["kill", "-KILL", str(pid)], check=False)


def _launched_pid(sandbox_module, info) -> int:
    return sandbox_module._launched[info["launcher_key"]][1]


def test_stop_signals_the_chromium_it_launched(local_sandbox, tmp_path):
    info = local_sandbox.create_sandbox_session("task-A")
    pid = _launched_pid(local_sandbox, info)
    try:
        local_sandbox.stop_sandbox_browser(info)
        assert _sigterm_pending(pid)
    finally:
        _kill_if_ours(pid, tmp_path)


def test_stop_leaves_alone_a_pid_that_now_names_another_process(local_sandbox, tmp_path, caplog):
    """Chromium crashed and the sandbox reused its pid for an unrelated job: stale-session eviction or idle
    cleanup must not SIGTERM that job."""
    info = local_sandbox.create_sandbox_session("task-A")
    key = info["launcher_key"]
    pid = _launched_pid(local_sandbox, info)
    _kill_if_ours(pid, tmp_path)  # the crash
    job = subprocess.Popen(  # the unrelated job now holding the recorded pid number
        [sys.executable, "-c", "import signal,sys,time; signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM}); "
         "print('ready', flush=True); time.sleep(120)"], stdout=subprocess.PIPE, text=True)
    try:
        assert job.stdout.readline().strip() == "ready"
        env, _pid, *identity = local_sandbox._launched[key]
        local_sandbox._launched[key] = (env, job.pid, *identity)
        with caplog.at_level("INFO", logger="browser.session_sandbox"):
            local_sandbox.stop_sandbox_browser(info)
        assert not _sigterm_pending(job.pid), "an unrelated process on a reused pid was signalled"
        assert str(job.pid) in caplog.text
    finally:
        job.kill()
        job.wait()


def _record_owner_as(tmp_path, owner_pid: int) -> None:
    """Point the sandbox's owner record at ``owner_pid`` (no start time), as a restarted gateway finds it."""
    path = tmp_path / "profile.hermes-owner"
    pid, start, _owner, _owner_start, ns = path.read_text(encoding="ascii").split()
    path.write_text(f"{pid} {start} {owner_pid} - {ns}\n", encoding="ascii")


def _dead_pid() -> int:
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    return proc.pid


def test_a_new_process_stops_the_chromium_its_dead_owner_launched(local_sandbox, tmp_path):
    """The gateway that launched the sandbox Chromium restarted: the next process that attaches owns it, so its
    teardown stops the browser instead of leaving it (and its tabs) running for the container's lifetime."""
    info = local_sandbox.create_sandbox_session("task-A")
    pid = _launched_pid(local_sandbox, info)
    try:
        local_sandbox._launched.clear()  # the restart: this process's memory of the launch is gone
        _record_owner_as(tmp_path, _dead_pid())
        attached = local_sandbox.create_sandbox_session("task-B")
        local_sandbox.stop_sandbox_browser(attached)
        assert _sigterm_pending(pid), "the orphaned sandbox Chromium was left running"
    finally:
        _kill_if_ours(pid, tmp_path)


def test_a_process_that_attaches_leaves_a_live_owners_chromium_alone(local_sandbox, tmp_path):
    """Another live Hermes process launched the browser: an attacher's teardown must not stop it under that
    owner's sessions."""
    info = local_sandbox.create_sandbox_session("task-A")
    pid = _launched_pid(local_sandbox, info)
    owner = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    try:
        local_sandbox._launched.clear()  # this process did not launch it
        _record_owner_as(tmp_path, owner.pid)
        attached = local_sandbox.create_sandbox_session("task-B")
        local_sandbox.stop_sandbox_browser(attached)
        assert not _sigterm_pending(pid), "an attacher stopped a browser its live owner still runs"
    finally:
        owner.kill()
        owner.wait()
        _kill_if_ours(pid, tmp_path)


def test_start_clears_stale_singleton_files_from_replaced_container(local_sandbox, tmp_path):
    """Regression for #166411: a replaced container leaves Singleton* symlinks pointing to the old
    container hostname; sandbox launch clears them so Chromium does not refuse to start."""
    import os

    profile = tmp_path / "profile"
    profile.mkdir()
    for name, target in (
        ("SingletonLock", "old-container-host-99999"),
        ("SingletonCookie", "1234567890"),
        ("SingletonSocket", "/tmp/old-chromium/SingletonSocket"),
    ):
        os.symlink(target, profile / name)

    info = local_sandbox.create_sandbox_session("task-A")
    pid = _launched_pid(local_sandbox, info)
    try:
        for name in ("SingletonLock", "SingletonCookie", "SingletonSocket"):
            assert not os.path.lexists(profile / name), f"stale {name} was not cleared before launch"
    finally:
        _kill_if_ours(pid, tmp_path)


def test_start_preserves_singleton_lock_held_by_live_local_chromium(local_sandbox, tmp_path):
    """If a live Chromium on this host holds SingletonLock with --user-data-dir=<profile>, launch
    must not unlink its Singleton* files."""
    import os
    import socket

    profile = tmp_path / "profile"
    profile.mkdir()
    holder = subprocess.Popen(
        [sys.executable, "-c", "import time; print('ready', flush=True); time.sleep(120)",
         f"--user-data-dir={profile}"],
        stdout=subprocess.PIPE, text=True,
    )
    try:
        assert holder.stdout is not None and holder.stdout.readline().strip() == "ready"
        os.symlink(f"{socket.gethostname()}-{holder.pid}", profile / "SingletonLock")
        os.symlink("1234567890", profile / "SingletonCookie")
        os.symlink("/tmp/live-chromium/SingletonSocket", profile / "SingletonSocket")

        info = local_sandbox.create_sandbox_session("task-A")
        pid = _launched_pid(local_sandbox, info)
        try:
            for name in ("SingletonLock", "SingletonCookie", "SingletonSocket"):
                assert os.path.lexists(profile / name), f"live local browser's {name} was deleted"
        finally:
            _kill_if_ours(pid, tmp_path)
    finally:
        holder.kill()
        holder.wait()


def test_clear_stale_singleton_skips_rm_when_absent_and_does_not_leak_launch_flock(local_sandbox, tmp_path):
    """When no SingletonLock exists, _CLEAR_STALE_SINGLETON must never invoke rm (so a racing launch
    cannot unlink a newly-created live Chromium lock), and the launched child must not hold the flock."""
    import fcntl
    import os
    from browser.session_sandbox import _CLEAR_STALE_SINGLETON

    profile = tmp_path / "profile"
    profile.mkdir()
    proc = subprocess.run(
        ["bash", "-c", 'u=$1; rm() { echo "CALLED_RM $*"; }; ' + _CLEAR_STALE_SINGLETON, "probe", str(profile)],
        capture_output=True, text=True, check=True,
    )
    assert proc.stdout == "", f"rm should not run without an observed stale lock: {proc.stdout!r}"

    # If a stale lock is replaced by a live browser's lock before unlink, re-check skips rm.
    os.symlink("old-host-99999", profile / "SingletonLock")
    race = subprocess.run(
        [
            "bash", "-c",
            'u=$1; uname() { ln -sfn "live-host-42" "$u/SingletonLock"; command uname "$@"; }; '
            'rm() { echo "CALLED_RM $*"; }; ' + _CLEAR_STALE_SINGLETON,
            "probe", str(profile),
        ],
        capture_output=True, text=True, check=True,
    )
    assert race.stdout == "", f"rm ran after SingletonLock target changed: {race.stdout!r}"
    assert os.readlink(profile / "SingletonLock") == "live-host-42"
    os.unlink(profile / "SingletonLock")

    # Cross-process launch lock is created alongside profile and released once launch returns (fd 9 closed in child).
    info = local_sandbox.create_sandbox_session("task-A")
    pid = _launched_pid(local_sandbox, info)
    try:
        lockfile = tmp_path / "profile.hermes-launch.lock"
        if lockfile.exists():
            with open(lockfile, "a+", encoding="utf-8") as fh:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    finally:
        _kill_if_ours(pid, tmp_path)
