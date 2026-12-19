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

# Rewrite argv in place so Linux exposes the Chromium process-title shape in /proc.
_REWRITE_TITLE = textwrap.dedent("""\
    import ctypes
    with open("/proc/self/stat", encoding="ascii") as fh:
        fields = fh.read().rsplit(")", 1)[1].split()
    arg_start, arg_end = int(fields[45]), int(fields[46])
    block = ctypes.string_at(arg_start, arg_end - arg_start - 1).replace(b"\\0", b" ")
    ctypes.memmove(arg_start, block, len(block))
    """)

_STUB = textwrap.dedent("""\
    #!{python}
    import os, signal, socket, sys, time
    signal.pthread_sigmask(signal.SIG_BLOCK, {{signal.SIGTERM}})
    if os.path.exists(__file__ + ".rewrite-title"):
    {rewrite_title}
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


def _assert_rewritten_title(pid: int) -> None:
    with open(f"/proc/{pid}/cmdline", "rb") as fh:
        args = fh.read().split(b"\0")
    assert len(args) == 2 and args[0] and args[1] == b"", "the fixture did not rewrite its title"


@pytest.fixture
def local_sandbox(tmp_path, monkeypatch):
    from browser import session_sandbox as browser_session_sandbox
    from bots.desktop import runtime, sandbox_host
    from terminal_backends import streams

    stub = tmp_path / "chromium"
    stub.write_text(
        _STUB.format(python=sys.executable, rewrite_title=textwrap.indent(_REWRITE_TITLE.rstrip(), "    ")),
        encoding="utf-8",
    )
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


@pytest.mark.parametrize(
    ("rewrite_title", "correct_start"),
    [(False, True), (True, True), (True, False)],
    ids=["argv", "rewritten-title", "rewritten-title-wrong-start"],
)
def test_stop_signals_only_the_chromium_it_launched(local_sandbox, tmp_path, rewrite_title, correct_start):
    if rewrite_title:
        (tmp_path / "chromium.rewrite-title").touch()
    info = local_sandbox.create_sandbox_session("task-A")
    key = info["launcher_key"]
    env, pid, start, udd = local_sandbox._launched[key]
    try:
        if rewrite_title:
            _assert_rewritten_title(pid)
        if not correct_start:
            assert start is not None
            local_sandbox._launched[key] = (env, pid, str(int(start) + 1), udd)
        local_sandbox.stop_sandbox_browser(info)
        assert _sigterm_pending(pid) == correct_start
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


@pytest.mark.parametrize(
    ("rewrite_title", "same_profile"),
    [(False, True), (True, True), (True, False)],
    ids=["argv", "rewritten-title", "rewritten-title-other-profile"],
)
def test_start_preserves_live_local_singleton_lock_for_its_profile(local_sandbox, tmp_path, rewrite_title, same_profile):
    """Preserve a live local Chromium's lock, but not one pointing to a different profile."""
    import os
    import socket

    profile = tmp_path / "profile"
    profile.mkdir()
    holder_profile = profile if same_profile else profile.with_name("profile-other")
    holder_script = (_REWRITE_TITLE if rewrite_title else "") + "import time; print('ready', flush=True); time.sleep(120)"
    holder = subprocess.Popen(
        [sys.executable, "-c", holder_script, f"--user-data-dir={holder_profile}"],
        stdout=subprocess.PIPE, text=True,
    )
    try:
        assert holder.stdout is not None and holder.stdout.readline().strip() == "ready"
        if rewrite_title:
            _assert_rewritten_title(holder.pid)
        os.symlink(f"{socket.gethostname()}-{holder.pid}", profile / "SingletonLock")
        os.symlink("1234567890", profile / "SingletonCookie")
        os.symlink("/tmp/live-chromium/SingletonSocket", profile / "SingletonSocket")

        info = local_sandbox.create_sandbox_session("task-A")
        pid = _launched_pid(local_sandbox, info)
        try:
            for name in ("SingletonLock", "SingletonCookie", "SingletonSocket"):
                assert os.path.lexists(profile / name) == same_profile, name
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
