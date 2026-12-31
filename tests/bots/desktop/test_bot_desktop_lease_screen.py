"""The control lease outlives the screen it was taken on: a new screen starts with the agent in control only when
the old takeover provably belongs to a screen that is gone. Every unclear case keeps the person in control."""

from __future__ import annotations

import contextlib
import errno
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import psutil
import pytest

from agent.deadline import poll_until
from bots.desktop import lease, runtime
from tests.bot_desktop_lease import reset_lease

# Stands in for launcher.sh: a child plays the X server (the lock names it) and outlives a killed launcher.
_LAUNCHER = """#!/usr/bin/env bash
sleep 60 &
echo $! > "$HERMES_BD_XLOCK_DIR/.X${HERMES_BD_DISPLAY_NUM}-lock"
: > "$HERMES_BD_SOCKET"
printf 'DISPLAY=:%s\\n' "$HERMES_BD_DISPLAY_NUM" > "$HERMES_BD_ENV_FILE"
wait
"""

pytestmark = [pytest.mark.platforms("linux"), pytest.mark.live_system_guard_bypass]  # real launcher groups are signalled


@pytest.fixture(autouse=True)
def screens(tmp_path, monkeypatch):
    reset_lease()
    locks = tmp_path / "xlocks"
    locks.mkdir()
    (tmp_path / "launcher.sh").write_text(_LAUNCHER, encoding="utf-8")
    monkeypatch.setattr(runtime, "_LAUNCHER", tmp_path / "launcher.sh")
    monkeypatch.setattr(runtime, "_X_LOCK_DIR", locks)
    monkeypatch.setattr(runtime, "_X_UNIX_TABLE", tmp_path / "unix")
    monkeypatch.setattr(runtime, "_ALLOC_LOCK", tmp_path / "alloc.lock")
    monkeypatch.setattr(runtime, "missing_binaries", list)
    monkeypatch.setattr(runtime, "geometry", lambda: "800x600")
    monkeypatch.setenv("HERMES_BD_XLOCK_DIR", str(locks))
    yield
    with contextlib.suppress(Exception):
        runtime.stop()
    for lock in locks.glob(".X*-lock"):
        with contextlib.suppress(OSError, ValueError):
            os.kill(int(lock.read_text(encoding="utf-8-sig")), 9)
    reset_lease()


def _take_over(viewer: str) -> lease.Lease:
    """What ``display.lease.acquire`` does."""
    return lease.acquire(viewer, screen=runtime.screen_instance())


def _rewrite(**changes) -> None:
    path = lease._path(None)
    path.write_text(json.dumps({**json.loads(path.read_text(encoding="utf-8")), **changes}), encoding="utf-8")


def test_a_takeover_ends_with_the_screen_it_was_made_on_and_never_before():
    runtime.start(wait_seconds=10)
    held = _take_over("ana")
    runtime.start(wait_seconds=10)  # a restarted gateway finds the same screen up
    assert lease.get() == held, "the screen is the same one: the person keeps control"

    runtime.stop()
    runtime.start(wait_seconds=10)
    assert lease.assert_agent_may_act().epoch > held.epoch, "the screen ana controlled is gone"

    second = _take_over("ben")
    runtime.start(wait_seconds=10)
    assert lease.get() == second, "a takeover on the new screen is as good as the first one was"


def test_an_agent_lease_from_before_the_screen_is_dated_to_it_without_voiding_the_running_action():
    lease.acquire("ana")
    epoch = lease.release("ana").epoch
    _rewrite(since=1.0)
    before = time.time()
    runtime.start(wait_seconds=10)
    now = lease.get()
    assert now.since >= before, "the record no longer predates the screen it is about"
    assert now.epoch == epoch, "the tool call that started the screen was admitted under this epoch"


@pytest.mark.parametrize("case", ["taken while no screen ran", "unreadable record", "the old server was still alive"])
def test_an_unclear_takeover_stays_with_the_person(case):
    if case == "taken while no screen ran":
        _take_over("ana")
    elif case == "unreadable record":
        _take_over("ana")
        lease._path(None).write_text("{", encoding="utf-8")
    else:
        launcher = runtime.start(wait_seconds=10).pid
        _take_over("ana")
        os.kill(launcher, signal.SIGKILL)  # windows-footgun: ok — Linux-only test
        deadline = time.monotonic() + 10
        while runtime.is_running() and time.monotonic() < deadline:
            time.sleep(0.05)
    assert runtime.start(wait_seconds=10).running
    with pytest.raises(lease.HumanHasControl):
        lease.assert_agent_may_act()


def _boot_id() -> str:
    return Path("/proc/sys/kernel/random/boot_id").read_text(encoding="utf-8-sig").strip()


def _kill_screen() -> None:
    """Every process of the screen at once, nothing tidied up: what a container restart does."""
    launcher = runtime._launcher_pid()
    server = psutil.Process(launcher).children(recursive=True)
    os.killpg(launcher, signal.SIGKILL)  # windows-footgun: ok — Linux-only test
    with contextlib.suppress(ChildProcessError):
        os.waitpid(launcher, 0)  # windows-footgun: ok — Linux-only test
    # A server still on its way out counts as alive, and keeps its person.
    assert poll_until(lambda: not any(map(_alive, server)), 10.0, 0.05)


def _alive(process: psutil.Process) -> bool:
    try:
        return process.status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


def test_a_screen_in_another_container_keeps_its_person_and_its_files():
    """Two containers on one profile volume: the other one's processes do not show here, its lock does."""
    sd = runtime.state_dir()
    sd.mkdir(parents=True, exist_ok=True)
    elsewhere = f"{_boot_id()} 999999999 1.0"  # no such process in this PID namespace
    files = {"launcher.pid": "999999999 1.0", "env": "DISPLAY=:20\n", "rfb.sock": "theirs", "display": "20",
             "Xauthority": "theirs", "launcher.log": "theirs"}
    for name, text in files.items():
        (sd / name).write_text(text, encoding="utf-8")
    server = subprocess.Popen(
        [sys.executable, "-c", "import fcntl,sys,time; f=open(sys.argv[1],'w'); f.write(sys.argv[2]); f.flush(); "
         "fcntl.flock(f, fcntl.LOCK_EX); print('up', flush=True); time.sleep(120)", str(sd / "screen.lock"), elsewhere],
        stdout=subprocess.PIPE, stdin=subprocess.DEVNULL)
    try:
        assert server.stdout.readline() == b"up\n"
        held = lease.acquire("ana", screen=elsewhere)
        with pytest.raises(RuntimeError, match="already running somewhere else"):
            runtime.start(wait_seconds=10)
        assert lease.get() == held
        assert {name: (sd / name).read_text(encoding="utf-8") for name in files} == files
    finally:
        server.kill()
        server.wait()
        server.stdout.close()

    assert runtime.start(wait_seconds=10).running, "that container is gone: its screen can be replaced"
    assert not lease.human_holds()


def test_a_takeover_ends_when_the_container_of_its_screen_restarted():
    runtime.start(wait_seconds=10)
    _take_over("ana")
    _kill_screen()
    assert runtime.start(wait_seconds=10).running
    assert not lease.human_holds()


@pytest.mark.parametrize(("fstype", "kept"), [("ext4", False), ("nfs4", True)])
def test_after_a_reboot_only_a_disk_of_this_machine_proves_the_old_screen_gone(monkeypatch, fstype, kept):
    """On a network volume the lock may be held on another machine, where this one cannot see it."""
    runtime.start(wait_seconds=10)
    _take_over("ana")
    _kill_screen()
    before = "0b8e7a52-aaaa-bbbb-cccc-000000000000 7 1.0"
    (runtime.state_dir() / "screen.lock").write_text(before, encoding="utf-8")
    _rewrite(screen=before, since=1.0)
    monkeypatch.setattr(psutil, "disk_partitions", lambda all: [SimpleNamespace(mountpoint="/", fstype=fstype)])
    assert runtime.start(wait_seconds=10).running
    assert lease.human_holds() is kept


def test_a_file_system_without_locks_still_starts_and_keeps_the_person(monkeypatch):
    import fcntl

    runtime.start(wait_seconds=10)
    _take_over("ana")
    _kill_screen()
    real = fcntl.flock

    def _unsupported(fd, op):
        if op & fcntl.LOCK_NB:
            raise OSError(errno.ENOLCK, "No locks available")
        return real(fd, op)

    monkeypatch.setattr(fcntl, "flock", _unsupported)
    assert runtime.start(wait_seconds=10).running
    assert lease.human_holds()


def test_a_sandbox_screen_is_proven_gone_only_by_its_own_sandbox():
    from bots.desktop import sandbox_host

    held = lease.acquire("ana", screen=sandbox_host.screen_name({"container": "one"}))
    assert lease.screen_replaced(sandbox_host.screen_name({"container": "two"})) == held
    assert lease.screen_replaced(sandbox_host.screen_name({"backend": "SSHEnvironment"})) == held
    assert lease.screen_replaced(sandbox_host.screen_name({"container": "one"})).holder == lease.AGENT


def test_a_takeover_recorded_by_an_older_hermes_ends_only_with_a_reboot():
    import psutil

    _take_over("ana")
    _rewrite(since=psutil.boot_time() + 1)
    runtime.start(wait_seconds=10)
    assert lease.human_holds(), "same boot, no recorded screen: nothing proves the old one is gone"

    runtime.stop()
    _rewrite(since=psutil.boot_time() - 60)
    runtime.start(wait_seconds=10)
    assert not lease.human_holds()


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    """A sandbox whose commands run here, for real; ``sandbox.fail`` answers instead of them, as a daemon that is down."""
    from bots.desktop import sandbox_host

    rdir = tmp_path / "hermes-bot-desktop" / "default"
    rdir.mkdir(parents=True)
    box = SimpleNamespace(dir=rdir, fail=None, env=SimpleNamespace(_container_id="one"), host=sandbox_host)

    def _run_in(env, argv, **kw):
        if box.fail is not None:
            return subprocess.CompletedProcess(argv, box.fail, b"", b"Error response from daemon")
        return subprocess.run(argv, capture_output=True, stdin=subprocess.DEVNULL, timeout=30, check=False)

    monkeypatch.setattr(sandbox_host, "_remote_dir", lambda env, profile: str(rdir))
    monkeypatch.setattr(sandbox_host, "_user_for", lambda env: None)
    monkeypatch.setattr(sandbox_host.streams, "run_in", _run_in)
    return box


@contextlib.contextmanager
def _server_in(sandbox):
    server = subprocess.Popen(["bash", "-c", "sleep 60; :", f"{sandbox.dir}/rfb.sock"], stdin=subprocess.DEVNULL)
    try:
        yield server
    finally:
        server.kill()
        server.wait()


def test_a_sandbox_with_nothing_left_of_the_old_screen_is_told_from_one_that_has_something(sandbox, tmp_path, monkeypatch):
    """``sandbox_host.start`` hands control to the agent only when ``stop`` found nothing alive. Its search for
    leftovers must not find itself, or every takeover would look like one on a screen that is still there. It
    needs no ``pgrep``: an image without it would hide a live server."""
    tools = tmp_path / "tools"
    tools.mkdir()
    for name in ("bash", "cat", "grep", "rm", "sleep"):
        (tools / name).symlink_to(f"/usr/bin/{name}")
    monkeypatch.setenv("PATH", str(tools))
    assert sandbox.host.stop(sandbox.env, "default") is False
    with _server_in(sandbox):
        assert sandbox.host.stop(sandbox.env, "default") is True


@pytest.mark.parametrize("code", [1, 255])
def test_a_sandbox_that_cannot_be_asked_keeps_the_person_and_the_screen(sandbox, code):
    """``docker exec`` also exits 1 for its own errors: only an answer from inside the sandbox is one."""
    marker = sandbox.host._marker()
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps({"container": "one"}), encoding="utf-8")
    held = lease.acquire("ana", screen=sandbox.host.screen_name({"container": "one"}))
    with _server_in(sandbox) as server:
        sandbox.fail = code
        with pytest.raises(RuntimeError, match="could not be checked"):
            sandbox.host.start(sandbox.env, "default", geometry="800x600", on_new_screen=runtime._hand_new_screen_to_agent)
        assert server.poll() is None
    assert lease.get() == held
    assert marker.exists(), "the next takeover still has to name this sandbox"


def test_a_reboot_of_this_machine_proves_nothing_about_a_sandbox_screen():
    held = lease.acquire("ana", screen="sandbox:one")
    assert lease.screen_replaced(None, booted=time.time() + 60) == held


def test_taking_over_a_sandbox_screen_asks_the_sandbox_nothing_and_a_retry_keeps_the_record(sandbox, monkeypatch):
    marker = sandbox.host._marker()
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps({"container": "one"}), encoding="utf-8")

    def _asked():
        raise AssertionError("the agent stays in control for as long as this takes")

    monkeypatch.setattr(runtime, "is_running", _asked)
    held = _take_over("ana")
    assert held.screen == "sandbox:one"
    assert lease.acquire("ana", screen=None) == held
