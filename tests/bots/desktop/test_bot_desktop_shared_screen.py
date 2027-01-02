"""Shared-screen lease authority across profiles and processes."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import queue
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from bots.desktop import lease


def _shared_lease(name: str) -> Path:
    from gateway.status import _get_lock_dir

    return _get_lock_dir() / "bot-screens" / hashlib.sha256(name.encode()).hexdigest() / "lease.json"


def test_binding_private_shared_and_idempotent(tmp_path):
    home = str(tmp_path / "profile")
    assert lease.binding(home) is None
    assert lease.lease_path(home) == Path(home) / "bot-desktop" / "lease.json"
    lease.bind_screen("vm", "one", profile_key=home)
    path = Path(home) / "bot-desktop" / "screen.json"
    assert json.loads(path.read_text()) == {"provider": "vm", "screen": "one"}
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    shared = _shared_lease("one")
    assert lease.lease_path(home) == shared
    before = path.stat().st_mtime_ns
    lease.bind_screen("vm", "one", profile_key=home)
    assert path.stat().st_mtime_ns == before
    assert lease.binding(home) == lease.ScreenBinding("vm", "one")
    lease.unbind_screen(profile_key=home)
    assert lease.binding(home) is None


def test_shared_files_and_directories_are_private(tmp_path):
    home = str(tmp_path / "home")
    lease.bind_screen("vm", "screen", profile_key=home)
    lease.acquire("human", profile_key=home)
    path = lease.lease_path(home)
    for item in (path.parent.parent, path.parent, path, path.with_suffix(".lock")):
        assert item.exists()
        assert stat.S_IMODE(item.stat().st_mode) & 0o077 == 0, item
    lease.release("human", profile_key=home)
    lease.unbind_screen(profile_key=home)
    assert lease.binding(home) is None


def test_bind_clears_private_takeover_if_shared_already_held(tmp_path):
    a, b = str(tmp_path / "a"), str(tmp_path / "b")
    lease.bind_screen("vm", "same", profile_key=b)
    lease.acquire("other", profile_key=b)
    lease.acquire("private", profile_key=a)
    lease.bind_screen("vm", "same", profile_key=a)
    assert lease.human_holds(b)
    assert lease._read(lease._path(a)).holder == lease.AGENT


def test_shared_takeover_across_profiles_and_distinct_screens(tmp_path):
    a, b, c = (str(tmp_path / p) for p in ("a", "b", "c"))
    for home in (a, b):
        lease.bind_screen("vm", "same", profile_key=home)
    lease.bind_screen("vm", "other", profile_key=c)
    assert lease.same_screen(a, b)
    assert not lease.same_screen(a, c)
    lease.acquire("human", profile_key=a)
    assert lease.human_holds(b)
    with pytest.raises(lease.HumanHasControl):
        lease.assert_agent_may_act(b)
    assert not lease.human_holds(c)
    assert lease.release("human", profile_key=b).holder == lease.AGENT


def test_host_and_admission_records(tmp_path):
    a, b = str(tmp_path / "a"), str(tmp_path / "b")
    lease.bind_screen("vm", "host", profile_key=a)
    lease.bind_screen("vm", "host", profile_key=b)
    lease.acquire("h", profile_key=a)
    assert lease.human_holds(b)
    with pytest.raises(lease.HumanHasControl):
        lease.agent_admission(b, drives_host=False)
    providerless = str(tmp_path / "providerless")
    assert lease.agent_admission(providerless, drives_host=False).epoch
    with pytest.raises(lease.HumanHasControl):
        lease.agent_admission(providerless, drives_host=True)


def test_bind_carries_private_takeover_and_refuses_leaving_held_shared(tmp_path):
    home = str(tmp_path / "home")
    lease.acquire("h", profile_key=home)
    lease.bind_screen("vm", "new", profile_key=home)
    assert lease.human_holds(home)
    assert lease._read(Path(home) / "bot-desktop" / "lease.json").holder == lease.AGENT
    with pytest.raises(RuntimeError, match="hand control back first"):
        lease.bind_screen("vm", "elsewhere", profile_key=home)
    assert lease.binding(home) == lease.ScreenBinding("vm", "new")
    lease.release("h", profile_key=home)
    lease.bind_screen("vm", "elsewhere", profile_key=home)


def test_unknown_binding_fails_closed_and_can_be_repaired(tmp_path):
    home = str(tmp_path / "home")
    path = Path(home) / "bot-desktop" / "screen.json"
    path.parent.mkdir(parents=True)
    path.write_text("{bad")
    assert lease.get(home).viewer_id == "unreadable-screen"
    assert lease.lease_path(home) == lease._path(home)
    with pytest.raises(RuntimeError):
        lease.acquire("h", profile_key=home)
    with pytest.raises(RuntimeError):
        lease.release(profile_key=home)
    assert not lease.same_screen(home, str(tmp_path / "other"))
    lease.bind_screen("vm", "fixed", profile_key=home)
    assert lease.binding(home) == lease.ScreenBinding("vm", "fixed")


def test_unreadable_shared_record_fails_closed(tmp_path):
    home = str(tmp_path / "home")
    lease.bind_screen("vm", "screen", profile_key=home)
    path = lease.lease_path(home)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("bad")
    assert lease.get(home).holder == lease.HUMAN
    with pytest.raises(lease.HumanHasControl):
        lease.assert_agent_may_act(home)


def test_on_change_uses_profile_key(tmp_path):
    home, seen = str(tmp_path / "home"), []
    off = lease.on_change(lambda key, current: seen.append((key, current.holder)))
    try:
        lease.bind_screen("vm", "screen", profile_key=home)
        assert seen and seen[-1][1] == lease.AGENT
    finally:
        off()


def test_real_process_observes_shared_takeover(tmp_path):
    home = str(tmp_path / "home")
    lease.bind_screen("vm", "screen", profile_key=home)
    lease.acquire("human", profile_key=home)
    code = "from bots.desktop import lease; import sys; print(lease.human_holds(sys.argv[1]))"
    env = {**os.environ, "HERMES_HOME": home}
    result = subprocess.run([sys.executable, "-c", code, home], env=env,
                            capture_output=True, text=True, timeout=30, check=False)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "True"


def test_concurrent_bind_and_acquire_never_admits_agent(tmp_path):
    home = str(tmp_path / "home")
    lease.bind_screen("vm", "one", profile_key=home)
    barrier = threading.Barrier(2)
    errors = []

    def bind():
        barrier.wait()
        try:
            lease.bind_screen("vm", "two", profile_key=home)
        except RuntimeError as exc:
            errors.append(exc)

    def take():
        barrier.wait()
        lease.acquire("human", profile_key=home)

    t1, t2 = threading.Thread(target=bind), threading.Thread(target=take)
    t1.start(); t2.start(); t1.join(10); t2.join(10)
    assert not t1.is_alive() and not t2.is_alive()
    assert len(errors) <= 1
    assert lease.human_holds(home)


def test_get_retries_when_binding_changes_during_carry(tmp_path, monkeypatch):
    home = str(tmp_path / "home")
    lease.acquire("human", profile_key=home)
    read_binding = lease.binding
    changed = False

    def hooked(profile_key=None):
        nonlocal changed
        result = read_binding(profile_key)
        if not changed:
            changed = True
            lease.bind_screen("vm", "screen", profile_key=home)
        return result

    monkeypatch.setattr(lease, "binding", hooked)
    assert lease.get(home).holder == lease.HUMAN


def test_agent_admission_retries_when_binding_changes_during_carry(tmp_path, monkeypatch):
    home = str(tmp_path / "home")
    lease.acquire("human", profile_key=home)
    read_binding = lease.binding
    changed = False

    def hooked(profile_key=None):
        nonlocal changed
        result = read_binding(profile_key)
        if not changed:
            changed = True
            lease.bind_screen("vm", "screen", profile_key=home)
        return result

    monkeypatch.setattr(lease, "binding", hooked)
    with pytest.raises(lease.HumanHasControl):
        lease.agent_admission(home, drives_host=False)


@pytest.mark.parametrize("crash_at", ["shared", "binding", "private"])
def test_carry_crashes_remain_human_held_until_one_handback(tmp_path, monkeypatch, crash_at):
    home = str(tmp_path / "home")
    lease.acquire("human", profile_key=home)
    write_record = lease._write
    write_binding = lease._write_binding
    crashed = False

    def crash_record(path, value):
        nonlocal crashed
        if crash_at == "shared" and path == lease._shared_path("screen") and not crashed:
            write_record(path, value)
            crashed = True
            raise SystemExit("simulated crash")
        if crash_at == "private" and path == lease._path(home) and not crashed:
            write_record(path, value)
            crashed = True
            raise SystemExit("simulated crash")
        write_record(path, value)

    def crash_binding(profile_key, value):
        nonlocal crashed
        write_binding(profile_key, value)
        if crash_at == "binding" and not crashed:
            crashed = True
            raise SystemExit("simulated crash")

    monkeypatch.setattr(lease, "_write", crash_record)
    monkeypatch.setattr(lease, "_write_binding", crash_binding)
    with pytest.raises(SystemExit, match="simulated crash"):
        lease.bind_screen("vm", "screen", profile_key=home)
    monkeypatch.setattr(lease, "_write", write_record)
    monkeypatch.setattr(lease, "_write_binding", write_binding)
    lease.bind_screen("vm", "screen", profile_key=home)
    assert lease.get(home).holder == lease.HUMAN
    assert lease.release("human", profile_key=home).holder == lease.AGENT
    assert lease.agent_admission(home, drives_host=False)


def test_release_unless_human_refuses_legacy_private_takeover(tmp_path):
    home = str(tmp_path / "home")
    lease.bind_screen("vm", "screen", profile_key=home)
    lease._write(lease._path(home), lease.Lease(holder=lease.HUMAN, viewer_id="old"))
    refused = lease.release(profile_key=home, unless_human=True)
    assert refused.holder == lease.HUMAN
    with pytest.raises(lease.HumanHasControl):
        lease.agent_admission(home, drives_host=False)


def test_legacy_private_takeover_is_cleared_by_handback(tmp_path):
    home = str(tmp_path / "home")
    lease.bind_screen("vm", "screen", profile_key=home)
    lease._write(lease._path(home), lease.Lease(holder=lease.HUMAN, viewer_id="old"))
    with pytest.raises(lease.HumanHasControl):
        lease.agent_admission(home, drives_host=False)
    lease.acquire("new", profile_key=home)
    assert lease.release("new", profile_key=home).holder == lease.AGENT
    assert lease.agent_admission(home, drives_host=False)


def _legacy_takeover(home: str, viewer: str = "old") -> None:
    """A takeover an older Hermes process wrote to the private record of a profile on a shared screen."""
    lease._write(lease._path(home), lease.Lease(holder=lease.HUMAN, viewer_id=viewer, epoch=7))


def test_admission_without_a_screen_plugin_creates_nothing(tmp_path):
    home = tmp_path / "plain"
    home.mkdir()
    before = sorted(tmp_path.rglob("*"))
    assert lease.agent_admission(str(home), drives_host=True).epoch
    assert not lease.human_holds(str(home))
    assert lease.assert_agent_may_act(str(home)).holder == lease.AGENT
    assert not lease.viewer_may_send_input("v", profile_key=str(home))
    assert sorted(tmp_path.rglob("*")) == before


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory modes")
def test_admission_works_on_a_read_only_home_and_lock_folder(tmp_path):
    from gateway.status import _get_lock_dir

    home, locks = tmp_path / "ro", _get_lock_dir()
    home.mkdir()
    locks.mkdir(parents=True, exist_ok=True)
    home.chmod(0o500)
    locks.chmod(0o500)
    try:
        assert lease.agent_admission(str(home), drives_host=True).epoch
        assert not lease.human_holds(str(home))
    finally:
        home.chmod(0o700)
        locks.chmod(0o700)


@pytest.mark.parametrize("kwargs", [{"viewer_id": "stranger"}, {"epoch": 99},
                                    {"viewer_id": "old", "epoch": 99}, {"unless_human": True}])
def test_release_that_is_not_entitled_keeps_a_private_takeover(tmp_path, kwargs):
    home = str(tmp_path / "home")
    lease.bind_screen("vm", "screen", profile_key=home)
    _legacy_takeover(home)
    assert lease.release(profile_key=home, **kwargs).holder == lease.HUMAN
    assert lease._read(lease._path(home)).holder == lease.HUMAN
    with pytest.raises(lease.HumanHasControl):
        lease.agent_admission(home, drives_host=False)


@pytest.mark.parametrize("shared_holder, kwargs", [
    (None, {}),                                    # (b) shared already the agent's, bare release
    (None, {"viewer_id": "old"}),                  # (b) the private takeover's own viewer
    ("new", {}),                                   # (a) this call moves the shared record
    ("new", {"viewer_id": "new"}),
    ("new", {"epoch": 1}),
])
def test_entitled_release_clears_a_private_takeover(tmp_path, shared_holder, kwargs):
    home = str(tmp_path / "home")
    lease.bind_screen("vm", "screen", profile_key=home)
    if shared_holder:
        lease.acquire(shared_holder, profile_key=home)
    _legacy_takeover(home)
    assert lease.release(profile_key=home, **kwargs).holder == lease.AGENT
    assert lease._read(lease._path(home)).holder == lease.AGENT
    assert lease.agent_admission(home, drives_host=False)


def test_release_by_a_stranger_leaves_both_records_when_shared_is_held(tmp_path):
    home = str(tmp_path / "home")
    lease.bind_screen("vm", "screen", profile_key=home)
    lease.acquire("new", profile_key=home)
    _legacy_takeover(home)
    assert lease.release("stranger", profile_key=home).holder == lease.HUMAN
    assert lease._read(lease._path(home)).holder == lease.HUMAN
    assert lease._read(lease._shared_path("screen")).viewer_id == "new"


def test_a_private_takeover_on_a_shared_screen_is_visible_to_every_reader(tmp_path):
    home = str(tmp_path / "home")
    lease.bind_screen("vm", "screen", profile_key=home)
    _legacy_takeover(home)
    assert lease.get(home).holder == lease.HUMAN
    assert lease.viewer_may_send_input("old", profile_key=home)
    with pytest.raises(lease.HumanHasControl):
        lease.assert_agent_may_act(home)


def test_bind_with_an_unchanged_binding_carries_a_private_takeover(tmp_path):
    home = str(tmp_path / "home")
    lease.bind_screen("vm", "screen", profile_key=home)
    _legacy_takeover(home)
    lease.bind_screen("vm", "screen", profile_key=home)
    shared = lease._read(lease._shared_path("screen"))
    assert (shared.holder, shared.viewer_id) == (lease.HUMAN, "old")
    assert lease._read(lease._path(home)).holder == lease.AGENT


def test_admission_reads_the_private_record_before_the_shared_one(tmp_path, monkeypatch):
    # A healing carry landing between the two reads must not turn into an admission. The nested bind can take
    # its locks inside the hook because admission itself takes none (see the read-only test).
    home = str(tmp_path / "home")
    lease.bind_screen("vm", "screen", profile_key=home)
    _legacy_takeover(home)
    real, seen = lease._read, []

    def carry_after_first_read(path):
        value = real(path)
        if not seen:
            seen.append(path)
            lease.bind_screen("vm", "screen", profile_key=home)
        return value

    monkeypatch.setattr(lease, "_read", carry_after_first_read)
    with pytest.raises(lease.HumanHasControl):
        lease.agent_admission(home, drives_host=False)
    assert seen == [lease._path(home)]
    assert real(lease._shared_path("screen")).holder == lease.HUMAN


def test_a_private_lease_works_without_file_locks(tmp_path, monkeypatch):
    home = str(tmp_path / "home")
    monkeypatch.setattr(lease, "_FILE_LOCKS", False)
    lease.bind_screen("vm", None, profile_key=home)
    lease.acquire("h", profile_key=home)
    with pytest.raises(lease.HumanHasControl):
        lease.agent_admission(home, drives_host=False)
    assert lease.release("h", profile_key=home).holder == lease.AGENT
    assert lease.agent_admission(home, drives_host=False)


def test_a_shared_screen_is_refused_where_files_cannot_be_locked(tmp_path, monkeypatch):
    """One takeover for several processes needs the lock, so without it the binding is refused, even one
    already on disk, instead of being coordinated by luck."""
    home = str(tmp_path / "home")
    lease.bind_screen("vm", "screen", profile_key=home)
    monkeypatch.setattr(lease, "_FILE_LOCKS", False)
    for screen in ("screen", "other", lease.HOST_SCREEN):
        with pytest.raises(RuntimeError, match="no file locks"):
            lease.bind_screen("vm", screen, profile_key=home)
    assert lease.binding(home) == lease.ScreenBinding("vm", "screen")


_TAKEOVERS = 40


def _takeover_worker(home: str, worker: int, ready) -> None:
    lease.bind_screen("vm", "contended", profile_key=home)
    ready.wait(30)
    for i in range(_TAKEOVERS):
        lease.acquire(f"{worker}-{i}", profile_key=home)


def test_competing_processes_lose_no_takeover(tmp_path):
    """Every takeover by a new viewer raises the shared epoch by one, so a write lost between processes (or a
    clash on the temporary file) shows as a wrong total or a failed worker. Runs on every platform: the lock
    is fcntl's on POSIX and msvcrt's on Windows."""
    import multiprocessing

    context = multiprocessing.get_context("spawn")
    workers = 4
    ready = context.Barrier(workers)
    processes = [context.Process(target=_takeover_worker, args=(str(tmp_path / f"p{n}"), n, ready))
                 for n in range(workers)]
    for process in processes:
        process.start()
    for process in processes:
        process.join(60)
        assert process.exitcode == 0
    assert lease._read(_shared_lease("contended")).epoch == workers * _TAKEOVERS


def test_same_screen_normalizes_symlinked_homes(tmp_path):
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "link"
    link.symlink_to(real)
    lease.bind_screen("vm", "screen", profile_key=str(real))
    assert lease.same_screen(str(link), str(real))


def _hold_check(holder: str, viewer: str, other: str) -> str:
    """Admit ``other`` while ``viewer`` holds ``holder``'s screen. Control is last-writer-wins, so another
    profile may take over and hand back meanwhile: only the same hold before and after is a fault."""
    before = lease.get(holder)
    try:
        lease.agent_admission(other, drives_host=False)
    except lease.HumanHasControl:
        return "refused"
    in_force = before.holder == lease.HUMAN and before.viewer_id == viewer and lease.get(holder) == before
    return "fault" if in_force else "ignored"


def _stress_lease_worker(home: str, profile_id: str, stop_at: float, results) -> None:
    twin, i, refused = home + "-twin", 0, 0  # twin: a second profile on the same screen as `home`
    while time.monotonic() < stop_at:
        screen = f"stress-{i % 2}"
        try:
            lease.bind_screen("vm", screen, profile_key=home)
            lease.bind_screen("vm", screen, profile_key=twin)
            viewer = f"{profile_id}-{i}"
            lease.acquire(viewer, profile_key=home)
            for other in (home, twin):
                outcome = _hold_check(home, viewer, other)
                refused += outcome == "refused"
                if outcome == "fault":
                    results.put(f"{other} admitted inside {viewer}'s hold")
            lease.release(viewer, profile_key=home)
            with contextlib.suppress(lease.HumanHasControl):
                lease.agent_admission(home, drives_host=False)
        except RuntimeError as exc:
            if "hand control back first" not in str(exc):
                results.put(str(exc))
        i += 1
    results.put(refused)  # a queue's feeder blocks the exit once its pipe fills, so the counts go in once


def test_process_stress_bind_acquire_release_and_admission(tmp_path):
    import multiprocessing

    context = multiprocessing.get_context("spawn")
    results = context.Queue()
    stop_at = time.monotonic() + 2
    homes = [str(tmp_path / "a"), str(tmp_path / "b")]
    processes = [context.Process(target=_stress_lease_worker,
                                 args=(home, str(index), stop_at, results))
                 for index, home in enumerate(homes)]
    for process in processes:
        process.start()
    for process in processes:
        process.join(10)
        assert not process.is_alive(), "worker deadlocked"
        assert process.exitcode == 0
    reported = []
    while True:
        try:
            reported.append(results.get_nowait())
        except queue.Empty:
            break
    faults = [item for item in reported if isinstance(item, str)]
    assert not faults
    assert sum(item for item in reported if isinstance(item, int)) > 0, "no refusal was ever checked"


def test_hold_check_only_counts_a_hold_that_stayed_in_force(tmp_path, monkeypatch):
    home = str(tmp_path / "home")
    lease.bind_screen("vm", "screen", profile_key=home)
    lease.acquire("a", profile_key=home)
    real = lease.agent_admission

    def taken_over_and_handed_back(*args, **kwargs):
        lease.acquire("b", profile_key=home)
        lease.release("b", profile_key=home)
        return lease.Admission(())

    monkeypatch.setattr(lease, "agent_admission", taken_over_and_handed_back)
    assert _hold_check(home, "a", home) == "ignored"
    lease.acquire("a", profile_key=home)
    monkeypatch.setattr(lease, "agent_admission", lambda *args, **kwargs: lease.Admission(()))
    assert _hold_check(home, "a", home) == "fault"
    monkeypatch.setattr(lease, "agent_admission", real)
    assert _hold_check(home, "a", home) == "refused"


@pytest.mark.parametrize("screen", ["host", "vm:one"])
def test_profiles_bound_to_same_named_screen_share_control(tmp_path, screen):
    a, b = str(tmp_path / "a"), str(tmp_path / "b")
    provider, name = ("host", "host") if screen == "host" else ("vm", "one")
    lease.bind_screen(provider, name, profile_key=a)
    lease.bind_screen(provider, name, profile_key=b)
    lease.acquire("h", profile_key=a)
    assert lease.human_holds(b)


@pytest.mark.parametrize("screen", ["one", None])
def test_an_unchanged_bind_takes_no_lock(tmp_path, monkeypatch, screen):
    home = str(tmp_path / "profile")
    lease.bind_screen("vm", screen, profile_key=home)

    def no_lock(*args, **kwargs):
        raise AssertionError("an unchanged bind took a lock")

    monkeypatch.setattr(lease, "_locked", no_lock)
    lease.bind_screen("vm", screen, profile_key=home)
    if screen is None:  # a private takeover is the screen's own record, not something to carry
        monkeypatch.undo()
        lease.acquire("h", profile_key=home)
        monkeypatch.setattr(lease, "_locked", no_lock)
        lease.bind_screen("vm", screen, profile_key=home)


def test_an_unchanged_bind_still_locks_to_carry_a_private_takeover(tmp_path, monkeypatch):
    """The unlocked comparison must not return while a private takeover waits to be carried."""
    home = str(tmp_path / "profile")
    lease.bind_screen("vm", "one", profile_key=home)
    lease._write(lease._path(home), lease.Lease(holder=lease.HUMAN, viewer_id="old", epoch=7))
    taken = []
    real = lease._locked
    monkeypatch.setattr(lease, "_locked", lambda path: taken.append(path) or real(path))
    lease.bind_screen("vm", "one", profile_key=home)
    assert taken and lease._read(_shared_lease("one")).holder == lease.HUMAN
    assert lease._read(lease._path(home)).holder == lease.AGENT


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory modes")
def test_an_unchanged_bind_works_on_a_read_only_home(tmp_path):
    home = tmp_path / "profile"
    lease.bind_screen("vm", "one", profile_key=str(home))
    for folder in (home / "bot-desktop", home):
        folder.chmod(0o500)
    try:
        lease.bind_screen("vm", "one", profile_key=str(home))
    finally:
        for folder in (home, home / "bot-desktop"):
            folder.chmod(0o700)
