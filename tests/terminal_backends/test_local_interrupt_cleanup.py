"""Regression tests for _wait_for_process subprocess cleanup on exception exit.

When the poll loop exits via KeyboardInterrupt or SystemExit (SIGTERM via
cli.py signal handler, SIGINT on the main thread in non-interactive -q mode,
or explicit sys.exit from some caller), the child subprocess must be killed
before the exception propagates — otherwise the local backend's use of
os.setsid leaves an orphan with PPID=1.

The live repro that motivated this: hermes chat -q ... 'sleep 300', SIGTERM
to the python process, sleep 300 survived with PPID=1 for the full 300 s
because _wait_for_process never got to call _kill_process before python
died.  See commit message for full context.
"""
import contextlib
import json
import os
import signal
import subprocess
import threading
import time
from types import SimpleNamespace

import pytest

from session_rules.tool_outcomes import is_unfinished_tool_result
from terminal_backends import local as local_mod
from terminal_backends.local import LocalEnvironment


@pytest.fixture(autouse=True)
def _isolate_hermes_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "logs").mkdir(exist_ok=True)


def _pgid_still_alive(pgid: int) -> bool:
    """Return True if any process in the given process group is still alive."""
    try:
        os.killpg(pgid, 0)  # signal 0 = existence check
        return True
    except ProcessLookupError:
        return False


def _process_group_snapshot(pgid: int) -> str:
    """Return a process-table snapshot for diagnostics."""
    return subprocess.run(
        ["ps", "-o", "pid,ppid,pgid,stat,cmd", "-g", str(pgid)],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()


def _wait_for_pgid_exit(pgid: int, timeout: float = 60.0) -> bool:
    """Wait for a process group to disappear under loaded CI hosts.

    The cleanup chain is: SIGTERM → 3s TimeoutStopSec → SIGKILL → reap.
    Under heavy parallel-test load (40 workers, 6-shard CI), the full
    sequence can exceed 10s. Default timeout is generous to avoid CI
    flakes; in practice the wait returns in <1s on quiet hosts.
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _pgid_still_alive(pgid):
            return True
        time.sleep(0.1)
    return not _pgid_still_alive(pgid)


@pytest.mark.platforms("linux")
def test_kill_process_uses_cached_pgid_if_wrapper_already_exited(monkeypatch):
    """If the shell wrapper exits before cleanup, still kill its process group.

    Without the cached pgid fallback, ``os.getpgid(proc.pid)`` raises for the
    dead wrapper and cleanup falls back to ``proc.kill()``, which cannot reach
    orphaned grandchildren still running in the original process group.
    """
    env = object.__new__(LocalEnvironment)
    proc = SimpleNamespace(
        pid=12345,
        _hermes_pgid=67890,
        poll=lambda: 0,
        kill=lambda: None,
    )
    killpg_calls = []

    def fake_getpgid(_pid):
        raise ProcessLookupError

    def fake_killpg(pgid, sig):
        killpg_calls.append((pgid, sig))
        if sig == 0:
            raise ProcessLookupError

    monkeypatch.setattr(os, "getpgid", fake_getpgid)
    monkeypatch.setattr(os, "killpg", fake_killpg)

    env._kill_process(proc)

    assert killpg_calls == [(67890, signal.SIGTERM), (67890, 0)]


@pytest.mark.platforms("linux")
def test_wait_for_process_kills_subprocess_on_keyboardinterrupt():
    """When KeyboardInterrupt arrives mid-poll, the subprocess group must be
    killed before the exception is re-raised."""
    env = LocalEnvironment(cwd="/tmp")
    try:
        result_holder = {}

        # Drive execute() on a separate thread so we can SIGNAL-interrupt it
        # via a thread-targeted exception without killing our test process.
        def worker():
            # Spawn a subprocess that will definitely be alive long enough
            # to observe the cleanup, via env.execute(...) — the normal path
            # that goes through _wait_for_process.
            try:
                result_holder["result"] = env.execute("sleep 30", timeout=60)
            except BaseException as e:
                result_holder["exception"] = type(e).__name__

        t = threading.Thread(target=worker, daemon=True)
        t.start()
        # Wait until the subprocess actually exists.  LocalEnvironment.execute
        # does init_session() (one spawn) before the real command, so we need
        # to wait until a sleep 30 is visible.  Use pgrep-style lookup via
        # /proc to find the bash process running our sleep.
        deadline = time.monotonic() + 20.0  # generous: init_session + spawn dilate under CI load
        target_pid = None
        while time.monotonic() < deadline:
            # Walk our children and grand-children to find one running 'sleep 30'
            try:
                import psutil  # optional — fall back if absent
                for p in psutil.Process(os.getpid()).children(recursive=True):
                    try:
                        if "sleep 30" in " ".join(p.cmdline()):
                            target_pid = p.pid
                            break
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        continue
            except ImportError:
                # Fall back to ps
                ps = subprocess.run(
                    ["ps", "-eo", "pid,ppid,pgid,cmd"], capture_output=True, text=True,
                    check=False,
                )
                for line in ps.stdout.splitlines():
                    if "sleep 30" in line and "grep" not in line:
                        parts = line.split()
                        if parts and parts[0].isdigit():
                            target_pid = int(parts[0])
                            break
            if target_pid:
                break
            time.sleep(0.1)

        assert target_pid is not None, (
            "test setup: couldn't find 'sleep 30' subprocess after 5 s"
        )
        pgid = os.getpgid(target_pid)
        assert _pgid_still_alive(pgid), "sanity: subprocess should be alive"

        # Now inject a KeyboardInterrupt into the worker thread the same
        # way CPython's signal machinery would.  We use ctypes.PyThreadState_SetAsyncExc
        # which is how signal delivery to non-main threads is simulated.
        import ctypes
        # py-thread-state exception targets need the ident, not the Thread
        tid = t.ident
        assert tid is not None
        # Fire KeyboardInterrupt into the worker thread
        ret = ctypes.pythonapi.PyThreadState_SetAsyncExc(
            ctypes.c_ulong(tid), ctypes.py_object(KeyboardInterrupt),
        )
        assert ret == 1, f"SetAsyncExc returned {ret}, expected 1"

        # Give the worker a moment to: hit the exception at the next poll,
        # run the except-block cleanup (_kill_process), and exit.  Under
        # heavy load the SIGTERM → 3s wait → SIGKILL chain can take longer
        # than 5s before the worker's join() returns; bumped to 15s.
        t.join(timeout=30.0)
        assert not t.is_alive(), "worker didn't exit within 30 s of the interrupt"

        # The critical assertion: the subprocess GROUP must be dead.  Not
        # just the bash wrapper — the 'sleep 30' child too. Under heavy load,
        # process-group disappearance can lag briefly after the worker exits,
        # especially if the process is already dying or waiting to be reaped.
        assert _wait_for_pgid_exit(pgid), (
            f"subprocess group {pgid} is STILL ALIVE after worker received "
            f"KeyboardInterrupt — orphan bug regressed.  This is the "
            f"sleep-300-survives-SIGTERM scenario from Physikal's Apr 2026 "
            f"report.  See terminal_backends/environment.py _wait_for_process "
            f"except-block.\n{_process_group_snapshot(pgid)}"
        )
        # And the worker should have observed the KeyboardInterrupt (i.e.
        # it re-raised cleanly, not silently swallowed).
        assert result_holder.get("exception") == "KeyboardInterrupt", (
            f"worker result: {result_holder!r} — expected KeyboardInterrupt "
            f"propagation after cleanup"
        )
    finally:
        try:
            env.cleanup()
        except Exception:
            pass


def _descendant_running(marker: str):
    import psutil
    for p in psutil.Process(os.getpid()).children(recursive=True):
        try:
            if marker in " ".join(p.cmdline()):
                return p
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return None


def _assert_reads_as_interrupted(result: dict) -> None:
    """The result says Hermes stopped the command, so a resumed child's effect fence holds the call."""
    assert result.get("returncode") == 130 and result.get("hermes_interrupted") is True, result
    stored = json.dumps({"output": result["output"].strip(), "exit_code": result["returncode"], "error": None})
    assert is_unfinished_tool_result({"role": "tool", "content": stored}), stored


@pytest.mark.parametrize("command", ["sleep 3517", "trap 'exit 0' TERM; sleep 3517 & wait"])
def test_exit_cleanup_kills_foreground_command_still_running(command):
    """The host-exit funnel (CLI, one-shot, messaging gateway, serve atexit) must take an
    in-flight foreground command's process group with it: it runs in its own session, so
    the host exiting mid-command would otherwise orphan it to init. Its result must read as
    interrupted, not as a command that ended by itself, also when it exits 0 on the signal."""
    from terminal_backends import lifecycle as terminal_tool_lifecycle

    env = LocalEnvironment(cwd="/tmp")
    result: dict = {}
    t = threading.Thread(target=lambda: result.update(env.execute(command, timeout=600)), daemon=True)
    try:
        t.start()
        deadline = time.monotonic() + 20.0
        while (proc := _descendant_running("sleep 3517")) is None and time.monotonic() < deadline:
            time.sleep(0.05)
        assert proc is not None, "test setup: foreground sleep never started"
        pgid = os.getpgid(proc.pid)

        terminal_tool_lifecycle.cleanup_all_environments()

        assert _wait_for_pgid_exit(pgid, timeout=15.0), (
            f"foreground command survived exit cleanup:\n{_process_group_snapshot(pgid)}")
        t.join(timeout=15.0)
        assert not t.is_alive()
        _assert_reads_as_interrupted(result)
    finally:
        with contextlib.suppress(Exception):
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        env.cleanup()


@pytest.mark.platforms("linux", "macos")
@pytest.mark.parametrize(("command", "code"), [("exit 7", 7), ("kill -TERM $$", -signal.SIGTERM)])
def test_exit_cleanup_keeps_the_result_of_a_command_it_did_not_kill(monkeypatch, command, code):
    """A command that ended before the sweep reached it, by itself or by someone else's signal, keeps its exit code."""
    from terminal_backends import environment_foreground as fg

    env = LocalEnvironment(cwd="/tmp")
    proc = env._run_bash(command)
    monkeypatch.setitem(fg._live_foreground, id(proc), (env, proc))
    try:
        proc.wait(timeout=20)  # over, but the waiter has not polled it yet
        fg.kill_live_foreground_processes(now=False)
        result = env._wait_for_process(proc, timeout=20)
        assert result["returncode"] == code and "interrupted" not in result["output"], result
    finally:
        env.cleanup()


def test_exit_cleanup_interrupts_every_command_of_a_shared_sandbox(monkeypatch):
    """Cancelling one SDK command stops the sandbox it shares, so its siblings can be over before the sweep
    reaches them: they were killed all the same."""
    from terminal_backends import environment as base
    from terminal_backends import environment_foreground as fg
    from terminal_backends.environment_output import _ThreadedProcessHandle

    class _SdkEnv(base.BaseEnvironment):
        def cleanup(self):
            pass

    stopped = threading.Event()
    handles: list = []

    def cancel():
        stopped.set()
        for handle in handles:
            handle.wait(timeout=10)

    def exec_fn():
        stopped.wait(30)
        return "", 1

    env = _SdkEnv(cwd="/", timeout=30)
    handles += [_ThreadedProcessHandle(exec_fn, cancel_fn=cancel) for _ in range(2)]
    for handle in handles:
        monkeypatch.setitem(fg._live_foreground, id(handle), (env, handle))
    fg.kill_live_foreground_processes(now=False)
    for handle in handles:
        _assert_reads_as_interrupted(env._wait_for_process(handle, timeout=20))


@pytest.mark.platforms("linux")
def test_exit_cleanup_waits_for_in_flight_spawn_before_killing(monkeypatch):
    """Graceful exit cleanup must wait for an in-flight spawn to publish its handle so a command
    already spawned in the OS cannot slip past cleanup_all_environments()."""
    from terminal_backends import lifecycle as terminal_tool_lifecycle

    env = LocalEnvironment(cwd="/tmp")
    spawned, release = threading.Event(), threading.Event()
    holder: list = []
    real_run_bash = LocalEnvironment._run_bash

    def gated(self, command, **kw):
        proc = real_run_bash(self, command, **kw)
        if "sleep 3518" in command:
            holder.append(proc)
            spawned.set()
            release.wait(10)
        return proc

    monkeypatch.setattr(LocalEnvironment, "_run_bash", gated)
    result: dict = {}
    t = threading.Thread(target=lambda: result.update(env.execute("sleep 3518", timeout=600)), daemon=True)
    timer = None
    try:
        t.start()
        assert spawned.wait(20), "test setup: gated spawn never fired"
        pgid = os.getpgid(holder[0].pid)
        timer = threading.Timer(0.15, release.set)
        timer.start()

        terminal_tool_lifecycle.cleanup_all_environments()
        assert _wait_for_pgid_exit(pgid, timeout=15.0), (
            f"in-flight spawn survived exit cleanup:\n{_process_group_snapshot(pgid)}")
        t.join(timeout=15.0)
        assert not t.is_alive() and result.get("returncode") not in (None, 0), result
    finally:
        if timer is not None:
            timer.cancel()
        release.set()
        if holder:
            with contextlib.suppress(Exception):
                os.killpg(os.getpgid(holder[0].pid), signal.SIGKILL)
        env.cleanup()


# Child for the hard-exit race tests: it really os._exit()s right after the kill, like the watchdogs.
_HARD_EXIT_RACE_CHILD = r"""
import os, sys, threading
from terminal_backends import environment_foreground as fg
from terminal_backends.local import LocalEnvironment
scenario, cmd = sys.argv[1], sys.argv[2]
env = LocalEnvironment(cwd=os.getcwd())
if scenario == "spawn_before_publish":
    spawned, release = threading.Event(), threading.Event()
    real_run_bash = LocalEnvironment._run_bash
    def gated(self, command, **kw):
        proc = real_run_bash(self, command, **kw)
        if cmd in command:
            spawned.set()
            release.wait(10)  # barrier: the child exists, it is not published yet
        return proc
    LocalEnvironment._run_bash = gated
    threading.Thread(target=env.execute, args=(cmd,), kwargs={"timeout": 600}, daemon=True).start()
    assert spawned.wait(20)
    threading.Timer(0.2, release.set).start()  # registration lands while the killer is in flight
    fg.kill_live_foreground_processes(now=True)
else:  # launch_after_fence
    fg.kill_live_foreground_processes(now=True)
    t = threading.Thread(target=env.execute, args=(cmd,), kwargs={"timeout": 600}, daemon=True)
    t.start()
    t.join(3)
os._exit(0)
"""


@pytest.mark.skipif(os.name == "nt", reason="POSIX process groups")
@pytest.mark.live_system_guard_bypass  # a red run must reap survivors reparented to init
@pytest.mark.parametrize("scenario", ["spawn_before_publish", "launch_after_fence"])
def test_hard_exit_leaves_no_foreground_survivor_around_the_spawn(scenario, tmp_path):
    """A hard exit must own every foreground child: one spawned but not yet registered when the kill
    runs, and one launched after the kill took its snapshot (the exit fence refuses it)."""
    import sys

    import psutil

    cmd = f"sleep {35000 + os.getpid() % 1000}.{len(scenario)}"
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    r = subprocess.run([sys.executable, "-c", _HARD_EXIT_RACE_CHILD, scenario, cmd], cwd=str(tmp_path),
                       env={**os.environ, "PYTHONPATH": repo}, capture_output=True, text=True, timeout=120, check=False)
    assert r.returncode == 0, r.stderr[-2000:]
    time.sleep(0.3)
    survivors = [p for p in psutil.process_iter(["cmdline"]) if cmd in " ".join(p.info["cmdline"] or [])]
    for p in survivors:
        with contextlib.suppress(psutil.Error):
            p.kill()
    assert not survivors, f"{scenario}: {[' '.join(p.info['cmdline']) for p in survivors]} outlived the hard exit"


def test_hard_exit_kill_never_blocks_on_a_slow_remote_cancel(monkeypatch):
    """Modal/Daytona/Vercel cancel through a blocking SDK call; the hard-exit kill runs just before
    os._exit, so it must give those one short deadline instead of waiting them out."""
    from terminal_backends import environment as base
    from terminal_backends import environment_foreground as fg
    from terminal_backends.environment_output import _ThreadedProcessHandle

    class _SdkEnv:  # the kill every SDK backend inherits: proc.kill() -> cancel_fn
        _kill_process = base.BaseEnvironment._kill_process
        _force_kill_process = base.BaseEnvironment._force_kill_process

    cancelled = threading.Event()
    handle = _ThreadedProcessHandle(lambda: ("", 0), cancel_fn=lambda: (cancelled.set(), time.sleep(8)))
    monkeypatch.setitem(fg._live_foreground, id(handle), (_SdkEnv(), handle))
    t0 = time.monotonic()
    fg.kill_live_foreground_processes(now=True)
    elapsed = time.monotonic() - t0
    assert cancelled.is_set() and elapsed < 1.0, f"blocked {elapsed:.2f}s"


def test_graceful_cleanup_signals_known_handles_before_waiting_on_stalled_spawn(monkeypatch):
    """Already-known foreground handles must be signalled immediately even when another spawn is stalled."""
    from terminal_backends import environment_foreground as fg

    monkeypatch.setattr(fg, "_GRACEFUL_SPAWN_WAIT_S", 5.0)
    known_killed = threading.Event()
    stalled_entered = threading.Event()
    release_stalled = threading.Event()

    class _KnownEnv:
        def _kill_process(self, _proc):
            known_killed.set()

    known_proc = object()
    monkeypatch.setitem(fg._live_foreground, id(known_proc), (_KnownEnv(), known_proc))

    def stalled_spawn():
        epoch = fg._enter_foreground_spawn()
        assert epoch is not None
        stalled_entered.set()
        release_stalled.wait(10.0)
        fg._leave_foreground_spawn(_KnownEnv(), None, epoch)

    spawn_thread = threading.Thread(target=stalled_spawn, daemon=True)
    cleanup_thread = threading.Thread(target=fg.kill_live_foreground_processes, daemon=True)
    try:
        spawn_thread.start()
        assert stalled_entered.wait(5.0)
        cleanup_thread.start()
        # Causal proof: known handle is signalled BEFORE release_stalled is ever set.
        assert known_killed.wait(2.0), "known foreground handle was delayed by stalled spawn"
    finally:
        release_stalled.set()
        spawn_thread.join(timeout=5.0)
        cleanup_thread.join(timeout=5.0)


@pytest.mark.platforms("linux")
def test_graceful_cleanup_late_registration_after_timeout_self_kills(monkeypatch):
    """A spawn that registers after graceful cleanup's wait budget expires must self-kill instead of escaping."""
    from terminal_backends import environment_foreground as fg

    monkeypatch.setattr(fg, "_GRACEFUL_SPAWN_WAIT_S", 0.05)
    env = LocalEnvironment(cwd="/tmp")
    spawned, release = threading.Event(), threading.Event()
    holder: list = []
    real_run_bash = LocalEnvironment._run_bash

    def gated(self, command, **kw):
        proc = real_run_bash(self, command, **kw)
        if "sleep 3519" in command:
            holder.append(proc)
            spawned.set()
            release.wait(10.0)
        return proc

    monkeypatch.setattr(LocalEnvironment, "_run_bash", gated)
    result: dict = {}
    t = threading.Thread(target=lambda: result.update(env.execute("sleep 3519", timeout=600)), daemon=True)
    try:
        t.start()
        assert spawned.wait(20.0), "test setup: gated spawn never fired"
        pgid = os.getpgid(holder[0].pid)

        # Cleanup times out while the spawn is still blocked in _run_bash.
        fg.kill_live_foreground_processes(now=False)
        assert not release.is_set()

        # Now let the spawn finish and register late; epoch ownership must kill it instead of leaking.
        release.set()
        assert _wait_for_pgid_exit(pgid, timeout=15.0), (
            f"late-registered spawn escaped graceful cleanup:\n{_process_group_snapshot(pgid)}"
        )
        t.join(timeout=15.0)
        assert not t.is_alive()
        _assert_reads_as_interrupted(result)
        assert id(holder[0]) not in fg._live_foreground

        # Graceful cleanup must not permanently fence subsequent commands.
        after = env.execute("echo ok", timeout=30)
        assert after.get("returncode") == 0 and "ok" in after.get("output", ""), after
    finally:
        release.set()
        if holder:
            with contextlib.suppress(Exception):
                os.killpg(os.getpgid(holder[0].pid), signal.SIGKILL)
        env.cleanup()


def test_graceful_late_spawn_stays_visible_to_hard_shutdown_and_cleanup_is_bounded(monkeypatch):
    """A late-registered handle stays in _live_foreground for concurrent hard shutdown, and
    continuous new spawns arriving during draining cannot keep graceful cleanup looping past its deadline."""
    from terminal_backends import environment_foreground as fg

    monkeypatch.setattr(fg, "_GRACEFUL_SPAWN_WAIT_S", 0.05)
    epoch = fg._enter_foreground_spawn()
    assert epoch is not None
    # Cleanup runs and times out while our spawn is in flight.
    fg.kill_live_foreground_processes(now=False)
    late_proc = object()
    try:
        mode = fg._leave_foreground_spawn(object(), late_proc, epoch)
        assert mode == "graceful"
        # Still visible in _live_foreground so a concurrent hard shutdown can force-kill it.
        assert id(late_proc) in fg._live_foreground
    finally:
        fg._live_foreground.pop(id(late_proc), None)

    # Deterministic churn: every kill registers the next handle synchronously while advancing a
    # fake clock so the drain loop MUST observe live arrivals on every pass and stop at its deadline.
    clock = [0.0]
    monkeypatch.setattr(fg.time, "monotonic", lambda: clock[0])
    killed_handles: list[object] = []
    registered_handles: list[object] = []
    max_cap = 20

    class _ChurnEnv:
        def _kill_process(self, proc):
            killed_handles.append(proc)
            clock[0] += 0.02
            if len(killed_handles) < max_cap and fg._cleanup_waiters > 0:
                ep = fg._enter_foreground_spawn()
                assert ep is not None
                nxt = object()
                registered_handles.append(nxt)
                fg._leave_foreground_spawn(self, nxt, ep)

    seed = object()
    registered_handles.append(seed)
    monkeypatch.setitem(fg._live_foreground, id(seed), (_ChurnEnv(), seed))
    try:
        fg.kill_live_foreground_processes(now=False)
        # Drain must process chained arrivals during the budget and exit once the deadline expires
        # (an unbounded loop would run all the way to max_cap).
        assert 2 <= len(killed_handles) < max_cap, f"killed {len(killed_handles)} handles"
    finally:
        for h in registered_handles:
            fg._live_foreground.pop(id(h), None)


def test_graceful_cleanup_self_kills_spawn_admitted_during_cleanup_and_guards_kill_errors(monkeypatch):
    """A spawn admitted *during* graceful cleanup that registers after cleanup finishes must still
    self-kill, and an error inside self-kill must not crash execute()."""
    from terminal_backends import environment_foreground as fg

    monkeypatch.setattr(fg, "_GRACEFUL_SPAWN_WAIT_S", 0.05)
    cleanup_in_progress = threading.Event()
    spawn_admitted = threading.Event()
    admitted_epoch: list[int] = []

    class _SlowEnv:
        def _kill_process(self, _proc):
            cleanup_in_progress.set()
            spawn_admitted.wait(5.0)

    seed = object()
    monkeypatch.setitem(fg._live_foreground, id(seed), (_SlowEnv(), seed))

    def _run_cleanup():
        fg.kill_live_foreground_processes(now=False)

    t = threading.Thread(target=_run_cleanup, daemon=True)
    late_proc = object()
    try:
        t.start()
        assert cleanup_in_progress.wait(5.0)
        # Enter the spawn window *while* graceful cleanup is active.
        ep = fg._enter_foreground_spawn()
        assert ep is not None
        admitted_epoch.append(ep)
        spawn_admitted.set()
        t.join(timeout=5.0)
        assert not t.is_alive()

        # Registering after cleanup returned must still self-kill (epoch bumped on cleanup exit).
        mode = fg._leave_foreground_spawn(_SlowEnv(), late_proc, admitted_epoch[0])
        assert mode == "graceful"
    finally:
        spawn_admitted.set()
        t.join(timeout=5.0)
        fg._live_foreground.pop(id(late_proc), None)

    # Guarded self-kill: _quiet_kill swallows errors instead of surfacing them as a command crash.
    def _boom(_proc):
        raise RuntimeError("kill failed")

    fg._quiet_kill(_boom, object())


@pytest.mark.platforms("linux")
def test_graceful_cleanup_fans_out_sigterm_with_shared_grace_and_no_threads(monkeypatch, tmp_path):
    """Multiple SIGTERM-ignoring commands must share one 1 s TERM grace window (not N seconds
    sequentially) and succeed without spawning threads (RLIMIT_NPROC resilience)."""
    from terminal_backends import environment_foreground as fg
    from tests.waiting import wait_until

    env = LocalEnvironment(cwd=str(tmp_path))
    marker = 'trap "" TERM; sleep 3542'
    threads = [
        threading.Thread(target=lambda: env.execute(marker, timeout=600), daemon=True)
        for _ in range(3)
    ]
    pgids: list[int] = []
    with fg._live_foreground_cond:
        before = {id(p) for _, p in fg._live_foreground.values()}
    try:
        for t in threads:
            t.start()

        def all_registered():
            # The command text is not on the shell's argv (pkill -f self-match), so pick ours by newness.
            with fg._live_foreground_cond:
                procs = [p for _, p in fg._live_foreground.values() if id(p) not in before]
                return procs if len(procs) == 3 else []

        procs = wait_until(all_registered, timeout=20.0, what="3 commands registering")
        pgids = [os.getpgid(p.pid) for p in procs]

        # Refuse thread creation from the cleanup thread to prove RLIMIT_NPROC exhaustion cannot
        # prevent graceful cleanup from killing every command.
        real_start = threading.Thread.start
        cleanup_tid = threading.get_ident()

        def _no_cleanup_threads(self):
            if threading.get_ident() == cleanup_tid:
                raise RuntimeError("can't start new thread")
            return real_start(self)

        monkeypatch.setattr(threading.Thread, "start", _no_cleanup_threads)
        t0 = time.monotonic()
        killed = fg.kill_live_foreground_processes(now=False)
        elapsed = time.monotonic() - t0
        assert killed >= 3
        # 3 sequential 1s TERM waits would exceed 3.0s; fan-out shares one 1s grace (~1.05s).
        assert elapsed < 2.5, f"graceful cleanup serialized TERM waits ({elapsed:.2f}s for 3 commands)"
        for pgid in pgids:
            assert _wait_for_pgid_exit(pgid, timeout=5.0), f"pgid {pgid} survived graceful cleanup"
    finally:
        for pgid in pgids:
            with contextlib.suppress(OSError):
                os.killpg(pgid, signal.SIGKILL)
        for t in threads:
            if t.is_alive():
                t.join(timeout=15.0)
        env.cleanup()


def test_hard_exit_skips_blocking_remote_cancel_when_thread_start_fails(monkeypatch):
    """If Thread.start() raises RuntimeError (e.g. RLIMIT_NPROC exhausted), now=True must never run
    a blocking remote SDK cancel inline on the hard-exit caller, and must still kill local handles."""
    from terminal_backends import environment_foreground as fg

    remote_called = threading.Event()
    local_killed: list[object] = []

    class _RemoteEnv:
        def _force_kill_process(self, _proc):
            remote_called.set()

    class _LocalEnv:
        def _force_kill_process(self, proc):
            local_killed.append(proc)

    remote_proc = object()
    local_proc = object.__new__(subprocess.Popen)
    monkeypatch.setitem(fg._live_foreground, id(remote_proc), (_RemoteEnv(), remote_proc))
    monkeypatch.setitem(fg._live_foreground, id(local_proc), (_LocalEnv(), local_proc))
    monkeypatch.setattr(threading.Thread, "start", lambda self: (_ for _ in ()).throw(RuntimeError("no threads")))
    fg.kill_live_foreground_processes(now=True)
    assert not remote_called.is_set(), "blocking remote cancel ran inline on the hard-exit caller"
    assert local_killed == [local_proc]
