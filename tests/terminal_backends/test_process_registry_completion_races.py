"""A process's completion is published once, by its owner, and only with its final output.

Child exit, result finalization, notice publication and output consumption are separate steps.
Each test forces one interleaving where another caller treated an earlier step as the last one.
"""

import shlex
import sys
import threading
import time
from types import SimpleNamespace
from typing import Any, cast

import pytest

from gateway import systemd_scope
from gateway.session_context import scoped_current_session_id
from session_rules.automation import encode_completion_identity
import terminal_backends.process_registry as module
from terminal_backends.process_registry import ProcessRegistry, ProcessSession
from terminal_backends.process_registry_results import CompletionReads


def _session(sid: str, **fields) -> ProcessSession:
    return ProcessSession(id=sid, command="cmd", task_id="task", started_at=time.time(), **fields)


def test_duplicate_finisher_leaves_completion_to_the_owner(monkeypatch):
    """A second finisher must not release waiters while the first is still publishing the notice."""
    registry = ProcessRegistry()
    session = _session("proc_dup_finish", notify_on_complete=True)
    registry._running[session.id] = session
    entered, release = threading.Event(), threading.Event()
    calls = []

    def checkpoint(*_args, **_kwargs):
        calls.append(None)
        if len(calls) == 1:  # the owner, between the registry move and the notice
            entered.set()
            release.wait(10)

    monkeypatch.setattr(registry, "_write_checkpoint", checkpoint)
    owner = threading.Thread(target=registry._move_to_finished, args=(session,), daemon=True)
    owner.start()
    try:
        assert entered.wait(5)
        assert registry._move_to_finished(session) is False
        assert not session._completion_event.is_set(), "duplicate released waiters before the notice"
        assert registry.completion_queue.empty()
    finally:
        release.set()
        owner.join(5)
    assert session._completion_event.is_set()
    assert registry.completion_queue.qsize() == 1


def test_a_notice_armed_after_a_fast_exit_is_queued_exactly_once(monkeypatch):
    """A command that exits before its spawner turns on ``notify_on_complete`` (``echo``, a failed
    ``cd``) still gets the one notice the spawner promised; one armed before the exit is not queued
    again by a repeated arm."""
    monkeypatch.setattr(ProcessRegistry, "_write_checkpoint", lambda *_a, **_k: None)
    for arm_before_exit in (False, True):
        registry = ProcessRegistry()
        session = _session(f"proc_fast_{arm_before_exit}", exited=True, exit_code=0, parent_session_id="owner")
        registry._running[session.id] = session
        if arm_before_exit:
            registry.arm_completion_notice(session)
        registry._move_to_finished(session)
        registry.arm_completion_notice(session)
        queued = [evt["session_id"] for evt in registry.completion_queue.queue]
        assert queued == [session.id], (arm_before_exit, queued)
        fresh = ProcessRegistry()
        with scoped_current_session_id("owner"):
            restored = fresh.get(session.id)
        assert restored is not None and restored.notify_on_complete
        assert fresh.completion_queue.empty()


def test_late_arm_cannot_overwrite_a_concurrent_kill_receipt(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from terminal_backends import process_registry_results as results

    registry = ProcessRegistry()
    session = _session("proc_arm_vs_kill", parent_session_id="owner")
    registry._running[session.id] = session
    exited, snapshot, correcting, release = (threading.Event() for _ in range(4))
    write, save = results.atomic_json_write, module.save_completed_result
    serialized = []

    def signal(process, consume_output):
        registry._finish_exited(process, 0)
        exited.set()
        assert snapshot.wait(10)

    def pause_arm(path, record, **kwargs):
        if record["notify_on_complete"] and record["completion_reason"] == "exited":
            serialized.append(session._receipt_lock.locked())
            snapshot.set()
            assert release.wait(10)
        return write(path, record, **kwargs)

    def observe_correction(process):
        if process.completion_reason == "killed":
            correcting.set()
        save(process)

    monkeypatch.setattr(registry, "_signal_kill", signal)
    monkeypatch.setattr(registry, "_write_checkpoint", lambda: None)
    monkeypatch.setattr(results, "atomic_json_write", pause_arm)
    monkeypatch.setattr(module, "save_completed_result", observe_correction)
    with ThreadPoolExecutor(2) as pool:
        kill = pool.submit(registry.kill_process, session.id)
        try:
            assert exited.wait(5)
            arm = pool.submit(registry.arm_completion_notice, session)
            assert correcting.wait(5)
            assert serialized == [True]
        finally:
            release.set()
            snapshot.set()
        arm.result(timeout=5)
        assert kill.result(timeout=5)["status"] == "killed"
    fresh = ProcessRegistry()
    with scoped_current_session_id("owner"):
        restored = fresh.get(session.id)
    assert restored is not None
    assert restored.completion_reason == "killed"
    assert restored.notify_on_complete
    assert registry.completion_queue.qsize() == 1
    assert fresh.completion_queue.empty()


def test_owner_that_fails_mid_publish_still_releases_waiters(monkeypatch):
    registry = ProcessRegistry()
    session = _session("proc_owner_fails", notify_on_complete=True)
    registry._running[session.id] = session

    def checkpoint(*_args, **_kwargs):
        raise RuntimeError("checkpoint write failed")

    monkeypatch.setattr(registry, "_write_checkpoint", checkpoint)
    with pytest.raises(RuntimeError):
        registry._move_to_finished(session)
    assert session._completion_event.is_set()


def test_reader_exit_cannot_overwrite_a_committed_kill(monkeypatch):
    """The reader records its exit under the session lock, so it sees a kill committed under it."""
    registry = ProcessRegistry()
    session = _session("proc_kill_vs_reader")
    registry._running[session.id] = session
    monkeypatch.setattr(registry, "_write_checkpoint", lambda *_a, **_k: None)

    reader = threading.Thread(target=registry._finish_exited, args=(session, 0), daemon=True)
    with session._lock:  # kill_process commits its result under this lock
        reader.start()
        time.sleep(0.2)
        recorded_early = session.exited
        session.exited = True
        session.exit_code = -15
        session.completion_reason = "killed"
        session.termination_source = "process.kill"
    reader.join(5)

    assert not recorded_early, "reader recorded its exit without the session lock"
    assert (session.exit_code, session.completion_reason, session.termination_source) == (
        -15, "killed", "process.kill")


def _finalizing_session(registry: ProcessRegistry) -> ProcessSession:
    """Direct child exited and a reconcile flipped ``exited``; the reader is still on its final drain."""
    session = _session("proc_finalizing", notify_on_complete=True)
    session.process = cast(Any, SimpleNamespace(poll=lambda: 0, stdout=None, stderr=None, stdin=None))
    session._reader_selectable = True
    session._reader_thread = cast(Any, SimpleNamespace(is_alive=lambda: True))
    session._reader_finish_requested.set()
    session.mark_exited(0)
    session.append_output("partial")
    registry._running[session.id] = session
    return session


def test_status_reads_do_not_consume_a_completion_still_being_finalized():
    registry = ProcessRegistry()
    session = _finalizing_session(registry)

    assert registry.poll(session.id)["status"] == "exited"
    registry.read_log(session.id)

    assert session.id not in registry._poll_observed
    assert session.id not in registry._completion_consumed


class _ReleaseHookLock:
    """Session lock that runs a hook once, right after its first release."""

    def __init__(self, hook):
        self._lock, self._hook = threading.Lock(), hook

    def acquire(self, *args, **kwargs):
        return self._lock.acquire(*args, **kwargs)

    __enter__ = acquire

    def release(self):
        self._lock.release()
        hook, self._hook = self._hook, None
        if hook:
            hook()

    def __exit__(self, *_exc):
        self.release()


@pytest.mark.parametrize("read", [
    lambda registry, sid: registry.poll(sid),
    lambda registry, sid: registry.read_log(sid),
    lambda registry, sid: registry.kill_process(sid),
], ids=["poll", "read_log", "kill_exited"])
def test_a_snapshot_taken_before_the_reader_finishes_does_not_consume_it(read, monkeypatch):
    """The reader finishes between the snapshot and the consume decision: the decision must
    describe the snapshot returned, so the completion still delivers the whole output."""
    registry = ProcessRegistry()
    monkeypatch.setattr(registry, "_write_checkpoint", lambda *_a, **_k: None)
    session = _finalizing_session(registry)

    def reader_finishes():
        session.append_output("FINAL")
        registry._finish_exited(session, 0)

    session._lock = cast(Any, _ReleaseHookLock(reader_finishes))
    read(registry, session.id)

    assert session._completion_event.is_set()
    assert session.id not in registry._poll_observed
    assert not registry.is_completion_consumed(session.id)
    assert registry.completion_queue.get_nowait()["output"].endswith("FINAL")


@pytest.mark.platforms("posix")
def test_wait_returns_the_final_tail_when_the_reader_drains_slowly(tmp_path, monkeypatch):
    """``wait`` must not take (and consume) the output before the reader has drained the exited
    child's tail, however long the reader takes."""
    monkeypatch.setattr(systemd_scope, "_SYSTEMD_SCOPE_AVAILABLE", False, raising=False)
    registry = ProcessRegistry()
    stalled, release = threading.Event(), threading.Event()

    def slow_sink(_session, _chunk):  # a live-output consumer that falls behind
        if not stalled.is_set():
            stalled.set()
            release.wait(10)

    registry.on_output = slow_sink
    burst = ("import sys; sys.stdout.write('x' * 99 + '\\n'); "
             "sys.stdout.write(('y' * 99 + '\\n') * 100 + 'FINAL\\n')")
    session = registry.spawn_local(f"{shlex.quote(sys.executable)} -c {shlex.quote(burst)}", cwd=str(tmp_path))
    session.notify_on_complete = True
    try:
        assert stalled.wait(10)
        assert session.process.wait(timeout=10) == 0
        # Longer than any bounded wait inside the reconcile.
        threading.Timer(2.5, release.set).start()
        result = registry.wait(session.id, timeout=15)
        assert result["status"] == "exited"
        assert result["output"].rstrip().endswith("FINAL"), result["output"][-80:]
    finally:
        release.set()
        registry.kill_all(source="test")


def test_kill_with_a_failed_scope_stop_keeps_the_session_running(monkeypatch):
    """Without a stopped scope, nothing proves the detached descendants are gone."""
    registry = ProcessRegistry()
    session = _session("proc_scope_stuck", systemd_unit="hermes-worker-proc_scope_stuck.scope")
    registry._running[session.id] = session
    monkeypatch.setattr(registry, "_signal_kill", lambda *_args: None)
    monkeypatch.setattr(registry, "_post_kill_survivors", lambda _session: [])
    monkeypatch.setattr(registry, "_write_checkpoint", lambda *_a, **_k: None)
    monkeypatch.setattr(module, "_stop_systemd_unit", lambda _unit: False)

    result = registry.kill_process(session.id)

    assert result["status"] == "error"
    assert result["process_running"] is True
    assert "hermes-worker-proc_scope_stuck.scope" in result["error"]
    assert session.id in registry._running
    assert not session.exited


def test_kill_of_an_exited_session_reports_a_failed_scope_stop(monkeypatch):
    registry = ProcessRegistry()
    session = _session("proc_exited_scope_stuck", systemd_unit="hermes-worker-proc_exited_scope_stuck.scope")
    session.mark_exited(0)
    registry._finished[session.id] = session
    monkeypatch.setattr(module, "_stop_systemd_unit", lambda _unit: False)

    result = registry.kill_process(session.id)

    assert result["status"] == "already_exited"
    assert result["scope_stop_failed"] == "hermes-worker-proc_exited_scope_stuck.scope"


def test_a_reader_exit_during_a_failed_scope_stop_is_not_reported_as_killed(monkeypatch):
    """The root exiting proves nothing about the scope's detached descendants."""
    registry = ProcessRegistry()
    session = _session("proc_scope_race", systemd_unit="hermes-worker-proc_scope_race.scope")
    registry._running[session.id] = session
    monkeypatch.setattr(registry, "_signal_kill", lambda *_args: None)
    monkeypatch.setattr(registry, "_write_checkpoint", lambda *_a, **_k: None)

    def stop_while_the_reader_finishes(_unit):
        registry._finish_exited(session, 0)
        return False

    monkeypatch.setattr(module, "_stop_systemd_unit", stop_while_the_reader_finishes)
    result = registry.kill_process(session.id)

    assert result["status"] == "error"
    assert result["scope_stop_failed"] == "hermes-worker-proc_scope_race.scope"
    assert result["process_running"] is False
    assert (session.completion_reason, session.exit_code) == ("exited", 0)
    assert session.id in registry._finished  # keeps its unit, so a later kill retries the stop


class _SandboxEnv:
    """Non-local backend double: answers the poller's combined log-delta + status read,
    running ``hooks["poll"]`` first so a test can land a kill at an exact point."""

    def __init__(self, *, delta="", alive=False, hooks=None):
        self.delta, self.alive, self.hooks = delta, alive, hooks or {}

    def execute(self, command, **_kwargs):
        if command.startswith("kill "):
            return {"output": ""}
        hook = self.hooks.pop("poll", None)
        if hook:
            hook()
        status = "run" if self.alive else "exit:0"
        return {"output": f"{len(self.delta.encode())} 0 {status}\n{self.delta}"}


def _sandbox_session(registry, monkeypatch, env) -> ProcessSession:
    session = _session("proc_sandbox", pid=4242, pid_scope="sandbox", env_ref=env, notify_on_complete=True)
    registry._running[session.id] = session
    monkeypatch.setattr(module.time, "sleep", lambda _s: None)
    monkeypatch.setattr(registry, "_write_checkpoint", lambda *_a, **_k: None)
    monkeypatch.setattr(registry, "_post_kill_survivors", lambda _session: [])
    return session


def _poll_sandbox(registry, session, env):
    registry._env_poller_loop(session, env, "/tmp/bg.log", "/tmp/bg.pid", "/tmp/bg.exit")


def test_a_sandbox_exit_read_after_a_kill_keeps_the_kill(monkeypatch):
    registry = ProcessRegistry()
    killed = []
    env = _SandboxEnv(hooks={"poll": lambda: killed.append(registry.kill_process("proc_sandbox"))})
    session = _sandbox_session(registry, monkeypatch, env)

    _poll_sandbox(registry, session, env)

    assert killed[0]["status"] == "killed"
    assert (session.exit_code, session.completion_reason, session.termination_source) == (
        -15, "killed", "process.kill")


def test_a_sandbox_lost_after_a_kill_keeps_the_kill(monkeypatch):
    registry = ProcessRegistry()

    def kill_then_lose_the_backend():
        registry.kill_process("proc_sandbox")
        raise RuntimeError("sandbox reaped")

    env = _SandboxEnv(alive=True, hooks={"poll": kill_then_lose_the_backend})
    session = _sandbox_session(registry, monkeypatch, env)

    _poll_sandbox(registry, session, env)

    assert (session.exit_code, session.completion_reason, session.termination_source) == (
        -15, "killed", "process.kill")


def test_a_lost_sandbox_without_a_kill_is_reported_lost(monkeypatch):
    registry = ProcessRegistry()

    def lose_the_backend():
        raise RuntimeError("sandbox reaped")

    env = _SandboxEnv(hooks={"poll": lose_the_backend})
    session = _sandbox_session(registry, monkeypatch, env)

    _poll_sandbox(registry, session, env)

    assert (session.exit_code, session.completion_reason, session.termination_source) == (
        -1, "lost", "backend_lost")
    assert session.id in registry._finished
    assert session._completion_event.is_set()


def test_sandbox_output_fetched_before_a_kill_is_not_added_after_it(monkeypatch):
    """The kill published its snapshot; a delta the poller already had in hand must not grow
    the session's output past what the caller and the completion were given."""
    registry = ProcessRegistry()
    killed = []
    env = _SandboxEnv(delta="FINAL", alive=True,
                      hooks={"poll": lambda: killed.append(registry.kill_process("proc_sandbox"))})
    session = _sandbox_session(registry, monkeypatch, env)
    session.append_output("partial")

    _poll_sandbox(registry, session, env)

    assert killed[0]["output"] == "partial"
    assert session.output_buffer == "partial"


def test_a_log_rotation_seen_after_a_kill_does_not_clear_its_output(monkeypatch):
    registry = ProcessRegistry()
    env = _SandboxEnv(delta="partial", alive=True)
    session = _sandbox_session(registry, monkeypatch, env)
    execute = env.execute

    def rotated_on_the_second_read(command, **kwargs):
        if "O=7;" in command:  # second log read: the log shrank, so the offset restarts
            registry.kill_process("proc_sandbox")
            return {"output": "3 0 run\nnew"}
        return execute(command, **kwargs)

    monkeypatch.setattr(env, "execute", rotated_on_the_second_read)
    _poll_sandbox(registry, session, env)

    assert session.output_buffer == "partial"


def _scoped_session(registry, monkeypatch, sid, stops, **fields) -> ProcessSession:
    """A session with its own systemd scope; ``stops`` lists each stop's outcome in turn."""
    session = _session(sid, systemd_unit=f"hermes-worker-{sid}.scope", **fields)
    registry._running[session.id] = session
    monkeypatch.setattr(registry, "_write_checkpoint", lambda *_a, **_k: None)
    monkeypatch.setattr(module, "_stop_systemd_unit", lambda _unit: stops.pop(0))
    return session


def test_a_recovered_pid_that_dies_mid_kill_reports_the_failed_scope_stop(monkeypatch):
    """``get`` sees the recovered PID alive, ``_signal_kill`` sees it gone: the scope stop it
    then runs can still fail, and that must not be reported as a clean exit."""
    registry = ProcessRegistry()
    session = _scoped_session(registry, monkeypatch, "proc_recovered", [False],
                              pid=4242, detached=True, pid_scope="host")
    fates = iter(["running", "gone"])
    monkeypatch.setattr(registry, "_detached_host_fate", lambda *_args: next(fates))

    result = registry.kill_process(session.id)

    assert result["status"] == "already_exited"
    assert result["scope_stop_failed"] == session.systemd_unit
    assert session.id in registry._finished  # keeps its unit for a retry


def test_bulk_cleanup_does_not_count_a_failed_scope_stop_and_retries_it(monkeypatch):
    """The root exits after ``kill_all`` picked the session, and the scope stop fails."""
    registry = ProcessRegistry()
    stops = [False, False, True]
    session = _scoped_session(registry, monkeypatch, "proc_bulk_scope", stops)
    kill_process = registry.kill_process

    def root_exits_first(sid, **kwargs):
        if not session.exited:
            registry._finish_exited(session, 0)
        return kill_process(sid, **kwargs)

    monkeypatch.setattr(registry, "kill_process", root_exits_first)

    assert registry.kill_all() == 0
    assert session.id in registry._finished
    assert registry.kill_all() == 0, "the scope still did not stop"
    assert stops == [True], "the finished session's scope stop was not retried"
    assert registry.kill_all() == 1
    assert registry.kill_all() == 0
    assert stops == [], "a stopped scope was retried"


def _failed_scope_stop(registry, monkeypatch, stops) -> ProcessSession:
    """A long-running session whose root just exited and whose scope stop then failed."""
    session = _scoped_session(registry, monkeypatch, "proc_pending_scope", stops)
    session.started_at -= module.FINISHED_TTL_SECONDS + 1
    registry._finish_exited(session, 0)
    assert "scope_stop_failed" in registry.kill_process(session.id)
    return session


def test_ttl_pruning_keeps_a_session_whose_scope_stop_is_pending(monkeypatch):
    registry = ProcessRegistry()
    stops = [False, True]
    session = _failed_scope_stop(registry, monkeypatch, stops)

    with registry._lock:
        registry._prune_if_needed()

    assert session.id in registry._finished
    assert registry.kill_all() == 1 and stops == []
    with registry._lock:
        registry._prune_if_needed()
    assert session.id not in registry._finished, "a stopped scope is pruned as usual"


def test_capacity_pruning_keeps_a_session_whose_scope_stop_is_pending(monkeypatch):
    registry = ProcessRegistry()
    session = _failed_scope_stop(registry, monkeypatch, [False])
    for i in range(module.MAX_PROCESSES):
        registry._finished[f"proc_newer_{i}"] = _session(f"proc_newer_{i}", exited=True)

    with registry._lock:
        registry._prune_if_needed()

    assert session.id in registry._finished
    assert "proc_newer_0" not in registry._finished  # the oldest prunable one goes instead


def test_completion_read_history_is_bounded_and_distinguishes_reused_ids():
    reads = CompletionReads(limit=2)
    first, second, third = [encode_completion_identity(("completion", "proc_a", t)) for t in (1.0, 2.0, 3.0)]
    reads.record("proc_a", 1.0)
    assert not reads.covers([first, second])
    reads.record("proc_a", 2.0)
    reads.record("proc_a", 1.0)  # Reading again refreshes the entry.
    reads.record("proc_a", 3.0)
    assert reads.covers([first, third])
    assert not reads.covers([second])
    assert not reads.covers([])
