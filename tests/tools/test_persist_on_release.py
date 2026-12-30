"""Lifecycle kill sweeps must skip terminal(background=true, persist_on_release=true) jobs (#41225).

Background processes are killed from three agent-lifecycle paths — the release()
``kill_all`` sweep, a gateway turn timeout's ``kill_started_since``, and
``agent_close``'s owned-process loop. An explicitly persisted job must survive
all three, while an operator-driven stop still reaches it.
"""

import pytest
from unittest.mock import MagicMock, patch

from terminal_backends.process_registry import ProcessRegistry, ProcessSession, _CHECKPOINT_FIELDS


def _make_session(sid="proc_test123", task_id="t1", persist=False) -> ProcessSession:
    s = ProcessSession(id=sid, command="sleep 60", task_id=task_id, started_at=0.0)
    s.persist_on_release = persist
    return s


@pytest.fixture()
def registry():
    return ProcessRegistry()


def _fake_kill_collector(registry):
    """Replace kill_process so tests observe targeting without signalling."""
    calls = []

    def fake_kill(session_id, **kwargs):
        calls.append((session_id, kwargs))
        registry._running[session_id].exited = True
        return {"status": "killed"}

    registry.kill_process = fake_kill
    return calls


def test_kill_all_release_sweep_skips_persisted_sessions(registry):
    """The default-source kill_all (agent release()) must not kill a
    persist_on_release job owned by the task (#41225)."""
    volatile = _make_session(sid="proc_volatile", task_id="session-a")
    persisted = _make_session(sid="proc_persisted", task_id="session-a", persist=True)
    registry._running[volatile.id] = volatile
    registry._running[persisted.id] = persisted
    calls = _fake_kill_collector(registry)

    assert registry.kill_all("session-a") == 1
    assert [c[0] for c in calls] == ["proc_volatile"]
    assert persisted.exited is False


def test_gateway_turn_timeout_reap_skips_persisted_sessions(registry):
    """A timed-out turn's kill_started_since (source=gateway_turn_timeout) is a
    lifecycle sweep: a persisted job started mid-turn must survive it (#41225)."""
    persisted = _make_session(sid="proc_persisted", task_id="session-a", persist=True)
    volatile = _make_session(sid="proc_new", task_id="session-a")
    registry._running[persisted.id] = persisted
    registry._running[volatile.id] = volatile
    calls = _fake_kill_collector(registry)

    assert registry.kill_started_since("session-a", frozenset(), source="gateway_turn_timeout") == 1
    assert [c[0] for c in calls] == ["proc_new"]
    assert persisted.exited is False


def test_agent_close_owned_loop_skips_persisted_sessions(registry, monkeypatch):
    """_close_task_resources' owned-process loop (source=agent_close) walks
    list_sessions() directly, bypassing kill_all's filter: a persisted session
    must be skipped there too (#41225)."""
    from types import SimpleNamespace

    from agent import client_lifecycle
    from agent.client_lifecycle import ClientLifecycleMixin
    import terminal_backends.process_registry as registry_module

    persisted = _make_session(sid="proc_persisted", task_id="turn-1", persist=True)
    volatile = _make_session(sid="proc_volatile", task_id="turn-1")
    registry._running[persisted.id] = persisted
    registry._running[volatile.id] = volatile
    calls = _fake_kill_collector(registry)

    agent = SimpleNamespace(_process_owner_task_ids=("turn-1",))
    monkeypatch.setattr(registry_module, "process_registry", registry)
    # _close_task_resources also runs cleanup_vm/cleanup_browser/release_computer_use;
    # stub them so the loop under test is the only thing that runs.
    monkeypatch.setattr(client_lifecycle, "cleanup_vm", lambda *a, **k: None)
    monkeypatch.setattr(client_lifecycle, "cleanup_browser", lambda *a, **k: None)
    import tools.computer_use.tool as cu
    monkeypatch.setattr(cu, "release_computer_use_session", lambda *a, **k: None)

    ClientLifecycleMixin._close_task_resources(agent, "turn-1")

    assert [c[0] for c in calls] == ["proc_volatile"]
    assert all(c[1]["source"] == "agent_close" for c in calls)
    assert persisted.exited is False


def test_explicit_operator_stop_still_reaches_persisted_sessions(registry):
    """persist_on_release is an agent-lifecycle opt-out, never a protection
    against being stopped on purpose: a caller-driven source still kills."""
    persisted = _make_session(sid="proc_persisted", task_id="session-a", persist=True)
    registry._running[persisted.id] = persisted
    calls = _fake_kill_collector(registry)

    assert registry.kill_all("session-a", source="process.kill") == 1
    assert [c[0] for c in calls] == ["proc_persisted"]


def test_list_sessions_flags_persist_on_release(registry):
    """The agent_close loop reads list_sessions(); the flag must be visible
    there for it (and for the agent) to act on."""
    persisted = _make_session(sid="proc_persisted", task_id="session-a", persist=True)
    volatile = _make_session(sid="proc_volatile", task_id="session-a")
    registry._running[persisted.id] = persisted
    registry._running[volatile.id] = volatile

    entries = {e["session_id"]: e for e in registry.list_sessions()}
    assert entries["proc_persisted"].get("persist_on_release") is True
    assert "persist_on_release" not in entries["proc_volatile"]


def test_spawn_local_stamps_persist_on_release(registry, monkeypatch, tmp_path):
    """spawn_local(persist_on_release=True) stamps the flag onto the minted
    ProcessSession so every kill filter can see it (#41225)."""
    import os

    from terminal_backends import sudo as terminal_tool_sudo

    # Stay off the real hermes home: the spawn-path env sanitizer resolves the
    # real console-script install (_resolve_hermes_bin_dir), which the test
    # suite's HomeIOGuard forbids. None == "no managed install found".
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from terminal_backends import local as local_env
    monkeypatch.setattr(local_env, "_resolve_hermes_bin_dir", lambda: None)
    monkeypatch.setattr(registry, "_track_started", lambda *a, **k: None)
    monkeypatch.setattr(terminal_tool_sudo, "_rewrite_compound_background", lambda c: c)
    monkeypatch.setattr(ProcessRegistry, "_scope_argv", lambda *a, **k: None)
    fake_popen = MagicMock()
    fake_popen.pid = 4242
    monkeypatch.setattr("subprocess.Popen", MagicMock(return_value=fake_popen))

    session = registry.spawn_local(
        "python -c 'import time; time.sleep(60)'", task_id="t1", persist_on_release=True)
    assert session.persist_on_release is True

    session = registry.spawn_local("echo hi", task_id="t1")
    assert session.persist_on_release is False


def test_checkpoint_carries_persist_on_release():
    """A crash-recovery checkpoint must carry the flag, or a persisted job
    resurrects as killable by the next session's release sweep (#41225)."""
    assert "persist_on_release" in _CHECKPOINT_FIELDS


def test_gateway_restart_sweep_skips_scoped_and_persisted_sessions(registry):
    """A planned gateway restart leaves live persisted and systemd-scoped jobs
    running (#178927) while killing plain jobs and retrying stuck scopes
    (_scope_stop_pending). Definitive shutdown and explicit stops kill all."""
    plain = _make_session(sid="proc_plain", task_id="session-a")
    scoped = _make_session(sid="proc_scoped", task_id="session-a")
    scoped.systemd_unit = "hermes-worker-proc_scoped.scope"
    stuck_scope = _make_session(sid="proc_stuck", task_id="session-a")
    stuck_scope.systemd_unit = "hermes-worker-proc_stuck.scope"
    stuck_scope.exited = True
    stuck_scope._scope_stop_pending = True
    persisted = _make_session(sid="proc_persisted", task_id="session-a", persist=True)
    fg_scoped = _make_session(sid="proc_fg", task_id="session-a")
    fg_scoped.systemd_unit = "hermes-fg-123-abc.scope"
    registry._running.update({
        plain.id: plain,
        scoped.id: scoped,
        stuck_scope.id: stuck_scope,
        persisted.id: persisted,
        fg_scoped.id: fg_scoped,
    })
    calls = _fake_kill_collector(registry)

    assert registry.kill_all(source="gateway_restart") == 3
    assert {c[0] for c in calls} == {"proc_plain", "proc_stuck", "proc_fg"}
    # Clear the fake pending flag once retried so later assertions isolate live targets.
    stuck_scope._scope_stop_pending = False

    # Normal lifecycle kill (outside restart) still kills scoped non-persisted jobs.
    calls.clear()
    assert registry.kill_all("session-a", source="kill_all") == 1
    assert [c[0] for c in calls] == ["proc_scoped"]

    # Definitive host shutdown and explicit stop still kill persisted + scoped jobs.
    scoped.exited = False
    calls.clear()
    assert registry.kill_all(source="gateway_shutdown") == 2
    assert {c[0] for c in calls} == {"proc_scoped", "proc_persisted"}

    scoped.exited = False
    persisted.exited = False
    calls.clear()
    assert registry.kill_all(source="process.kill") == 2
    assert {c[0] for c in calls} == {"proc_scoped", "proc_persisted"}


def test_gateway_scoped_job_survives_restart_sweep_and_recovers(tmp_path, monkeypatch):
    """Non-PTY supervised gateway worker scope uses output_log, survives restart sweep +
    old-gateway exit, and recovers as exited with exit_code=0."""
    import time
    from terminal_backends import process_registry as pr

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    marker = tmp_path / "after_exit"
    checkpoint = tmp_path / "processes.json"
    monkeypatch.setattr(pr, "_IS_LINUX", True)
    monkeypatch.setattr(pr, "_is_supervised_gateway_process", lambda: True)
    monkeypatch.setattr(pr, "_systemd_run_user_scope_available", lambda: True)
    monkeypatch.setattr(pr, "_build_systemd_scope_argv", lambda argv, unit_suffix, **kw: list(argv))
    monkeypatch.setattr(pr, "_stop_systemd_unit", lambda unit: True)
    monkeypatch.setattr(pr, "_checkpoint_path", lambda: checkpoint)

    reg = pr.ProcessRegistry()
    s = reg.spawn_local(f"sleep 0.5; echo DONE; echo ok > {marker}", cwd=str(tmp_path), task_id="gw-task")
    assert s.systemd_unit == f"hermes-worker-{s.id}.scope"
    assert s.output_log.endswith(f"{s.id}.log")
    assert reg.kill_all(source="gateway_restart") == 0

    # Snapshot the checkpoint before the in-process reader thread retires it (simulating
    # the old gateway process crashing/exiting right after the restart sweep).
    saved_checkpoint = checkpoint.read_text()
    s._reader_finish_requested.set()
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and not marker.exists():
        time.sleep(0.05)
    assert marker.exists()
    exit_file = tmp_path / "logs" / "process-output" / f"{s.id}.exit"
    while time.monotonic() < deadline and not exit_file.exists():
        time.sleep(0.05)
    assert exit_file.exists()
    if s._reader_thread is not None:
        s._reader_thread.join(timeout=2.0)

    checkpoint.write_text(saved_checkpoint)
    reg2 = pr.ProcessRegistry()
    assert reg2.recover_from_checkpoint() >= 1
    polled = reg2.poll(s.id)
    assert polled["status"] == "exited"
    assert polled["exit_code"] == 0
    assert "DONE" in polled["output_preview"]


def test_agent_close_keeps_scoped_processes_only_on_gateway_restart(registry, monkeypatch):
    """_close_task_resources skips scoped non-persisted processes only when
    _keep_scoped_processes_on_close is set by gateway restart teardown (#178927),
    checks systemd_unit under _lock without exposing it via list_sessions(),
    and handles delegated owner_task_id distinct from task_id."""
    from types import SimpleNamespace

    import run_agent as _ra
    import terminal_backends.process_registry as _pr
    import tools.computer_use.tool as _cu
    from agent.client_lifecycle import ClientLifecycleMixin

    plain = _make_session(sid="proc_plain", task_id="delegated-1")
    scoped = _make_session(sid="proc_scoped", task_id="delegated-1")
    scoped.systemd_unit = "hermes-worker-proc_scoped.scope"
    registry._running.update({plain.id: plain, scoped.id: scoped})
    calls = _fake_kill_collector(registry)

    monkeypatch.setattr(_pr, "process_registry", registry)
    monkeypatch.setattr(_ra, "cleanup_vm", lambda *a, **k: None)
    monkeypatch.setattr(_ra, "cleanup_browser", lambda *a, **k: None)
    monkeypatch.setattr(_cu, "release_computer_use_session", lambda *a, **k: None)

    assert all("systemd_unit" not in entry for entry in registry.list_sessions())

    restart_agent = SimpleNamespace(_process_owner_task_ids=("delegated-1",), _keep_scoped_processes_on_close=True)
    ClientLifecycleMixin._close_task_resources(restart_agent, "parent-turn")
    assert [c[0] for c in calls] == ["proc_plain"]
    assert not scoped.exited

    calls.clear()
    normal_agent = SimpleNamespace(_process_owner_task_ids=("delegated-1",))
    ClientLifecycleMixin._close_task_resources(normal_agent, "parent-turn")
    assert [c[0] for c in calls] == ["proc_scoped"]
    assert scoped.exited
