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


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("forced", [False, True])
def test_a_scoped_job_outlives_a_requested_restart_but_not_a_forced_one(tmp_path, monkeypatch, forced):
    """#178927: both shutdown sweeps leave a job in its own systemd scope running when the restart was
    requested, and the next gateway reads its output and exit code. A forced restart stops it."""
    import asyncio
    import time
    from types import SimpleNamespace

    from gateway import restart_when_idle
    from terminal_backends import process_registry as pr

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(pr, "_is_supervised_gateway_process", lambda: True)
    monkeypatch.setattr(pr, "_systemd_run_user_scope_available", lambda: True)
    monkeypatch.setattr(pr, "_build_systemd_scope_argv", lambda argv, unit_suffix, **kw: list(argv))
    monkeypatch.setattr(pr, "_stop_systemd_unit", lambda unit: True)
    monkeypatch.setattr(pr, "_checkpoint_path", lambda: tmp_path / "processes.json")
    old = pr.ProcessRegistry()
    monkeypatch.setattr(pr, "process_registry", old)
    go = tmp_path / "go"
    job = old.spawn_local(f"while [ ! -e {go} ]; do sleep 0.05; done; echo DONE", cwd=str(tmp_path), task_id="t")
    checkpoint = (tmp_path / "processes.json").read_text()

    async def stop(**_kw):
        old.kill_all(source="gateway_shutdown")
        old.kill_process(job.id, source="agent_close")

    async def cutover(_runner):
        return []

    monkeypatch.setattr(restart_when_idle, "_idle", lambda _runner: not forced)
    monkeypatch.setattr(restart_when_idle, "_try_idle_cutover", cutover)
    runner = SimpleNamespace(_restart_task_started=False, stop=stop, _restart_drain_timeout=0, _cron_drain_timeout=0,
                             _restart_after_turn_timeout=60, _describe_active_work=list,
                             _scale_to_zero_status=lambda *_a: None)

    async def restart():
        (restart_when_idle.force_restart(runner) if forced else
         restart_when_idle.request_restart(runner, detached=False, via_service=True))
        await runner._restart_task

    asyncio.run(restart())
    assert job.exited is forced
    if forced:
        return
    (tmp_path / "processes.json").write_text(checkpoint)
    new = pr.ProcessRegistry()
    assert new.recover_from_checkpoint() == 1
    go.touch()
    deadline = time.monotonic() + 20
    while new.poll(job.id)["status"] != "exited" and time.monotonic() < deadline:
        time.sleep(0.05)
    result = new.poll(job.id)
    assert (result["status"], result["exit_code"]) == ("exited", 0) and "DONE" in result["output_preview"], result


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("command, code, output", [
    ("echo first; echo err >/dev/stderr; echo last; exit 3", 3, "first\nerr\nlast"),  # reopens its own stdout
    ("sleep 30 & echo DONE", 0, "DONE"),  # a child that keeps the output open does not hold the job
])
def test_a_scoped_job_keeps_all_its_output_and_ends_with_its_command(tmp_path, monkeypatch, command, code, output):
    from terminal_backends import process_registry as pr

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(pr, "_is_supervised_gateway_process", lambda: True)
    monkeypatch.setattr(pr, "_systemd_run_user_scope_available", lambda: True)
    monkeypatch.setattr(pr, "_build_systemd_scope_argv", lambda argv, unit_suffix, **kw: list(argv))
    monkeypatch.setattr(pr, "_stop_systemd_unit", lambda unit: True)
    registry = pr.ProcessRegistry()
    job = registry.spawn_local(command, cwd=str(tmp_path), task_id="t")
    result = registry.wait(job.id, timeout=20)
    assert (result["status"], result["exit_code"]) == ("exited", code), result
    assert output in result["output"], result


@pytest.mark.platforms("linux")
def test_after_a_restart_each_profile_finds_its_own_job(tmp_path, monkeypatch):
    """The registry is shared, so the launch profile's checkpoint also lists beta's job. Only beta's own
    pass can read that job's log; adopting it from the launch profile lost its output and exit code."""
    from gateway.config import GatewayConfig
    from gateway.run import GatewayRunner, _profile_runtime_scope
    from terminal_backends import process_registry as pr

    root, beta = tmp_path, tmp_path / "profiles" / "beta"
    beta.mkdir(parents=True)
    (beta / "config.yaml").write_text("{}", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.setattr(pr, "_is_supervised_gateway_process", lambda: True)
    monkeypatch.setattr(pr, "_systemd_run_user_scope_available", lambda: True)
    monkeypatch.setattr(pr, "_build_systemd_scope_argv", lambda argv, unit_suffix, **kw: list(argv))
    monkeypatch.setattr(pr, "_stop_systemd_unit", lambda unit: True)
    old, go, jobs = pr.ProcessRegistry(), tmp_path / "go", {}
    for home in (beta, root):
        with _profile_runtime_scope(home):
            jobs[home] = old.spawn_local(f"while [ ! -e {go} ]; do sleep 0.05; done; echo DONE {home.name}; exit 7",
                                         cwd=str(home), task_id=home.name)

    runner = GatewayRunner.__new__(GatewayRunner)
    runner.config = GatewayConfig()
    runner.config.multiplex_profiles = True
    runner.config._runtime_profile_homes = [("default", root), ("beta", beta)]
    new = pr.ProcessRegistry()
    try:
        assert runner._recover_process_checkpoints(new) == 2
    finally:
        go.touch()
    for home, job in jobs.items():
        with _profile_runtime_scope(home):
            new.wait(job.id, timeout=20)
            result = new.poll(job.id)
        assert (result["status"], result.get("exit_code")) == ("exited", 7), result
        assert f"DONE {home.name}" in result["output_preview"]
