import asyncio
import subprocess
import sys
import threading
import time
import types
from datetime import datetime
from unittest.mock import AsyncMock, MagicMock

import pytest

import gateway.run as gateway_run
from agent.i18n import t
from gateway.platforms.event import MessageEvent, MessageType
from gateway.restart import (
    DEFAULT_GATEWAY_SIGNAL_INTERRUPT_GRACE_TIMEOUT,
)
from gateway.session import SessionEntry, build_session_key
from tests.gateway.restart_test_helpers import make_restart_runner, make_restart_source


@pytest.mark.asyncio
async def test_restart_command_while_busy_requests_drain_without_interrupt(monkeypatch):
    # Ensure INVOCATION_ID is NOT set — systemd sets this in service mode,
    # which changes the restart call signature.
    monkeypatch.delenv("INVOCATION_ID", raising=False)
    monkeypatch.delenv("XPC_SERVICE_NAME", raising=False)
    monkeypatch.delenv("HERMES_S6_SUPERVISED_CHILD", raising=False)
    monkeypatch.delenv("HERMES_GATEWAY_EXTERNAL_SUPERVISOR", raising=False)
    # Hermeticity: neutralize the real container probe (see
    # test_restart_service_detection.py) — /.dockerenv on a containerized CI
    # runner would otherwise route via_service=True under this test.
    monkeypatch.setattr(
        "gateway.restart.is_container_restart_context", lambda: False
    )
    runner, _adapter = make_restart_runner()
    runner.request_restart = MagicMock(return_value=True)
    event = MessageEvent(
        text="/restart",
        message_type=MessageType.TEXT,
        source=make_restart_source(),
        message_id="m1",
    )
    session_key = build_session_key(event.source)
    running_agent = MagicMock()
    runner._running_agents[session_key] = running_agent

    result = await runner._handle_message(event)

    expected = t("gateway.draining", count=1)
    assert result == expected
    # Guard against the silent-degradation regression in #22266: if the i18n
    # catalog cannot be resolved (e.g. workers losing the locales path)
    # then ``t("gateway.draining", count=1)`` returns the bare key
    # ``"gateway.draining"`` instead of the formatted English string, and both
    # sides of the equality above would still match. Assert on the catalog
    # output explicitly so a broken locale resolution fails loudly here.
    assert expected != "gateway.draining"
    assert "Draining" in expected and "1" in expected
    running_agent.interrupt.assert_not_called()
    runner.request_restart.assert_called_once_with(detached=True, via_service=False)


@pytest.mark.asyncio
@pytest.mark.parametrize("busy_mode, slash_queue", [("queue", False), ("interrupt", True)],
                         ids=["followup", "slash-queue-in-interrupt-mode"])
async def test_forced_restart_keeps_queued_followup_for_shutdown_flush(
    tmp_path, monkeypatch, busy_mode, slash_queue
):
    """A turn still live when a restart closes admission (a forced restart, or one finishing in
    the idle-to-stop tick) must leave its queued follow-up for the shutdown flush to persist for
    the next process (#82381): the draining runner would only refuse and drop it."""
    from gateway.restart_when_idle import force_restart

    monkeypatch.setattr(gateway_run, "_hermes_home", tmp_path)
    monkeypatch.setattr(gateway_run, "_resolve_runtime_agent_kwargs", lambda: {"api_key": "***"})
    turn_started, release_turn = threading.Event(), threading.Event()
    agent_calls: list[str] = []

    class BlockingAgent:
        def __init__(self, **_kwargs):
            self.tools = []

        def run_conversation(self, message, conversation_history=None, task_id=None):
            agent_calls.append(message)
            turn_started.set()
            assert release_turn.wait(timeout=5), "blocked test turn was not released"
            return {"final_response": "done", "messages": conversation_history or [], "api_calls": 1}

    fake_run_agent = types.ModuleType("run_agent")
    fake_run_agent.AIAgent = BlockingAgent
    monkeypatch.setitem(sys.modules, "run_agent", fake_run_agent)

    runner, adapter = make_restart_runner()
    adapter.gateway_runner = runner
    runner._busy_input_mode = busy_mode
    runner._prefill_messages, runner._ephemeral_system_prompt = [], ""
    runner._reasoning_config, runner._provider_routing, runner._fallback_model = None, {}, None
    runner._session_db, runner._session_run_generation = None, {}
    runner.hooks.loaded_hooks = False
    flushed: list[dict] = []
    monkeypatch.setattr("gateway.shutdown_flush.flush_pending_to_file",
                        lambda pending, *, reason="shutdown": flushed.append(dict(pending)) or len(pending))

    source = make_restart_source()
    session_key = build_session_key(source)
    first = MessageEvent(text="first turn", message_type=MessageType.TEXT, source=source, message_id="first")

    async def dispatch(event):
        if event is first:
            result = await runner._run_agent(message=event.text, context_prompt="", history=[], source=source,
                                             session_id="session-82381", session_key=session_key)
            return result["final_response"]
        return await runner._handle_message(event)

    adapter.set_message_handler(dispatch)
    await adapter.handle_message(first)
    assert await asyncio.to_thread(turn_started.wait, 5)
    for _ in range(100):
        if session_key in runner._running_agents:
            break
        await asyncio.sleep(0.01)
    text = "/queue follow up" if slash_queue else "follow up"
    await adapter.handle_message(MessageEvent(text=text, message_type=MessageType.TEXT, source=source,
                                              message_id="followup"))
    queued = adapter._pending_messages[session_key]

    async def stop(**_kwargs):
        # The interrupted turn ends while admission is closed, then teardown flushes the adapter.
        task = adapter._session_tasks.get(session_key)
        release_turn.set()
        if task is not None:
            await asyncio.wait_for(asyncio.shield(task), timeout=5)
        for _ in range(5):
            await asyncio.sleep(0)
        await adapter.cancel_background_tasks()

    runner.stop = AsyncMock(side_effect=stop)
    assert force_restart(runner, detached=False, via_service=True)
    await asyncio.wait_for(runner._restart_task, timeout=5)

    assert agent_calls == ["first turn"]
    assert flushed and flushed[-1].get(session_key) is queued


def test_load_busy_text_mode_follows_input_mode_and_honors_legacy(tmp_path, monkeypatch):
    monkeypatch.setattr(gateway_run, "_hermes_home", tmp_path)
    monkeypatch.delenv("HERMES_GATEWAY_BUSY_TEXT_MODE", raising=False)
    monkeypatch.delenv("HERMES_GATEWAY_BUSY_INPUT_MODE", raising=False)

    # No knobs set → follows busy_input_mode, which defaults to interrupt.
    assert gateway_run.GatewayRunner._load_busy_text_mode() == "interrupt"

    # busy_input_mode=queue propagates to text handling (single source of truth).
    (tmp_path / "config.yaml").write_text(
        "display:\n  busy_input_mode: queue\n", encoding="utf-8"
    )
    assert gateway_run.GatewayRunner._load_busy_text_mode() == "queue"

    # Legacy explicit busy_text_mode still wins for backward compat.
    (tmp_path / "config.yaml").write_text(
        "display:\n  busy_input_mode: interrupt\n  busy_text_mode: queue\n",
        encoding="utf-8",
    )
    assert gateway_run.GatewayRunner._load_busy_text_mode() == "queue"

    # Legacy env override wins too.
    (tmp_path / "config.yaml").write_text(
        "display:\n  busy_input_mode: interrupt\n", encoding="utf-8"
    )
    monkeypatch.setenv("HERMES_GATEWAY_BUSY_TEXT_MODE", "queue")
    assert gateway_run.GatewayRunner._load_busy_text_mode() == "queue"

    # Bogus legacy value is ignored → falls through to busy_input_mode (interrupt).
    monkeypatch.setenv("HERMES_GATEWAY_BUSY_TEXT_MODE", "bogus")
    assert gateway_run.GatewayRunner._load_busy_text_mode() == "interrupt"


def test_load_signal_interrupt_grace_timeout_from_typed_config(
    tmp_path, monkeypatch, caplog
):
    monkeypatch.setattr(gateway_run, "_hermes_home", tmp_path)

    assert (
        gateway_run.GatewayRunner._load_signal_interrupt_grace_timeout()
        == DEFAULT_GATEWAY_SIGNAL_INTERRUPT_GRACE_TIMEOUT
    )

    (tmp_path / "config.yaml").write_text(
        "gateway:\n  signal_interrupt_grace_timeout: 0.25\n",
        encoding="utf-8",
    )
    assert gateway_run.GatewayRunner._load_signal_interrupt_grace_timeout() == 0.25

    (tmp_path / "config.yaml").write_text(
        "gateway:\n  signal_interrupt_grace_timeout: 0\n",
        encoding="utf-8",
    )
    assert gateway_run.GatewayRunner._load_signal_interrupt_grace_timeout() == 0.0

    (tmp_path / "config.yaml").write_text(
        "gateway:\n  signal_interrupt_grace_timeout: .inf\n",
        encoding="utf-8",
    )
    assert (
        gateway_run.GatewayRunner._load_signal_interrupt_grace_timeout()
        == DEFAULT_GATEWAY_SIGNAL_INTERRUPT_GRACE_TIMEOUT
    )

    (tmp_path / "config.yaml").write_text(
        "gateway:\n  signal_interrupt_grace_timeout: invalid\n",
        encoding="utf-8",
    )
    assert (
        gateway_run.GatewayRunner._load_signal_interrupt_grace_timeout()
        == DEFAULT_GATEWAY_SIGNAL_INTERRUPT_GRACE_TIMEOUT
    )


@pytest.mark.asyncio
async def test_request_restart_is_idempotent():
    runner, _adapter = make_restart_runner()
    runner.stop = AsyncMock()
    runner._launch_detached_restart_command = AsyncMock()

    # _run_restart is held on self._restart_task and is intentionally NOT in
    # _background_tasks, so _stop_impl's cancel loop can't abort it mid-await
    # (see #12875).
    assert runner.request_restart(detached=True, via_service=False) is True
    assert runner._restart_task is not None
    assert runner._restart_task not in runner._background_tasks
    assert runner.request_restart(detached=True, via_service=False) is False
    # Restart when idle: admission stays open until stop() begins.
    assert runner._draining is False

    await runner._restart_task

    runner._launch_detached_restart_command.assert_awaited_once_with()
    runner.stop.assert_awaited_once_with(
        restart=True, detached_restart=True, service_restart=False
    )


@pytest.mark.asyncio
async def test_request_restart_defers_stop_until_active_turn_finishes():
    """Regression for #77184: requesting turn must not enter the drain set."""
    runner, _adapter = make_restart_runner()
    runner.stop = AsyncMock()
    runner._launch_detached_restart_command = AsyncMock()
    runner._restart_after_turn_timeout = 5.0
    session_key = "agent:main:telegram:dm:123"
    runner._running_agents[session_key] = MagicMock()

    assert runner.request_restart(detached=False, via_service=True) is True
    assert runner._draining is False  # keeps serving while the turn runs

    # While the requesting turn is still active, stop() must not run.
    await asyncio.sleep(0.25)
    runner.stop.assert_not_awaited()
    assert session_key in runner._running_agents

    # Turn finishes → restart proceeds immediately (drain set empty).
    del runner._running_agents[session_key]
    await runner._restart_task

    runner.stop.assert_awaited_once_with(
        restart=True, detached_restart=False, service_restart=True
    )
    # Detached helper is only for the non-service path.
    runner._launch_detached_restart_command.assert_not_awaited()


@pytest.mark.asyncio
async def test_request_restart_waits_for_async_delegation(monkeypatch):
    runner, _adapter = make_restart_runner()
    runner.stop = AsyncMock()
    runner._restart_after_turn_timeout = 5.0
    active_delegations = [1]
    monkeypatch.setattr(
        "agent.subagents.background.active_count", lambda: active_delegations[0]
    )
    monkeypatch.setattr("agent.subagents.background.list_async_delegations", lambda: [
        {"delegation_id": "d1", "status": "running", "parent_session_id": "parent-s", "goal": "g"}
    ] if active_delegations[0] else [])

    assert runner.request_restart(detached=False, via_service=True) is True

    await asyncio.sleep(0.25)  # health: allow HX013 -- proves stop() is not reached while the delegation runs
    runner.stop.assert_not_awaited()
    assert {"kind": "delegation", "delegation_id": "d1", "session": "parent-s"}.items() <= next(
        u for u in runner._describe_active_work() if u["kind"] == "delegation").items()

    active_delegations[0] = 0
    await runner._restart_task

    runner.stop.assert_awaited_once_with(
        restart=True, detached_restart=False, service_restart=True
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("fails", ["idle_wait", "before_stop", "inside_stop"])
async def test_restart_that_fails_before_the_stop_is_logged_and_the_next_request_runs(monkeypatch, caplog, fails):
    """The restart task is held only on the runner, so nothing else logs its failure. Until stop() has
    begun the gateway keeps serving: the failure is logged, admission reopens and the next request runs.
    Once stop() has begun, the stop's own guard logs the failure and its watchdog ends the process."""
    runner, _adapter = make_restart_runner()
    runner._scale_to_zero_status = MagicMock()

    async def stop(**_kwargs):
        if fails == "inside_stop":
            runner._stop_task, runner._stop_guard_entered = object(), True
        if fails != "idle_wait":
            raise RuntimeError("stop failed")
    runner.stop = stop
    if fails == "idle_wait":
        def units(_runner):
            raise ImportError("cannot import name 'x' from 'agent.subagents.background'")
        monkeypatch.setattr("gateway.restart_when_idle.background_units", units)

    with caplog.at_level("ERROR", logger="gateway.run"):
        assert runner.request_restart(detached=False, via_service=True) is True
        await asyncio.gather(runner._restart_task, return_exceptions=True)
    failed_before_stop = [r for r in caplog.records if "before the gateway began stopping" in r.getMessage()]

    if fails == "inside_stop":
        assert failed_before_stop == [] and runner._draining is True
        return
    assert len(failed_before_stop) == 1 and failed_before_stop[0].exc_info is not None
    assert runner._draining is False and runner._restart_requested is False
    monkeypatch.undo()
    runner.stop = AsyncMock()
    assert runner.request_restart(detached=False, via_service=True) is True
    await runner._restart_task
    runner.stop.assert_awaited_once_with(restart=True, detached_restart=False, service_restart=True)


@pytest.mark.asyncio
async def test_a_restart_whose_stop_fails_before_its_guard_is_logged(monkeypatch, caplog):
    """A stop() that raises before its teardown guard is entered (arming the watchdog can fail when the
    unit hits its task limit) was logged by nothing: the restart task must log it."""
    from gateway import run_shutdown

    def arm_fails(*_args, **_kwargs):
        raise RuntimeError("can't start new thread")
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setattr(run_shutdown, "arm_shutdown_watchdog", arm_fails)
    runner, _adapter = make_restart_runner()
    runner._scale_to_zero_status = MagicMock()

    with caplog.at_level("ERROR", logger="gateway.run"):
        assert runner.request_restart(detached=False, via_service=True) is True
        await asyncio.gather(runner._restart_task, return_exceptions=True)
    logged = [r for r in caplog.records if r.exc_info and "can't start new thread" in str(r.exc_info[1])]
    assert logged, [r.getMessage() for r in caplog.records]


@pytest.mark.asyncio
async def test_a_forced_restart_that_fails_before_the_stop_gives_the_drain_budgets_back(monkeypatch):
    """A force zeroes both drain budgets for the stop it expects. When the restart fails before that
    stop, the gateway keeps serving, so its later stops drain with the budgets it had before."""
    from gateway.restart_when_idle import force_restart
    runner, _adapter = make_restart_runner()
    runner._scale_to_zero_status = MagicMock()
    runner._restart_drain_timeout, runner._cron_drain_timeout = 180.0, 60.0

    def units(_runner):
        raise ImportError("cannot import name 'x' from 'agent.subagents.background'")
    monkeypatch.setattr("gateway.restart_when_idle.background_units", units)

    assert force_restart(runner) is True
    await asyncio.gather(runner._restart_task, return_exceptions=True)
    assert (runner._restart_drain_timeout, runner._cron_drain_timeout) == (180.0, 60.0)
    assert runner._draining is False


@pytest.mark.asyncio
async def test_a_planned_stop_after_a_failed_service_restart_exits_cleanly(monkeypatch):
    """The failed restart's plan is dropped with it: a later plain stop does not exit 75, which would
    have the service manager relaunch a gateway the operator stopped."""
    from gateway.run_shutdown import _resolve_gateway_exit_verdict

    runner, _adapter = make_restart_runner()
    runner._scale_to_zero_status = MagicMock()
    runner._exit_with_failure, runner._exit_reason, runner._exit_code = False, None, None

    def units(_runner):
        raise ImportError("cannot import name 'x' from 'agent.subagents.background'")
    monkeypatch.setattr("gateway.restart_when_idle.background_units", units)

    assert runner.request_restart(detached=True, via_service=True) is True
    await asyncio.gather(runner._restart_task, return_exceptions=True)
    assert (runner._restart_via_service, runner._restart_detached) == (False, False)
    assert _resolve_gateway_exit_verdict(runner, signal_initiated_shutdown=False) is True


@pytest.mark.asyncio
async def test_a_failed_chat_restart_does_not_claim_the_next_restart(monkeypatch):
    """A /restart that fails before its stop drops its requester too: the next restart (the CLI's, an
    update's) would otherwise pass as that chat's, with no home-channel notice and no planned-restart marker."""
    runner, _adapter = make_restart_runner()
    runner._scale_to_zero_status = MagicMock()
    runner._restart_command_source = make_restart_source()

    def units(_runner):
        raise ImportError("cannot import name 'x' from 'agent.subagents.background'")
    monkeypatch.setattr("gateway.restart_when_idle.background_units", units)

    assert runner.request_restart(detached=True, via_service=False) is True
    await asyncio.gather(runner._restart_task, return_exceptions=True)
    monkeypatch.undo()
    runner.stop = AsyncMock()
    assert runner.request_restart(detached=False, via_service=True) is True
    await runner._restart_task
    assert runner._home_shutdown_broadcast_skip_reason() != "in-chat restart"


@pytest.mark.asyncio
async def test_a_failed_chat_restart_leaves_no_restart_notice_for_the_next_boot(monkeypatch):
    """/restart writes the requester's .restart_notify.json before it asks for the restart. When that
    restart fails, the notice goes with it: the next boot would tell that chat its restart succeeded."""
    from hermes_constants import get_hermes_home

    runner, _adapter = make_restart_runner()
    runner._scale_to_zero_status = MagicMock()
    runner._restart_command_source = make_restart_source()
    notice = get_hermes_home() / ".restart_notify.json"
    notice.write_text("{}", encoding="utf-8")

    def units(_runner):
        raise ImportError("cannot import name 'x' from 'agent.subagents.background'")
    monkeypatch.setattr("gateway.restart_when_idle.background_units", units)

    assert runner.request_restart(detached=True, via_service=False) is True
    await asyncio.gather(runner._restart_task, return_exceptions=True)
    assert not notice.exists()


@pytest.mark.asyncio
async def test_a_notice_that_cannot_be_removed_does_not_stop_the_recovery(monkeypatch):
    """A read-only home makes removing the notice raise; the rest of the recovery still runs."""
    from gateway.restart_when_idle import force_restart

    class ReadOnlyHome:
        def __truediv__(self, _name):
            return self

        def unlink(self, missing_ok=False):
            raise PermissionError("read-only file system")

    runner, _adapter = make_restart_runner()
    runner._scale_to_zero_status = MagicMock()
    runner._restart_command_source = make_restart_source()
    runner._restart_drain_timeout, runner._cron_drain_timeout = 180.0, 60.0
    monkeypatch.setattr("gateway.restart_when_idle.get_hermes_home", ReadOnlyHome)

    def units(_runner):
        raise ImportError("cannot import name 'x' from 'agent.subagents.background'")
    monkeypatch.setattr("gateway.restart_when_idle.background_units", units)

    assert force_restart(runner) is True
    await asyncio.gather(runner._restart_task, return_exceptions=True)
    assert runner._draining is False and getattr(runner, "_restart_force_event", None) is None
    assert (runner._restart_drain_timeout, runner._cron_drain_timeout) == (180.0, 60.0)
    assert runner._scale_to_zero_status.called


@pytest.mark.asyncio
async def test_a_failed_restart_keeps_an_external_drain_in_the_status(monkeypatch):
    """While an operator's external drain refuses new turns, a restart that fails before its stop does
    not report the gateway as running."""
    runner, _adapter = make_restart_runner()
    runner._scale_to_zero_status = MagicMock()
    runner._external_drain_active = True

    def units(_runner):
        raise ImportError("cannot import name 'x' from 'agent.subagents.background'")
    monkeypatch.setattr("gateway.restart_when_idle.background_units", units)

    assert runner.request_restart(detached=False, via_service=True) is True
    await asyncio.gather(runner._restart_task, return_exceptions=True)
    assert "running" not in [c.args[0] for c in runner._scale_to_zero_status.call_args_list]


@pytest.mark.asyncio
async def test_a_restart_wait_that_fails_while_another_stop_runs_is_still_logged(monkeypatch, caplog):
    """The restart task returns quietly only for a failure raised inside its own stop() call, which the
    stop's guard logs; a failure in the idle wait while some other stop runs is logged here."""
    runner, _adapter = make_restart_runner()
    runner._stop_task = object()  # a SIGTERM stop is under way

    def units(_runner):
        raise ImportError("cannot import name 'x' from 'agent.subagents.background'")
    monkeypatch.setattr("gateway.restart_when_idle.background_units", units)

    with caplog.at_level("WARNING", logger="gateway.run"):
        assert runner.request_restart(detached=False, via_service=True) is True
        await asyncio.gather(runner._restart_task, return_exceptions=True)
    assert [r for r in caplog.records if r.exc_info and isinstance(r.exc_info[1], ImportError)]


@pytest.mark.asyncio
async def test_restart_wait_never_interrupts_a_delegation_at_the_cap(monkeypatch):
    """Ruling 2026-11-13: the cap only warns; a live delegation keeps the restart waiting."""
    runner, _adapter = make_restart_runner()
    runner._restart_after_turn_timeout = 0.05
    runner._scale_to_zero_status = MagicMock()
    monkeypatch.setattr("agent.subagents.background.active_count", lambda: 1)
    monkeypatch.setattr("gateway.restart_when_idle.background_units",
                        lambda _r: [{"kind": "delegation", "delegation_id": "d1", "session": "parent-s"}])
    warned = asyncio.Event()
    monkeypatch.setattr("gateway.restart_when_idle.logger.warning",
                        lambda msg, *args: warned.set() if "NOT interrupted" in msg and "d1" in str(args) else None)
    waiting = asyncio.ensure_future(runner._await_active_work_before_restart())
    await asyncio.wait_for(warned.wait(), timeout=5.0)  # the cap elapsed and only warned
    assert not waiting.done()
    waiting.cancel()


@pytest.mark.asyncio
async def test_request_restart_after_turn_cap_elapsed_keeps_waiting_and_serving():
    """Ruling 2026-11-13: the cap no longer forces stop(); only a forced restart does."""
    from gateway.restart_when_idle import force_restart
    runner, _adapter = make_restart_runner()
    runner.stop = AsyncMock()
    runner._scale_to_zero_status = MagicMock()
    runner._restart_after_turn_timeout = 0.05
    runner._running_agents["agent:main:telegram:dm:1"] = MagicMock()

    warned = asyncio.Event()
    import gateway.restart_when_idle as idle_mod
    real_warning = idle_mod.logger.warning
    idle_mod.logger.warning = lambda msg, *args: (warned.set(), real_warning(msg, *args))
    try:
        assert runner.request_restart(detached=False, via_service=True) is True
        await asyncio.wait_for(warned.wait(), timeout=5.0)  # the cap elapsed while the turn ran
    finally:
        idle_mod.logger.warning = real_warning
    runner.stop.assert_not_awaited()
    assert runner._draining is False and not runner._restart_task.done()

    assert force_restart(runner) is True
    await asyncio.wait_for(runner._restart_task, timeout=2.0)
    runner.stop.assert_awaited_once_with(restart=True, detached_restart=False, service_restart=True)
    assert runner._restart_drain_timeout == 0.0


@pytest.mark.asyncio
async def test_run_restart_excluded_from_stop_cancel_loop():
    """Regression for #12875: _run_restart is held on self._restart_task and
    kept OUT of _background_tasks, and the _stop_impl cancel loop explicitly
    skips it. If it were in _background_tasks, the cancel loop (which fires
    while _run_restart is awaiting _stop_task) would propagate CancelledError
    into _stop_impl and skip _shutdown_event.set() / _exit_code = 75."""
    runner, _adapter = make_restart_runner()
    runner.stop = AsyncMock()

    # A decoy background task that SHOULD be cancelled, plus the restart task
    # that must NOT be.
    async def _decoy():
        await asyncio.sleep(0.2)

    decoy = asyncio.create_task(_decoy())
    runner._background_tasks.add(decoy)
    decoy.add_done_callback(runner._background_tasks.discard)

    assert runner.request_restart(detached=False, via_service=True) is True
    restart_task = runner._restart_task
    assert restart_task is not None
    assert restart_task not in runner._background_tasks

    # Run the real cancel loop body in isolation (mirrors _stop_impl:7234).
    runner._stop_task = None
    for _task in list(runner._background_tasks):
        if _task is runner._stop_task:
            continue
        if _task is runner._restart_task:
            continue
        _task.cancel()

    await asyncio.sleep(0)  # let cancellation settle
    assert decoy.cancelled()
    assert not restart_task.cancelled()

    await restart_task
    runner.stop.assert_awaited_once_with(
        restart=True, detached_restart=False, service_restart=True
    )


@pytest.mark.asyncio
async def test_restart_from_served_profile_chat_restarts_the_host_gateway(monkeypatch):
    """A /restart handled inside a served profile's runtime scope restarts the HOST gateway: the
    detached watcher relaunches `hermes gateway restart` under the launch home (under a named
    profile's home it exits 78 and nothing comes back), and stop() - which flushes pending
    messages under get_hermes_home() - runs outside the requester's profile scope."""
    from agent.secret_scope import current_secret_scope
    from hermes_constants import get_hermes_home

    launch_home = get_hermes_home()
    profile_home = launch_home / "profiles" / "research"
    profile_home.mkdir(parents=True)
    (profile_home / ".env").write_text("RESEARCH_ONLY_TOKEN=x\n", encoding="utf-8")

    runner, _adapter = make_restart_runner()
    seen = {}

    async def _recording_stop(**_kwargs):
        seen["stop_home"] = get_hermes_home()
        seen["stop_secret_scope"] = current_secret_scope()

    runner.stop = _recording_stop
    watcher_envs = []
    monkeypatch.setattr(gateway_run, "_resolve_hermes_bin", lambda: ["hermes"])
    monkeypatch.setattr(
        subprocess, "Popen", lambda _argv, **kwargs: watcher_envs.append(kwargs["env"]) or MagicMock()
    )

    async with gateway_run._async_profile_runtime_scope(profile_home):
        assert get_hermes_home() == profile_home
        assert runner.request_restart(detached=True, via_service=False) is True
    await runner._restart_task

    assert [env.get("HERMES_HOME") for env in watcher_envs] == [str(launch_home)]
    assert seen == {"stop_home": launch_home, "stop_secret_scope": None}


@pytest.mark.platforms("windows")
@pytest.mark.asyncio
async def test_windows_detached_restart_scrubs_gateway_marker(monkeypatch, tmp_path):
    """Faking sys.platform="win32" on Linux could not reach the real Windows
    detach branch (msvcrt/creationflags spawn, Lib/site-packages venv layout);
    this runs on the Windows CI job instead."""
    runner, _adapter = make_restart_runner()
    popen_calls = []

    monkeypatch.setattr(gateway_run, "_resolve_hermes_bin", lambda: ["hermes"])
    monkeypatch.setattr(gateway_run.os, "getpid", lambda: 321)
    monkeypatch.setenv("_HERMES_GATEWAY", "1")

    import hermes_cli._subprocess_compat as subprocess_compat

    monkeypatch.setattr(
        subprocess_compat,
        "windows_detach_popen_kwargs",
        dict,
    )

    def fake_popen(cmd, **kwargs):
        popen_calls.append((cmd, kwargs))
        return MagicMock()

    monkeypatch.setattr(subprocess, "Popen", fake_popen)

    await runner._launch_detached_restart_command()

    assert len(popen_calls) == 1
    cmd, kwargs = popen_calls[0]
    assert cmd[-3:] == ["hermes", "gateway", "restart"]
    assert kwargs["env"].get("_HERMES_GATEWAY") is None
    # The watcher is an installation-bound command: PM's bootstrap selects the
    # dependency generation at child start, no venv is captured in its env.
    from hermes_cli._launchers import runtime_command
    from pathlib import Path
    assert cmd[:3] == runtime_command(Path(gateway_run.__file__).resolve().parent.parent)[:3]
    assert kwargs["stdout"] is subprocess.DEVNULL
    assert kwargs["stderr"] is subprocess.DEVNULL


@pytest.mark.platforms("windows")
@pytest.mark.asyncio
async def test_windows_restart_respawn_is_bound_to_this_checkout(monkeypatch):
    """The watcher's bootstrap drops PYTHONPATH, so a bare ``python -m hermes_cli.main`` respawn
    from a PYTHONPATH-only checkout could not import Hermes (#152714)."""
    runner, _adapter = make_restart_runner()
    popen_calls = []
    monkeypatch.setattr(gateway_run, "_resolve_hermes_bin", lambda: [sys.executable, "-m", "hermes_cli.main"])
    import hermes_cli._subprocess_compat as subprocess_compat
    monkeypatch.setattr(subprocess_compat, "windows_detach_popen_kwargs", dict)
    monkeypatch.setattr(subprocess, "Popen", lambda cmd, **kw: popen_calls.append(cmd) or MagicMock())

    await runner._launch_detached_restart_command()

    from hermes_cli._launchers import runtime_command
    from pathlib import Path
    respawn = runtime_command(Path(gateway_run.__file__).resolve().parent.parent, python=sys.executable)
    assert popen_calls[0][-len(respawn) - 2:] == [*respawn, "gateway", "restart"]


@pytest.mark.platforms("windows")
@pytest.mark.asyncio
async def test_windows_detached_restart_watcher_keeps_console_python(monkeypatch, tmp_path):
    """The restart watcher must run sys.executable (console python) under the
    hidden-console detach kwargs — NOT swap in GUI-subsystem pythonw.exe,
    which would leave the watcher console-less and make its descendants
    flash visible conhosts (#54220/#56747).

    Faking sys.platform on Linux could not enter the Windows-only watcher
    spawn branch this asserts on, so it runs on the Windows CI job.
    """
    runner, _adapter = make_restart_runner()
    popen_calls = []
    venv_dir = tmp_path / "venv"
    site_packages = venv_dir / "Lib" / "site-packages"
    site_packages.mkdir(parents=True)

    monkeypatch.setattr(gateway_run.sys, "executable", r"C:\venv\Scripts\python.exe")
    monkeypatch.setattr(gateway_run, "_resolve_hermes_bin", lambda: ["hermes"])
    monkeypatch.setattr(gateway_run.os, "getpid", lambda: 321)
    monkeypatch.setenv("VIRTUAL_ENV", str(venv_dir))

    import hermes_cli._subprocess_compat as subprocess_compat

    monkeypatch.setattr(
        subprocess_compat,
        "windows_detach_popen_kwargs",
        lambda: {"creationflags": 0x08000200},
    )

    def fake_popen(cmd, **kwargs):
        popen_calls.append((cmd, kwargs))
        return MagicMock()

    monkeypatch.setattr(subprocess, "Popen", fake_popen)

    await runner._launch_detached_restart_command()

    assert len(popen_calls) == 1
    cmd, kwargs = popen_calls[0]
    assert cmd[0] == r"C:\venv\Scripts\python.exe"
    assert cmd[-3:] == ["hermes", "gateway", "restart"]
    assert kwargs["creationflags"] == 0x08000200


@pytest.mark.platforms("posix")
@pytest.mark.asyncio
async def test_posix_detached_restart_logs_helper_output_and_exit_status(monkeypatch, tmp_path):
    """The detached restart helper runs after the gateway exits, so a failed
    respawn used to vanish into /dev/null: the user was told the gateway is
    restarting and it stayed down. Its stderr and exit status must land in
    <HERMES_HOME>/logs/detached-restart.log (#152714)."""
    import shlex

    runner, _adapter = make_restart_runner()
    popen_calls = []

    monkeypatch.setattr(gateway_run, "_resolve_hermes_bin", lambda: ["hermes"])
    monkeypatch.setattr(gateway_run.os, "getpid", lambda: 321)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    def fake_popen(cmd, **kwargs):
        popen_calls.append((cmd, kwargs))
        return MagicMock()

    monkeypatch.setattr(subprocess, "Popen", fake_popen)

    await runner._launch_detached_restart_command()

    assert len(popen_calls) == 1
    shell_cmd = popen_calls[0][0][-1]
    log_path = tmp_path / "logs" / "detached-restart.log"
    assert log_path.parent.is_dir()
    log_arg = shlex.quote(str(log_path))
    assert "hermes gateway restart" in shell_cmd
    assert f">> {log_arg} 2>&1" in shell_cmd
    assert f'echo "detached restart exited with status $?" >> {log_arg}' in shell_cmd

    # A log that cannot be opened must still run the helper: bash skips a command whose redirect fails.
    monkeypatch.undo()  # the real Popen runs the probe
    log_path.mkdir()  # a directory at the log path cannot be opened for append, even by root
    probe = shell_cmd.replace("hermes gateway restart", "echo helper-ran")
    out = subprocess.run(["bash", "-c", probe], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30, check=False)  # noqa: ASYNC221 -- the probe shell must finish before the assert
    assert "helper-ran" in out.stdout


# ── Shutdown notification tests ──────────────────────────────────────


@pytest.mark.asyncio
async def test_shutdown_notification_uses_persisted_origin_for_colon_ids():
    """Shutdown notifications should route from persisted origin, not reparsed keys."""
    runner, adapter = make_restart_runner()
    adapter.send = AsyncMock()
    source = make_restart_source(chat_id="!room123:example.org", chat_type="group")
    source.platform = gateway_run.Platform.MATRIX
    session_key = build_session_key(source)
    runner._running_agents[session_key] = MagicMock()
    runner.session_store._entries = {
        session_key: SessionEntry(
            session_key=session_key,
            session_id="sess-1",
            created_at=datetime.now(),
            updated_at=datetime.now(),
            origin=source,
            platform=source.platform,
            chat_type=source.chat_type,
        )
    }
    runner.adapters = {gateway_run.Platform.MATRIX: adapter}

    await runner._notify_active_sessions_of_shutdown()

    assert adapter.send.await_count == 1


@pytest.mark.asyncio
async def test_drain_suppress_skips_home_channel_keeps_session_ping(tmp_path, monkeypatch):
    """A suppress_notification drain marker mutes ONLY the home-channel broadcast.

    The per-active-session interrupt ping MUST still fire (it carries the
    "your task was interrupted, message me to resume" hint). This is the core
    drain-notification-suppression contract.
    """
    from gateway.config import HomeChannel, Platform
    import gateway.drain_control as dc

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    runner, adapter = make_restart_runner()
    # A home channel distinct from the active session's chat.
    runner.config.platforms[Platform.TELEGRAM].home_channel = HomeChannel(
        platform=Platform.TELEGRAM,
        chat_id="home-42",
        name="Ops Home",
    )
    # One active session in a different chat.
    runner._running_agents["agent:main:telegram:dm:999"] = MagicMock()

    # NAS auto-update drain: marker present with suppress_notification=True.
    dc.write_drain_request(principal="nas", suppress_notification=True)

    await runner._notify_active_sessions_of_shutdown()

    # Exactly one send — the active-session ping to chat 999. The home-channel
    # broadcast to home-42 was suppressed.
    assert len(adapter.sent_calls) == 1
    sent_chat_ids = {chat_id for chat_id, _content, _meta in adapter.sent_calls}
    assert "999" in sent_chat_ids
    assert "home-42" not in sent_chat_ids
    assert "shutting down" in adapter.sent[0]




def _wedged_agent(idle_seconds: float = 4000.0) -> MagicMock:
    """Agent double whose activity summary reports it idle past the timeout."""
    agent = MagicMock()
    agent.get_activity_summary = MagicMock(
        return_value={"seconds_since_activity": idle_seconds}
    )
    return agent


def _live_agent(idle_seconds: float = 1.0) -> MagicMock:
    agent = MagicMock()
    agent.get_activity_summary = MagicMock(
        return_value={"seconds_since_activity": idle_seconds}
    )
    return agent


@pytest.mark.asyncio
async def test_request_restart_skips_wait_when_only_wedged_turns(monkeypatch):
    """A turn idle past agent.gateway_timeout must not defer the restart.

    Regression: a WhatsApp turn wedged for 30+ min pinned `hermes update`
    in "draining" for the full restart_after_turn_timeout cap — the
    after-turn wait counted the wedged agent as active work even though
    the inactivity watchdog had already declared it dead (Aug 2026).
    """
    monkeypatch.delenv("HERMES_AGENT_TIMEOUT", raising=False)
    runner, _adapter = make_restart_runner()
    runner.stop = AsyncMock()
    # A cap long enough that the test would hang without the wedge bypass.
    runner._restart_after_turn_timeout = 300.0
    runner._running_agents["agent:main:whatsapp:dm:1"] = _wedged_agent()

    assert runner.request_restart(detached=False, via_service=True) is True
    await asyncio.wait_for(runner._restart_task, timeout=5.0)

    runner.stop.assert_awaited_once_with(
        restart=True, detached_restart=False, service_restart=True
    )
    # Wedged agent stays in the map — stop() owns the interrupt from here.
    assert runner._running_agents


@pytest.mark.asyncio
async def test_request_restart_still_waits_for_live_turn_alongside_wedged(monkeypatch):
    """Mixed live + wedged: the live turn is honored, the wedged one ignored."""
    monkeypatch.delenv("HERMES_AGENT_TIMEOUT", raising=False)
    runner, _adapter = make_restart_runner()
    runner.stop = AsyncMock()
    runner._launch_detached_restart_command = AsyncMock()
    runner._restart_after_turn_timeout = 300.0
    live_key = "agent:main:telegram:dm:2"
    runner._running_agents["agent:main:whatsapp:dm:1"] = _wedged_agent()
    runner._running_agents[live_key] = _live_agent()

    assert runner.request_restart(detached=False, via_service=True) is True

    # Live turn active → stop() must not run yet, wedged turn notwithstanding.
    await asyncio.sleep(0.25)
    runner.stop.assert_not_awaited()

    # Live turn finishes → restart proceeds without waiting on the wedged one.
    del runner._running_agents[live_key]
    await asyncio.wait_for(runner._restart_task, timeout=5.0)
    runner.stop.assert_awaited_once()


def test_wedged_agent_count_disabled_timeout_counts_nothing(monkeypatch):
    """gateway_timeout=0 (unbounded turns) disables wedge detection."""
    monkeypatch.setenv("HERMES_AGENT_TIMEOUT", "0")
    runner, _adapter = make_restart_runner()
    runner._running_agents["agent:main:telegram:dm:1"] = _wedged_agent(10**6)
    assert runner._wedged_agent_count() == 0


def test_wedged_agent_count_ignores_sentinels_and_bad_summaries(monkeypatch):
    monkeypatch.delenv("HERMES_AGENT_TIMEOUT", raising=False)
    runner, _adapter = make_restart_runner()
    broken = MagicMock()
    broken.get_activity_summary = MagicMock(side_effect=RuntimeError("boom"))
    non_dict = MagicMock()  # auto-attr summary returns a MagicMock, not a dict
    runner._running_agents.update(
        {
            "pending": gateway_run._AGENT_PENDING_SENTINEL,
            "broken": broken,
            "non_dict": non_dict,
            "wedged": _wedged_agent(),
            "live": _live_agent(),
        }
    )
    assert runner._wedged_agent_count() == 1


@pytest.mark.asyncio
async def test_request_restart_skips_wait_for_cron_run_past_inflight_allowance(monkeypatch, tmp_path):
    """A cron run older than the scheduler's stale-inflight allowance is wedged: the restart proceeds.

    #115469 Defect B: a no-agent job whose delivery hung pinned ``hermes update`` in "draining" for the
    full ``restart_after_turn_timeout`` because ``_wedged_agent_count`` only ever looked at chat agents,
    so the cron unit was structurally un-skippable ("0 wedged and excluded").
    """
    import cron.scheduler as sched

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("HERMES_AGENT_TIMEOUT", raising=False)
    monkeypatch.setattr("cron.jobs.load_jobs", list)
    runner, _adapter = make_restart_runner()
    runner.stop = AsyncMock()
    runner._restart_after_turn_timeout = 300.0  # would hang the test without the wedge bypass
    assert sched.try_register_running_job("hung-delivery-job")
    try:
        with sched._running_lock:
            sched._running_since[sched._inflight_key("hung-delivery-job")] = time.time() - 702 * 60
        assert runner._wedged_agent_count() == 1 and runner._awaitable_work_count() == 0
        cron_units = [u for u in runner._describe_active_work() if u["kind"] == "cron"]
        assert cron_units[0]["job_id"] == "hung-delivery-job" and cron_units[0]["wedged"] is True

        assert runner.request_restart(detached=False, via_service=True) is True
        await asyncio.wait_for(runner._restart_task, timeout=5.0)
        runner.stop.assert_awaited_once()
    finally:
        sched.release_running_job("hung-delivery-job")


def test_wedged_cron_allowance_honours_young_runs_and_job_interval(monkeypatch, tmp_path):
    """Control: a run inside ``max(2 * interval, cron.inflight_max_minutes)`` is live work, not wedged."""
    import cron.scheduler as sched

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("cron.jobs.load_jobs", lambda: [{"id": "six-hourly-job", "schedule": {"kind": "interval", "minutes": 360}}])
    runner, _adapter = make_restart_runner()
    assert sched.try_register_running_job("six-hourly-job")
    try:
        assert runner._wedged_agent_count() == 0 and runner._awaitable_work_count() == 1
        with sched._running_lock:
            sched._running_since[sched._inflight_key("six-hourly-job")] = time.time() - 11 * 3600  # past the 30m floor, inside 2 * 6h
        assert runner._wedged_agent_count() == 0
        with sched._running_lock:
            sched._running_since[sched._inflight_key("six-hourly-job")] = time.time() - 13 * 3600
        assert runner._wedged_agent_count() == 1 and runner._awaitable_work_count() == 0
    finally:
        sched.release_running_job("six-hourly-job")


def test_wedged_cron_check_parses_jobs_once_per_run(monkeypatch, tmp_path):
    """The restart drain polls the wedged count every 0.1 s on the event loop; the job interval
    must be resolved once per in-flight run, not by a full jobs.json parse per job per tick."""
    import cron.scheduler as sched

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    loads = []
    monkeypatch.setattr("cron.jobs.load_jobs", lambda: loads.append(1) or [
        {"id": jid, "schedule": {"kind": "interval", "minutes": 360}} for jid in ("job-a", "job-b", "job-c")])
    for jid in ("job-a", "job-b", "job-c"):
        assert sched.try_register_running_job(jid)
    try:
        for _ in range(50):
            assert sched.get_wedged_job_ids() == frozenset()
        assert len(loads) == 1
        with sched._running_lock:
            sched._running_since[sched._inflight_key("job-b")] = time.time() - 13 * 3600
        assert sched.get_wedged_job_ids() == frozenset({"job-b"})
        assert len(loads) == 1
    finally:
        for jid in ("job-a", "job-b", "job-c"):
            sched.release_running_job(jid)
    assert not sched._running_allowance_s


@pytest.mark.asyncio
async def test_request_restart_skips_wait_for_scope_isolated_cron_worker(monkeypatch, tmp_path):
    """A cron run in its own restart-safe systemd scope outlives the restart: the wait must skip it.

    Its worker lives outside the gateway cgroup, so the shutdown drain deliberately leaves it
    unmarked (``mark_running_jobs_interrupted``) and its final send rides the durable delivery queue
    for the next gateway. Holding the after-turn wait for it therefore only kept the gateway in
    "draining" — refusing new turns for up to the whole ``agent.restart_after_turn_timeout`` — while
    the worker kept running (observed live: a 100-minute job held the gateway ~30 minutes).
    """
    import cron.scheduler as sched

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("cron.jobs.load_jobs", list)
    runner, _adapter = make_restart_runner()
    runner.stop = AsyncMock()
    runner._restart_after_turn_timeout = 300.0  # would hang the test without the scope bypass
    assert sched.try_register_running_job("scoped-screening-job")
    try:
        sched._record_external_cron_worker("scoped-screening-job", 4321, scope_isolated=True)
        # Counted as work (the drain still sees it), but not awaited.
        assert runner._active_work_count() == 1
        assert runner._restart_safe_cron_count() == 1
        assert runner._awaitable_work_count() == 0
        cron_units = [u for u in runner._describe_active_work() if u["kind"] == "cron"]
        assert cron_units[0]["job_id"] == "scoped-screening-job"
        assert cron_units[0]["external"] is True and cron_units[0]["restart_safe"] is True

        assert runner.request_restart(detached=False, via_service=True) is True
        await asyncio.wait_for(runner._restart_task, timeout=5.0)
        runner.stop.assert_awaited_once()
    finally:
        sched.release_running_job("scoped-screening-job")
        assert sched.get_restart_wait_cron_counts()["restart_safe"] == 0


@pytest.mark.asyncio
async def test_request_restart_still_waits_for_worker_without_its_own_scope(monkeypatch, tmp_path):
    """Control: an external worker WITHOUT its own scope dies with the gateway, so the wait holds.

    A ``degraded`` dispatch (no reachable user D-Bus) is still an external subprocess but stays in
    the gateway cgroup — a systemd stop kills it mid-run. The fix must not degrade into "never wait
    for a cron worker".
    """
    import cron.scheduler as sched

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("cron.jobs.load_jobs", list)
    runner, _adapter = make_restart_runner()
    runner._restart_after_turn_timeout = 300.0
    runner._scale_to_zero_status = MagicMock()
    assert sched.try_register_running_job("degraded-job")
    try:
        sched._record_external_cron_worker("degraded-job", 4322, scope_isolated=False)
        assert runner._restart_safe_cron_count() == 0
        assert runner._awaitable_work_count() == 1
        cron_units = [u for u in runner._describe_active_work() if u["kind"] == "cron"]
        assert cron_units[0]["external"] is True and cron_units[0]["restart_safe"] is False
        # Still awaited: the wait does not return while this run is in flight.
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(runner._await_active_work_before_restart(), timeout=0.5)
    finally:
        sched.release_running_job("degraded-job")


def _register_in_profile(monkeypatch, sched, home, job_id):
    """Claim ``job_id`` in-flight under profile ``home`` (the multiplexed ticker binds it per tick)."""
    home.mkdir(exist_ok=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    assert sched.try_register_running_job(job_id)


def test_same_job_id_scoped_in_one_profile_does_not_hide_degraded_in_another(monkeypatch, tmp_path):
    """One gateway ticks every profile, so two profiles can run ``daily-brief`` at once.

    Profile A's run is in its own scope (outlives the restart); profile B's is degraded (shares the
    gateway cgroup, dies with a systemd stop). The wait must still hold for B: counting by bare job
    ID let A's exclusion cancel the single collapsed ``daily-brief`` and restart killed B mid-run.
    """
    import cron.scheduler as sched

    monkeypatch.setattr("cron.jobs.load_jobs", list)
    runner, _adapter = make_restart_runner()
    home_a, home_b = tmp_path / "profile-a", tmp_path / "profile-b"
    try:
        _register_in_profile(monkeypatch, sched, home_a, "daily-brief")
        sched._record_external_cron_worker("daily-brief", 4321, scope_isolated=True)
        _register_in_profile(monkeypatch, sched, home_b, "daily-brief")
        sched._record_external_cron_worker("daily-brief", 4322, scope_isolated=False)

        assert runner._restart_safe_cron_count() == 1
        assert runner._awaitable_work_count() == 1
        flags = sorted(u["restart_safe"] for u in runner._describe_active_work() if u["kind"] == "cron")
        assert flags == [False, True]

        # B finishes: only the scoped run is left, and it no longer holds the wait.
        sched.release_running_job("daily-brief", home_b)
        assert runner._awaitable_work_count() == 0
    finally:
        sched.release_running_job("daily-brief", home_a)
        sched.release_running_job("daily-brief", home_b)


def test_same_job_id_wedged_in_one_profile_does_not_hide_live_run_in_another(monkeypatch, tmp_path):
    """Sibling of the scoped case for the wedged exclusion: profile A's ``daily-brief`` is past its
    in-flight allowance, profile B's is a young live run. Only A may be skipped.
    """
    import cron.scheduler as sched

    monkeypatch.delenv("HERMES_AGENT_TIMEOUT", raising=False)
    monkeypatch.setattr("cron.jobs.load_jobs", list)
    runner, _adapter = make_restart_runner()
    home_a, home_b = tmp_path / "profile-a", tmp_path / "profile-b"
    try:
        _register_in_profile(monkeypatch, sched, home_a, "daily-brief")
        with sched._running_lock:
            sched._running_since[sched._inflight_key("daily-brief")] = time.time() - 702 * 60
        _register_in_profile(monkeypatch, sched, home_b, "daily-brief")

        assert runner._wedged_agent_count() == 1
        assert runner._awaitable_work_count() == 1
    finally:
        sched.release_running_job("daily-brief", home_a)
        sched.release_running_job("daily-brief", home_b)


@pytest.mark.asyncio
async def test_forced_update_pause_replaces_a_waiting_restarts_relaunch_and_closes_admission():
    """A /restart waiting on a turn captured ``detached=True``; the update's forced pause must stop
    for the service instead of launching the detached helper, and admission closes before stop()."""
    from gateway.restart_when_idle import force_restart
    runner, _adapter = make_restart_runner()
    seen = {}

    async def _stop(**kwargs):
        seen.update(kwargs, draining=runner._draining)
    runner.stop = _stop
    runner._launch_detached_restart_command = AsyncMock()
    runner._scale_to_zero_status = MagicMock()
    runner._restart_after_turn_timeout = 60.0
    runner._running_agents["agent:main:telegram:dm:1"] = MagicMock()

    assert runner.request_restart(detached=True, via_service=False) is True
    assert force_restart(runner) is True
    await asyncio.wait_for(runner._restart_task, timeout=5.0)
    runner._launch_detached_restart_command.assert_not_awaited()
    assert seen == {"restart": True, "detached_restart": False, "service_restart": True, "draining": True}


def test_a_dequeued_completion_notice_still_holds_the_restart():
    """The watcher has taken the notice off the queue but not yet admitted its turn: not idle."""
    from gateway.restart_when_idle import background_units
    runner, _adapter = make_restart_runner()
    runner._async_notices_in_delivery = [{"type": "async_delegation", "delegation_id": "d9",
                                          "parent_session_id": "parent-s"}]
    assert {"kind": "notice", "id": "d9", "session": "parent-s"}.items() <= next(
        u for u in background_units(runner) if u["kind"] == "notice").items()


@pytest.mark.platforms("posix")  # unix control socket
@pytest.mark.asyncio
async def test_an_update_pause_adopts_a_waiting_restart_instead_of_reporting_it_stopping(tmp_path, monkeypatch):
    """A /restart is waiting on a live turn (detached helper captured). An ordinary pause-for-update
    over the real control socket must ACK ``pausing`` (an ``already_stopping`` ACK makes the updater
    stop the gateway at once, killing the turn) and take the plan over: exit for the service, no
    detached helper mid-update."""
    from gateway.control_socket import pause_gateway_for_update
    from gateway.run_bootstrap import _start_gateway_start_control_socket
    from gateway.runtime_bootstrap import TicketStore
    home = tmp_path / "boot"
    home.mkdir(mode=0o700)
    home = home.resolve()
    monkeypatch.setenv("HERMES_HOME", str(home))
    runner, _adapter = make_restart_runner()
    runner.session_runtime_descriptor = {"runtime_protocol": 1, "state": "ready", "instance_id": "i-1",
                                         "authority_epoch": 1, "served_profiles": []}
    runner.session_ticket_store = TicketStore("i-1", frozenset({str(home)}))
    runner.config.multiplex_profiles = False
    seen = {}

    async def _stop(**kwargs):
        seen.update(kwargs)
    runner.stop = _stop
    runner._launch_detached_restart_command = AsyncMock()
    runner._scale_to_zero_status = MagicMock()
    runner._running_agents["agent:main:telegram:dm:1"] = MagicMock()
    assert runner.request_restart(detached=True, via_service=False) is True

    server = await _start_gateway_start_control_socket(runner)
    assert server is not None
    try:
        ack = await asyncio.to_thread(pause_gateway_for_update, home, timeout=5.0)
    finally:
        await server.stop()
    assert ack and ack["pausing"] is True and ack["already_stopping"] is False, ack
    assert not runner._restart_task.done(), "the live turn must keep the restart waiting"
    runner._running_agents.clear()
    await asyncio.wait_for(runner._restart_task, timeout=5.0)
    runner._launch_detached_restart_command.assert_not_awaited()
    assert seen == {"restart": True, "detached_restart": False, "service_restart": True}
