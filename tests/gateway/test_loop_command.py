"""Gateway /loop command tests — dispatch, routing capture, mid-run guard."""

import asyncio
import logging
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner
from gateway.session import SessionSource
from hermes_cli import loops
from hermes_cli.goals import manager as goals
class _FakeSessionEntry:
    session_id = "sid-gateway-loop"


class _FakeSessionStore:
    def __init__(self):
        self.entry = _FakeSessionEntry()

    def get_or_create_session(self, source, *, touch_activity=True):
        return self.entry

    def _generate_session_key(self, source):
        return "agent:main:discord:channel:loop-test"


@pytest.fixture
def loop_env(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    goals._DB_CACHE.clear()
    # Pre-warm the SessionDB cache from this sync (non-loop) context. Inside
    # the async tests, a cold cache makes GoalManager.set() kick the bounded
    # background bootstrap (loop-thread path) and wait only
    # _DB_BOOTSTRAP_INIT_WAIT_S — on a loaded CI runner the init overruns the
    # window, the goal is never persisted, and the active-goal assertion
    # flakes (main run 33455779041). Warming here removes the race entirely.
    goals._get_session_db()
    yield home
    goals._DB_CACHE.clear()


def _make_runner():
    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(
        platforms={Platform.DISCORD: PlatformConfig(enabled=True, token="token")}
    )
    runner.session_store = _FakeSessionStore()
    runner.adapters = {}
    return runner


def _make_event(text: str) -> MessageEvent:
    return MessageEvent(
        text=text,
        message_type=MessageType.TEXT,
        source=SessionSource(
            platform=Platform.DISCORD,
            chat_id="chat-loop",
            chat_type="channel",
            thread_id="thread-9",
            user_id="user-loop",
        ),
        message_id="msg-loop",
    )


@pytest.mark.asyncio
async def test_gateway_loop_create_captures_route(loop_env):
    runner = _make_runner()
    response = await GatewayRunner._handle_loop_command(runner, _make_event("/loop 5m check the deploy"))
    assert "Loop set" in response
    assert "every 5m" in response

    state = loops.load_loop("sid-gateway-loop")
    assert state is not None
    assert state.prompt == "check the deploy"
    assert state.route["platform"] == "discord"
    assert state.route["chat_id"] == "chat-loop"
    assert state.route["thread_id"] == "thread-9"


@pytest.mark.asyncio
async def test_gateway_loop_status_pause_stop(loop_env):
    runner = _make_runner()
    await GatewayRunner._handle_loop_command(runner, _make_event("/loop 5m poll CI"))

    status = await GatewayRunner._handle_loop_command(runner, _make_event("/loop status"))
    assert "poll CI" in status

    paused = await GatewayRunner._handle_loop_command(runner, _make_event("/loop pause"))
    assert "paused" in paused.lower()

    stopped = await GatewayRunner._handle_loop_command(runner, _make_event("/loop stop"))
    assert "stopped" in stopped.lower()




@pytest.mark.asyncio
async def test_post_turn_loop_completion_noop_without_inflight_tick(loop_env):
    runner = _make_runner()
    await GatewayRunner._handle_loop_command(runner, _make_event("/loop 5m poll CI"))
    entry = _FakeSessionEntry()
    # No tick fired — the ordinary user turn must not consume loop state.
    await GatewayRunner._post_turn_loop_completion(
        runner,
        session_entry=entry,
        source=None,
        final_response="regular reply LOOP_COMPLETE",
    )
    reloaded = loops.load_loop("sid-gateway-loop")
    assert reloaded.status == "active"
    assert reloaded.ticks_fired == 0


@pytest.mark.asyncio
async def test_streamed_already_sent_completes_loop_tick(loop_env):
    """A streamed wakeup must not leave awaiting_response stuck."""
    runner = _make_runner()
    await GatewayRunner._handle_loop_command(runner, _make_event("/loop 5m poll CI"))

    mgr = loops.LoopManager(session_id="sid-gateway-loop")
    mgr.state.next_due_at = time.time() - 1
    assert mgr.fire_tick() is not None
    assert mgr.state.awaiting_response is True
    assert mgr.is_due() is False

    event = _make_event("wakeup")
    event._streamed_final_response = "CI is done.\nLOOP_COMPLETE"
    # Same inputs the already_sent branch leaves for _handle_message.
    final_text = GatewayRunner._final_text_for_post_turn_hooks(None, event)
    assert final_text.strip()

    await GatewayRunner._post_turn_loop_completion(
        runner,
        session_entry=_FakeSessionEntry(),
        source=None,
        final_response=final_text,
    )
    reloaded = loops.load_loop("sid-gateway-loop")
    assert reloaded.awaiting_response is False
    assert reloaded.status == "done"


@pytest.mark.asyncio
async def test_empty_agent_result_releases_inflight_loop_tick(loop_env):
    runner = _make_runner()
    await GatewayRunner._handle_loop_command(runner, _make_event("/loop 5m poll CI"))

    mgr = loops.LoopManager(session_id="sid-gateway-loop")
    mgr.state.next_due_at = time.time() - 1
    assert mgr.fire_tick() is not None
    assert mgr.state.awaiting_response is True

    runner._post_turn_goal_continuation = AsyncMock()
    await GatewayRunner._run_post_turn_hooks(
        runner,
        agent_result={"final_response": ""},
        source=_make_event("wakeup").source,
        is_internal=True,
    )

    runner._post_turn_goal_continuation.assert_not_awaited()
    reloaded = loops.load_loop("sid-gateway-loop")
    assert reloaded.awaiting_response is False
    assert reloaded.status == "active"
    assert reloaded.next_due_at > time.time()


@pytest.mark.asyncio
async def test_failed_turn_with_text_never_drives_goal_or_until_judge(loop_env, monkeypatch):
    """A refused turn (its folder is gone) settles failed WITH text. That text is not evidence: the
    goal judge must not run on it (it burned the whole turn budget in seconds) and the /loop tick is
    released with no text, so a --until judge never grades it; the loop still reschedules."""
    from gateway.session_results import execution_result
    from hermes_cli.goals import manager as goals
    runner = _make_runner()
    await GatewayRunner._handle_loop_command(runner, _make_event("/loop 5m poll CI --until CI is green"))
    mgr = loops.LoopManager(session_id="sid-gateway-loop")
    mgr.state.next_due_at = time.time() - 1
    assert mgr.fire_tick() is not None

    judged = []
    monkeypatch.setattr(goals, "judge_goal", lambda *a, **k: judged.append(a) or ("done", "green", False, None, False))
    runner._post_turn_goal_continuation = AsyncMock()
    refusal = "⚠️ This chat's working folder no longer exists (/gone), so your message was not run."
    token = execution_result.set({"result": {"final_response": refusal, "failed": True, "completed": False}})
    try:
        await GatewayRunner._run_post_turn_hooks(
            runner, agent_result=refusal, source=_make_event("wakeup").source, is_internal=True,
        )
    finally:
        execution_result.reset(token)

    runner._post_turn_goal_continuation.assert_not_awaited()
    assert judged == []
    reloaded = loops.load_loop("sid-gateway-loop")
    assert reloaded.awaiting_response is False and reloaded.status == "active"


@pytest.mark.asyncio
@pytest.mark.parametrize("flags,evidence", [
    ({"completed": False, "partial": True, "error": "Response remained truncated"}, False),
    ({"completed": False, "partial": True, "error": None, "interrupted": False}, False),
    ({"completed": False, "partial": False, "failed": False, "turn_exit_reason": "max_iterations_reached(3/3)"}, True),
    ({"completed": True, "failed": False, "api_calls": 0, "turn_exit_reason": "blocked_by_plugin_pre_llm_call"}, False),
    ({"completed": True, "partial": False, "failed": False, "api_calls": 0}, True),
    (None, True),
], ids=["cut-off", "server-ended", "iteration-summary", "plugin-veto", "zero-call-reply", "outside-an-owner"])
async def test_only_a_real_reply_drives_goal_and_until_judge(loop_env, monkeypatch, flags, evidence):
    """A cut-off turn carries no ``failed`` key until it settles, after these hooks: its text was judged
    as an answer. The iteration limit's summary, and a turn nobody captured, are still judged."""
    from gateway.session_results import execution_result
    from hermes_cli.goals import manager as goals
    runner = _make_runner()
    await GatewayRunner._handle_loop_command(runner, _make_event("/loop 5m poll CI --until CI is green"))
    mgr = loops.LoopManager(session_id="sid-gateway-loop")
    mgr.state.next_due_at = time.time() - 1
    assert mgr.fire_tick() is not None

    judged = []
    monkeypatch.setattr(goals, "judge_goal", lambda *a, **k: judged.append(a) or ("continue", "red", False, None, False))
    monkeypatch.setattr("hermes_cli.goals.judge_goal", goals.judge_goal)
    runner._post_turn_goal_continuation = AsyncMock()
    token = execution_result.set({} if flags is None else {"result": {"final_response": "CI is", **flags}})
    try:
        await GatewayRunner._run_post_turn_hooks(
            runner, agent_result="CI is", source=_make_event("wakeup").source, is_internal=True,
        )
    finally:
        execution_result.reset(token)

    assert runner._post_turn_goal_continuation.await_count == len(judged) == int(evidence)
    reloaded = loops.load_loop("sid-gateway-loop")
    assert reloaded.awaiting_response is False and reloaded.status == "active"


@pytest.mark.asyncio
async def test_plugin_veto_preserves_goal_gate_for_next_reply(loop_env, monkeypatch):
    from gateway.session_results import execution_result

    runner = _make_runner()
    runner._queue_goal_continuation = AsyncMock()
    sid = _FakeSessionEntry.session_id
    mgr = goals.GoalManager(sid)
    mgr.set("Get CI green")
    mgr.add_gate("check-ci")
    gate = Mock(return_value=(False, 1, "CI failed"))
    judge = Mock(return_value=("done", "green", False, None, False))
    monkeypatch.setattr(goals, "run_gate", gate)
    monkeypatch.setattr(goals, "judge_goal", judge)

    async def post_turn(text, reason):
        token = execution_result.set({"result": {"final_response": text, "completed": True, "turn_exit_reason": reason}})
        try:
            await runner._run_post_turn_hooks(agent_result=text, source=_make_event("start").source, is_internal=False)
        finally:
            execution_result.reset(token)

    await post_turn("Quota exceeded", "blocked_by_plugin_pre_llm_call")
    state = goals.GoalManager(sid).state
    assert state.turns_used == state.gates[0].attempts == 0
    gate.assert_not_called()
    runner._queue_goal_continuation.assert_not_awaited()
    judge.assert_not_called()

    gate.return_value = (True, 0, "CI passed")
    await post_turn("CI passed", "text_response(finish_reason=stop)")
    gate.assert_called_once()
    judge.assert_called_once()
    assert judge.call_args.args[1] == "CI passed"
    assert goals.GoalManager(sid).state.turns_used == 1


@pytest.mark.asyncio
async def test_interrupted_turn_never_drives_goal_judge(loop_env, monkeypatch):
    """Stop must actually stop a /goal: an interrupted turn's partial text is not an answer, so the
    goal judge must not run on it. Before this gate the judge re-admitted the continuation the user
    had just cancelled."""
    from gateway.session_results import execution_result
    import hermes_cli.goals as goals_pkg

    runner = _make_runner()
    await GatewayRunner._handle_loop_command(runner, _make_event("/loop 5m poll CI --until CI is green"))
    mgr = loops.LoopManager(session_id="sid-gateway-loop")
    state = mgr.state
    assert state is not None
    due_before = time.time() - 1
    state.next_due_at = due_before
    assert mgr.fire_tick() is not None

    judged = []
    monkeypatch.setattr(goals_pkg, "judge_goal", lambda *a, **k: judged.append(a) or ("continue", "pending", False, None, False))
    runner._post_turn_goal_continuation = AsyncMock()
    partial = "Operation interrupted: waiting for model response (79.5s elapsed)."
    token = execution_result.set({"result": {"final_response": partial, "interrupted": True, "completed": False}})
    try:
        await GatewayRunner._run_post_turn_hooks(
            runner, agent_result=partial, source=_make_event("wakeup").source, is_internal=True,
        )
    finally:
        execution_result.reset(token)

    runner._post_turn_goal_continuation.assert_not_awaited()
    assert judged == []
    reloaded = loops.load_loop("sid-gateway-loop")
    assert reloaded is not None
    assert reloaded.awaiting_response is False, "the in-flight tick is released"
    assert reloaded.status == "active", "the loop keeps running; only the goal judge is skipped"
    assert reloaded.next_due_at > due_before, "the interrupted tick reschedules next_due_at"

    # Negative control: a completed (non-interrupted) turn reaches both the goal hook and the --until judge spy.
    mgr2 = loops.LoopManager(session_id="sid-gateway-loop")
    state2 = mgr2.state
    assert state2 is not None
    state2.next_due_at = time.time() - 1
    assert mgr2.fire_tick() is not None
    token = execution_result.set({"result": {"final_response": "CI still running", "interrupted": False, "completed": True}})
    try:
        await GatewayRunner._run_post_turn_hooks(
            runner, agent_result="CI still running", source=_make_event("wakeup").source, is_internal=True,
        )
    finally:
        execution_result.reset(token)
    runner._post_turn_goal_continuation.assert_awaited_once()
    assert len(judged) == 1


@pytest.mark.asyncio
async def test_goal_hook_failure_does_not_block_loop_completion(loop_env, caplog):
    runner = _make_runner()
    await GatewayRunner._handle_loop_command(runner, _make_event("/loop 5m poll CI"))

    mgr = loops.LoopManager(session_id="sid-gateway-loop")
    mgr.state.next_due_at = time.time() - 1
    assert mgr.fire_tick() is not None

    runner._post_turn_goal_continuation = AsyncMock(side_effect=RuntimeError("judge failed"))
    with caplog.at_level(logging.DEBUG, logger="gateway.run"):
        await GatewayRunner._run_post_turn_hooks(
            runner,
            agent_result={"final_response": "still working"},
            source=_make_event("wakeup").source,
            is_internal=True,
        )

    reloaded = loops.load_loop("sid-gateway-loop")
    assert reloaded.awaiting_response is False






@pytest.mark.asyncio
async def test_loop_wakeup_watcher_runs_every_sessiondb_call_off_loop_thread(loop_env):
    """Full wakeup path (slash-command loop, adapter present): list_active_loops,
    fire_tick and complete_tick must each execute on an executor thread, never
    on the event-loop thread (#92413)."""
    runner = _make_runner()
    runner._running = True
    runner._running_agents = {}

    class _Adapter:
        handled = []

        async def handle_message(self, event):
            self.handled.append(event.text)

    runner.adapters = {Platform.DISCORD: _Adapter()}
    runner._build_process_event_source = lambda evt: SimpleNamespace(
        platform=Platform.DISCORD, chat_id=evt["chat_id"], chat_type=evt["chat_type"],
        thread_id=evt["thread_id"] or None, user_id=evt["user_id"], user_name=evt["user_name"],
    )
    runner._session_key_for_source = lambda source: "agent:main:discord:channel:chat-loop"
    runner._is_user_authorized_for_source = lambda source: True  # the loop's sender is still allowed

    # A slash-command loop that is due now.
    await GatewayRunner._handle_loop_command(runner, _make_event("/loop 5m /status"))
    state = loops.load_loop("sid-gateway-loop")
    state.next_due_at = time.time() - 1
    loops.save_loop("sid-gateway-loop", state)

    loop_thread = threading.current_thread()
    on_loop_calls = []
    seen_calls = []

    def _record(name):
        # Positive count guards against a future import hoist in run.py that
        # would bypass these wrappers and leave the off-loop assertion vacuous.
        seen_calls.append(name)
        if threading.current_thread() is loop_thread:
            on_loop_calls.append(name)

    real_list = loops.list_active_loops
    real_fire = loops.LoopManager.fire_tick
    real_complete = loops.LoopManager.complete_tick

    def _list_active_loops(*a, **k):
        _record("list_active_loops")
        return real_list(*a, **k)

    def _fire_tick(self):
        _record("fire_tick")
        return real_fire(self)

    def _complete_tick(self, last_response):
        _record("complete_tick")
        return real_complete(self, last_response)

    orig_sleep = asyncio.sleep
    calls = {"n": 0}

    async def _one_pass_sleep(delay):
        calls["n"] += 1
        if calls["n"] >= 2:
            runner._running = False
        return await orig_sleep(0)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(loops, "list_active_loops", _list_active_loops)
        mp.setattr(loops.LoopManager, "fire_tick", _fire_tick)
        mp.setattr(loops.LoopManager, "complete_tick", _complete_tick)
        mp.setattr(asyncio, "sleep", _one_pass_sleep)
        await GatewayRunner._loop_wakeup_watcher(runner, interval=0)

    assert _Adapter.handled == ["/status"], _Adapter.handled
    assert seen_calls == ["list_active_loops", "fire_tick", "complete_tick"], seen_calls
    assert on_loop_calls == [], f"SessionDB calls ran on the event-loop thread: {on_loop_calls}"
    # complete_tick ran (slash-command loops complete immediately).
    assert loops.load_loop("sid-gateway-loop").ticks_fired == 1


@pytest.mark.asyncio
async def test_loop_wakeup_watcher_gates_profile_scope_on_active_loops(loop_env, monkeypatch, tmp_path):
    """A secondary profile with no ACTIVE loop must not get its runtime scope entered on
    every tick (each entry re-parses the profile's config/secrets — the dominant idle-CPU
    cost on multiplex gateways); a profile holding an active loop must still be scanned."""
    from persistence_assembly import open_persistence, profile_scope

    work_home = tmp_path / "profiles" / "work"
    work_home.mkdir(parents=True)
    work_db = open_persistence(profile_scope(home=work_home))
    goals._DB_CACHE[str(work_home)] = work_db

    scopes = [(None, None), ("work", work_home)]
    on_main_thread = []

    def _scopes(_runner):
        # profiles_to_serve() walks the filesystem: it must resolve off the loop thread.
        on_main_thread.append(threading.current_thread() is threading.main_thread())
        return scopes

    monkeypatch.setattr("gateway.run._handoff_watch_scopes", _scopes)

    entered = []

    class _SpyScope:
        def __init__(self, home):
            self.home = home

        async def __aenter__(self):
            entered.append(self.home)
            return self

        async def __aexit__(self, *exc):
            return False

    monkeypatch.setattr("gateway.run._async_profile_runtime_scope", _SpyScope)

    runner = _make_runner()
    runner.config.multiplex_profiles = True
    runner._running_agents = {}
    runner.adapters = {}

    orig_sleep = asyncio.sleep

    async def _run_one_tick():
        runner._running = True
        calls = {"n": 0}

        async def _one_pass_sleep(delay):
            calls["n"] += 1
            if calls["n"] >= 2:  # 5s connect grace, then exactly one scan pass
                runner._running = False
            return await orig_sleep(0)

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(asyncio, "sleep", _one_pass_sleep)
            await asyncio.wait_for(
                GatewayRunner._loop_wakeup_watcher(runner, interval=0), timeout=5)

    try:
        # Idle: no loop rows in the work profile's store → its scope is never entered.
        await _run_one_tick()
        assert entered == [], f"idle profile scope must not be entered; got {entered}"
        assert on_main_thread == [False], f"scopes must resolve off the loop; got {on_main_thread}"

        # An ACTIVE loop row in the work profile's store opens the gate.
        await GatewayRunner._handle_loop_command(runner, _make_event("/loop 5m poll CI"))
        raw = loops._get_session_db().state_meta.get("loop:sid-gateway-loop")
        assert raw
        work_db.state_meta.set("loop:sid-work-loop", raw)
        await _run_one_tick()
        assert entered == [work_home], (
            f"profile with an active loop must still be scanned; got {entered}")

        # A cleared loop keeps its row (status=cleared): the gate must read status, not key existence.
        entered.clear()
        cleared = loops.LoopState.from_json(raw)
        cleared.status = "cleared"
        work_db.state_meta.set("loop:sid-work-loop", cleared.to_json())
        await _run_one_tick()
        assert entered == [], f"cleared loop row must not open the gate; got {entered}"

        # Fail OPEN: a store the probe cannot open is "unknown", never "idle" — the scan runs.
        monkeypatch.setattr("gateway.run_idle_gates._profile_session_db_probe", lambda _home: None)
        await _run_one_tick()
        assert entered == [work_home], (
            f"unavailable store must fall back to the historical scan; got {entered}")
    finally:
        work_db.close()
