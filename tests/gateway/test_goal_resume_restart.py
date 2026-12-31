"""#75362 — /goal resume must restart work, not just flip persisted state.

After a goal auto-pauses on turn-budget exhaustion, each surface's
``resume`` handler must schedule exactly one canonical
``GoalManager.next_continuation_prompt()`` turn through that surface's
existing input path:

- classic CLI  → ``self._pending_input``
- messaging gateway → the adapter FIFO (``_enqueue_fifo``)

The TUI/Desktop ``command.dispatch`` boundary is covered in
``tests/tui_gateway/test_goal_command.py``.
"""

from __future__ import annotations

import asyncio
import queue
import time
import uuid
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner
from gateway.session import SessionSource
from hermes_cli.goals import manager as goals
@pytest.fixture
def hermes_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))
    # get_hermes_home() prefers the context-local override over the env
    # var, so a set_hermes_home_override() leaked by ANY earlier test in
    # this process would silently point the goals DB at a dead tmp
    # dir and make resume enqueue nothing (CI-only flake). Pin the
    # override to THIS home so the fixture is immune to leaks.
    from hermes_constants import (
        reset_hermes_home_override,
        set_hermes_home_override,
    )

    token = set_hermes_home_override(str(home))
    goals._DB_CACHE.clear()
    # Pre-warm the SessionDB cache from sync context so async GoalManager
    # writes never race the bounded loop-thread bootstrap window on loaded
    # CI runners (goal silently unpersisted; main run 33455779041).
    goals._get_session_db()
    yield home
    try:
        reset_hermes_home_override(token)
    except Exception:
        pass
    goals._DB_CACHE.clear()


def _exhaust_budget(session_id: str, goal_text: str = "ship the benchmark"):
    """Set a 1-turn goal and drive it to budget-exhaustion auto-pause."""
    mgr = goals.GoalManager(session_id)
    mgr.set(goal_text, max_turns=1)
    with patch(
        "hermes_cli.goals.manager.judge_goal",
        return_value=("continue", "needs more steps", False, None, False),
    ):
        decision = mgr.evaluate_after_turn("worked a bit")
    assert decision["status"] == "paused"
    assert decision["should_continue"] is False
    assert "turn budget exhausted" in (mgr.state.paused_reason or "")
    return mgr


# ──────────────────────────────────────────────────────────────────────
# Classic CLI
# ──────────────────────────────────────────────────────────────────────


def _make_cli(session_id: str):
    from cli import HermesCLI

    cli = HermesCLI.__new__(HermesCLI)
    cli._pending_input = queue.Queue()
    cli.session_id = session_id
    cli.agent = MagicMock()
    cli.agent.session_id = session_id
    return cli


class TestCliResumeRestartsWork:
    def test_resume_after_budget_exhaustion_queues_continuation(self, hermes_home):
        sid = f"sid-cli-resume-{uuid.uuid4().hex}"
        cli = _make_cli(sid)
        _exhaust_budget(sid)

        cli._handle_goal_command("goal resume")

        assert not cli._pending_input.empty(), (
            "/goal resume must queue the continuation prompt on _pending_input "
            "— otherwise the goal sits idle until the user types something"
        )
        queued = cli._pending_input.get_nowait()
        assert queued.startswith("[Continuing toward your standing goal]")

        state = goals.GoalManager(sid).state
        assert state.status == "active"
        assert state.turns_used == 0

    def test_resume_without_goal_queues_nothing(self, hermes_home):
        sid = f"sid-cli-noresume-{uuid.uuid4().hex}"
        cli = _make_cli(sid)

        cli._handle_goal_command("goal resume")

        assert cli._pending_input.empty()


# ──────────────────────────────────────────────────────────────────────
# Messaging gateway
# ──────────────────────────────────────────────────────────────────────

_GW_SID = "sid-gateway-goal-resume"
_GW_KEY = "agent:main:discord:channel:goal-resume"


class _FakeSessionEntry:
    session_id = _GW_SID


class _FakeSessionStore:
    def __init__(self):
        self.entry = _FakeSessionEntry()

    def get_or_create_session(self, source, **_kwargs):
        return self.entry

    def _generate_session_key(self, source):
        return _GW_KEY


class _FakeAdapter:
    def __init__(self):
        self._pending_messages = {}


def _make_runner() -> tuple[GatewayRunner, _FakeAdapter]:
    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(
        platforms={Platform.DISCORD: PlatformConfig(enabled=True, token="token")}
    )
    runner.session_store = _FakeSessionStore()
    adapter = _FakeAdapter()
    runner.adapters = {Platform.DISCORD: adapter}
    return runner, adapter


def _resume_event() -> MessageEvent:
    return MessageEvent(
        text="/goal resume",
        message_type=MessageType.TEXT,
        source=SessionSource(
            platform=Platform.DISCORD,
            chat_id="chat-goal-resume",
            chat_type="channel",
            user_id="user-goal-resume",
        ),
        message_id="msg-goal-resume",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize('button,action', [(True, 'edit'), (False, 'edit'), (True, 'pause'), (False, 'clear')])
async def test_resume_resolves_at_claim_without_rewriting_user_text(tmp_path, monkeypatch, button, action):
    from types import SimpleNamespace
    from gateway.session_contract import SessionRef
    from gateway.session_controls import AuthorityConnection
    from persistence_assembly import close_stores_under
    from tests.gateway.test_local_source_labels import _authority, _create

    owner, store = await _authority(tmp_path, monkeypatch)
    conn = AuthorityConnection(owner, SimpleNamespace(write=lambda frame: None), {'user_id': 'owner'})
    try:
        sid = await _create(conn, owner, store, 'cli', 'chat')
        ref = SessionRef(owner.profile_id, sid)

        async def call(method, **params):
            reply = await conn.dispatch({'id': 1, 'method': method, 'params': {'session_id': sid, **params}})
            assert 'result' in reply, reply
            return reply['result']

        await call('slash.exec', command='goal original')
        await call('session.control', action='goal.pause')
        await call('prompt.submit', submission_id='first', text='busy')
        running, _ = await owner._claim_next(ref, owner.sessions[sid])
        if button:
            reply = await call('session.control', action='goal.resume')
            dispatch = {**reply['dispatch'], 'goal_resume': reply.get('goal_resume')}
        else:
            dispatch = await call('slash.exec', command='goal resume')
        original = dispatch['message']
        if not button:
            await call('prompt.submit', submission_id='human', text=original)
        params = dict(submission_id='resume', text=('@file:notes\n\n' if action == 'edit' else '') + original,
                      goal_resume=dispatch['goal_resume'], **({'display_kind': 'hidden'} if button else {}))
        sent = await call('prompt.submit', **params)
        args = {'expected_title': 'original', 'text': 'updated'} if action == 'edit' else {}
        await call('session.control', action='goal.' + action, args=args)
        owner.persistence.admissions.settle(epoch=owner.epoch, admission_id=running['admission_id'],
                                            generation=running['generation'], outcome='completed', result=None)
        row, _ = await owner._claim_next(ref, owner.sessions[sid])
        if action != 'edit':
            assert row is False  # cancelled only the stale admission; retry the validated prefix
            receipt = await call('prompt.submit', **params)
            assert receipt['admission_id'] == sent['admission_id']
            assert (receipt['status'], receipt['outcome']) == ('terminal', 'cancelled')
            row, _ = await owner._claim_next(ref, owner.sessions[sid])
            if button:
                assert row is None
            else:
                assert row['payload']['text'] == original
            return
        prefix = '' if button else original + '\n\n'
        assert row['payload']['text'] == prefix + '@file:notes\n\n' + original.replace('Goal: original', 'Goal: updated')
    finally:
        await conn.close()
        close_stores_under(owner.persistence.scope.profile_dir)


class TestGatewayResumeRestartsWork:
    @pytest.mark.asyncio
    async def test_resume_after_budget_exhaustion_enqueues_continuation(
        self, hermes_home
    ):
        runner, adapter = _make_runner()
        _exhaust_budget(_GW_SID)

        response = await GatewayRunner._handle_goal_command(runner, _resume_event())

        assert "resume" in response.lower() or "Goal" in response
        pending = adapter._pending_messages.get(_GW_KEY)
        assert pending is not None, (
            "/goal resume must enqueue the continuation on the adapter FIFO "
            "— otherwise the goal sits idle until the next real user message"
        )
        assert pending.text.startswith("[Continuing toward your standing goal]")
        # The pause/clear stale-work guard must recognize the queued turn as
        # a synthetic goal continuation so it can be cleaned up on /goal pause.
        assert GatewayRunner._is_goal_continuation_event(pending)

        state = goals.GoalManager(_GW_SID).state
        assert state.status == "active"
        assert state.turns_used == 0

    @pytest.mark.asyncio
    async def test_resume_without_goal_enqueues_nothing(self, hermes_home):
        runner, adapter = _make_runner()

        response = await GatewayRunner._handle_goal_command(runner, _resume_event())

        assert "No goal to resume" in response
        assert adapter._pending_messages == {}


# ──────────────────────────────────────────────────────────────────────
# Idle wake for a /goal waiting on a deadline alone (#180201)
# ──────────────────────────────────────────────────────────────────────

_WAIT_SID = "20260103_000000_goalwait"
_WAIT_KEY = "agent:main:discord:channel:goal-wait"
_WAIT_CHAT = "chat-goal-wait"
_CONTINUATION = "[Continuing toward your standing goal]"


def _wait_entry():
    return SimpleNamespace(
        origin=SessionSource(platform=Platform.DISCORD, chat_id=_WAIT_CHAT, chat_type="channel",
                             user_id="uid:1"),
        suspended=False, session_key=_WAIT_KEY, session_id=_WAIT_SID,
    )


class _WaitAdapter:
    def __init__(self):
        self._pending_messages = {}
        self._active_sessions = {}
        self._message_handler = object()  # an adapter that can start a turn for an idle chat
        self.handled = []
        self.events = []
        self.sent = []

    async def send(self, *_args, **_kwargs):
        self.sent.append(_args[1] if len(_args) > 1 else "")

    async def handle_message(self, event):
        event._gateway_accepted = True  # the receipt ``admit_internal_event`` requires
        self.handled.append(event.text)
        self.events.append(event)


class _WaitStore:
    """Routing index stand-in: the one session this goal's chat owns."""

    def __init__(self, entry):
        self.entry = entry

    def lookup_by_session_id(self, sid):
        return self.entry if sid == self.entry.session_id else None

    def get_or_create_session(self, source, **_kwargs):
        return self.entry


def _wait_runner(*, viewers=None):
    adapter = _WaitAdapter()
    entry = _wait_entry()
    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(
        platforms={Platform.DISCORD: PlatformConfig(enabled=True, token="token")}
    )
    runner.session_store = _WaitStore(entry)
    runner.session_authority = SimpleNamespace(viewer_automation=viewers or {})
    runner.adapters = {Platform.DISCORD: adapter}
    runner._running = True
    runner._running_agents = {}

    async def in_executor(func, *args):
        return func(*args)

    async def allow(_source, _check=None):
        return True

    runner._authorize_source_prepared = allow
    runner._run_in_executor_with_context = in_executor
    runner._restored_source = lambda restored: restored.origin
    runner._session_key_for_source = lambda _source: _WAIT_KEY
    runner._delivery_adapter_for = lambda _source: adapter
    runner._prime_revived_route = lambda *_args: None
    runner._goal_judge_runtime = lambda *_args, **_kwargs: nullcontext()
    return runner, adapter


@pytest.fixture
def wait_env(hermes_home):
    """``hermes_home`` plus the open session row the routing index resolves the goal's chat to."""
    from persistence.conversation.sessions import NewSession
    from persistence.core.identity import SessionId

    goals._get_session_db().sessions.create(NewSession(session_id=SessionId(_WAIT_SID), source="discord"))
    return hermes_home


def _park_goal(until, text="ship the benchmark"):
    mgr = goals.GoalManager(_WAIT_SID)
    mgr.set(text)
    mgr.wait_for_seconds(3600, reason="waiting on CI")
    state = mgr.state
    state.waiting_until = until
    goals.save_goal(_WAIT_SID, state)


def _goal_state():
    return goals.GoalManager(_WAIT_SID).state


def _admissions(monkeypatch, *, admit=True, refuses=""):
    """Stand in for the session authority's admission; returns the (producer, text, request_id) wakes."""
    calls = []

    async def fake_admit(runner, adapter, source, text, producer, metadata=None, **kwargs):
        calls.append((producer, text, kwargs.get("request_id")))
        if refuses:
            from persistence.core.errors import AuthorityRefusal

            raise AuthorityRefusal(refuses)
        return admit

    monkeypatch.setattr("gateway.session_automation.admit_route_wake", fake_admit)
    return calls


def _checkpoint_log(name: str):
    """A checkpointed output log inside this profile's process-output directory (``adoptable_log``)."""
    from terminal_backends.process_registry_output_log import output_dir

    directory = output_dir()
    directory.mkdir(parents=True, exist_ok=True)
    log = directory / name
    log.write_text("polling\n", encoding="utf-8")
    return log


def _write_checkpoint(session_id: str, pid: int, log=None) -> None:
    """The profile's ``processes.json`` as a managed worker's registry writes it."""
    import json

    from hermes_constants import get_hermes_home

    entry = {"session_id": session_id, "pid": pid, "pid_scope": "host"}
    if log is not None:
        entry["output_log"] = str(log)
    (get_hermes_home() / "processes.json").write_text(json.dumps([entry]), encoding="utf-8")


async def _local_restarted(hermes_home, tmp_path, monkeypatch, end_reason: str):
    """A local chat *end_reason* stamped, seen by a restarted gateway that restored it: boot restores open
    rows only, so its routing entry is pruned and its adapter never registered. ``(runner, authority, sid)``."""
    from gateway import run
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from gateway.session_authority import initialize_session_authority
    from gateway.session_controls import AuthorityConnection
    from gateway.session_local import create_local_session
    from persistence.core.identity import SessionId

    monkeypatch.setattr(run, "_load_gateway_config", lambda: {"platform_toolsets": {"cli": []}})
    profile = str(hermes_home)
    store = SessionStore(tmp_path / "sessions", GatewayConfig())
    first = SimpleNamespace(session_store=store, _session_db=store.persistence, adapters={}, _draining=False,
                            _cached_agent_for=lambda _route: None)
    first._adapter_for_source = lambda source: first.adapters.get(source.platform)
    origin = await initialize_session_authority(first, profile_id=profile, instance_id="first")
    actor = AuthorityConnection(origin, object(), {"user_id": "human", "profile_id": profile}).actor
    ref = create_local_session(origin, actor, {"request_id": "goal-local", "source": "gui",
                                               "cwd": str(tmp_path), "model": "frozen", "toolsets": []})
    entry = store.lookup_by_session_id(ref.session_id)
    origin.persistence.sessions.end(SessionId(entry.session_id), end_reason)

    # The restart: a cold routing index (the ended row's route is pruned on load) and an empty adapter map.
    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig()
    runner.session_store = SessionStore(tmp_path / "sessions", GatewayConfig())
    runner._session_db = runner.session_store.persistence
    runner.adapters = {}
    runner._draining = False
    runner._running = True
    runner._running_agents = {}
    runner._cached_agent_for = lambda _route: None
    runner._adapter_for_source = lambda source: runner.adapters.get(source.platform)

    async def in_executor(func, *args):
        return func(*args)

    runner._run_in_executor_with_context = in_executor
    runner._prime_revived_route = lambda *_args: None
    cold = await initialize_session_authority(runner, profile_id=profile, instance_id="restart")
    assert runner.session_store.lookup_by_session_id(ref.session_id) is None
    return runner, cold, ref.session_id


async def _run_one_tick(runner, monkeypatch):
    """One idle wakeup scan: the start-up grace, then exactly one store scan (goal scan, then loops)."""
    original_sleep = asyncio.sleep
    passes = {"n": 0}

    async def one_pass(delay):
        passes["n"] += 1
        if passes["n"] >= 2:
            runner._running = False
        return await original_sleep(0)

    runner._running = True
    with monkeypatch.context() as mp:
        mp.setattr(asyncio, "sleep", one_pass)
        await GatewayRunner._loop_wakeup_watcher(runner, interval=0)


class TestIdleParkedGoalWake:
    @pytest.mark.asyncio
    async def test_the_idle_wakeup_watcher_admits_one_continuation_for_an_expired_wait(self, wait_env, monkeypatch):
        runner, adapter = _wait_runner()
        _park_goal(time.time() - 1)
        calls = _admissions(monkeypatch)
        original_sleep = asyncio.sleep
        passes = {"n": 0}

        async def few_passes(delay):
            passes["n"] += 1
            if passes["n"] >= 3:
                runner._running = False
            return await original_sleep(0)

        with monkeypatch.context() as mp:
            mp.setattr(asyncio, "sleep", few_passes)
            await GatewayRunner._loop_wakeup_watcher(runner, interval=0)

        assert [producer for producer, *_ in calls] == ["goal-continuation"], calls
        assert calls[0][1].startswith(_CONTINUATION)
        # Admitted into the route's FIFO (which wakes the idle chat), never the adapter slot alone.
        assert adapter._pending_messages == {}
        assert adapter.handled == []
        assert _goal_state().waiting_until == 0.0  # settled only after the wake was committed

    @pytest.mark.asyncio
    async def test_without_a_route_to_admit_the_wake_starts_the_adapters_turn(self, wait_env, monkeypatch):
        runner, adapter = _wait_runner()
        _park_goal(time.time() - 1)
        _admissions(monkeypatch, admit=False)

        await GatewayRunner._parked_goal_wakeup(runner, None, set())

        assert adapter.handled and adapter.handled[0].startswith(_CONTINUATION)
        event = adapter.events[0]
        # An automation turn (as a /loop tick and a heartbeat wake are), never a human reply.
        assert event.internal is True
        assert event.metadata["gateway_session_key"] == _WAIT_KEY
        assert adapter._pending_messages == {}
        assert _goal_state().waiting_until == 0.0

    @pytest.mark.asyncio
    @pytest.mark.parametrize("failure", ["refused", "declined"])
    async def test_a_wake_that_cannot_be_delivered_keeps_the_barrier_for_the_next_tick(
            self, wait_env, monkeypatch, failure):
        runner, adapter = _wait_runner()
        deadline = time.time() - 1
        _park_goal(deadline)
        if failure == "refused":
            _admissions(monkeypatch, refuses="storage_unavailable")
        else:
            _admissions(monkeypatch, admit=False)
            adapter._message_handler = None  # no classic turn to fall back to either

        await GatewayRunner._parked_goal_wakeup(runner, None, set())

        assert adapter.handled == []
        assert adapter._pending_messages == {}
        assert _goal_state().waiting_until == deadline  # nothing ran, so the wait stands

        adapter._message_handler = object()
        calls = _admissions(monkeypatch)
        await GatewayRunner._parked_goal_wakeup(runner, None, set())

        assert len(calls) == 1
        assert _goal_state().waiting_until == 0.0  # the retry settled it

    @pytest.mark.asyncio
    async def test_a_draining_gateway_rejects_the_wake_and_the_barrier_waits_for_the_restart(
            self, wait_env, monkeypatch):
        runner, adapter = _wait_runner()
        _park_goal(time.time() - 1)
        _admissions(monkeypatch, admit=False)
        adapter.gateway_runner = SimpleNamespace(_draining=True)  # a restart in progress discards new work

        await GatewayRunner._parked_goal_wakeup(runner, None, set())

        assert adapter.handled == []
        assert adapter._pending_messages == {}
        assert _goal_state().waiting_until  # rejected, not lost: the wait stands for the next tick

        del adapter.gateway_runner
        await GatewayRunner._parked_goal_wakeup(runner, None, set())

        assert adapter.handled and adapter.handled[0].startswith(_CONTINUATION)
        assert _goal_state().waiting_until == 0.0

    @pytest.mark.asyncio
    async def test_a_deferred_goal_wake_holds_its_due_loop_and_its_wait(self, wait_env, monkeypatch):
        from hermes_cli import loops as loop_state

        runner, adapter = _wait_runner()
        _park_goal(time.time() - 1)
        loop_state.LoopManager(session_id=_WAIT_SID).set("poll CI", interval_seconds=60)  # due now
        _admissions(monkeypatch, refuses="storage_unavailable")

        await _run_one_tick(runner, monkeypatch)
        deadline = _goal_state().waiting_until
        assert deadline  # the goal wake was refused: the wait stays parked for its retry
        assert loop_state.load_loop(_WAIT_SID).ticks_fired == 0  # the loop after it in the tick must not fire

        calls = _admissions(monkeypatch)
        await _run_one_tick(runner, monkeypatch)

        assert [producer for producer, *_ in calls] == ["goal-continuation"]
        assert _goal_state().waiting_until == 0.0  # the retry admitted and settled it
        assert loop_state.load_loop(_WAIT_SID).ticks_fired == 0  # the running goal owns the boundary
        assert adapter._pending_messages == {}

    @pytest.mark.asyncio
    async def test_a_wait_that_has_not_expired_is_left_parked(self, wait_env, monkeypatch):
        runner, adapter = _wait_runner()
        deadline = time.time() + 3600
        _park_goal(deadline)
        calls = _admissions(monkeypatch)

        await GatewayRunner._parked_goal_wakeup(runner, None, set())

        assert calls == []
        assert adapter.handled == []
        assert adapter._pending_messages == {}
        assert _goal_state().waiting_until == deadline

    @pytest.mark.asyncio
    async def test_a_turn_in_flight_keeps_the_wake_for_the_next_idle_scan(self, wait_env, monkeypatch):
        runner, adapter = _wait_runner()
        _park_goal(time.time() - 1)
        calls = _admissions(monkeypatch)
        runner._running_agents[_WAIT_KEY] = object()

        await GatewayRunner._parked_goal_wakeup(runner, None, set())
        assert calls == []
        assert adapter.handled == []
        assert _goal_state().waiting_until  # still parked, for the scan that finds no turn running

        del runner._running_agents[_WAIT_KEY]
        await GatewayRunner._parked_goal_wakeup(runner, None, set())

        assert len(calls) == 1
        assert _goal_state().waiting_until == 0.0

    @pytest.mark.asyncio
    @pytest.mark.parametrize("drop", ["cleared", "replaced", "unparked"])
    async def test_a_wake_is_dropped_when_the_goal_changed_after_the_scan(self, wait_env, monkeypatch, drop):
        from hermes_cli.goals import list_parked_goals

        runner, adapter = _wait_runner()
        _park_goal(time.time() - 1)
        scanned = list_parked_goals()  # what the tick listed, before the write below landed
        assert [sid for sid, _state in scanned] == [_WAIT_SID]
        calls = _admissions(monkeypatch)
        mgr = goals.GoalManager(_WAIT_SID)
        if drop == "cleared":
            mgr.clear()
        elif drop == "replaced":
            mgr.set("a different objective")
        else:
            mgr.stop_waiting()  # /goal unwait, or the /goal resume that queues its own continuation
        monkeypatch.setattr("hermes_cli.goals.list_parked_goals", lambda: scanned)

        await GatewayRunner._parked_goal_wakeup(runner, None, set())

        assert calls == []
        assert adapter.handled == []
        assert adapter._pending_messages == {}

    @pytest.mark.asyncio
    async def test_an_attached_viewer_keeps_driving_its_own_goal(self, wait_env, monkeypatch):
        connection = SimpleNamespace(subscriptions={_WAIT_CHAT: object()})
        runner, adapter = _wait_runner(viewers={_WAIT_CHAT: connection})
        _park_goal(time.time() - 1)
        calls = _admissions(monkeypatch)

        await GatewayRunner._parked_goal_wakeup(runner, None, set())
        assert calls == []
        assert adapter.handled == []

    def test_a_parked_goal_holds_an_idle_exiting_gateway(self, wait_env):
        from gateway import run_idle_exit

        assert run_idle_exit._store_gates_busy([wait_env]) is None
        _park_goal(time.time() + 60)  # its wake is due here, not on the next start

        assert run_idle_exit._store_gates_busy([wait_env]) == f"active goal in {wait_env}"

        goals.GoalManager(_WAIT_SID).clear()
        assert run_idle_exit._store_gates_busy([wait_env]) is None

    def test_a_parked_goal_in_an_ended_session_does_not_hold_an_idle_exit(self, wait_env):
        from gateway import run_idle_exit
        from persistence.core.identity import SessionId

        _park_goal(time.time() + 60)
        assert run_idle_exit._store_gates_busy([wait_env]) == f"active goal in {wait_env}"

        goals._get_session_db().sessions.end(SessionId(_WAIT_SID), "cli_close")

        assert run_idle_exit._store_gates_busy([wait_env]) is None
        assert _goal_state().waiting_until  # the row stays for a manual resume, just not this process's work

    @pytest.mark.asyncio
    async def test_a_vanished_viewers_parked_goal_still_wakes_and_holds_idle_exit(self, wait_env, monkeypatch):
        from gateway import run_idle_exit
        from hermes_cli.goals import store_has_parked_goal
        from persistence.core.identity import SessionId

        runner, _adapter = _wait_runner()
        _park_goal(time.time() - 1)
        # Losing the viewer socket starts the orphan timer, which ends the row with this reason. Nobody
        # closed the chat, so its parked goal still belongs to this gateway.
        goals._get_session_db().sessions.end(SessionId(_WAIT_SID), "ws_orphan_reap")
        calls = _admissions(monkeypatch)

        assert store_has_parked_goal(goals._get_session_db(), live_sessions_only=True) is True
        assert run_idle_exit._store_gates_busy([wait_env]) == f"active goal in {wait_env}"

        await GatewayRunner._parked_goal_wakeup(runner, None, set())

        assert len(calls) == 1
        assert _goal_state().waiting_until == 0.0

    @pytest.mark.asyncio
    async def test_an_orphan_reaped_local_session_restores_its_adapter_and_wakes(self, hermes_home, tmp_path,
                                                                                 monkeypatch):
        """A restart restores only open local rows, so an orphan-reaped chat has no ``LocalSessionAdapter``
        in the map yet. The wake restores its route — which is what registers that adapter — instead of
        deferring forever as "no adapter for local" (#181114)."""
        from gateway.session_local import LocalSessionAdapter

        runner, authority, sid = await _local_restarted(hermes_home, tmp_path, monkeypatch, "ws_orphan_reap")
        assert sid not in authority.sessions  # an orphan-reaped row is not a boot restore
        assert Platform.LOCAL not in runner.adapters

        mgr = goals.GoalManager(sid)
        mgr.set("ship the benchmark")
        mgr.wait_for_seconds(3600, reason="waiting on CI")
        mgr.state.waiting_until = time.time() - 1
        goals.save_goal(sid, mgr.state)
        calls = _admissions(monkeypatch)

        await GatewayRunner._parked_goal_wakeup(runner, None, set())

        local = runner.adapters[Platform.LOCAL]
        assert isinstance(local, LocalSessionAdapter) and local.authority is authority
        assert sid in authority.sessions  # the restore reopened the chat under the same receipt
        assert [producer for producer, *_ in calls] == ["goal-continuation"], calls
        assert goals.GoalManager(sid).state.waiting_until == 0.0  # settled only after the wake ran

    @pytest.mark.asyncio
    @pytest.mark.parametrize("reason", ["ws_orphan_reap", "startup_orphan_reap", "cli_close"])
    async def test_parked_goal_after_local_owner_restart(self, hermes_home, tmp_path, monkeypatch, reason):
        """Restart leaves an orphan-ended local chat's route unregistered; its receipt still names the
        conversation, so the wake it was owed runs. A viewer's own close is not an orphan: it stays dormant."""
        runner, _authority, sid = await _local_restarted(hermes_home, tmp_path, monkeypatch, reason)
        mgr = goals.GoalManager(sid)
        mgr.set("ship the benchmark")
        mgr.wait_for_seconds(3600, reason="waiting on CI")
        mgr.state.waiting_until = time.time() - 1
        goals.save_goal(sid, mgr.state)
        calls = _admissions(monkeypatch)

        await GatewayRunner._parked_goal_wakeup(runner, None, set())

        if reason == "cli_close":  # a person closed the chat: the parked goal is theirs to resume by hand
            assert calls == []
            assert goals.GoalManager(sid).state.waiting_until
        else:
            assert [producer for producer, *_ in calls] == ["goal-continuation"], calls
            assert goals.GoalManager(sid).state.waiting_until == 0.0

    @pytest.mark.asyncio
    async def test_deliberately_archived_goal_stays_dormant(self, wait_env, monkeypatch):
        from hermes_cli.goals import store_has_parked_goal
        from persistence.core.identity import SessionId

        runner, adapter = _wait_runner()
        _park_goal(time.time() - 1)
        db = goals._get_session_db()
        db.sessions.set_archived(SessionId(_WAIT_SID), True)  # its owner archived the chat on purpose
        calls = _admissions(monkeypatch)

        assert store_has_parked_goal(db, live_sessions_only=True) is False
        await GatewayRunner._parked_goal_wakeup(runner, None, set())
        assert calls == [] and adapter.handled == []
        assert _goal_state().waiting_until  # dormant, not spent: a manual resume still finds it

        # The idle sweep's own archive is not a decision: the goal is still this gateway's to wake.
        db.sessions.set_archived(SessionId(_WAIT_SID), False)
        assert db.maintenance.auto_archive_lineage(SessionId(_WAIT_SID)) is True
        assert store_has_parked_goal(db, live_sessions_only=True) is True

        await GatewayRunner._parked_goal_wakeup(runner, None, set())

        assert len(calls) == 1
        assert _goal_state().waiting_until == 0.0

    @pytest.mark.asyncio
    async def test_idle_goal_checks_the_sender_before_admission(self, wait_env, monkeypatch):
        runner, adapter = _wait_runner()
        _park_goal(time.time() - 1)
        calls = _admissions(monkeypatch)
        denied = []

        async def deny(source, _check=None):
            denied.append(source.chat_id)
            return False

        runner._authorize_source_prepared = deny

        await GatewayRunner._parked_goal_wakeup(runner, None, set())

        assert denied == [_WAIT_CHAT]
        assert calls == []  # admission borrows the route's credentials: never for a sender who lost access
        assert adapter.handled == [] and adapter._pending_messages == {}
        assert _goal_state().waiting_until  # a refusal keeps the wait for the retry, never spends it

    @pytest.mark.asyncio
    async def test_wait_expiring_between_goal_and_loop_scans_retries_once(self, wait_env, monkeypatch):
        from hermes_cli import loops as loop_state
        from hermes_cli.goals import wait_wake

        runner, _adapter = _wait_runner()
        deadline = 1000.0
        _park_goal(deadline)
        loop_state.LoopManager(session_id=_WAIT_SID).set("poll CI", interval_seconds=60)  # due now
        calls = _admissions(monkeypatch)
        # The goal scan reads the barrier still watching; by the loop scan's read it has lifted.
        reads = iter((deadline - 1, deadline + 1))
        monkeypatch.setattr(wait_wake, "time", SimpleNamespace(time=lambda: next(reads, deadline + 1)))

        await _run_one_tick(runner, monkeypatch)

        assert loop_state.load_loop(_WAIT_SID).ticks_fired == 0  # the loop does not spend the goal's wake
        assert _goal_state().waiting_until == deadline  # read, not settled, by the loop scan

        await _run_one_tick(runner, monkeypatch)  # the retry: the same barrier is now the goal's to wake

        assert [producer for producer, *_ in calls] == ["goal-continuation"]
        assert _goal_state().waiting_until == 0.0
        assert loop_state.load_loop(_WAIT_SID).ticks_fired == 0  # the resumed goal still owns the boundary

    @pytest.mark.asyncio
    @pytest.mark.parametrize("reason", ["new_session", "tui_close"])
    async def test_a_closed_chats_parked_goal_stays_closed(self, wait_env, monkeypatch, reason):
        from hermes_cli.goals import store_has_parked_goal
        from persistence.core.identity import SessionId

        runner, _adapter = _wait_runner()
        _park_goal(time.time() - 1)
        goals._get_session_db().sessions.end(SessionId(_WAIT_SID), reason)
        calls = _admissions(monkeypatch)

        assert store_has_parked_goal(goals._get_session_db(), live_sessions_only=True) is False
        await GatewayRunner._parked_goal_wakeup(runner, None, set())

        assert calls == []
        assert _goal_state().waiting_until  # saved for a manual resume, never woken by this process

    def test_a_judged_wait_at_the_budget_pauses_instead_of_parking(self, hermes_home):
        """The turn that just ran was the last one, and the judge asked for a wait: parking would leave
        no turn to continue with, so the budget pause wins over setting the barrier."""
        sid = f"sid-budget-wait-{uuid.uuid4().hex}"
        mgr = goals.GoalManager(sid)
        mgr.set("ship the benchmark", max_turns=1)
        with patch("hermes_cli.goals.manager.judge_goal",
                   return_value=("wait", "waiting on CI", False, {"seconds": 600}, False)):
            decision = mgr.evaluate_after_turn("worked a bit")

        assert decision["status"] == "paused" and decision["should_continue"] is False
        assert (mgr.state.paused_reason or "").startswith("turn budget exhausted")
        assert mgr.state.waiting_until == 0.0  # never parked on a barrier the goal could not retry

    def _park_exhausted(self, *, budget: int, used: int) -> None:
        mgr = goals.GoalManager(_WAIT_SID)
        mgr.set("ship the benchmark", max_turns=budget)
        mgr.wait_for_seconds(3600, reason="waiting on CI")
        mgr.state.waiting_until = time.time() - 1
        mgr.state.turns_used = used
        goals.save_goal(_WAIT_SID, mgr.state)

    @pytest.mark.asyncio
    async def test_an_exhausted_parked_goal_pauses_on_the_idle_wake(self, wait_env, monkeypatch):
        """A parked goal persisted before the budget check existed: its wait lifted, but it has no turn
        left, so the wake pauses it (and says so) instead of queueing a continuation it cannot judge."""
        runner, adapter = _wait_runner()
        self._park_exhausted(budget=2, used=2)
        calls = _admissions(monkeypatch)

        await GatewayRunner._parked_goal_wakeup(runner, None, set())

        state = _goal_state()
        assert calls == [] and adapter.handled == []  # no continuation queued
        assert state.status == "paused" and (state.paused_reason or "").startswith("turn budget exhausted")
        assert state.waiting_until == 0.0  # the spent barrier is cleared with the pause
        assert adapter.sent and "turns used" in adapter.sent[-1]

    @pytest.mark.asyncio
    async def test_an_exhausted_goal_never_pauses_over_an_in_flight_turn(self, wait_env, monkeypatch):
        """A turn owns the idle boundary: its own post-turn judgment decides the goal, so the wake must
        not pause it mid-turn just because the budget is spent."""
        runner, _adapter = _wait_runner()
        self._park_exhausted(budget=2, used=2)
        runner._running_agents[_WAIT_KEY] = object()  # a turn owns the idle boundary
        calls = _admissions(monkeypatch)

        await GatewayRunner._parked_goal_wakeup(runner, None, set())

        assert calls == []
        assert _goal_state().status == "active"  # untouched until the turn settles

    @pytest.mark.asyncio
    async def test_a_parked_goal_with_budget_left_still_wakes(self, wait_env, monkeypatch):
        runner, _adapter = _wait_runner()
        self._park_exhausted(budget=3, used=2)
        calls = _admissions(monkeypatch)

        await GatewayRunner._parked_goal_wakeup(runner, None, set())

        assert [producer for producer, *_ in calls] == ["goal-continuation"], calls
        assert _goal_state().waiting_until == 0.0

    def test_a_replaced_goal_is_not_paused_by_the_wake(self, wait_env, monkeypatch):
        import gateway.run_goals_wakeup as wakeup

        self._park_exhausted(budget=1, used=1)

        def replaced_then_lifted(*_args, **_kwargs):
            goals.GoalManager(_WAIT_SID).set("a different objective")  # replaced mid-check
            return False

        monkeypatch.setattr(wakeup, "barrier_still", replaced_then_lifted)
        runner, _adapter = _wait_runner()

        assert runner._pause_exhausted_goal_wait(_WAIT_SID) is None  # the stale write is refused

        fresh = goals.GoalManager(_WAIT_SID).state
        assert (fresh.goal, fresh.status) == ("a different objective", "active")
        assert not fresh.paused_reason and not fresh.waiting_until

    @pytest.mark.asyncio
    async def test_a_worker_process_in_the_checkpoint_keeps_the_goal_parked(self, wait_env, monkeypatch):
        """A managed worker's poller lives in ITS registry, not this interpreter's: only the profile's
        processes.json checkpoint can still see it. The goal waits while the host PID is alive and wakes
        once it is not."""
        import json
        import sys

        from hermes_constants import get_hermes_home

        worker = await asyncio.create_subprocess_exec(sys.executable, "-c", "import time; time.sleep(60)")
        try:
            (get_hermes_home() / "processes.json").write_text(json.dumps([{
                "session_id": "proc-worker-poller", "pid": worker.pid, "pid_scope": "host",
                "command": "poll the tracker"}]), encoding="utf-8")
            runner, adapter = _wait_runner()
            mgr = goals.GoalManager(_WAIT_SID)
            mgr.set("ship the benchmark")
            mgr.wait_on_session("proc-worker-poller", reason="waiting on the worker's poller")
            calls = _admissions(monkeypatch)

            await GatewayRunner._parked_goal_wakeup(runner, None, set())

            assert calls == [] and adapter.handled == []
            assert _goal_state().waiting_on_session == "proc-worker-poller"  # still live, still parked

            worker.kill()
            await worker.wait()
            await GatewayRunner._parked_goal_wakeup(runner, None, set())

            assert [producer for producer, *_ in calls] == ["goal-continuation"], calls
            assert _goal_state().waiting_until == 0.0  # settled only after the wake ran
        finally:
            if worker.returncode is None:
                worker.kill()
                await worker.wait()

    @pytest.mark.asyncio
    async def test_a_durable_delegation_keeps_the_goal_parked(self, wait_env, monkeypatch):
        """A restarted profile has no in-process delegation records; the ledger row still owes the
        result, so the delegation wait holds until that row completes."""
        from tests.fixtures.storage_holder import raw_holder

        runner, adapter = _wait_runner()
        mgr = goals.GoalManager(_WAIT_SID)
        mgr.set("ship the benchmark")
        mgr.wait_for_seconds(3600, reason="waiting on a subagent", on_delegations=1)
        db = goals._get_session_db()
        now = time.time()

        def insert(conn):
            conn.execute("INSERT INTO async_delegations (delegation_id, origin_session, state, dispatched_at, "
                         "updated_at, parent_session_id) VALUES (?, ?, 'running', ?, ?, ?)",
                         ("deleg_durable_1", _WAIT_KEY, now, now, _WAIT_SID))

        raw_holder(db)._execute_write(insert)
        calls = _admissions(monkeypatch)

        await GatewayRunner._parked_goal_wakeup(runner, None, set())

        assert calls == [] and adapter.handled == []
        assert _goal_state().waiting_until  # the ledger still owes the result

        def complete(conn):
            conn.execute("UPDATE async_delegations SET state='completed', completed_at=? WHERE delegation_id=?",
                         (time.time(), "deleg_durable_1"))

        raw_holder(db)._execute_write(complete)
        await GatewayRunner._parked_goal_wakeup(runner, None, set())

        assert [producer for producer, *_ in calls] == ["goal-continuation"], calls
        assert _goal_state().waiting_until == 0.0

    def _park_on_worker(self, session_id: str) -> None:
        mgr = goals.GoalManager(_WAIT_SID)
        mgr.set("ship the benchmark")
        mgr.wait_on_session(session_id, reason="waiting on the worker's poller")

    @pytest.mark.asyncio
    async def test_a_checkpointed_log_process_counts_only_while_its_pid_lives(self, wait_env, monkeypatch):
        """A worker log's presence is not proof of work: without a recorded exit the host PID decides,
        and the log's own exit file is what lifts the wait."""
        import sys

        from terminal_backends.process_registry_output_log import _exit_path

        log = _checkpoint_log("goal-wait-log.log")
        worker = await asyncio.create_subprocess_exec(sys.executable, "-c", "import time; time.sleep(60)")
        try:
            _write_checkpoint("goal-wait-log", worker.pid, log)
            self._park_on_worker("goal-wait-log")
            runner, _adapter = _wait_runner()
            calls = _admissions(monkeypatch)

            await GatewayRunner._parked_goal_wakeup(runner, None, set())
            assert calls == [] and _goal_state().waiting_on_session == "goal-wait-log"  # PID still owns it

            _exit_path(log).write_text("0\n", encoding="utf-8")  # the job recorded its own exit
            await GatewayRunner._parked_goal_wakeup(runner, None, set())
            assert [producer for producer, *_ in calls] == ["goal-continuation"], calls
            assert _goal_state().waiting_until == 0.0
        finally:
            if worker.returncode is None:
                worker.kill()
                await worker.wait()

    @pytest.mark.asyncio
    async def test_a_sigkilled_checkpointed_log_process_lifts_the_wait(self, wait_env, monkeypatch):
        """A SIGKILLed job never writes its exit file: the dead host PID must lift the wait on its own."""
        import sys

        log = _checkpoint_log("goal-wait-killed.log")
        worker = await asyncio.create_subprocess_exec(sys.executable, "-c", "import time; time.sleep(60)")
        worker.kill()
        await worker.wait()
        _write_checkpoint("goal-wait-killed", worker.pid, log)
        self._park_on_worker("goal-wait-killed")
        runner, _adapter = _wait_runner()
        calls = _admissions(monkeypatch)

        await GatewayRunner._parked_goal_wakeup(runner, None, set())

        assert [producer for producer, *_ in calls] == ["goal-continuation"], calls
        assert _goal_state().waiting_until == 0.0  # no exit file, but the process is gone

    @pytest.mark.asyncio
    async def test_a_published_delegation_does_not_hold_the_wait(self, wait_env, monkeypatch):
        """The completion reached the queue but its durable row still reads running (a failed write). The
        in-memory tracker decides: the unit is not owed, so the wait must lift."""
        from agent.subagents import background
        from tests.fixtures.storage_holder import raw_holder

        runner, _adapter = _wait_runner()
        mgr = goals.GoalManager(_WAIT_SID)
        mgr.set("ship the benchmark")
        mgr.wait_for_seconds(3600, reason="waiting on a subagent", on_delegations=1)
        db = goals._get_session_db()
        now = time.time()

        def insert(conn):
            conn.execute("INSERT INTO async_delegations (delegation_id, origin_session, state, dispatched_at, "
                         "updated_at, parent_session_id) VALUES (?, ?, 'running', ?, ?, ?)",
                         ("deleg_published_1", _WAIT_KEY, now, now, _WAIT_SID))

        raw_holder(db)._execute_write(insert)
        with background._records_lock:
            background._records["deleg_published_1"] = {
                "delegation_id": "deleg_published_1", "status": "running", "parent_session_id": _WAIT_SID}
        try:
            background._mark_result_published("deleg_published_1")  # the result already went to the queue
            calls = _admissions(monkeypatch)

            await GatewayRunner._parked_goal_wakeup(runner, None, set())

            assert [producer for producer, *_ in calls] == ["goal-continuation"], calls
            assert _goal_state().waiting_until == 0.0
        finally:
            with background._records_lock:
                background._records.pop("deleg_published_1", None)
