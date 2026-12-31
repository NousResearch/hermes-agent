"""A /loop the classic CLI saved (no route: its own idle hook fires it) must not die with that CLI.

Once the CLI is gone (closed terminal, reboot) the open chat that owns the session drives the loop, the
way heartbeats are restored from the routing index; while the CLI still drives it, or after the chat ended,
the gateway leaves it alone.
"""

import asyncio
import time
from types import SimpleNamespace

import pytest

from gateway.config import Platform
from gateway.run import GatewayRunner
from gateway.session import SessionSource
from hermes_cli.goals import manager as goals
from persistence.conversation.sessions import NewSession
from persistence.core.identity import SessionId

CHAT = "local-conversation-1"
KEY = f"agent:main:local:dm:{CHAT}"
SID = "20260101_000000_abcdef"


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    (tmp_path / ".hermes").mkdir()
    goals._DB_CACHE.clear()
    goals._get_session_db().sessions.create(NewSession(session_id=SessionId(SID), source="local"))
    yield
    goals._DB_CACHE.clear()


def _runner(monkeypatch, *, viewers=None):
    from gateway import session_authorities, session_automation

    runner = object.__new__(GatewayRunner)
    origin = SessionSource(platform=Platform.LOCAL, chat_id=CHAT, chat_type="dm", user_id="uid:1000")
    entry = SimpleNamespace(origin=origin, suspended=False, session_key=KEY, session_id=SID)
    runner.session_store = SimpleNamespace(lookup_by_session_id=lambda sid: entry if sid == SID else None)
    runner._restored_source = lambda e: e.origin
    runner._build_process_event_source = lambda fields: SimpleNamespace(**fields)
    runner._session_key_for_source = lambda _source: KEY
    runner._running_agents = {}
    runner._delivery_adapter_for = lambda _source: object()
    runner._prime_revived_route = lambda *_a: None

    async def in_executor(fn, *args):
        return fn(*args)

    async def publish(_source):
        return None

    runner._run_in_executor_with_context = in_executor
    runner._publish_local_control = publish
    authority = SimpleNamespace(viewer_automation=viewers or {})
    monkeypatch.setattr(session_authorities, "active_authority", lambda _runner: authority)
    admitted = []

    async def admit(_runner, _adapter, source, text, producer, **_kw):
        admitted.append((getattr(source.platform, "value", source.platform), source.chat_id, producer,
                         text.splitlines()[0]))
        return True

    monkeypatch.setattr(session_automation, "admit_route_wake", admit)
    return runner, admitted


def _cli_saved_due_loop():
    """The loop exactly as the classic CLI saves it: ``session.automation`` loop.set (it carries no route)."""
    from gateway.session_viewer_automation import invoke
    from hermes_cli.loops import LoopManager

    out = invoke(None, "loop", SID, "set", ["check the tracker"], {"interval_seconds": 2700})
    assert "error" not in out
    mgr = LoopManager(SID)
    assert mgr.state.route == {}
    mgr.state.next_due_at = time.time() - 60  # came due while nothing was attached
    mgr._save()
    return mgr.state


def _scan(runner):
    from hermes_cli.loops import LoopManager

    asyncio.run(runner._loop_wakeup_fire_one(SID, LoopManager(SID).state, time.time(), set()))
    return LoopManager(SID).state


def test_a_cli_saved_loop_fires_through_its_open_chat_once_the_cli_is_gone(home, monkeypatch):
    runner, admitted = _runner(monkeypatch)
    _cli_saved_due_loop()
    state = _scan(runner)
    assert admitted == [("local", CHAT, "loop-tick", "[/loop wakeup #1, every 45m]")]
    assert state.ticks_fired == 1 and state.awaiting_response


def test_the_gateway_leaves_a_cli_loop_to_its_live_cli_and_to_an_ended_chat(home, monkeypatch):
    connection = SimpleNamespace(subscriptions={CHAT: object()})
    runner, admitted = _runner(monkeypatch, viewers={CHAT: connection})
    _cli_saved_due_loop()
    assert _scan(runner).ticks_fired == 0  # the CLI's idle hook still drives it

    runner, admitted = _runner(monkeypatch)
    goals._get_session_db().sessions.end(SessionId(SID), "cli_close")
    assert _scan(runner).ticks_fired == 0  # the user quit that CLI: no wakeup into a closed chat
    assert admitted == []


def test_a_scoped_chat_gets_the_wake_under_its_own_routing_key(home, monkeypatch, tmp_path):
    """A Slack chat's routing key carries its workspace (``scope_id``); a wake keyed without it names another chat.
    The real store's entry is the one the CLI resumed: its restored origin and key are what the tick runs under."""
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore, build_session_key

    store = SessionStore(tmp_path / "sessions", GatewayConfig())
    slack = SessionSource(platform=Platform.SLACK, chat_id="C123", chat_type="group", user_id="U1",
                          scope_id="T-workspace")
    entry = store.get_or_create_session(slack)
    assert "T-workspace" in entry.session_key  # the key really is scoped
    goals._get_session_db().sessions.create(NewSession(session_id=SessionId(entry.session_id), source="slack"))
    from gateway.session_viewer_automation import invoke
    from hermes_cli.loops import LoopManager

    assert "error" not in invoke(None, "loop", entry.session_id, "set", ["check the tracker"],
                                 {"interval_seconds": 2700})
    mgr = LoopManager(entry.session_id)
    mgr.state.next_due_at = time.time() - 60
    mgr._save()

    runner, _admitted = _runner(monkeypatch)
    runner.session_store = store
    runner.config = GatewayConfig()
    runner._session_key_for_source = lambda source: GatewayRunner._session_key_for_source(runner, source)
    runner._build_process_event_source = lambda evt: GatewayRunner._build_process_event_source(runner, evt)
    runner._get_cached_session_source = lambda _key: None
    keys = []

    async def admit(_runner, _adapter, source, text, producer, **_kw):
        keys.append((getattr(source, "scope_id", None), runner._session_key_for_source(source)))
        return True

    from gateway import session_automation
    monkeypatch.setattr(session_automation, "admit_route_wake", admit)
    asyncio.run(runner._loop_wakeup_fire_one(entry.session_id, LoopManager(entry.session_id).state, time.time(),
                                             set()))
    assert keys == [("T-workspace", entry.session_key)]
    assert build_session_key(slack) == entry.session_key
