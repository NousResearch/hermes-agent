"""Gateway /sessions listing compatibility reaches the real idle and busy dispatch."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from agent.i18n import t
from gateway.config import Platform
from gateway.session import SessionSource, build_session_key
from hermes_cli.commands import retired_command_notice, should_bypass_active_session
from tests.gateway import test_resume_authorization as resume_fixtures
from tests.gateway.test_resume_authorization import seed_origin
from tests.gateway.test_unknown_command import _make_event, _make_runner, _make_source

store = resume_fixtures.store
LISTING_ARGS = ["", "all", "full", "all full"]


def dispatch_runner(store, monkeypatch, busy):
    runner = _make_runner()
    monkeypatch.setattr(type(runner), "persistence", property(lambda self: store))
    runner.config.platforms[Platform.TELEGRAM].extra["allow_admin_from"] = ["u1"]
    runner._run_agent = AsyncMock(side_effect=AssertionError("command reached the agent"))
    if busy:
        runner._running_agents[build_session_key(_make_source())] = MagicMock()
    return runner


@pytest.mark.asyncio
@pytest.mark.parametrize("busy", [False, True], ids=["idle", "busy"])
@pytest.mark.parametrize("args", LISTING_ARGS)
async def test_sessions_listing_dispatch(store, monkeypatch, busy, args):
    runner = dispatch_runner(store, monkeypatch, busy)
    source = _make_source()
    seed_origin(store, "named", source, title="Local Named")
    seed_origin(store, "unnamed1", source)
    other = SessionSource(platform=Platform.DISCORD, chat_id="other", user_id="u1")
    seed_origin(store, "discord", other, title="Discord Named")
    seed_origin(store, "unnamed2", other)
    event = _make_event(f"/sessions {args}".strip())
    assert should_bypass_active_session(event.get_command())

    reply = await runner._handle_message(event)
    assert reply is not None

    assert "Local Named" in reply
    assert ("unnamed1" in reply) == ("full" in args)
    assert ("Discord Named" in reply) == ("all" in args)
    assert ("unnamed2" in reply) == (args == "all full")
    assert "/sessions" not in reply
    runner.session_store.get_or_create_session.assert_not_called()
    runner.session_store.switch_session.assert_not_called()
    runner._run_agent.assert_not_called()
    assert not runner._pending_messages
    if busy:
        runner._running_agents[build_session_key(source)].interrupt.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("busy", [False, True], ids=["idle", "busy"])
@pytest.mark.parametrize("text", [
    "/sessions target", "/sessions list", "/sessions search Work", "/sessions --all",
    "/sessions full all", "/sessions full target", "/sessions all all", "/sessions all\u00a0full",
    "/session", "/switch", "/snapshot",
])
async def test_unrelated_retired_forms_stay_retired(store, monkeypatch, busy, text):
    runner = dispatch_runner(store, monkeypatch, busy)
    event = _make_event(text)

    assert await runner._handle_message(event) == retired_command_notice(event.get_command())
    runner.session_store.switch_session.assert_not_called()
    runner._run_agent.assert_not_called()
    assert not runner._pending_messages


@pytest.mark.asyncio
@pytest.mark.parametrize("busy", [False, True], ids=["idle", "busy"])
@pytest.mark.parametrize("args", [*LISTING_ARGS, "search Local", "--all"])
async def test_native_resume_dispatch_preserved(store, monkeypatch, busy, args):
    runner = dispatch_runner(store, monkeypatch, busy)
    seed_origin(store, "named", _make_source(), title="Local Named")
    seed_origin(store, "discord", SessionSource(
        platform=Platform.DISCORD, chat_id="other", user_id="u1"), title="Discord Named")

    reply = await runner._handle_message(_make_event(f"/resume {args}".strip()))

    if busy:
        assert reply == t("gateway.busy.slash_rejected", command="resume")
    else:
        assert "Local Named" in reply
        assert "Discord Named" not in reply
    runner.session_store.switch_session.assert_not_called()
    runner._run_agent.assert_not_called()
    assert not runner._pending_messages


@pytest.mark.asyncio
@pytest.mark.parametrize("busy", [False, True], ids=["idle", "busy"])
@pytest.mark.parametrize("args", LISTING_ARGS)
async def test_sessions_listing_keeps_resume_access_gate(store, monkeypatch, busy, args):
    runner = dispatch_runner(store, monkeypatch, busy)
    runner.config.platforms[Platform.TELEGRAM].extra.update(
        allow_admin_from=["admin"], user_allowed_commands=["status"])
    seed_origin(store, "named", _make_source(), title="Local Named")
    event = _make_event(f"/sessions {args}".strip())
    denied = await runner._slash_access_reply(event.source, "resume", args)
    assert denied is not None

    assert await runner._handle_message(event) == denied
    runner.session_store.switch_session.assert_not_called()
    runner._run_agent.assert_not_called()
    assert not runner._pending_messages
