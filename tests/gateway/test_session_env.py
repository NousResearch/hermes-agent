import asyncio
import os

import pytest

from gateway.config import GatewayConfig, Platform
from gateway.platforms.event import MessageEvent
from gateway.run import GatewayRunner
from gateway.session import SessionContext, SessionSource, build_session_context
from gateway.session_context import (
    get_session_env,
    set_session_vars,
    clear_session_vars,
    reset_session_vars,
    _VAR_MAP,
    _UNSET,
    set_current_session_id,
)


@pytest.fixture(autouse=True)
def _reset_contextvars():
    """Reset all session contextvars to _UNSET between tests.

    In production each asyncio.Task gets a fresh context copy where the
    defaults are _UNSET.  In tests all functions share the same thread
    context, so a clear_session_vars() from test A (which sets vars to "")
    would leak into test B.  This fixture ensures each test starts clean.
    """
    yield
    for var in _VAR_MAP.values():
        # Can't use var.reset() without a token; just set back to sentinel.
        var.set(_UNSET)


def test_set_session_env_sets_contextvars(monkeypatch):
    """_set_session_env should populate contextvars, not os.environ."""
    runner = object.__new__(GatewayRunner)
    source = SessionSource(
        platform=Platform.TELEGRAM,
        chat_id="-1001",
        chat_name="Group",
        chat_type="group",
        user_id="123456",
        user_name="alice",
        thread_id="17585",
    )
    context = SessionContext(source=source, connected_platforms=[], home_channels={})

    monkeypatch.delenv("HERMES_SESSION_PLATFORM", raising=False)
    monkeypatch.delenv("HERMES_SESSION_SOURCE", raising=False)
    monkeypatch.delenv("HERMES_SESSION_CHAT_ID", raising=False)
    monkeypatch.delenv("HERMES_SESSION_CHAT_NAME", raising=False)
    monkeypatch.delenv("HERMES_SESSION_CHAT_TYPE", raising=False)
    monkeypatch.delenv("HERMES_SESSION_USER_ID", raising=False)
    monkeypatch.delenv("HERMES_SESSION_USER_NAME", raising=False)
    monkeypatch.delenv("HERMES_SESSION_THREAD_ID", raising=False)

    tokens = runner._set_session_env(context)

    # Values should be readable via get_session_env (contextvar path)
    assert get_session_env("HERMES_SESSION_PLATFORM") == "telegram"
    assert get_session_env("HERMES_SESSION_SOURCE") == ""
    assert get_session_env("HERMES_SESSION_CHAT_ID") == "-1001"
    assert get_session_env("HERMES_SESSION_CHAT_NAME") == "Group"
    assert get_session_env("HERMES_SESSION_CHAT_TYPE") == "group"
    assert get_session_env("HERMES_SESSION_USER_ID") == "123456"
    assert get_session_env("HERMES_SESSION_USER_NAME") == "alice"
    assert get_session_env("HERMES_SESSION_THREAD_ID") == "17585"

    # os.environ should NOT be touched
    assert os.getenv("HERMES_SESSION_PLATFORM") is None
    assert os.getenv("HERMES_SESSION_SOURCE") is None
    assert os.getenv("HERMES_SESSION_CHAT_TYPE") is None
    assert os.getenv("HERMES_SESSION_THREAD_ID") is None

    # Clean up
    runner._clear_session_env(tokens)


def test_shared_source_uses_current_event_author_for_live_actor_context():
    """Regression for #140059: shared routing does not erase this turn's actor."""
    shared_source = SessionSource(
        platform=Platform.TELEGRAM, chat_id="-1001", chat_type="group",
    )
    event = MessageEvent(
        text="@bot save this", source=shared_source,
        user_id="current-author", user_name="Current Author",
    )

    context = build_session_context(shared_source, GatewayConfig(), event=event)
    runner = object.__new__(GatewayRunner)
    tokens = runner._set_session_env(context)
    try:
        assert shared_source.user_id is None
        assert get_session_env("HERMES_SESSION_ACTOR_ID") == "current-author"
        assert get_session_env("HERMES_SESSION_ACTOR_NAME") == "Current Author"
        # The route stays the shared, sender-less one (kanban/cron/send_message rebuild it).
        assert get_session_env("HERMES_SESSION_USER_ID") == ""
    finally:
        runner._clear_session_env(tokens)


def test_clear_session_env_restores_previous_state(monkeypatch):
    """_clear_session_env should restore contextvars to their pre-handler values."""
    runner = object.__new__(GatewayRunner)

    monkeypatch.delenv("HERMES_SESSION_PLATFORM", raising=False)
    monkeypatch.delenv("HERMES_SESSION_CHAT_ID", raising=False)
    monkeypatch.delenv("HERMES_SESSION_CHAT_NAME", raising=False)
    monkeypatch.delenv("HERMES_SESSION_CHAT_TYPE", raising=False)
    monkeypatch.delenv("HERMES_SESSION_USER_ID", raising=False)
    monkeypatch.delenv("HERMES_SESSION_USER_NAME", raising=False)
    monkeypatch.delenv("HERMES_SESSION_THREAD_ID", raising=False)

    source = SessionSource(
        platform=Platform.TELEGRAM,
        chat_id="-1001",
        chat_name="Group",
        chat_type="group",
        user_id="123456",
        user_name="alice",
        thread_id="17585",
    )
    context = SessionContext(source=source, connected_platforms=[], home_channels={})

    tokens = runner._set_session_env(context)
    assert get_session_env("HERMES_SESSION_PLATFORM") == "telegram"
    assert get_session_env("HERMES_SESSION_USER_ID") == "123456"
    assert get_session_env("HERMES_SESSION_CHAT_TYPE") == "group"

    runner._clear_session_env(tokens)

    # After clear, contextvars should return to defaults (empty)
    assert get_session_env("HERMES_SESSION_PLATFORM") == ""
    assert get_session_env("HERMES_SESSION_CHAT_ID") == ""
    assert get_session_env("HERMES_SESSION_CHAT_NAME") == ""
    assert get_session_env("HERMES_SESSION_CHAT_TYPE") == ""
    assert get_session_env("HERMES_SESSION_USER_ID") == ""
    assert get_session_env("HERMES_SESSION_USER_NAME") == ""
    assert get_session_env("HERMES_SESSION_THREAD_ID") == ""


def test_mask_session_context_restores_enclosing_turn(monkeypatch):
    from gateway.session_context import bound_session_env, mask_session_context

    monkeypatch.setenv("HERMES_SESSION_ID", "stale")
    tokens = set_session_vars(session_id="asking", chat_id="123", profile="ops")
    try:
        before = {name: var.get() for name, var in _VAR_MAP.items()}
        with mask_session_context():
            with mask_session_context():
                assert bound_session_env("HERMES_SESSION_ID") == ""
            for name in _VAR_MAP:
                expected = "ops" if name == "HERMES_SESSION_PROFILE" else ""
                assert get_session_env(name) == bound_session_env(name) == expected
        assert {name: var.get() for name, var in _VAR_MAP.items()} == before
    finally:
        clear_session_vars(tokens)


def test_get_session_env_falls_back_to_os_environ(monkeypatch):
    """get_session_env should fall back to os.environ when contextvar is unset."""
    monkeypatch.setenv("HERMES_SESSION_PLATFORM", "discord")

    # No contextvar set — should read from os.environ
    assert get_session_env("HERMES_SESSION_PLATFORM") == "discord"

    # Now set a contextvar — should prefer it
    tokens = set_session_vars(platform="telegram")
    assert get_session_env("HERMES_SESSION_PLATFORM") == "telegram"

    # After clear — should return "" (explicitly cleared), NOT fall back
    # to os.environ.  This is the fix for #10304: stale os.environ values
    # must not leak through after a gateway session is cleaned up.
    clear_session_vars(tokens)
    assert get_session_env("HERMES_SESSION_PLATFORM") == ""


# ---------------------------------------------------------------------------
# SESSION_KEY contextvars tests
# ---------------------------------------------------------------------------


def test_session_key_falls_back_to_os_environ(monkeypatch):
    """get_session_env for SESSION_KEY should fall back to os.environ."""
    monkeypatch.setenv("HERMES_SESSION_KEY", "env-session-123")

    # No contextvar set — should read from os.environ
    assert get_session_env("HERMES_SESSION_KEY") == "env-session-123"

    # Set contextvar — should prefer it
    tokens = set_session_vars(session_key="ctx-session-456")
    assert get_session_env("HERMES_SESSION_KEY") == "ctx-session-456"

    # After clear — should return "" (explicitly cleared), not os.environ (#10304)
    clear_session_vars(tokens)
    assert get_session_env("HERMES_SESSION_KEY") == ""


def test_session_key_no_race_condition_with_contextvars(monkeypatch):
    """Prove contextvars isolates SESSION_KEY across concurrent async tasks.

    Two tasks set different session keys. With contextvars each task
    reads back its own value. With os.environ the second task would
    overwrite the first (the old bug).
    """
    monkeypatch.delenv("HERMES_SESSION_KEY", raising=False)

    results = {}

    async def handler(key: str, delay: float):
        tokens = set_session_vars(session_key=key)
        try:
            await asyncio.sleep(delay)
            read_back = get_session_env("HERMES_SESSION_KEY")
            results[key] = read_back
        finally:
            clear_session_vars(tokens)

    async def run():
        task_a = asyncio.create_task(handler("session-A", 0.15))
        await asyncio.sleep(0.05)
        task_b = asyncio.create_task(handler("session-B", 0.05))
        await asyncio.gather(task_a, task_b)

    asyncio.run(run())

    # Both tasks must read back their own session key
    assert results["session-A"] == "session-A", (
        f"Session A got '{results['session-A']}' instead of 'session-A' — race condition!"
    )
    assert results["session-B"] == "session-B", (
        f"Session B got '{results['session-B']}' instead of 'session-B' — race condition!"
    )


@pytest.mark.asyncio
async def test_run_in_executor_with_context_preserves_session_env(monkeypatch):
    """Gateway executor work should inherit session contextvars for tool routing."""
    runner = object.__new__(GatewayRunner)
    monkeypatch.delenv("HERMES_SESSION_PLATFORM", raising=False)
    monkeypatch.delenv("HERMES_SESSION_CHAT_ID", raising=False)
    monkeypatch.delenv("HERMES_SESSION_THREAD_ID", raising=False)
    monkeypatch.delenv("HERMES_SESSION_USER_ID", raising=False)

    source = SessionSource(
        platform=Platform.TELEGRAM,
        chat_id="2144471399",
        chat_type="dm",
        user_id="123456",
        user_name="alice",
        thread_id=None,
    )
    context = SessionContext(
        source=source,
        connected_platforms=[],
        home_channels={},
        session_key="agent:main:telegram:dm:2144471399",
    )

    tokens = runner._set_session_env(context)
    try:
        result = await runner._run_in_executor_with_context(
            lambda: {
                "platform": get_session_env("HERMES_SESSION_PLATFORM"),
                "chat_id": get_session_env("HERMES_SESSION_CHAT_ID"),
                "user_id": get_session_env("HERMES_SESSION_USER_ID"),
                "session_key": get_session_env("HERMES_SESSION_KEY"),
            }
        )
    finally:
        runner._clear_session_env(tokens)
        runner._shutdown_executor()

    assert result == {
        "platform": "telegram",
        "chat_id": "2144471399",
        "user_id": "123456",
        "session_key": "agent:main:telegram:dm:2144471399",
    }




def test_cron_session_contextvar_preserves_legacy_env_fallback(monkeypatch):
    """Unset cron ContextVar keeps old env-only cron callers working."""
    monkeypatch.setenv("HERMES_CRON_SESSION", "1")

    assert get_session_env("HERMES_CRON_SESSION") == "1"


def test_cron_session_explicit_blank_masks_leaked_env(monkeypatch):
    """Non-cron session bindings must override a stale process cron env flag."""
    monkeypatch.setenv("HERMES_CRON_SESSION", "1")

    tokens = set_session_vars(platform="api_server", cron_session="")
    try:
        assert get_session_env("HERMES_CRON_SESSION") == ""
    finally:
        clear_session_vars(tokens)

    assert get_session_env("HERMES_CRON_SESSION") == ""


def test_cron_session_set_clear_and_reset_tristate(monkeypatch):
    """Cron marker supports _UNSET fallback, 1 cron, and  explicit clear."""
    monkeypatch.setenv("HERMES_CRON_SESSION", "1")

    tokens = set_session_vars(cron_session="1")
    assert get_session_env("HERMES_CRON_SESSION") == "1"

    clear_session_vars(tokens)
    assert get_session_env("HERMES_CRON_SESSION") == ""

    reset_session_vars()
    assert get_session_env("HERMES_CRON_SESSION") == "1"


@pytest.mark.asyncio
async def test_plugin_slash_command_sees_session_env(monkeypatch):
    """A plugin-registered slash command handler must see the same HERMES_SESSION_*
    contextvars an agent turn would for that event (#108698): the agent-turn path binds
    them via _set_session_env before running, but plugin command dispatch is a separate,
    earlier path that previously called the handler with nothing bound."""
    from gateway.config import GatewayConfig, PlatformConfig
    from gateway.platforms.event import MessageEvent

    monkeypatch.delenv("HERMES_SESSION_KEY", raising=False)
    monkeypatch.delenv("HERMES_SESSION_CHAT_ID", raising=False)

    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(platforms={Platform.TELEGRAM: PlatformConfig(enabled=True, token="***")})
    runner._draining = False

    source = SessionSource(
        platform=Platform.TELEGRAM, chat_id="c1", user_id="u1", user_name="tester", chat_type="dm",
    )
    event = MessageEvent(text="/gsd bind", source=source, message_id="m1")

    seen = {}

    def _handler(raw_args):
        seen["session_key"] = get_session_env("HERMES_SESSION_KEY")
        seen["chat_id"] = get_session_env("HERMES_SESSION_CHAT_ID")
        return f"Bound: {raw_args}"

    from hermes_cli import plugins as _plugins_mod
    monkeypatch.setattr(_plugins_mod, "get_plugin_command_handler",
                         lambda name: _handler if name == "gsd-bind" else None)

    handled, result, _command = await runner._hm_dispatch_quick_and_plugin_commands(event, source, "gsd_bind")

    assert handled is True
    assert result == "Bound: bind"
    assert seen["session_key"] == runner._session_key_for_source(source)
    assert seen["session_key"] != ""
    assert seen["chat_id"] == "c1"
    # Bound only for the handler call, not leaked past dispatch
    assert get_session_env("HERMES_SESSION_KEY") == ""



def test_set_session_env_binds_the_turn_session_id(monkeypatch):
    """A cached agent sets HERMES_SESSION_ID only on the turn that built it. Every later turn's
    task context must still carry the session id, or a command yielded to the background
    records no parent session and its completion is refused by the owner (admission_conflict)."""
    runner = object.__new__(GatewayRunner)
    source = SessionSource(platform=Platform.LOCAL, chat_id="local-abc", chat_type="dm", user_id="uid:1")
    context = SessionContext(source=source, connected_platforms=[], home_channels={},
                             session_key="agent:main:local:dm:local-abc", session_id="20261006_x")
    monkeypatch.setenv("HERMES_SESSION_ID", "stale-process-env")
    tokens = runner._set_session_env(context)
    assert get_session_env("HERMES_SESSION_ID") == "20261006_x"
    runner._clear_session_env(tokens)


@pytest.mark.asyncio
async def test_plugin_slash_command_receives_calling_session(monkeypatch):
    """A gateway plugin command handler that opts in receives the calling chat's source and its
    current session id (the one a later /new reports as old_session_id, #123245); the bound
    HERMES_SESSION_ID agrees with it."""
    from datetime import datetime
    from unittest.mock import MagicMock

    from gateway.config import GatewayConfig, PlatformConfig
    from gateway.platforms.event import MessageEvent
    from gateway.session import SessionEntry

    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(platforms={Platform.TELEGRAM: PlatformConfig(enabled=True, token="***")})
    runner._draining = False
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="c1", user_id="u1", chat_type="dm")
    key = runner._session_key_for_source(source)
    runner.session_store = MagicMock()
    runner.session_store.lookup_by_session_key.side_effect = lambda k: SessionEntry(
        session_key=k, session_id="20261018_live", created_at=datetime.now(), updated_at=datetime.now(),
    ) if k == key else None
    seen = []

    def _handler(raw_args, *, source, session_id, session_key, platform):
        seen.append((raw_args, source, session_id, session_key, platform, get_session_env("HERMES_SESSION_ID")))
        return "ok"

    from hermes_cli import plugins as _plugins_mod
    monkeypatch.setattr(_plugins_mod, "get_plugin_command_handler", lambda name: _handler)

    event = MessageEvent(text="/who details", source=source, message_id="m1")
    handled, result, _command = await runner._hm_dispatch_quick_and_plugin_commands(event, source, "who")

    assert (handled, result) == (True, "ok")
    assert seen == [("details", source, "20261018_live", key, "telegram", "20261018_live")]


def test_set_current_session_id_fails_closed_when_child_guard_raises(monkeypatch):
    """An unavailable child-context guard must not clobber the process env."""
    monkeypatch.setenv("HERMES_SESSION_ID", "parent-session")

    def raise_from_guard():
        raise RuntimeError("guard unavailable")

    monkeypatch.setattr(
        "agent.delegation_context.is_delegated_child_context",
        raise_from_guard,
    )

    set_current_session_id("child-session")

    assert os.environ["HERMES_SESSION_ID"] == "parent-session"
