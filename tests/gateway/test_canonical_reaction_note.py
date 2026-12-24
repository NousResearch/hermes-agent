"""A user's reaction in a Desktop or web chat reaches the model on their next message, once (#175651)."""

import asyncio
from types import SimpleNamespace

from gateway.config import GatewayConfig, Platform
from gateway.platforms.event import MessageEvent
from gateway.run import GatewayRunner
from gateway.session import SessionSource, SessionStore
from tests.fixtures.storage_seed import seed_messages, seed_session

# A gateway chat is routed by its key; its rows are stored under the session id.
KEY, SESSION_ID = "agent:main:local:dm:react", "local-react"


async def _none(*_args, **_kwargs):
    return None


def _turn_notes(runner, *, internal=False) -> list[str]:
    """Prepare one turn and return the notes staged for its user message."""
    source = SessionSource(platform=Platform.LOCAL, chat_id="react")
    entry = SimpleNamespace(yolo=None, session_id=SESSION_ID, session_key=KEY)
    event = MessageEvent(text="next", source=source, internal=internal)
    asyncio.run(runner._hmwa_prepare_turn(event, source, entry, KEY, KEY, 1))
    return runner._consume_pending_turn_sidecar_notes(KEY)


def test_a_reaction_rides_the_next_user_turn_once(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("gateway.run._load_gateway_config", lambda: {"display": {"message_reactions": True}})
    monkeypatch.setattr("gateway.run_turn_prepare.build_session_context", lambda *_args: None)
    runner = GatewayRunner.__new__(GatewayRunner)
    runner.config, runner.adapters = GatewayConfig(), {}
    runner.session_store = SessionStore(sessions_dir=tmp_path / "sessions", config=runner.config)
    runner._async_session_store = SimpleNamespace(_store=runner.session_store, load_transcript=_none)

    async def opened(*_args):
        return False, False

    async def history(*_args):
        return []

    runner._hmwa_open_session, runner._hmwa_run_session_hygiene = opened, history
    runner._hmwa_acquire_turn_lease = runner._mark_durable_active_turn = runner._hmwa_first_contact_notes = _none
    runner._set_session_env, runner._clear_session_env = lambda _context: [], lambda _tokens: None
    runner._bind_adapter_run_generation = lambda *_args: None
    runner._adapter_for_source = lambda _source: None

    store = runner.session_store._persistence_for_key(KEY)
    seed_session(store, SESSION_ID, "gui")
    rows = seed_messages(store, SESSION_ID, {"role": "user", "content": "how do i center a div"},
                         {"role": "assistant", "content": "use flexbox"})
    store.messages.set_reaction(SESSION_ID, rows[1], "👍", author="user")

    assert _turn_notes(runner, internal=True) == []  # a turn Hermes started leaves it for the user's
    assert _turn_notes(runner) == ['[The user reacted 👍 to your message: "use flexbox"]']
    assert _turn_notes(runner) == []
