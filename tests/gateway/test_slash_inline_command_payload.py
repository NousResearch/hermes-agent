"""Inline message after a session command: ``/new <title>\\n<text>`` and ``/resume <name>\\n<text>``.

The first line of the arguments names the target session; every line below it is sent as the
first message of the session the command opened or switched to.
"""

from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import GatewayConfig, Platform
from gateway.platforms.event import MessageEvent, MessageType
from gateway.session import SessionEntry, SessionSource, build_session_key
from gateway.slash_commands_session import split_inline_command_payload


def _source():
    return SessionSource(platform=Platform.TELEGRAM, chat_id="67890", chat_type="dm", user_id="12345")


# ---------------------------------------------------------------------------
# split_inline_command_payload / MessageEvent.get_command_args_raw
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("args,expected", [
    ("", ("", "")),
    ("Title", ("Title", "")),
    (" Title ", ("Title", "")),
    ("Title\nBody", ("Title", "Body")),
    ("Title\nBody\nmore", ("Title", "Body\nmore")),
    ("\nBody", ("", "Body")),
    ("Title\n  \n", ("Title", "")),
])
def test_split_inline_command_payload(args, expected):
    assert split_inline_command_payload(args) == expected


@pytest.mark.parametrize("text,expected", [
    ("/new", ""),
    ("/new Title", "Title"),
    ("/new  Title\nBody", "Title\nBody"),
    ("/new Title\nBody", "Title\nBody"),
    ("/new\nBody", "\nBody"),
    ("/new@hermes_bot Title\nBody", "Title\nBody"),
])
def test_command_args_raw_keeps_the_newline(text, expected):
    assert MessageEvent(text=text, source=_source()).get_command_args_raw() == expected


# ---------------------------------------------------------------------------
# /new <title>\n<text>
# ---------------------------------------------------------------------------


def _reset_runner(monkeypatch):
    """Bare GatewayRunner wired for _handle_reset_command, as test_reset_paused_queue_discard_command."""
    import gateway.session_authorities as authorities
    import gateway.slash_commands_session as session_commands
    from gateway.run import GatewayRunner

    source = _source()
    key = build_session_key(source)

    def entry(sid):
        return SessionEntry(session_key=key, session_id=sid, created_at=datetime.now(),
                            updated_at=datetime.now(), platform=Platform.TELEGRAM, chat_type="dm")

    runner = object.__new__(GatewayRunner)
    runner.config, runner.adapters, runner._background_tasks = GatewayConfig(), {}, set()
    runner.hooks = SimpleNamespace(emit=AsyncMock(), loaded_hooks=False)
    runner._session_model_overrides, runner._pending_model_notes, runner._voice_mode = {}, {}, {}
    runner._running_agents, runner._pending_messages = {}, {}
    runner._agent_cache_lock, runner._format_session_info = None, lambda: ""
    runner.session_store = MagicMock(_entries={key: entry("sid-1")})
    runner.session_store.reset_session.return_value = entry("sid-2")
    # ``persistence`` is a property over session_store.persistence (MagicMock by default).
    runner.session_store.persistence = MagicMock()
    runner.session_store.persistence.aio.sessions.set_title = AsyncMock()

    async def no_paused(_runner, session_id):
        return 0

    monkeypatch.setattr(session_commands, "paused_followers", no_paused)
    monkeypatch.setattr(authorities, "active_authority",
                        lambda _runner: MagicMock(logical_owner=lambda sid: sid, sessions={}))
    return runner, source


@pytest.mark.asyncio
async def test_new_with_inline_message_titles_the_session_and_runs_the_message(monkeypatch):
    runner, source = _reset_runner(monkeypatch)
    turns = []

    async def fake_handle_message(event):
        turns.append(event)
        return "Antwort der neuen Session"

    runner._handle_message = fake_handle_message

    event = MessageEvent(text="/new Wochenplan\nFass die Woche zusammen", source=source, message_id="m1")
    reply = str(await runner._handle_reset_command(event))

    runner.session_store.persistence.aio.sessions.set_title.assert_awaited_once_with("sid-2", "Wochenplan")
    assert "Wochenplan" in reply and "Antwort der neuen Session" in reply
    assert len(turns) == 1
    turn = turns[0]
    assert turn.text == "Fass die Woche zusammen"
    assert turn.message_type == MessageType.TEXT
    assert turn.source.chat_id == source.chat_id
    assert turn is not event


@pytest.mark.asyncio
async def test_new_without_inline_message_runs_no_turn(monkeypatch):
    runner, source = _reset_runner(monkeypatch)
    turns = []

    async def fake_handle_message(event):
        turns.append(event)
        return "unexpected"

    runner._handle_message = fake_handle_message

    event = MessageEvent(text="/new Wochenplan", source=source, message_id="m1")
    reply = str(await runner._handle_reset_command(event))

    runner.session_store.persistence.aio.sessions.set_title.assert_awaited_once_with("sid-2", "Wochenplan")
    assert "Wochenplan" in reply
    assert turns == []


@pytest.mark.asyncio
async def test_new_with_message_but_no_title_keeps_the_session_untitled(monkeypatch):
    runner, source = _reset_runner(monkeypatch)
    turns = []

    async def fake_handle_message(event):
        turns.append(event)
        return "Antwort"

    runner._handle_message = fake_handle_message

    event = MessageEvent(text="/new\nFass die Woche zusammen", source=source, message_id="m1")
    reply = str(await runner._handle_reset_command(event))

    runner.session_store.persistence.aio.sessions.set_title.assert_not_called()
    assert [t.text for t in turns] == ["Fass die Woche zusammen"]
    assert "Antwort" in reply


@pytest.mark.asyncio
async def test_new_with_inline_message_carries_the_command_events_media(monkeypatch):
    runner, source = _reset_runner(monkeypatch)
    turns = []

    async def fake_handle_message(event):
        turns.append(event)
        return "Antwort"

    runner._handle_message = fake_handle_message

    event = MessageEvent(text="/new Wochenplan\nWas zeigt das Bild?", source=source, message_id="m1",
                         message_type=MessageType.PHOTO, media_urls=["/tmp/chart.png"],
                         media_types=["image/png"], media_filenames=["chart.png"],
                         media_text_inlined=[False], metadata={"whatsapp_from_owner": True})
    await runner._handle_reset_command(event)

    assert len(turns) == 1
    turn = turns[0]
    assert turn.media_urls == ["/tmp/chart.png"]
    assert turn.media_filenames == ["chart.png"]
    assert turn.media_text_inlined == [False]
    assert turn.metadata == {"whatsapp_from_owner": True}
    assert turn.message_type == MessageType.PHOTO


@pytest.mark.asyncio
async def test_new_with_slash_leading_message_is_text_not_a_command(monkeypatch):
    """``/new T\\n/whoami`` asks about the text; the payload must not run as a gateway command."""
    runner, source = _reset_runner(monkeypatch)
    turns = []

    async def fake_handle_message(event):
        turns.append(event)
        return "Antwort"

    runner._handle_message = fake_handle_message

    event = MessageEvent(text="/new Kontostand\n/whoami", source=source, message_id="m1")
    await runner._handle_reset_command(event)

    assert [t.text for t in turns] == ["/whoami"]
    assert turns[0].allow_gateway_control is False
    assert turns[0].is_command() is False


# ---------------------------------------------------------------------------
# /resume <name>\n<text>
# ---------------------------------------------------------------------------


_STORAGE_HANDLES = []


@pytest.fixture(autouse=True)
def _close_storage_handles():
    yield
    while _STORAGE_HANDLES:
        _STORAGE_HANDLES.pop().close()


def _storage_handle(home):
    from persistence_assembly import open_persistence, profile_scope

    _STORAGE_HANDLES.append(open_persistence(profile_scope(home=home)))
    return _STORAGE_HANDLES[-1]


def _resume_runner(session_db, event, current_session_id="current_session_001"):
    """Bare GatewayRunner wired for _handle_resume_command, as tests/gateway/test_resume_command.py."""
    from gateway.run import GatewayRunner

    class _Runner(GatewayRunner):
        persistence = None

    runner = object.__new__(_Runner)
    runner.adapters = {}
    runner.config = SimpleNamespace(platforms={})
    runner._voice_mode = {}
    runner._session_db = runner.persistence = session_db
    runner._running_agents = {}
    runner._is_user_authorized = lambda _source: True

    session_key = build_session_key(event.source)
    entry = MagicMock()
    entry.session_id = current_session_id
    entry.session_key = session_key
    store = MagicMock()
    store.get_or_create_session.return_value = entry
    store.load_transcript.return_value = [{"role": "user", "content": "hi"}]
    store.switch_session.return_value = entry
    runner.session_store = store
    return runner


@pytest.mark.asyncio
async def test_resume_with_inline_message_runs_it_after_the_switch(tmp_path):
    from tests.fixtures.storage_seed import seed_session

    db = _storage_handle(tmp_path)
    seed_session(db, "saved_session", "telegram", user_id="12345", chat_id="67890", title="Earlier Work")
    seed_session(db, "current_session_001", "telegram", user_id="12345", chat_id="67890")

    event = MessageEvent(text="/resume Earlier Work\nUnd was war offen?", source=_source())
    runner = _resume_runner(db, event)
    turns = []

    async def fake_handle_message(turn):
        turns.append(turn)
        return "Antwort aus Earlier Work"

    runner._handle_message = fake_handle_message

    reply = await runner._handle_resume_command(event)

    runner.session_store.switch_session.assert_called_once()
    assert "Earlier Work" in reply and "Antwort aus Earlier Work" in reply
    assert [t.text for t in turns] == ["Und was war offen?"]


@pytest.mark.asyncio
async def test_resume_with_slash_leading_message_is_text_not_a_command(tmp_path):
    from tests.fixtures.storage_seed import seed_session

    db = _storage_handle(tmp_path)
    seed_session(db, "saved_session", "telegram", user_id="12345", chat_id="67890", title="Earlier Work")
    seed_session(db, "current_session_001", "telegram", user_id="12345", chat_id="67890")

    event = MessageEvent(text="/resume Earlier Work\n/start", source=_source())
    runner = _resume_runner(db, event)
    turns = []

    async def fake_handle_message(turn):
        turns.append(turn)
        return "Antwort"

    runner._handle_message = fake_handle_message

    await runner._handle_resume_command(event)

    assert [t.text for t in turns] == ["/start"]
    assert turns[0].allow_gateway_control is False
    assert turns[0].is_command() is False


@pytest.mark.asyncio
async def test_resume_unknown_name_does_not_send_the_inline_message(tmp_path):
    from tests.fixtures.storage_seed import seed_session

    db = _storage_handle(tmp_path)
    seed_session(db, "current_session_001", "telegram", user_id="12345", chat_id="67890")

    event = MessageEvent(text="/resume No Such Session\nUnd was war offen?", source=_source())
    runner = _resume_runner(db, event)
    turns = []

    async def fake_handle_message(turn):
        turns.append(turn)
        return "unexpected"

    runner._handle_message = fake_handle_message

    reply = await runner._handle_resume_command(event)

    assert "No session found" in reply
    assert "not sent" in reply
    assert turns == []


@pytest.mark.asyncio
async def test_resume_listing_does_not_send_the_inline_message(tmp_path):
    from tests.fixtures.storage_seed import seed_session

    db = _storage_handle(tmp_path)
    lane_key = build_session_key(_source())
    seed_session(db, "saved_session", "telegram", session_key=lane_key, user_id="12345", chat_id="67890",
                 title="Earlier Work")
    seed_session(db, "current_session_001", "telegram", session_key=lane_key, user_id="12345", chat_id="67890")

    event = MessageEvent(text="/resume\nUnd was war offen?", source=_source())
    runner = _resume_runner(db, event)
    turns = []

    async def fake_handle_message(turn):
        turns.append(turn)
        return "unexpected"

    runner._handle_message = fake_handle_message

    reply = await runner._handle_resume_command(event)

    assert "Earlier Work" in reply
    assert "not sent" in reply
    assert turns == []
