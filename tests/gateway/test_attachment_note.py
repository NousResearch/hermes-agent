"""``MessageEvent.attachment_note``: the agent's turn gets it, and nothing reads it as the user's words."""

from types import SimpleNamespace

import pytest

from gateway.config import GatewayConfig, Platform
from gateway.platforms.base import merge_pending_message_event
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner
from gateway.session import SessionSource
from gateway.session_envelope import _snapshot_native, restore_native

NOTE = "[The user attempted to send \"a.pdf\" but it could not be downloaded.]"
KEY = "key"


def _event(text="", note=NOTE, **kwargs):
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="7", user_id="7", chat_type="dm")
    return MessageEvent(text=text, source=source, message_id=kwargs.pop("message_id", "m1"), attachment_note=note, **kwargs)


@pytest.fixture
def runner(tmp_path, monkeypatch):
    monkeypatch.setattr("gateway.run._hermes_home", tmp_path)
    return GatewayRunner(config=GatewayConfig(sessions_dir=tmp_path / "sessions"))


@pytest.mark.asyncio
@pytest.mark.parametrize("text", ["", "summarise this"])
async def test_the_turn_is_built_with_the_note_after_the_users_words(runner, text):
    event = _event(text)
    built = await runner._prepare_inbound_message_text(event=event, source=event.source, history=[], session_key=KEY)
    assert built == f"{text}\n\n{NOTE}".strip()
    assert event.text == text


@pytest.mark.asyncio
async def test_the_note_does_not_answer_a_pending_question(runner):
    from approval import clarify_gateway
    entry = clarify_gateway.register("cl-note", KEY, "Which one?", [])
    clarify_gateway.mark_awaiting_text(entry.clarify_id)
    try:
        event = _event()
        assert await runner._hm_clarify_reply(event, event.source, KEY) is None
        assert not entry.event.is_set()
    finally:
        clarify_gateway.clear_session(KEY)


def test_the_note_does_not_answer_a_pending_update_prompt(runner, monkeypatch):
    written = []
    monkeypatch.setattr(runner, "_hm_write_update_response", lambda text: written.append(text))
    persistent = runner._session_state(KEY).persistent
    persistent.update_prompt_pending = True
    assert runner._hm_update_prompt_reply(_event(), KEY) is None
    assert written == [] and persistent.update_prompt_pending is True


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["steer", "interrupt"])
@pytest.mark.parametrize("note", [None, NOTE])
async def test_a_message_with_a_note_waits_for_its_own_turn(runner, mode, note):
    """A running turn takes typed text only: joining it would lose the note."""
    taken = []
    agent = SimpleNamespace(_supports_active_turn_redirect=True, steer=lambda t: taken.append(t) or True,
                            redirect=lambda t: taken.append(t) or True, interrupt=lambda t: None)
    runner._session_state(KEY).turn.agent = agent
    outcome = await runner._resolve_busy_steer_or_redirect(_event("also this", note), KEY, mode, agent)
    assert bool(outcome.steered or outcome.redirected) is (note is None)
    assert len(taken) == (note is None)


def _debounced(first, second):
    first.absorb_debounced_text(second)
    return first


def _merged(first, second):
    pending = {KEY: first}
    merge_pending_message_event(pending, KEY, second, merge_text=True)
    return pending[KEY]


@pytest.mark.parametrize("join", [_debounced, _merged])
@pytest.mark.parametrize("notes", [(NOTE, None), (None, NOTE), (NOTE, "[other]")])
def test_joined_messages_keep_every_note(join, notes):
    joined = join(_event("one", notes[0]), _event("two", notes[1], message_id="m2"))
    assert joined.text.split() == ["one", "two"]
    assert joined.attachment_note == "\n\n".join(filter(None, notes))


def test_a_file_that_arrived_survives_the_join():
    media = _event("", message_type=MessageType.DOCUMENT, media_urls=["/cache/r.pdf"], media_types=["application/pdf"])
    joined = _merged(_event("one", None), media)
    assert (joined.media_urls, joined.attachment_note) == (["/cache/r.pdf"], NOTE)


def test_a_queued_message_keeps_its_note_through_the_durable_queue(runner, monkeypatch):
    monkeypatch.setattr("gateway.session_envelope._validate_native", lambda runner, event, *a: {
        **event.source.to_dict(), "is_bot": False})
    monkeypatch.setattr("gateway.session_envelope.mark_private", lambda *a: None)
    monkeypatch.setattr(runner, "_adapter_for_source", lambda source: None)
    payload = _snapshot_native(runner, _event("look"), None)
    restored = restore_native(payload, runner)
    assert (restored.text, restored.attachment_note) == ("look", NOTE)
    # An ordinary message's stored form (and so its retry fingerprint) is unchanged.
    assert "attachment_note" not in _snapshot_native(runner, _event("look", None), None)["native_text_v1"]["event"]


def test_queue_command_keeps_the_note(runner):
    queued = runner._queued_turn_event(_event("/queue later"), "later", False)
    assert (queued.text, queued.attachment_note) == ("later", NOTE)
