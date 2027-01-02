"""A voice-derived user row carries ``origin: "voice"`` in its persisted ``display_metadata``.

Stamped at ingest from the event the transport built, so no content prefix is needed: Discord
voice-mode speech arrives as a ``MessageType.VOICE`` event whose text is the transcript
(gateway/run_voice.py:519-522), and a voice note keeps ``MessageType.VOICE`` through the STT
enrichment that rewrites only its text (gateway/run_inbound.py:1829 ->
gateway/run_inbound_transcription.py:211). A typed message is stamped nothing here.

On this branch the agent also derives attribution under the caller's payload
(agent/turn_context.py ``_stage_turn_user_message``); the last test is the two layers together.
Synthetic fixtures only.
"""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from gateway.config import GatewayConfig, Platform
from gateway.platforms.event import MessageEvent, MessageType
from gateway.response_filters import (
    ORIGIN_KEY,
    VOICE_ORIGIN,
    origin_metadata_for_event,
    persisted_user_metadata_for_event,
    reply_expected_metadata,
)
from gateway.session import SessionSource


def _source():
    return SessionSource(platform=Platform.DISCORD, chat_id="chan-1", chat_type="dm", user_id="user-1")


def _runner():
    """A runner with just what the STT enrichment reads (no adapters, no echo)."""
    from gateway.run import GatewayRunner

    runner = GatewayRunner.__new__(GatewayRunner)
    runner.config = GatewayConfig(stt_enabled=True, stt_echo_transcripts=False)
    return runner


def _gateway_metadata(event):
    """The dict gateway/run_turn.py:209-211 persists for this event."""
    from gateway.warning_notifications import diagnostic_metadata

    return {
        "gateway_input_owner": "owner-1", **persisted_user_metadata_for_event(event),
        **reply_expected_metadata(event.reply_expected), **diagnostic_metadata(event),
    }


def test_voice_mode_speech_event_persists_origin_voice():
    """Discord voice-mode speech: the stored text is a plain transcript, the event says voice."""
    event = MessageEvent(
        text="hey, can you look at the build?", message_type=MessageType.VOICE, source=_source(),
    )
    assert origin_metadata_for_event(event) == {ORIGIN_KEY: VOICE_ORIGIN}
    assert persisted_user_metadata_for_event(event)[ORIGIN_KEY] == VOICE_ORIGIN


def test_voice_mode_turn_row_carries_origin_voice_through_the_gateway_composition():
    """The composite dict the gateway persists (gateway/run_turn.py:209-211) keeps the marker."""
    event = MessageEvent(
        text="spoken words", message_type=MessageType.VOICE, source=_source(), reply_expected=True,
    )
    composed = _gateway_metadata(event)
    assert composed["origin"] == VOICE_ORIGIN
    assert composed["gateway_input_owner"] == "owner-1" and composed["reply_expected"] is True


def test_voice_mode_turn_row_carries_origin_voice_on_the_session_store_row():
    """The user row the shared persist path builds (gateway/run_turn_persistence.py:593) has it."""
    from gateway.run import GatewayRunner

    event = MessageEvent(
        text="spoken words", message_type=MessageType.VOICE, source=_source(), message_id="v-1",
    )
    prepared = SimpleNamespace(
        persist_user_message=None, message_text="spoken words", persist_user_timestamp=None,
        persist_user_display_kind=None, persistence_owner="owner-1",
    )
    row = GatewayRunner._hmwa_user_transcript_entry(event, prepared, ts=1.0)
    assert row["display_metadata"]["origin"] == VOICE_ORIGIN


@pytest.mark.asyncio
async def test_transcribed_voice_note_persists_origin_voice(tmp_path):
    """A voice note keeps its voice nature through enrichment even though its text is rewritten."""
    clip = tmp_path / "note.ogg"
    clip.write_bytes(b"synthetic voice note bytes")
    event = MessageEvent(
        text="", message_type=MessageType.VOICE, source=_source(), media_urls=[str(clip)],
    )
    with patch(
        "speech.transcription.transcriber.transcribe_audio",
        return_value={"success": True, "transcript": "synthetic transcript", "provider": "local_command"},
    ):
        enriched, _transcripts = await _runner()._enrich_inbound_voice(event, _source(), event.text, [str(clip)])

    assert "synthetic transcript" in enriched
    assert event.message_type == MessageType.VOICE
    assert persisted_user_metadata_for_event(event)[ORIGIN_KEY] == VOICE_ORIGIN


def test_typed_text_control_carries_no_origin():
    """A typed message is stamped nothing: the marker is a fact, never a default."""
    event = MessageEvent(text="typed by hand", message_type=MessageType.TEXT, source=_source())
    assert origin_metadata_for_event(event) == {}
    assert ORIGIN_KEY not in persisted_user_metadata_for_event(event)


def test_an_audio_file_attachment_is_not_stamped_as_voice():
    """``MessageType.AUDIO`` is a file someone attached (tests/gateway/test_audio_file_vs_voice_note.py),
    not speech the gateway transcribed, so it stays unstamped."""
    event = MessageEvent(text="here's the track", message_type=MessageType.AUDIO, source=_source())
    assert ORIGIN_KEY not in persisted_user_metadata_for_event(event)


def test_voice_type_survives_as_a_plain_wire_string():
    """Restored envelopes and relayed events carry the type's value; both forms stamp."""
    event = SimpleNamespace(message_type="voice", internal=False, metadata={}, message_id=None)
    assert origin_metadata_for_event(event) == {ORIGIN_KEY: VOICE_ORIGIN}


def test_gateway_voice_origin_is_authoritative_over_the_content_derived_one():
    """The two layers together: the ingest stamp wins over the agent's content guess.

    A voice-mode transcript is a bare sentence — no wrapper, no marker — so the content heuristic
    can only call it ``text``. The gateway knew it was speech, and its value wins the merge
    (agent/turn_context.py ``_stage_turn_user_message``: derived attribution lands *under* the
    caller's keys). The derived attribution still rides alongside; only the disputed key flips.
    """
    from agent.turn_context import _stage_turn_user_message

    def _agent():
        return SimpleNamespace(
            session_id="sess-1", platform="discord",
            _chat_id="chan-1", _chat_type="dm", _chat_name="Test Channel",
            _user_id="user-1", _user_name="testuser", _pending_cli_user_message=None,
        )

    def _staged(event):
        row, _pending = _stage_turn_user_message(
            _agent(), user_message=event.text, persist_user_message=event.text,
            persist_user_timestamp=1.0, persist_user_platform_id=None,
            persist_user_display_kind=None, persist_user_display_metadata=_gateway_metadata(event),
        )
        return row["display_metadata"]

    # Voice: the transcript alone classifies as "text", the ingest stamp says "voice" and wins.
    spoken = MessageEvent(
        text="hey can you look at the build", message_type=MessageType.VOICE, source=_source(),
    )
    meta = _staged(spoken)
    assert meta["origin"] == VOICE_ORIGIN
    assert meta["platform"] == "discord" and meta["chat_id"] == "chan-1"
    assert meta["user_name"] == "testuser" and meta["chat_type"] == "dm"
    assert meta["gateway_input_owner"] == "owner-1"
    assert meta["presentation"] == "user"

    # Typed: nothing stamped, so the agent's derivation decides — and says "text".
    typed = MessageEvent(text="typed by hand", message_type=MessageType.TEXT, source=_source())
    assert _staged(typed)["origin"] == "text"
