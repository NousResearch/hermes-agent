"""Quote-reply display metadata (HADESK-838): committed per admission, persisted, never leaks."""
import pytest


def test_reply_metadata_is_committed_and_scoped_to_its_turn():
    from types import SimpleNamespace

    from gateway.response_filters import display_metadata_for_event
    from gateway.session_display import admission_display, admit_display, display_turn_scope

    reply = {"author": "assistant", "excerpt": "the earlier answer", "row_id": 12}
    assert admit_display({"reply_to": reply}) == {"display_v1": {"reply_to": reply}}
    # Malformed client input is refused before admission.
    with pytest.raises(Exception):
        admit_display({"reply_to": {"author": "system", "excerpt": "x", "row_id": 1}})

    event = SimpleNamespace(message_id="admission-1", internal=False, metadata={})
    with display_turn_scope("admission-1", {"reply_to": reply}):
        assert display_metadata_for_event(event) == {"reply_to": reply}
        assert admission_display(event) == {"reply_to": reply}
    # A follow-up event on the same task never inherits the quote.
    with display_turn_scope("admission-1", {"reply_to": reply}):
        assert display_metadata_for_event(SimpleNamespace(message_id="other", internal=False, metadata={})) == {}


def test_reply_note_frames_the_quote_for_the_model_only():
    from agent.reply_quote import normalize_reply_to, reply_context_note, with_reply_context

    reply = normalize_reply_to(
        {"author": "assistant", "excerpt": "db uses WAL\ncheckpoint hourly", "message_id": "assistant-3"}
    )
    assert reply == {
        "author": "assistant",
        "excerpt": "db uses WAL\ncheckpoint hourly",
        "message_id": "assistant-3",
    }
    note = reply_context_note(reply)
    assert "your earlier reply" in note
    assert "> db uses WAL checkpoint hourly" in note
    assert with_reply_context("why?", reply) == f"{note}\n\nwhy?"
    assert with_reply_context([{"type": "text", "text": "why?"}], reply)[0]["text"] == note
