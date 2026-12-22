"""Reopening an editor replays what the stored transcript shows, refused turns included."""
from acp_adapter.history import _history_replay_updates
from agent.turn_failure_copy import CONTENT_REFUSED_DISPLAY_KIND, CONTENT_REFUSED_NOTICE


def test_replay_keeps_a_refused_ask_visible_and_names_the_refusal():
    """The refused turn left the model context but stays in the display read; without the tag and the notice
    a reopened editor shows an unanswered question."""
    updates = list(_history_replay_updates([
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "Hello there."},
        {"role": "user", "content": "refused ask", "display_kind": CONTENT_REFUSED_DISPLAY_KIND},
    ]))
    assert [(u.session_update, u.content.text) for u in updates] == [
        ("user_message_chunk", "hello"), ("agent_message_chunk", "Hello there."),
        ("user_message_chunk", "refused ask"), ("agent_message_chunk", CONTENT_REFUSED_NOTICE)]
    tagged = [bool((u.field_meta or {}).get("hermes", {}).get("contentRefused")) for u in updates]
    assert tagged == [False, False, True, False]
