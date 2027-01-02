"""How stored transcript rows become the updates that replay them to an editor."""
from acp_adapter.history import _history_replay_updates
from agent.turn_failure_copy import CONTENT_REFUSED_DISPLAY_KIND, CONTENT_REFUSED_NOTICE


def test_a_refused_row_projects_as_a_tagged_ask_and_its_notice():
    """Covers the projection only. ``test_gateway_refused_replay.py`` covers which rows a reopened editor gets."""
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
