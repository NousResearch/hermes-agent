"""A delivery mirrored into a conversation is not a prompt written by its owner."""

from cron.scheduler_delivery import _cron_mirror_message
from gateway.mirror import mirror_to_session
from gateway.platforms.api_server import APIServerAdapter
from hermes_cli.web_routers.sessions import _project_for_display
from persistence.conversation.messages import NewMessage, TranscriptRead
from persistence.conversation.sessions import NewSession
from persistence_assembly import open_persistence, profile_scope


def test_only_the_scheduler_copy_is_shown_as_a_reply():
    from tui_gateway.server import _history_to_messages

    body = "First line\n\nSecond line"
    wrapped = _cron_mirror_message({"name": "Daily [news]"}, body)
    quote = wrapped + "\n\nWhat does this mean?"
    with open_persistence(profile_scope()) as store:
        store.sessions.create(NewSession("chat", "telegram"))
    assert mirror_to_session("telegram", "123", wrapped, source_label="cron", role="user", session_id="chat")
    with open_persistence(profile_scope()) as store:
        store.messages.append("chat", NewMessage(role="user", content=quote))
        rows = [row.as_wire_row() for row in store.messages.read_transcript_page("chat", TranscriptRead()).rows]

    expected = [("assistant", body), ("user", quote)]
    assert [(m["role"], m["content"]) for m in map(APIServerAdapter._message_response, rows)] == expected
    displayed = _project_for_display(rows)
    assert [(m["role"], m["content"]) for m in displayed] == expected
    assert "presentation" not in displayed[0]["display_metadata"]
    assert [(m["role"], m["text"]) for m in _history_to_messages(rows)] == expected
    assert [(m["role"], m["content"]) for m in rows] == [("user", wrapped), ("user", quote)]

    # A bare legacy prefix is not proof, even if the entire message matches.
    for extra in ({"display_metadata": None}, {"platform_message_id": "incoming"},
                  {"display_metadata": {"presentation": "user"}}):
        [unchanged] = _project_for_display([{**rows[0], **extra}])
        assert (unchanged["role"], unchanged["content"]) == ("user", wrapped)
