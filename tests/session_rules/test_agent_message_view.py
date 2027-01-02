"""People read another agent's message as who wrote it and its words, on every read path."""
import pytest

from agent.peer_messages import message_row
from bots.chat_mailbox import peer_message

WORDS = "The API changed to v2.\n\nUpdate the client [today]."


def _rows(kind):
    """The row a running turn reads, and the one that starts a turn (no ``agent_message`` key)."""
    row = message_row(peer_message({"id": "f6965d59e7ff", "from_title": "Release", "body": WORDS, "kind": kind}))
    started = {**row, "display_metadata": {k: v for k, v in row["display_metadata"].items() if k != "agent_message"}}
    return {"between steps": row, "starts the turn": started}


@pytest.mark.parametrize("how", ["between steps", "starts the turn"])
@pytest.mark.parametrize("kind", ["message", "ask"])
def test_every_read_path_shows_the_sender_and_the_words_only(how, kind):
    from hermes_cli.cli_agent_setup_mixin import _collect_resume_entries
    from hermes_cli.web_routers.sessions import _project_for_display
    from tui_gateway.server import _history_to_messages

    row = _rows(kind)[how]
    [rest], [resumed] = _project_for_display([row]), _history_to_messages([row])
    assert (rest["display_content"], resumed["text"]) == (WORDS, WORDS)
    assert rest["content"] == row["content"]
    for shown in (rest, resumed):
        assert shown["display_metadata"]["display_text"] == 'Message from chat "Release"'
    assert _collect_resume_entries([row], {}, lambda text: text)[0] == [("event", 'Message from chat "Release"')]


def test_the_same_text_from_a_person_stays_their_message():
    from hermes_cli.web_routers.sessions import _project_for_display
    from tui_gateway.server import _history_to_messages

    row = _rows("message")["starts the turn"]
    for metadata in ({"presentation": "user"}, None):
        typed = {**row, "display_kind": None, "display_metadata": metadata}
        [rest], [resumed] = _project_for_display([typed]), _history_to_messages([typed])
        assert "display_content" not in rest and resumed["text"] == row["content"]
