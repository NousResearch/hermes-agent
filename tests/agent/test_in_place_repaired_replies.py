"""A reply and a later notification remain separate and follow their question after compaction."""

from types import SimpleNamespace

import pytest

from persistence.conversation.messages import ConversationRequest, TranscriptRead, TranscriptView
from tests.agent import test_in_place_preflight_rewind as _rewind
from tests.fixtures.storage_read import conversation
from tests.fixtures.storage_seed import seed_messages

session = _rewind.session


@pytest.mark.parametrize("surface", ["resume", "cli", "gateway"])
def test_carried_reply_and_notification_follow_their_question(session, surface):
    db, agent = session
    cli = SimpleNamespace(conversation_history=[])
    for n in range(1, 14):
        _rewind._turn(db, agent, cli, surface, n, 5_000)
    seed_messages(db, "sid", {"role": "assistant", "content": "notice delivered separately"})
    if surface == "resume":
        cli.conversation_history = _rewind._resume(db)[0]
    elif surface == "cli":
        cli.conversation_history = conversation(db, "sid", ConversationRequest(repair_alternation=True))

    _rewind._turn(db, agent, cli, surface, 14, 200_000)
    _rewind._turn(db, agent, cli, surface, 15, 20_000)
    assert agent._last_compaction_in_place is True
    rows = db.messages.read_transcript("sid", TranscriptRead(view=TranscriptView.DISPLAY))
    labels = [m.content.split(" ")[0] for m in rows if isinstance(m.content, str)]
    assert labels[-7:] == ["U13", "A13", "notice", "U14", "A14", "U15", "A15"]
    assert labels.count("notice") == 1
