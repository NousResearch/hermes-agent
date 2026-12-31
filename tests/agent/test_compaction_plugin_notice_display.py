"""A compaction never shows a plugin's hidden notice, and never hides the person's messages behind one.

The compacted transcript joins rows to keep the roles alternating: the summary into the first kept row, the person's
last request into a trailing runtime row, the head's last row into the exchanges ``/compress here N`` keeps. Under the
summary a notice's row is still the notice for every reader; the other two never join it. A turn the compaction
restarts is still the notice's, not a request of the person to write back.
"""

import pytest

from agent.compaction.modes.manual import compress_now, parse_compress_args
from hermes_cli.cli_agent_setup_mixin import _user_row_text
from persistence.conversation.messages import ConversationRequest, TranscriptView
from session_rules.machinery_kind import PLUGIN_NOTICE_METADATA_KEY
from session_rules.turns import (
    _strip_context_summary_handoff_message, is_compaction_summary_message, user_originated_turn_view)
from tests.agent import test_in_place_preflight_rewind
from tests.agent.test_compaction_inflight_restatement_display import _surface_texts
from tests.fixtures.storage_read import conversation
from tests.fixtures.storage_seed import seed_messages, seed_session

session = test_in_place_preflight_rewind.session  # the fixture: a real agent on a real store
NOTICE = {"display_kind": "hidden", "display_metadata": {PLUGIN_NOTICE_METADATA_KEY: True}}


def _chat(shape):
    """``p`` is an exchange the person started, ``n`` one a notice started, ``N`` a notice nothing answered yet."""
    rows = []
    for i, turn in enumerate(shape):
        rows.append({"role": "user", "content": f"PERSON_{i} " + "ask " * 300} if turn == "p"
                    else {"role": "user", "content": f"WATCHER_{i} " + "notice " * 200, **NOTICE})
        if turn != "N":
            rows.append({"role": "assistant", "content": f"reply {i} " + "lorem ipsum " * 300})
    return rows


def _keep_a_short_tail(agent, compacted_before):
    compressor = agent.context_compressor
    compressor.tail_mode, compressor.summary_target_ratio, compressor.tail_token_budget = "legacy", 0.01, None
    compressor.protect_first_n, compressor.protect_last_n = 2, 3
    compressor.compression_count = compacted_before  # an earlier compaction ends the head's protection


@pytest.mark.parametrize("command, shape, compacted_before", [
    ("", "ppnnN", 0),  # the head is kept, so the summary follows the notice it is merged with
    ("", "pnnN", 1),  # it precedes the notice; the person's request goes back beside the unanswered one
    ("here 2", "pnnnnnn", 1),  # the compacted head ends on that request, the kept exchanges open on a notice
], ids=["notice-then-summary", "summary-then-notice", "kept-exchanges"])
def test_a_hidden_plugin_notice_stays_hidden_and_apart_from_the_person(session, command, shape, compacted_before):
    db, agent = session
    seed_session(db, "sid", "cli")
    seed_messages(db, "sid", *_chat(shape))
    _keep_a_short_tail(agent, compacted_before)
    history = conversation(db, "sid", ConversationRequest(include_row_ids=True))

    assert compress_now(agent, history, parse_compress_args(command), system_message="").status == "compressed"

    live = conversation(db, "sid")
    (carrier,) = [m for m in live if "Numbered steps" in str(m["content"])]
    assert "WATCHER_" in carrier["content"] and carrier["role"] == "user"  # the summary shares the notice's row
    for surface, texts in _surface_texts(db, "sid").items():
        assert not any("WATCHER_" in text for text in texts), surface
        if surface not in ("desktop /messages active", "session.history"):  # those two read the live rows alone
            people = [i for i, turn in enumerate(shape) if turn == "p"]
            assert [sum(f"PERSON_{i} " in text for text in texts) for i in people] == [1] * len(people), surface
    stored = [m for view in (TranscriptView.ACTIVE, TranscriptView.DISPLAY)
              for m in conversation(db, "sid", ConversationRequest(view=view))
              if m["role"] == "user" and "WATCHER_" in str(m["content"])]
    assert [_user_row_text(m) for m in stored] == [None] * len(stored)  # the classic CLI's /history
    for message in stored:
        assert user_originated_turn_view(message) is None
        carried = _strip_context_summary_handoff_message(message)  # what the next compaction works on
        assert carried["display_kind"] == "hidden" and "PERSON_" not in carried["content"]


def test_a_notice_still_drives_the_turn_an_overflow_restarts(session, monkeypatch):
    """A chat of notices alone, their texts long and the replies short, overflows on the next one. The compacted
    transcript is a summary, a reply and that notice, with no request of the person to answer."""
    db, agent = session
    seed_session(db, "sid", "cli")
    texts = ["look around and decide " * 150 + f"WATCHER_{n}" for n in range(17)]
    seed_messages(db, "sid", *(row for n, text in enumerate(texts[:-1]) for row in (
        {"role": "user", "content": text, **NOTICE}, {"role": "assistant", "content": f"beat {n} ok"})))
    _keep_a_short_tail(agent, 1)
    monkeypatch.setattr("agent.turn_interrupt_exit.COMPRESSION_RETRY_PAUSE_S", 0)
    overflow = Exception("This model's maximum context length is 128000 tokens, your messages resulted in 130000 tokens.")
    overflow.status_code = 400
    agent.client.chat.completions.create.side_effect = [
        overflow, test_in_place_preflight_rewind._reply("the build stopped", 5_000)]

    result = agent.run_conversation(
        user_message=texts[-1], conversation_history=conversation(db, "sid", ConversationRequest(include_row_ids=True)),
        task_id="sid", persist_user_display_kind=NOTICE["display_kind"],
        persist_user_display_metadata=dict(NOTICE["display_metadata"]))

    assert result["final_response"] == "the build stopped"
    live = [m for m in conversation(db, "sid") if m["role"] == "user"]
    assert is_compaction_summary_message(live[0]) and "WATCHER_" not in live[0]["content"]  # a row of its own
    assert [m["display_kind"] for m in live if "WATCHER_" in m["content"]] == ["hidden"]
    for surface, shown in _surface_texts(db, "sid").items():
        assert not any("WATCHER_" in text for text in shown), surface
