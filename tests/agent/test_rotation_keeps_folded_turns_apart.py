"""A prompt sent after an unanswered one is folded into it in memory, while each keeps its own stored row.

Compaction and session rebuilds save the live transcript. Writing the fold over the first row stored the follow-up
twice, and the next request, reload and transcript all repeated it. Which text is saved is decided by message identity: a user
may really send the same words twice.
"""

import copy
import os
from unittest.mock import MagicMock, patch

import pytest

from agent.compaction.context_compressor import _DB_PERSISTED_MARKER
from persistence.conversation.messages import ConversationRequest, TranscriptView
from session_rules.turns import MESSAGE_UID, repair_message_sequence
from tests.agent.test_session_row_under_live_agent_persist import _drop_row
from tests.fixtures.storage_read import conversation
from tests.fixtures.storage_seed import seed_messages, seed_session
from tests.gateway.fixtures.storage_handles import storage_handle


def _build_agent_with_db(db, session_id):
    """A real AIAgent on ``db`` whose compressor is a stub (no LLM call)."""
    with patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}):
        from run_agent import AIAgent

        agent = AIAgent(api_key="test-key", base_url="https://openrouter.ai/api/v1", model="test/model",
                        quiet_mode=True, persistence=db, session_id=session_id, skip_context_files=True,
                        skip_memory=True)
    compressor = MagicMock(compression_count=1, last_prompt_tokens=0, last_completion_tokens=0,
                           _last_summary_error=None, _last_compress_aborted=False,
                           _last_aux_model_failure_model=None, _last_aux_model_failure_error=None)
    agent.context_compressor = compressor
    agent._compression_feasibility_checked = True  # the probe would resolve a real auxiliary provider
    return agent


def _keep_protected_tail(messages, **_kw):
    """Compressor stub that keeps the last two rows verbatim, like a protected tail."""
    tail = [{key: value for key, value in copy.deepcopy(message).items() if key not in {_DB_PERSISTED_MARKER, "_row_id"}}
            for message in messages[-2:]]
    return [{"role": "user", "content": "[CONTEXT COMPACTION] summary"}, *tail]


def _user_rows(db, sid):
    rows = conversation(db, sid, ConversationRequest(view=TranscriptView.ALL))
    return [(m[MESSAGE_UID], m["content"]) for m in rows if m["role"] == "user" and "SUMMARY" not in m["content"]
            and "COMPACTION" not in m["content"]]


def _folded_session(tmp_path, sid, follow_up):
    """``(db, agent, messages)`` after the follow-up was folded into the unanswered prompt before it."""
    db = storage_handle(tmp_path)
    seed_session(db, sid, "desktop")
    seed_messages(db, sid, {"role": "user", "content": "question"}, {"role": "assistant", "content": "answer"},
                  {"role": "user", "content": "please continue"})
    agent = _build_agent_with_db(db, sid)
    agent.context_compressor.compress.side_effect = _keep_protected_tail
    messages = conversation(db, sid, ConversationRequest(include_row_ids=True))
    messages.append({"role": "user", "content": follow_up})
    assert agent._flush_messages_to_session_db(messages, messages[:-1])
    agent._persist_user_message_idx = len(messages) - 2
    assert repair_message_sequence(agent, messages) == 1
    return db, agent, messages


@pytest.mark.parametrize("follow_up", ["also check the tests", "please continue"])
def test_compaction_stores_each_folded_turn_once(tmp_path, follow_up):
    db, agent, messages = _folded_session(tmp_path, "FOLD", follow_up)
    before = _user_rows(db, "FOLD")
    assert [text for _, text in before] == ["question", "please continue", follow_up]

    for _ in range(2):
        messages, _ = agent._compress_context(messages, "sys", approx_tokens=120_000)
        assert agent.session_id == "FOLD"  # compaction keeps the session id
        active = conversation(db, "FOLD")
        # The live chat holds the fold once: one row carrying both requests, never the follow-up a second time.
        users = [m["content"] for m in active if m["role"] == "user" and "COMPACTION" not in m["content"]]
        assert users == [f"please continue\n\n{follow_up}"]
        assert [m["content"] for m in active].count("answer") <= 1
        # Each original request keeps its own archived row.
        assert set(before) <= set(_user_rows(db, "FOLD"))
        repair_message_sequence(agent, messages)
        agent._persist_user_message_idx = len(messages) - 1


def test_rebuilding_a_missing_session_replays_both_folded_requests(tmp_path):
    db, agent, messages = _folded_session(tmp_path, "REPLAY", "also check the tests")
    _drop_row(db, "REPLAY")
    messages.append({"role": "assistant", "content": "done"})
    assert agent._flush_messages_to_session_db(messages, messages[:-1])
    text = "\n".join(content for _, content in _user_rows(db, "REPLAY"))
    assert text.count("please continue") == text.count("also check the tests") == 1


def test_a_folded_turn_with_no_row_of_its_own_is_still_saved(tmp_path):
    db = storage_handle(tmp_path)
    seed_session(db, "UNSAVED", "desktop")
    agent = _build_agent_with_db(db, "UNSAVED")
    messages = [{"role": "user", "content": "please continue"}]
    assert agent._flush_messages_to_session_db(messages)
    messages.append({"role": "user", "content": "also check the tests"})
    assert repair_message_sequence(agent, messages) == 1

    assert agent._flush_messages_to_session_db(messages)
    assert "also check the tests" in _user_rows(db, "UNSAVED")[-1][1]
