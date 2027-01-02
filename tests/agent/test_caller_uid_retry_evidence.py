"""A caller-supplied ``message_uid`` stays retry evidence for its own batch, never the turn's own identity.

``_reserve_batch_uids`` (``agent/session_persistence.py``) keeps the caller's uids of a batch that may have
committed without its acknowledgement, so ``append_batch``'s content-checked dedupe recognises the retry
(#181019). It must not turn such a uid into durable evidence — a later turn reusing it writes new rows — must
not misclassify a row that repairs a stored row by address, and must back the evidence out only when the write
was certainly refused before it committed.
"""

import sqlite3

import pytest

from persistence.conversation.messages import ConversationRequest, NewMessage
from tests.agent.test_tool_call_incremental_persistence import (
    _attach_real_session_db, _make_agent, _wire_copies,
)
from tests.fixtures.storage_read import conversation, transcript_rows
from tests.fixtures.storage_seed import seed_session


@pytest.mark.parametrize("tagged", [False, True])
@pytest.mark.parametrize("supplied_roles", [("user",), ("assistant",), ("user", "assistant")])
def test_lost_ack_retry_of_a_caller_supplied_uid_keeps_one_copy(tmp_path, monkeypatch, supplied_roles, tagged):
    """A retry of the very same rows after a commit whose acknowledgement was lost must not duplicate them when
    the caller supplied the ids, tagged current-turn rows included (#181019)."""
    from agent.message_metadata import tag_turn_row

    agent = _make_agent()
    sid = "caller-uid-ack-loss"
    db = _attach_real_session_db(agent, tmp_path / "state.db", sid)
    messages = [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A"}]
    for index, msg in enumerate(messages, start=1):
        if msg["role"] in supplied_roles:
            msg["message_uid"] = str(index) * 32
    if tagged:
        agent._current_turn_token = "current"
        for msg in messages:
            tag_turn_row(msg, "current")
    append = type(db.messages).append_batch

    def lose_ack(repo, *args, **kwargs):
        append(repo, *args, **kwargs)
        raise sqlite3.OperationalError("database is locked")

    with monkeypatch.context() as scoped:
        scoped.setattr(type(db.messages), "append_batch", lose_ack)
        assert agent._flush_messages_to_session_db(messages) is False
    assert len(transcript_rows(db, sid)) == 2
    assert agent._flush_messages_to_session_db(messages)
    assert [(row["role"], row["content"]) for row in transcript_rows(db, sid)] == [("user", "Q"), ("assistant", "A")]


def test_caller_supplied_uid_retry_still_inserts_an_edited_message(tmp_path, monkeypatch):
    """Retry evidence only hands the store a row to compare: an edited copy under the same caller uid is written."""
    agent = _make_agent()
    sid = "caller-uid-edited"
    db = _attach_real_session_db(agent, tmp_path / "state.db", sid)
    messages = [{"role": "user", "content": "Q", "message_uid": "u" * 32},
                {"role": "assistant", "content": "A"}]
    append = type(db.messages).append_batch

    def lose_ack(repo, *args, **kwargs):
        append(repo, *args, **kwargs)
        raise sqlite3.OperationalError("database is locked")

    with monkeypatch.context() as scoped:
        scoped.setattr(type(db.messages), "append_batch", lose_ack)
        assert agent._flush_messages_to_session_db(messages) is False
    messages[0]["content"] = "Q (edited)"
    assert agent._flush_messages_to_session_db(messages)
    assert [row["content"] for row in transcript_rows(db, sid)] == ["Q", "A", "Q (edited)"]


def test_a_later_turn_reusing_a_caller_uid_gets_its_own_rows(tmp_path, monkeypatch):
    """The retry evidence ends with its acknowledgement and a caller's uid never reads as durable: the next
    turn's same words under the same uids are new rows, not copies of the stored ones."""
    agent = _make_agent()
    sid = "caller-uid-later-turn"
    db = _attach_real_session_db(agent, tmp_path / "state.db", sid)
    messages = [{"role": "user", "content": "Q", "message_uid": "x" * 32},
                {"role": "assistant", "content": "A", "message_uid": "y" * 32}]
    append = type(db.messages).append_batch

    def lose_ack(repo, *args, **kwargs):
        append(repo, *args, **kwargs)
        raise sqlite3.OperationalError("database is locked")

    with monkeypatch.context() as scoped:
        scoped.setattr(type(db.messages), "append_batch", lose_ack)
        assert agent._flush_messages_to_session_db(messages) is False
    assert agent._flush_messages_to_session_db(messages)
    messages += [{"role": "user", "content": "Q", "message_uid": "x" * 32},
                 {"role": "assistant", "content": "A", "message_uid": "y" * 32}]
    assert agent._flush_messages_to_session_db(messages)
    assert [(row["role"], row["content"]) for row in transcript_rows(db, sid)] == [
        ("user", "Q"), ("assistant", "A")] * 2


def test_compression_tip_adoption_does_not_treat_a_caller_uid_as_committed(tmp_path):
    """The closed session refused the append before writing, so a row the tip already holds under the caller's
    uid is not this batch's: the fresh message is written instead of silently dropped."""
    agent = _make_agent()
    db = _attach_real_session_db(agent, tmp_path / "state.db", "closed")
    db.sessions.end("closed", "compression")
    seed_session(db, "tip", "tui", parent_session_id="closed")
    db.messages.append("tip", NewMessage(role="user", content="hello", message_uid="s" * 32))
    messages = [{"role": "user", "content": "hello", "message_uid": "s" * 32}]
    assert agent._flush_messages_to_session_db(messages)
    assert agent.session_id == "tip"
    assert [row["content"] for row in transcript_rows(db, "tip")] == ["hello", "hello"]


def test_a_turn_lease_refusal_does_not_make_a_caller_uid_retry_evidence(tmp_path, monkeypatch):
    """A lease refusal writes nothing: a row already stored under the caller's uid must not stand in for the
    message that never committed."""
    from persistence import TurnLeaseLost

    agent = _make_agent()
    sid = "caller-uid-lease"
    db = _attach_real_session_db(agent, tmp_path / "state.db", sid)
    db.messages.append(sid, NewMessage(role="user", content="Q", message_uid="l" * 32))
    messages = [{"role": "user", "content": "Q", "message_uid": "l" * 32}]
    append = type(db.messages).append_batch
    refused = []

    def refuse_once(repo, *args, **kwargs):
        if not refused:
            refused.append(True)
            raise TurnLeaseLost(sid, "another writer holds the turn")
        return append(repo, *args, **kwargs)

    monkeypatch.setattr(type(db.messages), "append_batch", refuse_once)
    assert agent._flush_messages_to_session_db(messages) is False
    assert agent._flush_messages_to_session_db(messages)
    assert [row["content"] for row in transcript_rows(db, sid)] == ["Q", "Q"]


def test_pre_transaction_contention_does_not_make_a_caller_uid_retry_evidence(tmp_path, monkeypatch):
    """A writer lock that timed out before any transaction began wrote nothing, so a row already stored under
    the caller's uid must not stand in for the message: the next attempt inserts it."""
    from persistence import StoreContention
    from persistence.conversation.messages import BatchAppendProgress

    agent = _make_agent()
    sid = "caller-uid-contention"
    db = _attach_real_session_db(agent, tmp_path / "state.db", sid)
    db.messages.append(sid, NewMessage(role="user", content="Q", message_uid="k" * 32))
    messages = [{"role": "user", "content": "Q", "message_uid": "k" * 32}]
    append = type(db.messages).append_batch
    attempts = []

    def contend_once(repo, *args, **kwargs):
        if not attempts:
            attempts.append(True)
            exc = StoreContention("database is locked")
            exc.batch_progress = BatchAppendProgress(outcomes=(), uids=())
            raise exc
        return append(repo, *args, **kwargs)

    monkeypatch.setattr(type(db.messages), "append_batch", contend_once)
    assert agent._flush_messages_to_session_db(messages) is False
    assert agent._flush_messages_to_session_db(messages)
    assert [row["content"] for row in transcript_rows(db, sid)] == ["Q", "Q"]


def test_compression_adoption_keeps_an_earlier_unacknowledged_batch_evidence(tmp_path, monkeypatch):
    """Rotation refuses the retry before it writes and backs out only THAT attempt's evidence: the caller uid of
    the commit that may have landed survives into the tip, so the row compaction carried there is not stored
    twice."""
    agent = _make_agent()
    db = _attach_real_session_db(agent, tmp_path / "state.db", "closed")
    messages = [{"role": "user", "content": "Q", "message_uid": "w" * 32}]
    append = type(db.messages).append_batch

    def lose_ack(repo, *args, **kwargs):
        append(repo, *args, **kwargs)
        raise sqlite3.OperationalError("database is locked")

    with monkeypatch.context() as scoped:
        scoped.setattr(type(db.messages), "append_batch", lose_ack)
        assert agent._flush_messages_to_session_db(messages) is False
    assert len(transcript_rows(db, "closed")) == 1
    db.sessions.end("closed", "compression")
    seed_session(db, "tip", "tui", parent_session_id="closed")
    db.messages.append("tip", NewMessage(role="user", content="Q", message_uid="w" * 32))
    assert agent._flush_messages_to_session_db(messages)
    assert agent.session_id == "tip"
    assert [row["content"] for row in transcript_rows(db, "tip")] == ["Q"]


def test_a_row_repaired_by_address_stays_this_sessions_own_uid(tmp_path):
    """A resumed durable row repaired through its row address or snapshot is this session's, not the caller's:
    a wire-stripped restore of the same row is recognised as already stored instead of inserted again."""
    agent = _make_agent()
    sid = "cas-repair-uid"
    db = _attach_real_session_db(agent, tmp_path / "state.db", sid)
    # Rows another writer stored before this agent started: none of their uids were issued here.
    db.messages.append(sid, NewMessage(role="user", content="q"))
    db.messages.append(sid, NewMessage(role="assistant", content="old answer"))
    resumed = conversation(db, sid, ConversationRequest(repair_alternation=True))
    assert any(msg.get("_row_id") is not None or isinstance(msg.get("_db_row_snapshot"), str) for msg in resumed)
    for msg in resumed:
        msg.pop("_db_persisted", None)
    resumed[-1]["content"] = "new answer"
    assert agent._flush_messages_to_session_db(resumed)
    assert [row["content"] for row in transcript_rows(db, sid)] == ["q", "new answer"]
    # The wire drops every underscore key: the same rows offered back are not written twice.
    assert agent._flush_messages_to_session_db(_wire_copies(tmp_path / "state.db", sid))
    assert [row["content"] for row in transcript_rows(db, sid)] == ["q", "new answer"]


@pytest.mark.parametrize("supplied", [False, True])
def test_lost_ack_after_mixed_call_uid_fold(tmp_path, monkeypatch, supplied):
    """A fold (``repair_message_sequence_with_cursor``) can leave a request whose uid map names only some of its
    calls. The flush completes that map — keeping the uids already in it — before the write, so a result landing
    in a later flush still pairs with its call across a lost acknowledgement."""
    from agent.tool_dispatch_helpers import make_tool_result_message

    agent = _make_agent()
    sid = "mixed-call-uids"
    db = _attach_real_session_db(agent, tmp_path / "state.db", sid)
    call = {"type": "function", "function": {"name": "read_file", "arguments": "{}"}}
    request = {
        "role": "assistant", "content": None,
        "tool_calls": [dict(call, id="a"), dict(call, id="b")],
        "_tool_call_uids": {"a": "call-a-uid"},
    }
    if supplied:
        request["message_uid"] = "req" * 11
    messages = [request, make_tool_result_message("read_file", "first", "a")]
    append = type(db.messages).append_batch

    def lose_ack(repo, *args, **kwargs):
        append(repo, *args, **kwargs)
        raise sqlite3.OperationalError("database is locked")

    with monkeypatch.context() as scoped:
        scoped.setattr(type(db.messages), "append_batch", lose_ack)
        assert agent._flush_messages_to_session_db(messages) is False
    ids = request["_tool_call_uids"]
    assert ids.get("a") == "call-a-uid"
    assert ids.get("b") and ids["b"] != ids["a"]
    assert agent._flush_messages_to_session_db(messages)
    messages.append(make_tool_result_message("read_file", "second", "b"))
    assert agent._flush_messages_to_session_db(messages)
    saved, first, second = transcript_rows(db, sid)
    assert saved["role"] == "assistant"
    assert first["tool_call_uid"] == messages[1]["_tool_call_uid"] == ids["a"]
    assert second["tool_call_uid"] == messages[2]["_tool_call_uid"] == ids["b"]
