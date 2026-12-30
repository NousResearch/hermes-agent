"""#175441: a resume turn whose user uid is already durable adopts the row instead of inserting a second copy.

``message_uid`` survives every replay projection while the born-durable marker, ``_row_id`` and the CAS
snapshot are stripped at the wire, and the in-process retry dedup (``_issued_turn_user_uid``,
``_db_store_uid_scope``) dies with the interrupted process. So after a gateway restart the resume turn
re-runs the interrupted turn with the ORIGINAL uid and, absent adoption, the turn-start flush inserts a
second ACTIVE row for the same logical message (same uid, ``platform_message_id`` lost) — 19 duplicate
pairs over 3 days in one live Telegram session (rows 71471/71590, uid ``0c1e07b7be1b4a5e96258b0f885fa3a1``).
``adopt_unanswered_turn`` cannot help once queued follow-ups were appended after the interrupted row: its
tail rule declines, so ``adopt_durable_user_row`` covers that shape at turn staging.
"""
from types import SimpleNamespace

from agent.turn_context import _stage_turn_user_message
from run_agent import AIAgent
from tests.fixtures.storage_read import transcript_rows
from tests.fixtures.storage_seed import seed_messages, seed_session
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle

UID = "0c1e07b7be1b4a5e96258b0f885fa3a1"


def _flushing_agent(db, session_id):
    """Agent shell owning the real per-turn flush; a fresh object models the post-restart process."""
    agent = SimpleNamespace(
        _session_db=db, persistence=db, _session_db_created=True, _persist_disabled=False, session_id=session_id,
        _session_persist_lock=None, _flushed_db_message_ids=set(), _flushed_db_message_session_id=None,
        _last_flushed_db_idx=0, _persist_user_message_idx=None, _persist_user_message_override=None,
        _persist_user_message_timestamp=None, _pending_cli_user_message=None,
        context_compressor=SimpleNamespace(compression_count=0))
    agent._ensure_db_session = lambda: None
    agent._flush_messages_to_session_db = AIAgent._flush_messages_to_session_db.__get__(agent, AIAgent)
    agent._flush_messages_to_session_db_unlocked = AIAgent._flush_messages_to_session_db_unlocked.__get__(agent, AIAgent)
    return agent


def _interrupted_session(db):
    """The interrupted voice turn's row (uid UID, platform id 11818), its scaffolding, and a queued
    follow-up already appended after it — the shape ``adopt_unanswered_turn``'s tail rule declines."""
    seed_session(db, "s", "telegram")
    seed_messages(db, "s",
                  {"role": "user", "content": "voice ask", "message_uid": UID, "platform_message_id": "11818"},
                  {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function",
                                                                       "function": {"name": "t", "arguments": "{}"}}]},
                  {"role": "tool", "tool_call_id": "c1", "content": "tool output"},
                  {"role": "user", "content": "queued follow-up"})


def test_resume_with_a_durable_uid_adopts_the_row_instead_of_a_second_copy(tmp_path):
    db = storage_handle(tmp_path)
    _interrupted_session(db)
    before = transcript_rows(db, "s")
    agent = _flushing_agent(db, "s")  # fresh process: no uid reservations, no markers survive the restart

    # The resume turn re-runs the interrupted turn and replays its wire/turn id as the prompt uid.
    user = _stage_turn_user_message(agent, "voice ask", "voice ask", None, None, None, None, UID)[0]
    agent._persist_user_message_idx = 0
    agent._flush_messages_to_session_db([user], [])

    after = transcript_rows(db, "s")
    assert [r for r in after if r["role"] == "user" and r["message_uid"] == UID], "the row must still exist"
    assert len([r for r in after if r["message_uid"] == UID]) == 1, "exactly one row per message_uid"
    assert after == before, "adoption writes nothing: the durable row keeps its id, platform id and timestamp"
    assert user["message_id"] == "11818", "the adopted dict carries the row's platform id, not a NULL one"


def test_resume_adopts_even_with_queued_rows_after_the_interrupted_one(tmp_path):
    """The tail rule of ``adopt_unanswered_turn`` declines this shape; staging adoption must not."""
    db = storage_handle(tmp_path)
    _interrupted_session(db)
    agent = _flushing_agent(db, "s")

    user = _stage_turn_user_message(agent, "voice ask", "voice ask", None, None, None, None, UID)[0]
    agent._persist_user_message_idx = 0
    agent._flush_messages_to_session_db([user], [])

    rows = transcript_rows(db, "s")
    assert len(rows) == 4, "no second user row, and the queued follow-up row is untouched"
    assert [r["role"] for r in rows] == ["user", "assistant", "tool", "user"]


def test_deliberate_resend_mints_a_new_uid_and_still_inserts(tmp_path):
    """Uid equality is the whole guard: a re-send carries a NEW uid and must get its own row."""
    db = storage_handle(tmp_path)
    _interrupted_session(db)
    agent = _flushing_agent(db, "s")

    user = _stage_turn_user_message(agent, "voice ask", "voice ask", None, None, None, None, None)[0]
    agent._persist_user_message_idx = 0
    agent._flush_messages_to_session_db([user], [])

    rows = transcript_rows(db, "s")
    assert len(rows) == 5, "the re-send's fresh uid is not the durable row's uid"
    assert user["message_uid"] != UID
    assert rows[-1]["role"] == "user" and rows[-1]["content"] == "voice ask"
