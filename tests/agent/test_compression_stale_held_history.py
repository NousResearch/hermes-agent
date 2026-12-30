"""A compression that queued behind a committed one must not re-summarize the pre-commit history (#134239).

Two holders load the same session. The first compacts in place; the second took the lease only after that
commit, still holding the rows it loaded before it. Summarizing them would publish a second summary over the
first one's sources (the reported 352 -> 48, then 368 -> 64). Real AIAgent, real store; only the summary LLM
call is stubbed.
"""

from unittest.mock import patch

import pytest

from persistence.conversation.messages import ConversationRequest
from tests.fixtures.storage_read import conversation, transcript_rows
from tests.fixtures.storage_seed import seed_messages, seed_session
from tests.gateway.fixtures.storage_handles import storage_handle

FILLER = " ".join(["context"] * 200)


def _agent(persistence, session_id):
    from run_agent import AIAgent

    agent = AIAgent(
        api_key="test-key", base_url="https://openrouter.ai/api/v1", model="test/model", quiet_mode=True,
        persistence=persistence, session_id=session_id, skip_context_files=True, skip_memory=True,
    )
    agent.compression_in_place = True
    agent.context_compressor.tail_token_budget = 10
    return agent


def _loaded(store, session_id):
    return conversation(store, session_id, ConversationRequest(include_row_ids=True))


@pytest.mark.parametrize("flushed_after_commit", [False, True])
def test_a_compression_queued_behind_a_commit_does_not_summarize_stale_history(
    tmp_path, monkeypatch, flushed_after_commit,
):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    store = storage_handle(tmp_path)
    sid = "stale-snapshot-session"
    seed_session(store, sid, "telegram", model="test/model")
    seed_messages(store, sid, *(
        {"role": role, "content": f"{role} message {i} {FILLER}"}
        for i in range(10) for role in ("user", "assistant")))
    winner, loser = _agent(store, sid), _agent(store, sid)
    stale = _loaded(store, sid)  # the loser loaded before the winner committed
    try:
        with patch.object(winner.context_compressor, "_generate_summary", return_value="FIRST SUMMARY"):
            winner._compress_context(_loaded(store, sid), "sys", approx_tokens=80_000, trigger="pre_api")
        if flushed_after_commit:
            # The loser's own turn wrote one more row after the commit: its held tip is live again.
            [row_id] = seed_messages(store, sid, {"role": "user", "content": "a clarify answer"})
            stale.append(_loaded(store, sid)[-1] | {"_row_id": row_id})
        with patch.object(loser.context_compressor, "_generate_summary", return_value="SECOND SUMMARY") as summary:
            returned, _ = loser._compress_context(stale, "sys", approx_tokens=80_000, trigger="post_tool")
    finally:
        winner.close()
        loser.close()

    summaries = [row["content"] for row in transcript_rows(store, sid) if row.get("_compressed_summary")]
    assert summary.call_count == 0
    assert returned is stale
    assert len(summaries) == 1 and "FIRST SUMMARY" in str(summaries[0])


def test_a_summary_merged_into_a_held_tail_row_still_marks_the_history_stale(tmp_path, monkeypatch):
    """With no head to alternate against, the winner folds its summary into the first tail row, which
    keeps that row's ``message_uid``. The loser holds the same uid without the summary, so the shared
    identity must not read as "this holder already names the live summary"."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    store = storage_handle(tmp_path)
    sid = "merged-summary-session"
    seed_session(store, sid, "telegram", model="test/model")
    seed_messages(store, sid, *(
        {"role": role, "content": f"{role} message {i} {FILLER}"}
        for i in range(10) for role in ("user", "assistant")))
    winner, loser = _agent(store, sid), _agent(store, sid)
    for agent in (winner, loser):
        agent.context_compressor.protect_first_n = 0  # as after a first compaction, when head protection decays
    stale = _loaded(store, sid)
    try:
        with patch.object(winner.context_compressor, "_generate_summary", return_value="FIRST SUMMARY"):
            winner._compress_context(_loaded(store, sid), "sys", approx_tokens=80_000, trigger="pre_api")
        rows = transcript_rows(store, sid)
        [merged] = [row for row in rows if row.get("_compressed_summary")]
        assert "user message" in str(merged["content"])  # the summary really merged into the tail row
        assert merged["message_uid"] in {m.get("message_uid") for m in stale}
        with patch.object(loser.context_compressor, "_generate_summary", return_value="SECOND SUMMARY") as summary:
            returned, _ = loser._compress_context(stale, "sys", approx_tokens=80_000, trigger="post_tool")
    finally:
        winner.close()
        loser.close()

    assert summary.call_count == 0
    assert returned is stale


@pytest.mark.parametrize("summary_text", ["FIRST SUMMARY", "FIRST SUMMARY quotes <memory-context>a note</memory-context>"])
@pytest.mark.parametrize("merged", [False, True])
def test_a_holder_of_the_live_summary_still_compacts_after_a_rewind(tmp_path, monkeypatch, merged, summary_text):
    """The default replay projection carries neither row ids nor the summary marker, and returns the
    summary's text as a load sanitizes it. A holder that loaded after the commit holds the live summary;
    a rewind archiving one of its rows is not a commit."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    store = storage_handle(tmp_path)
    sid = "rewound-session"
    seed_session(store, sid, "telegram", model="test/model")

    def turns(start):
        seed_messages(store, sid, *(
            {"role": role, "content": f"{role} message {i} {FILLER}"}
            for i in range(start, start + 10) for role in ("user", "assistant")))

    turns(0)
    agent = _agent(store, sid)
    if merged:
        agent.context_compressor.protect_first_n = 0
    try:
        with patch.object(agent.context_compressor, "_generate_summary", return_value=summary_text):
            agent._compress_context(_loaded(store, sid), "sys", approx_tokens=80_000, trigger="pre_api")
        turns(10)
        current = conversation(store, sid)
        store.messages.rewind_user_turn(sid, -1)
        with patch.object(agent.context_compressor, "_generate_summary", return_value="SECOND SUMMARY") as summary:
            agent._compress_context(current, "sys", approx_tokens=80_000, force=True)
    finally:
        agent.close()

    assert summary.call_count == 1


def test_a_failed_staleness_read_skips_the_cycle_and_frees_the_lock(tmp_path, monkeypatch):
    """A store read that fails proves nothing: no summary is written from an unchecked history, and
    the compression lock is released at once, so the next attempt runs instead of waiting it out."""
    from persistence.core.errors import StoreContention

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    store = storage_handle(tmp_path)
    sid = "unreadable-check-session"
    seed_session(store, sid, "telegram", model="test/model")
    seed_messages(store, sid, *(
        {"role": role, "content": f"{role} message {i} {FILLER}"}
        for i in range(10) for role in ("user", "assistant")))
    agent = _agent(store, sid)
    try:
        with patch.object(agent.context_compressor, "_generate_summary", return_value="SUMMARY") as summary:
            with patch.object(type(store.messages), "active_message_ids",
                              side_effect=StoreContention("database is locked")):
                agent._compress_context(_loaded(store, sid), "sys", approx_tokens=80_000, force=True)
            skipped = summary.call_count
            agent._compress_context(_loaded(store, sid), "sys", approx_tokens=80_000, force=True)
    finally:
        agent.close()

    assert (skipped, summary.call_count) == (0, 1)


def test_history_from_the_gateway_loader_is_checked_too(tmp_path, monkeypatch):
    """The gateway's live-replay loader (``SessionStore.load_transcript``) stamps no ``_row_id``: the
    check must still find the loser's pre-commit history stale by the identities every load restores."""
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    store = storage_handle(tmp_path)
    sid = "gateway-loaded-session"
    seed_session(store, sid, "telegram", model="test/model")
    seed_messages(store, sid, *(
        {"role": role, "content": f"{role} message {i} {FILLER}"}
        for i in range(10) for role in ("user", "assistant")))
    sessions = SessionStore(config=GatewayConfig(), sessions_dir=tmp_path / "sessions")
    sessions._db, sessions._persistence_beside = store, lambda pinned: pinned
    winner, loser = _agent(store, sid), _agent(store, sid)
    stale = sessions.load_transcript(sid)
    assert stale and not any("_row_id" in m for m in stale)
    try:
        with patch.object(winner.context_compressor, "_generate_summary", return_value="FIRST SUMMARY"):
            winner._compress_context(sessions.load_transcript(sid), "sys", approx_tokens=80_000, trigger="pre_api")
        with patch.object(loser.context_compressor, "_generate_summary", return_value="SECOND SUMMARY") as summary:
            loser._compress_context(stale, "sys", approx_tokens=80_000, trigger="post_tool")
        fresh = sessions.load_transcript(sid)  # a holder that loaded after the commit still compacts
        with patch.object(loser.context_compressor, "_generate_summary", return_value="THIRD SUMMARY") as current:
            loser._compress_context(fresh, "sys", approx_tokens=80_000, force=True)
    finally:
        winner.close()
        loser.close()

    assert summary.call_count == 0
    assert current.call_count == 1
