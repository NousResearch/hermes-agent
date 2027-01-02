"""A compression that queued behind a committed one must not re-summarize the pre-commit history (#134239).

Two holders load the same session. The first compacts in place; the second took the lease only after that
commit, still holding the rows it loaded before it. Summarizing them would publish a second summary over the
first one's sources (the reported 352 -> 48, then 368 -> 64). Real AIAgent, real store; only the summary LLM
call is stubbed.
"""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent.compaction.persistence.store import commit_compaction
from gateway.run import _build_gateway_agent_history, _wrap_current_message_with_observed_context
from persistence.conversation.messages import ConversationRequest
from persistence.core.errors import StoreContention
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


def _refusal(status, message):
    error = Exception(message)
    error.status_code = status
    return error


def _turn_overtaken_by_a_commit(tmp_path, monkeypatch, refusal, *, separate=None, merged=False):
    """One turn whose first request is refused; another holder's compaction commits while it is in flight.
    Returns ``(result, request bodies, live rows, summary calls of the turn)``."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    store = storage_handle(tmp_path)
    sid = "overtaken-session"
    seed_session(store, sid, "telegram", model="test/model")
    seed_messages(store, sid, *(
        {"role": role, "content": f"{role} message {i} {FILLER}"}
        for i in range(10) for role in ("user", "assistant")))
    winner, agent = _agent(store, sid), _agent(store, sid)
    if separate is not None:
        seed_messages(store, sid, {"role": "user", "content": "[Alex] lunch at noon", "observed": True})
        if not separate:
            seed_messages(store, sid, {"role": "assistant", "content": "noted"})
        winner.context_compressor.protect_last_n = 6
    if merged:  # head protection decays after a first compaction; the kept tail starts at the observed row
        seed_messages(store, sid, *({"role": r, "content": f"{r} step"} for r in ("assistant", "user", "assistant")))
        winner.context_compressor.protect_first_n, winner.context_compressor.protect_last_n = 0, 4
    before = history = _loaded(store, sid)
    question = "the new question"
    if separate is not None:
        prompt = "observed Telegram group context may be provided in a separate context-only block"
        history, context = _build_gateway_agent_history(before, channel_prompt=prompt if separate else None)
        question = _wrap_current_message_with_observed_context(question, context)
    bodies, marked = [], []

    def provider(**request):
        marked.extend(m for m in request["messages"] if "observed" in m)
        bodies.append([str(m.get("content")) for m in request["messages"]])
        if len(bodies) == 1:
            with patch.object(winner.context_compressor, "_generate_summary", return_value="FIRST SUMMARY"):
                winner._compress_context(before, "sys", approx_tokens=80_000, trigger="gateway_hygiene")
            raise refusal
        message = SimpleNamespace(role="assistant", content="done", tool_calls=None, reasoning=None,
                                  reasoning_content=None, reasoning_details=None)
        return SimpleNamespace(id="r", model="test/model", usage=None,
                               choices=[SimpleNamespace(index=0, finish_reason="stop", message=message)])

    agent.client = MagicMock()
    agent.client.chat.completions.create.side_effect = provider
    agent._disable_streaming = agent.compression_enabled = True
    agent.context_compressor.threshold_tokens = 10 ** 9
    try:
        with patch.object(agent.context_compressor, "_generate_summary", return_value="SECOND SUMMARY") as summary, \
                patch("agent.model_metadata.fetch_model_metadata", return_value={}), \
                patch("agent.model_metadata.fetch_endpoint_model_metadata", return_value={}), \
                patch("agent.title_generator.maybe_auto_title", return_value=None), \
                patch.object(agent, "_cleanup_task_resources"):
            result = agent.run_conversation(question, conversation_history=history)
        rows = [str(row["content"]) for row in transcript_rows(store, sid)]
    finally:
        winner.close()
        agent.close()
    assert not marked, "the storage marker must not reach the provider: strict ones refuse unknown fields"
    return result, bodies, rows, summary.call_count


@pytest.mark.parametrize("separate", [True, False])
def test_adoption_preserves_observed_context(tmp_path, monkeypatch, separate):
    refusal = _refusal(400, "prompt is too long: 1200000 tokens > 1000000 maximum")
    result, bodies, _, _ = _turn_overtaken_by_a_commit(tmp_path, monkeypatch, refusal, separate=separate)
    assert result["completed"] and len(bodies) == 2
    assert any("FIRST SUMMARY" in text for text in bodies[1])
    for body in bodies:
        text = "\n".join(body)
        assert text.count("[Alex] lunch at noon") == 1
        if separate:
            assert text.index("[Observed Telegram group context") < text.index("[Alex] lunch at noon")


def test_adoption_keeps_a_summary_merged_into_an_observed_row(tmp_path, monkeypatch):
    refusal = _refusal(400, "prompt is too long: 1200000 tokens > 1000000 maximum")
    result, bodies, rows, _ = _turn_overtaken_by_a_commit(tmp_path, monkeypatch, refusal, separate=True, merged=True)
    assert any("FIRST SUMMARY" in row and "[Alex] lunch at noon" in row for row in rows)  # it really merged
    assert result["completed"] and len(bodies) == 2
    assert sum(text.count("FIRST SUMMARY") for text in bodies[1]) == 1


@pytest.mark.parametrize("refusal", [
    pytest.param(_refusal(400, "prompt is too long: 1200000 tokens > 1000000 maximum"), id="context-overflow"),
    pytest.param(_refusal(429, "Extra usage is required for long context requests."), id="long-context-tier"),
])
def test_a_turn_overtaken_by_a_commit_retries_on_the_committed_history(tmp_path, monkeypatch, refusal):
    """The session was already shortened: the turn sends that history plus its own rows, once, instead of ending as
    ``compression_exhausted`` (the gateway then resets the chat) or sending the refused history again."""
    result, bodies, rows, summaries = _turn_overtaken_by_a_commit(tmp_path, monkeypatch, refusal)

    assert result["completed"] is True and not result.get("compression_exhausted")
    assert len(bodies) == 2 and len(bodies[1]) < len(bodies[0])
    assert any("FIRST SUMMARY" in text for text in bodies[1]) and "the new question" in bodies[1][-1]
    assert summaries == 0  # the committed summary is used as it is, not summarized again
    assert [text for text in rows if text in ("the new question", "done")] == ["the new question", "done"]
    assert sum("FIRST SUMMARY" in text for text in rows) == 1


@pytest.mark.parametrize("case", [
    "accounted-for", "unsaved-row", "another-writers-row", "merged-summary", "unreadable-store", "no-turn"])
def test_the_committed_history_is_taken_only_when_every_row_of_the_turn_is_in_it(tmp_path, monkeypatch, case):
    """Otherwise the input comes back as before, so no row of the turn, and no summary, is dropped or passed over."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    store = storage_handle(tmp_path)
    sid = "turn-rows-session"
    seed_session(store, sid, "telegram", model="test/model")
    seed_messages(store, sid, *(
        {"role": role, "content": f"{role} message {i} {FILLER}"}
        for i in range(10) for role in ("user", "assistant")))
    winner, agent = _agent(store, sid), _agent(store, sid)
    before = _loaded(store, sid)
    seed_messages(store, sid, {"role": "user", "content": "the new question"})
    if case == "merged-summary":  # a commit during the turn, whose whole tail is the turn, with no head to alternate
        seed_messages(store, sid, *({"role": r, "content": f"{r} step"} for r in ("assistant", "user", "assistant")))
        winner.context_compressor.protect_first_n, winner.context_compressor.protect_last_n = 0, 4
        before = _loaded(store, sid)
    held = _loaded(store, sid)
    held[20]["content"] = [{"type": "text", "text": "the new question"}]  # the live dict still has its parts
    try:
        with patch.object(winner.context_compressor, "_generate_summary", return_value="FIRST SUMMARY"):
            winner._compress_context(before, "sys", approx_tokens=80_000, trigger="gateway_hygiene")
        agent._current_turn_message_uid = held[20]["message_uid"]
        agent._active_session_turn_lease_holder = None if case == "no-turn" else "this-turn"
        if case == "unsaved-row":
            held.append({"role": "assistant", "content": "not saved yet"})
        elif case == "another-writers-row":
            seed_messages(store, sid, {"role": "assistant", "content": "a mirrored delivery"})
        refused = StoreContention("busy") if case == "unreadable-store" else None
        with patch.object(type(store.messages), "read_conversation", side_effect=refused) if refused else nullcontext(), \
                patch("agent.compaction.conversation_compression._reset_read_dedup_caches") as forget_reads:
            returned, _ = agent._compress_context(held, "sys", approx_tokens=80_000, trigger="post_tool")
        lock = store.coordination.get_compression_lock_holder(session_id=sid)
        [summary_uid] = [row["message_uid"] for row in transcript_rows(store, sid) if row.get("_compressed_summary")]
    finally:
        winner.close()
        agent.close()

    assert lock is None and (summary_uid == held[20]["message_uid"]) is (case == "merged-summary")
    if case != "accounted-for":
        assert returned is held and not forget_reads.called
        return
    # The reads the commit summarized away are gone from the history: a reread must return the content again.
    assert forget_reads.call_count == 1 and forget_reads.call_args.kwargs["messages"] is returned
    assert len(returned) < len(held) and any("FIRST SUMMARY" in str(m["content"]) for m in returned)
    assert returned[-1]["content"] == held[-1]["content"]
    assert returned[-1]["_row_id"] == transcript_rows(store, sid)[-1]["id"]


def test_a_commit_that_keeps_the_row_count_is_taken_too(tmp_path, monkeypatch):
    """One huge early reply becomes one summary row: the turn's rows stay where they were, the chat is far smaller."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    store = storage_handle(tmp_path)
    sid = "same-count-session"
    seed_session(store, sid, "telegram", model="test/model")
    seed_messages(store, sid, {"role": "user", "content": "first"}, {"role": "assistant", "content": FILLER * 40},
                  *({"role": role, "content": f"{role} {i}"} for i in range(3) for role in ("user", "assistant")),
                  {"role": "user", "content": "the new question"})
    agent = _agent(store, sid)
    held = _loaded(store, sid)
    summary = {"role": "assistant", "content": "FIRST SUMMARY", "_compressed_summary": True}
    commit_compaction(None, store, sid, [dict(held[0]), summary, *map(dict, held[2:])],
                      watermark=held[-1]["_row_id"], tail_count=len(held) - 2)
    agent._current_turn_message_uid = held[-1]["message_uid"]
    agent._active_session_turn_lease_holder = "this-turn"
    try:
        with patch.object(agent.context_compressor, "_generate_summary", return_value="SECOND SUMMARY") as again:
            returned, _ = agent._compress_context(held, "sys", approx_tokens=80_000, trigger="overflow")
    finally:
        agent.close()

    assert again.call_count == 0 and len(returned) == len(held)
    assert [m["content"] for m in returned[:3]] == ["first", "FIRST SUMMARY", "user 0"]
    assert returned[-1]["content"] == "the new question"
