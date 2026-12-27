"""What ``/compress`` reports must match what the store kept, not what the lists look like.

A rotation can swap in a longer stored history before it summarizes, so after a rolled-back save (or an engine
that changed nothing) the returned list differs from the caller's and used to read as "Compressed: 60 → 61".
And the commit's session-end reset clears the compressor's fallback fields, so a stored static fallback used to
be reported as an ordinary summary. Real AIAgent, compressor and SQLite store; only the summary call is stubbed.
"""

import copy
import os
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agent.conversation_compression import finalize_context_engine_compression_notification
from agent.compaction.conversation_compression_manual import CompressRequest, compress_now
from tests.fixtures.storage_read import conversation
from tests.fixtures.storage_seed import seed_messages, seed_session

SID = "20261222_010000_outcome"


def _good_summary(*_a, **_kw):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="## Goal\nstub summary"))])


def _no_summary(*_a, **_kw):
    raise RuntimeError("stub summary outage")


@pytest.fixture(params=[True, False], ids=["in_place", "rotation"])
def chat(request, tmp_path):
    """A stored chat with one row newer than the caller's snapshot, the rotation's adoption trigger."""
    from persistence_assembly import open_persistence, profile_scope

    home = Path(tmp_path) / "home"
    store = open_persistence(profile_scope(home=home))
    try:
        seed_session(store, SID, "cli", model="test/model")
        seed_messages(store, SID, *(
            {"role": role, "content": f"{word} {i} " + role[0] * 1500}
            for i in range(30) for role, word in (("user", "ask"), ("assistant", "did"))))
        before = conversation(store, SID)
        seed_messages(store, SID, {"role": "assistant", "content": "late row"})
        with patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}):
            from run_agent import AIAgent

            agent = AIAgent(
                api_key="test-key", base_url="https://openrouter.ai/api/v1", model="test/model", quiet_mode=True,
                persistence=store, session_id=SID, skip_context_files=True, skip_memory=True)
        agent.compression_in_place = request.param
        agent._session_db_created = True
        agent.context_compressor.protect_first_n, agent.context_compressor.protect_last_n = 1, 2
        yield SimpleNamespace(store=store, agent=agent, before=before, path=home / "state.db")
    finally:
        store.close()


def _compress(chat):
    result = compress_now(chat.agent, copy.deepcopy(chat.before), CompressRequest(), system_message="")
    finalize_context_engine_compression_notification(chat.agent, committed=result.committed)
    return result


def _sql(chat, statement):
    with sqlite3.connect(chat.path, timeout=20) as conn:
        conn.execute(statement)
    conn.close()


@pytest.mark.parametrize("summarizer", [_good_summary, _no_summary], ids=["summary", "static_fallback"])
def test_report_follows_the_store(chat, summarizer):
    stored = conversation(chat.store, SID)
    with patch("agent.context_compressor.call_llm", summarizer):
        # Seeding is done, so every message insert is the compaction's own: its transaction really rolls back.
        _sql(chat, "CREATE TRIGGER fault BEFORE INSERT ON messages BEGIN SELECT RAISE(ABORT, 'injected'); END")
        failed = _compress(chat)
        assert conversation(chat.store, SID) == stored and chat.agent.session_id == SID
        _sql(chat, "DROP TRIGGER fault")
        saved = _compress(chat)

    assert not failed.committed and failed.removed == 0
    # A rollback restores the store, which other surfaces may have grown meanwhile: the attempt only knows
    # its own snapshot, so the headline names no count that could disagree with the stored transcript.
    assert len(failed.after_messages) == (60 if chat.agent.compression_in_place else 61)
    assert failed.summary["headline"] == "Compression failed: no messages were removed"
    # ``aborted`` + ``noop``: every surface already shows these as a failure that removed nothing.
    assert failed.summary["aborted"] and failed.summary["noop"] and not failed.summary["fallback_used"]
    assert "could not be saved" in failed.summary["note"] and "Summary generation failed" not in failed.summary["note"]
    assert "(unchanged)" in failed.summary["token_line"]

    assert saved.committed and conversation(chat.store, chat.agent.session_id) != stored
    fell_back = summarizer is _no_summary
    assert saved.summary["fallback_used"] is fell_back
    assert saved.summary["headline"].startswith("Compressed with fallback: " if fell_back else "Compressed: ")
    if fell_back:
        assert "stub summary outage" in saved.summary["note"] and "removed 0 " not in saved.summary["note"]


def test_a_discarded_fallback_is_not_reported_as_used(chat):
    """The summary call fails, a static fallback is built, and a newer attempt supersedes it: nothing is saved."""
    from agent import conversation_compression as cc

    def newer_attempt_began(agent, *a, attempt, **kw):
        agent.context_compressor._compression_working_attempt_generation = attempt.generation + 1
        return real(agent, *a, attempt=attempt, **kw)

    real, stored = cc._candidate_rejected, conversation(chat.store, SID)
    with patch("agent.context_compressor.call_llm", _no_summary), \
            patch.object(cc, "_candidate_rejected", newer_attempt_began):
        result = _compress(chat)
    assert chat.agent.context_compressor._last_summary_fallback_used is True  # the stale flag the report must ignore
    assert conversation(chat.store, SID) == stored and not result.committed and result.removed == 0
    summary = result.summary
    assert not summary["fallback_used"] and not summary["headline"].startswith("Compressed")
    assert "removed" not in (summary["note"] or "").replace("no messages were removed", "")


def test_an_engine_that_changed_nothing_is_not_a_success_or_a_failure(chat):
    chat.agent.context_compressor.compress = lambda messages, **_kw: copy.deepcopy(messages)
    result = _compress(chat)
    assert not result.committed
    assert result.summary["headline"] == f"No changes from compression: {len(result.after_messages)} messages"
    assert result.summary["noop"] and not result.summary["aborted"]


def test_an_engine_that_edits_its_input_list_is_reported_as_the_commit_it_made(chat):
    """With the deadline wrapper off the engine gets the caller's list itself; editing it must not edit the
    snapshot the report compares against."""
    def edit(messages, **_kw):
        del messages[2:40]
        return messages

    chat.agent.context_compressor.compress = edit
    with patch("agent.conversation_compression.resolve_context_compression_timeouts", return_value=(0.0, 600.0)):
        result = _compress(chat)
    assert chat.agent._last_compression_outcome.status == "committed"
    assert len(result.before_messages) == 60 and result.committed and result.removed > 0
    assert result.summary["headline"] == f"Compressed: 60 → {len(result.after_messages)} messages"


def test_a_result_the_gateway_discards_is_not_reported_as_compressed(chat):
    """A personality switch lands mid-compression: the gateway keeps its newer history and drops the result."""
    import threading

    from tui_gateway import server

    session = {"history_lock": threading.RLock(), "history": copy.deepcopy(chat.before), "agent": chat.agent,
               "history_version": 0, "session_key": SID, "running": True, "_manual_compress_active": True}

    def switch_personality(messages, **_kw):
        server._apply_personality_to_session("sid", session, "terse", "terse")
        return messages

    chat.agent.context_compressor.compress = switch_personality
    result = server._compress_live(1, "sid", session, "")["result"]
    assert result["removed"] == 0 and result["after_messages"] == 61
    assert result["summary"]["noop"] and not result["summary"]["headline"].startswith("Compressed")


@pytest.mark.parametrize("route", ["rpc", "slash"])
@pytest.mark.parametrize("rollback", [True, False])
def test_switched_session_reports_the_store_outcome(chat, route, rollback):
    """The switch lands while the summary is written: the store keeps the summary, the open session keeps its
    newer history with the pivot, and the report says both instead of "No changes from compression"."""
    import threading

    from tui_gateway import server

    session = {"history_lock": threading.RLock(), "history": copy.deepcopy(chat.before), "agent": chat.agent,
               "history_version": 0, "session_key": SID, "running": False, "cwd": str(Path.cwd())}

    def switch_then_summarize(*_a, **_kw):
        server._apply_personality_to_session("sid", session, "terse", "terse")
        return _good_summary()

    stored = conversation(chat.store, SID)
    if rollback:
        _sql(chat, "CREATE TRIGGER fault BEFORE INSERT ON messages BEGIN SELECT RAISE(ABORT, 'injected'); END")
    with patch.dict(server._sessions, {"sid": session}), patch.object(server, "_emit", lambda *_a, **_k: None), \
            patch.object(server, "_restart_slash_worker", lambda *_a, **_k: None), \
            patch("agent.context_compressor.call_llm", switch_then_summarize):
        if route == "rpc":
            summary = server._compress_live(1, "sid", session, "")["result"]["summary"]
            assert summary["aborted"] is rollback and summary["noop"] is rollback
            text = "\n".join(filter(None, [summary["headline"], summary["note"]]))
        else:
            text = server._compress_live_with_feedback("sid", session, chat.agent, "", snapshot_kwargs=True)
    saved = conversation(chat.store, chat.agent.session_id)
    assert len(session["history"]) == 61 and session["history"][-1]["display_kind"] == "personality_switch"
    if rollback:
        assert saved == stored and text.startswith("Compression failed:")
    else:
        assert saved != stored and any("stub summary" in m["content"] for m in saved)
        assert text.startswith("Compressed and saved") and "kept its 61 messages" in text
