"""A completed prepared summary survives its chat closing (``compression.prepare_ahead``).

Closing the agent saves the summary on the session row; the next agent of that session splices it at its
first automatic compaction, with no new summary call, and the row is consumed. /new deletes it, and a
transcript that no longer matches refuses it.
"""
from __future__ import annotations

import threading
from unittest.mock import patch

import pytest

from agent import prepared_compaction as pc
from agent.context_compressor import COMPRESSED_SUMMARY_METADATA_KEY
from tests.agent.test_prepared_compaction import _grow, _messages
from tests.agent.test_prepared_compaction_would_grow import _agent
from tests.fixtures.storage_seed import seed_session
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle


def _stub_summaries(agent, calls: list) -> None:
    cc = agent.context_compressor

    def summarise(turns, focus_topic=None, **_):
        worker = threading.current_thread().name == "compaction-prepare"
        calls.append(worker)
        return cc._with_summary_prefix(("PREPARED" if worker else "INLINE") + f" summary of {len(turns)} turns.")

    cc._generate_summary = summarise


def _close_with_ready_summary(db, msgs):
    first, calls = _agent(db, "S-SAVED"), []
    _stub_summaries(first, calls)
    pc.maybe_prepare(first, msgs, origin="tool-batch").join(5.0)
    assert calls == [True]
    return first


def _saved(db):
    return db.sessions.get_model_config_value("S-SAVED", pc.SAVED_SUMMARY_KEY)


def _record_into(events):
    return patch.object(pc, "_record", side_effect=lambda event, **d: events.append((event, d.get("reason"), d.get("origin"))))


def test_a_closed_chat_s_summary_is_spliced_by_the_next_agent_of_the_session(tmp_path):
    db = storage_handle(tmp_path)
    seed_session(db, "S-SAVED", "test")
    msgs, events = _messages(30)[1:], []
    with _record_into(events):
        _close_with_ready_summary(db, msgs).close()
        assert _saved(db) is not None
        second, calls = _agent(db, "S-SAVED"), []
        _stub_summaries(second, calls)
        compressed, _ = second._compress_context(_grow(msgs, 6), "sys", approx_tokens=21_000, task_id="S-SAVED")

    summaries = [m["content"] for m in compressed if m.get(COMPRESSED_SUMMARY_METADATA_KEY)]
    assert len(summaries) == 1 and "PREPARED summary" in summaries[0]
    assert calls == []  # no new summary call
    assert second.context_compressor._last_compression_telemetry.get("prepared_summary") is True
    assert ("used", None, "restored") in events and _saved(db) is None  # consumed once


@pytest.mark.parametrize("end", ["new_chat", "rewound"])
def test_new_chat_deletes_the_saved_summary_and_a_changed_transcript_refuses_it(tmp_path, end):
    db = storage_handle(tmp_path)
    seed_session(db, "S-SAVED", "test")
    msgs, events = _messages(30)[1:], []
    with _record_into(events):
        first = _close_with_ready_summary(db, msgs)
        if end == "new_chat":
            pc.forget_for_agent(first)  # /new or /reset
        first.close()
        assert (_saved(db) is None) is (end == "new_chat")
        second, calls = _agent(db, "S-SAVED"), []
        _stub_summaries(second, calls)
        history = _grow(msgs, 6)
        if end == "rewound":
            history[4] = {**history[4], "content": "an edited message"}
        compressed, _ = second._compress_context(history, "sys", approx_tokens=21_000, task_id="S-SAVED")

    summaries = [m["content"] for m in compressed if m.get(COMPRESSED_SUMMARY_METADATA_KEY)]
    assert len(summaries) == 1 and "INLINE summary" in summaries[0] and calls == [False]
    assert not [e for e in events if e[0] == "used"] and _saved(db) is None
    terminal = ("discarded", "user_reset", None) if end == "new_chat" else ("discarded", "text_changed", "restored")
    assert terminal in events
