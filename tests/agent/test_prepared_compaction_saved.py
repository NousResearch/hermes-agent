"""A completed prepared summary survives its chat closing (``compression.prepare_ahead``).

Closing the agent, or switching it to another chat, saves the summary on the session row; the next agent of
that session (or the same agent switched back) splices it at its
first automatic compaction, with no new summary call and none of the closed agent's per-call summary state
(its summary model, its aux failure), and the row is consumed. /new deletes it, and a transcript that no
longer matches refuses it.
"""
from __future__ import annotations

import threading
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agent.compaction.modes import prepared as pc
from agent.compaction.context_compressor import COMPRESSED_SUMMARY_METADATA_KEY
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
    # The closed agent's summary call state: a configured model that failed over to the main model.
    first_cc = first.context_compressor
    first_cc.summary_model, first_cc._last_aux_model_failure_model = "", "old/aux"
    first_cc._last_aux_model_failure_error = "old/aux failed"
    pc.maybe_prepare(first, msgs, origin="tool-batch").join(5.0)
    assert calls == [True]
    return first


def _saved(db):
    return db.sessions.get_model_config_value("S-SAVED", pc.SAVED_SUMMARY_KEY)


def _record_into(events):
    return patch.object(pc, "_record", side_effect=lambda event, **d: events.append((event, d.get("reason"), d.get("origin"))))


@pytest.mark.parametrize("leave", ["close", "switch"])
def test_a_closed_chat_s_summary_is_spliced_by_the_next_agent_of_the_session(tmp_path, leave):
    from hermes_cli.cli_session_switch import _sync_agent_to_session

    db = storage_handle(tmp_path)
    seed_session(db, "S-SAVED", "test")
    seed_session(db, "S-OTHER", "test")
    msgs, events = _messages(30)[1:], []
    with _record_into(events):
        first = _close_with_ready_summary(db, msgs)
        if leave == "close":
            first.close()
        else:  # classic CLI /resume onto another chat, on the same agent
            cli = SimpleNamespace(agent=first, conversation_history=[])
            _sync_agent_to_session(cli, "S-OTHER", parent_session_id="S-SAVED", reason="resume")
        assert _saved(db) is not None
        if leave == "close":
            second = _agent(db, "S-SAVED")
        else:  # ... and /resume back to the original
            _sync_agent_to_session(cli, "S-SAVED", parent_session_id="S-OTHER", reason="resume")
            second = first
        calls = []
        _stub_summaries(second, calls)
        second.context_compressor.summary_model = "new/aux"
        compressed, _ = second._compress_context(_grow(msgs, 6), "sys", approx_tokens=21_000, task_id="S-SAVED")

    cc = second.context_compressor
    assert (cc.summary_model, cc._last_aux_model_failure_model, cc._last_aux_model_failure_error) == (
        "new/aux", None, None)
    summaries = [m["content"] for m in compressed if m.get(COMPRESSED_SUMMARY_METADATA_KEY)]
    assert len(summaries) == 1 and "PREPARED summary" in summaries[0]
    assert calls == []  # no new summary call
    assert second.context_compressor._last_compression_telemetry.get("prepared_summary") is True
    assert ("used", None, "restored") in events and _saved(db) is None  # consumed once


@pytest.mark.parametrize("end", ["new_chat", "reset_hook", "rewound", "old_picture_digest"])
def test_new_chat_deletes_the_saved_summary_and_a_changed_transcript_refuses_it(tmp_path, end):
    db = storage_handle(tmp_path)
    seed_session(db, "S-SAVED", "test")
    msgs, events = _messages(30)[1:], []
    with _record_into(events):
        first = _close_with_ready_summary(db, msgs)
        if end == "new_chat":
            pc.forget_for_agent(first)  # /new or /reset
        elif end == "reset_hook":
            first.reset_session_state()  # ACP /reset: same session id, the engine's on_session_reset
        first.close()
        restored = end in {"rewound", "old_picture_digest"}
        assert (_saved(db) is not None) is restored
        second, calls = _agent(db, "S-SAVED"), []
        _stub_summaries(second, calls)
        history = _grow(msgs, 6)
        if end == "rewound":
            history[4] = {**history[4], "content": "an edited message"}
        elif end == "old_picture_digest":
            # The previous version hashed only the caption, exactly the plain row saved above.
            history[4] = {"role": "user", "content": [
                {"type": "text", "text": msgs[4]["content"]}, {"type": "image_url"},
            ]}
        compressed, _ = second._compress_context(history, "sys", approx_tokens=21_000, task_id="S-SAVED")

    summaries = [m["content"] for m in compressed if m.get(COMPRESSED_SUMMARY_METADATA_KEY)]
    assert len(summaries) == 1 and "INLINE summary" in summaries[0] and calls == [False]
    assert not [e for e in events if e[0] == "used"] and _saved(db) is None
    terminal = ("discarded", "text_changed", "restored") if restored else ("discarded", "user_reset", None)
    assert terminal in events
