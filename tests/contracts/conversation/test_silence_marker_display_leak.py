"""Bare silence-verdict assistant rows stay in ALL for crash recovery but never leak into ACTIVE/DISPLAY reads."""

import pytest

from gateway.response_filters import LIVE_GATEWAY_SILENT_MARKERS
from persistence.conversation.messages import NewMessage, TranscriptRead, TranscriptView
from persistence.conversation.sessions import NewSession
from persistence.core.identity import SessionId


def _seed_incident_turn(backend, scope, session_id: SessionId) -> None:
    store = backend.open(scope)
    store.sessions.create(NewSession(session_id=session_id, source="local", model="mock"))
    store.messages.append_batch(
        session_id,
        [
            NewMessage(
                role="user",
                content="[IMPORTANT: Background process proc_x completed normally (exit code 0).]",
                timestamp=100.0,
                display_kind="process_complete",
            ),
            NewMessage(role="tool", content='{"output": "done"}', timestamp=101.0, tool_name="terminal"),
            NewMessage(role="assistant", content="[SILENT]", timestamp=102.0, finish_reason="stop"),
            NewMessage(role="user", content="status?", timestamp=103.0),
            NewMessage(role="assistant", content="Saw [SILENT] in the log, all good.", timestamp=104.0),
        ],
    )


@pytest.mark.parametrize("view", [TranscriptView.ACTIVE, TranscriptView.DISPLAY])
def test_machinery_silence_verdict_row_does_not_leak_into_display_read(backend, scope_a, view):
    sid = SessionId("silence-leak-1")
    _seed_incident_turn(backend, scope_a, sid)
    store = backend.open(scope_a)
    page = store.messages.read_transcript_page(
        sid, TranscriptRead(view=view, limit=50, latest=True, include_lineage=True)
    )
    leaked = [
        r.content
        for r in page.rows
        if r.role == "assistant" and (r.content or "").strip() in LIVE_GATEWAY_SILENT_MARKERS
    ]
    assert leaked == []
    assert any("Saw [SILENT] in the log" in (r.content or "") for r in page.rows)


def test_machinery_silence_verdict_row_preserved_in_all_view(backend, scope_a):
    sid = SessionId("silence-leak-all")
    _seed_incident_turn(backend, scope_a, sid)
    store = backend.open(scope_a)
    page = store.messages.read_transcript_page(
        sid, TranscriptRead(view=TranscriptView.ALL, limit=50, latest=True, include_lineage=True)
    )
    assert any(r.role == "assistant" and r.content == "[SILENT]" for r in page.rows)


@pytest.mark.parametrize("view", [TranscriptView.ACTIVE, TranscriptView.DISPLAY])
def test_human_turn_one_word_answer_stays_readable(backend, scope_a, view):
    sid = SessionId("silence-human")
    store = backend.open(scope_a)
    store.sessions.create(NewSession(session_id=sid, source="local", model="mock"))
    store.messages.append_batch(
        sid,
        [
            NewMessage(role="user", content="Opposite of loud? One word.", timestamp=100.0),
            NewMessage(role="assistant", content="Silent.", timestamp=101.0),
        ],
    )
    rows = store.messages.read_transcript(sid, TranscriptRead(view=view, limit=1, latest=True))
    assert [r.content for r in rows] == ["Silent."]
