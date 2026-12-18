"""A turn stored behind an adapter's channel context previews as what the user typed (#148988).

The gateway persists a turn with ``MessageEvent.channel_context`` as ``{channel_context}\\n\\n[New message]\\n{text}``
(``gateway/run_inbound.py``). The listing preview (``/resume``, ``/sessions``) starts after that marker, so an adapter
that sets a context on every turn does not give every session the same preview. The stored content is unchanged.
"""

from __future__ import annotations

import pytest

from persistence import SessionId
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession, SessionQuery, SessionWindow

MARKER = "\n\n[New message]\n"

CASES = {
    "typed text after the context": (f"[Room id: X]{MARKER}where is the bug?", "where is the bug?"),
    "context of several lines": (f"[Room id: X]\n[Asker: alice]{MARKER}where is the bug?", "where is the bug?"),
    "multi-line typed text is flattened": (f"[Room id: X]{MARKER}line one\nline two", "line one line two"),
    "only the first marker counts": (f"[Room id: X]{MARKER}first{MARKER}second", "first  [New message] second"),
    "no marker leaves the text alone": ("where is the bug?", "where is the bug?"),
    # An attachment-only turn: its notes sit in front of the context and nothing follows the marker.
    "empty remainder keeps the stored content": (f"[note]\n\n[Room id: X]{MARKER}", "[note]  [Room id: X]  [New message]"),
    "blank remainder keeps the stored content": (f"[Room id: X]{MARKER}  \n ", "[Room id: X]  [New message]"),
}


def _seed(backend, scope, content: str):
    """The store of a session whose only turn is the user turn *content*."""
    store = backend.open(scope)
    sid = SessionId("ctx-1")
    store.sessions.create(NewSession(session_id=sid, source="gateway"))
    store.messages.append(sid, NewMessage(role="user", content=content, timestamp=1_800_000_000.0))
    return store


def _preview_of(backend, scope, content: str) -> tuple[str, str]:
    """``(summary preview, listing preview)`` of a session whose first user turn is *content*."""
    store = _seed(backend, scope, content)
    sid = SessionId("ctx-1")
    summary = store.sessions.summary(sid)
    [entry] = store.sessions.list_sessions(SessionQuery(), SessionWindow(limit=10))
    assert summary is not None
    return summary.preview, entry.preview


@pytest.mark.parametrize(("content", "expected"), list(CASES.values()), ids=list(CASES))
def test_preview_starts_after_the_channel_context_marker(backend, scope_a, content, expected):
    assert _preview_of(backend, scope_a, content) == (expected, expected)


@pytest.mark.parametrize(("content", "expected"), list(CASES.values()), ids=list(CASES))
def test_timeline_prompt_starts_after_the_channel_context_marker(backend, scope_a, content, expected):
    store = _seed(backend, scope_a, content)
    [entry] = store.messages.read_session_timeline(SessionId("ctx-1")).entries
    assert entry.preview == " ".join(expected.split())  # the timeline collapses whitespace


def test_the_stored_content_keeps_the_context(backend, scope_a):
    content = f"[Room id: X]{MARKER}where is the bug?"
    store = _seed(backend, scope_a, content)
    [row] = [r for r in store.messages.read_transcript(SessionId("ctx-1")) if r.role == "user"]
    assert row.content == content  # what the model saw is not rewritten
