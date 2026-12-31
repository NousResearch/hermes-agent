"""``TranscriptRead.max_bytes`` and ``deadline_s`` on every registered backend: a read over its byte limit is refused
with ``TranscriptTooLarge`` before any row loads, the limit counts the whole compression lineage when the read does, a
read past its deadline raises ``TranscriptReadTimedOut``, and a read inside both bounds returns exactly what the same
unbounded read returns."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from itertools import pairwise

import pytest

from persistence import TransientStoreError
from persistence.conversation.messages import (
    CONTENT_JSON_PREFIX,
    NewMessage,
    TranscriptRead,
    TranscriptReadTimedOut,
    TranscriptTooLarge,
    TranscriptView,
)
from persistence.conversation.sessions import NewSession
from persistence.core.identity import MessageId, SessionId
from tests.contracts.conversation.test_messages import rewind_from

SESSION = SessionId("bounds-session")
_T0 = datetime(2026, 9, 11, 10, tzinfo=UTC).timestamp()
_BODY = "x" * 1000


def _msg(i: int, body: str = _BODY) -> NewMessage:
    return NewMessage(role="user" if i % 2 == 0 else "assistant", content=body, timestamp=_T0 + i)


def _seed(store, session_id: SessionId, rows: int, *, start: int = 0) -> None:
    for i in range(start, start + rows):
        store.messages.append(session_id, _msg(i))


def _chain(store, *ids: str, rows: int) -> None:
    """A compression chain ``ids[0] -> ids[1] -> ...`` with ``rows`` 1000-byte messages in each segment."""
    store.sessions.create(NewSession(session_id=SessionId(ids[0]), source="cli"))
    _seed(store, SessionId(ids[0]), rows)
    for n, (parent, child) in enumerate(pairwise(ids), start=1):
        store.sessions.end(SessionId(parent), "compression")
        store.sessions.create(NewSession(session_id=SessionId(child), source="cli", parent_session_id=SessionId(parent)))
        _seed(store, SessionId(child), rows, start=n * rows)


@pytest.fixture
def store(backend, scope_a):
    handle = backend.open(scope_a)
    handle.sessions.create(NewSession(session_id=SESSION, source="cli"))
    return handle


def test_a_read_within_both_bounds_returns_what_the_unbounded_read_returns(store):
    _seed(store, SESSION, 5)
    bounded = store.messages.read_transcript(SESSION, TranscriptRead(max_bytes=1_000_000, deadline_s=30.0))
    assert bounded == store.messages.read_transcript(SESSION, TranscriptRead())
    assert len(bounded) == 5


def test_a_read_over_its_byte_limit_is_refused_with_the_count(store):
    _seed(store, SESSION, 5)
    with pytest.raises(TranscriptTooLarge) as refused:
        store.messages.read_transcript(SESSION, TranscriptRead(max_bytes=4_000))
    # CONTRACT: the error carries the session, the limit and a count that is over it (5 bodies of 1000 bytes).
    assert refused.value.session_id == SESSION and refused.value.limit == 4_000
    assert refused.value.byte_count >= 5_000
    # CONTRACT: a refusal changes nothing; the same read with room succeeds.
    assert len(store.messages.read_transcript(SESSION, TranscriptRead(max_bytes=1_000_000))) == 5


def _json_bytes(value) -> int:
    return len(json.dumps(value).encode())


@pytest.mark.parametrize("message, stored", [
    ({"content": "plain"}, 5),
    ({"content": "héé ✓"}, len("héé ✓".encode())),
    ({"content": "a\ud800b"}, 5),
    ({"content": [{"type": "text", "text": "é ✓"}]},
     len(CONTENT_JSON_PREFIX) + _json_bytes([{"type": "text", "text": "é ✓"}])),
    ({"content": CONTENT_JSON_PREFIX + "literal"},
     len(CONTENT_JSON_PREFIX) + _json_bytes(CONTENT_JSON_PREFIX + "literal")),
    ({"content": "x", "api_content": "wiré"}, 1 + len("wiré".encode())),
    ({"content": "x", "reasoning": "réason", "reasoning_details": [{"text": "é"}]},
     1 + len("réason".encode()) + _json_bytes([{"text": "é"}])),
    ({"content": "x", "display_metadata": {"label": "é"}}, 1 + _json_bytes({"label": "é"})),
], ids=["ascii", "utf-8", "lone surrogate", "structured", "literal prefix", "api_content", "reasoning", "metadata"])
def test_the_byte_count_is_the_stored_size_exactly(store, message, stored):
    store.messages.append(SESSION, NewMessage(role="assistant", timestamp=_T0, **message))
    # CONTRACT: every backend counts a body as it is stored, so the same limit decides the same way on each.
    with pytest.raises(TranscriptTooLarge) as refused:
        store.messages.read_transcript(SESSION, TranscriptRead(max_bytes=stored - 1))
    assert refused.value.byte_count == stored
    assert len(store.messages.read_transcript(SESSION, TranscriptRead(max_bytes=stored))) == 1


def test_the_byte_limit_counts_only_the_requested_view(store):
    _seed(store, SESSION, 4)
    rows = store.messages.read_transcript(SESSION, TranscriptRead())
    rewind_from(store.messages, SESSION, MessageId(rows[2].id))
    active = store.messages.read_transcript(SESSION, TranscriptRead())
    assert len(active) == 2
    # CONTRACT: rewound rows sit outside the active view, so a limit that fits only the two live rows passes,
    # and the ALL view, which holds all four, is refused by the same limit.
    assert store.messages.read_transcript(SESSION, TranscriptRead(max_bytes=2_500)) == active
    with pytest.raises(TranscriptTooLarge):
        store.messages.read_transcript(SESSION, TranscriptRead(view=TranscriptView.ALL, max_bytes=2_500))


def test_the_byte_limit_counts_the_whole_lineage_when_the_read_does(store):
    _chain(store, "bounds-root", "bounds-mid", "bounds-tip", rows=3)
    tip = SessionId("bounds-tip")
    # CONTRACT: every segment alone fits; the lineage together (9 bodies) does not.
    assert len(store.messages.read_transcript(tip, TranscriptRead(max_bytes=4_000))) == 3
    with pytest.raises(TranscriptTooLarge) as refused:
        store.messages.read_transcript(tip, TranscriptRead(include_lineage=True, max_bytes=8_000))
    assert refused.value.byte_count >= 9_000
    whole = store.messages.read_transcript(tip, TranscriptRead(include_lineage=True, max_bytes=100_000))
    assert [row.session_id for row in whole] == ["bounds-root"] * 3 + ["bounds-mid"] * 3 + ["bounds-tip"] * 3


def test_a_display_lineage_read_is_bounded_too(store):
    _chain(store, "bounds-d-root", "bounds-d-tip", rows=3)
    with pytest.raises(TranscriptTooLarge):
        store.messages.read_transcript(SessionId("bounds-d-tip"), TranscriptRead(
            view=TranscriptView.DISPLAY, include_lineage=True, max_bytes=5_000))


def test_a_read_past_its_deadline_times_out_as_a_transient_error(store):
    _seed(store, SESSION, 5)
    with pytest.raises(TranscriptReadTimedOut) as timed_out:
        store.messages.read_transcript(SESSION, TranscriptRead(deadline_s=1e-9))
    # CONTRACT: a timeout is transient (a retry on a quieter store may succeed) and names its deadline.
    assert isinstance(timed_out.value, TransientStoreError) and isinstance(timed_out.value, TimeoutError)
    assert timed_out.value.session_id == SESSION and timed_out.value.deadline_s == 1e-9


@pytest.mark.parametrize("request_kwargs", [
    {"max_bytes": 0}, {"max_bytes": -1}, {"max_bytes": 1.5}, {"max_bytes": True},
    {"max_bytes": 10, "limit": 5}, {"max_bytes": 10, "offset": 1}, {"max_bytes": 10, "latest": True, "limit": 3},
    {"deadline_s": 0}, {"deadline_s": -1.0}, {"deadline_s": float("inf")}, {"deadline_s": float("nan")},
    {"deadline_s": True}, {"deadline_s": "2"},
])
def test_invalid_bounds_are_refused_when_the_request_is_built(request_kwargs):
    with pytest.raises(ValueError):
        TranscriptRead(**request_kwargs)
