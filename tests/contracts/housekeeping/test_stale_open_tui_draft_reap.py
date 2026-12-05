"""Contract cases for the recurring reap of abandoned OPEN, untitled ``tui`` draft rows.

The verb (``maintenance.reap_stale_open_tui_drafts``) closes and HIDES the abandoned open
TUI drafts a crashed or abandoned tab leaves behind, and never deletes them: the id stays
resumable, and a later resume restores the row to the listing.

Runs against every registered backend through public protocol operations only, so the SQLite
backend and the in-memory reference backend must agree on the selection, the write and the
resume restoration.
"""

from __future__ import annotations

import time
from typing import Any

import pytest

from persistence import SessionId
from persistence.housekeeping.maintenance import ORPHAN_REAP_END_REASON

_HOUR = 3600.0
_DAY = 86400.0


def _open_draft(session_id: str, *, source: str = "tui", age: float = 3 * _DAY) -> dict[str, Any]:
    """An OPEN, untitled, message-less row: the abandoned-draft shape."""
    return {
        "id": session_id,
        "source": source,
        "started_at": time.time() - age,
        "ended_at": None,
        "end_reason": None,
        "model": "model-a",
        "messages": [],
    }


def _seed(backend, scope, *payloads: dict[str, Any]) -> None:
    result = backend.open(scope).maintenance.import_sessions(list(payloads))
    assert result.imported == len(payloads), result


def _reap(store, **kw: Any) -> tuple[SessionId, ...]:
    return store.maintenance.reap_stale_open_tui_drafts(max_idle_seconds=_HOUR, **kw)


def test_reap_closes_and_hides_the_abandoned_draft(backend, scope_a):
    store_a = backend.open(scope_a)
    _seed(backend, scope_a, _open_draft("sd-ghost"))
    # CONTRACT: an open, untitled, message-less tui row past the idle window is closed with the
    # recoverable reap reason and archived, and its id is returned.
    assert _reap(store_a) == (SessionId("sd-ghost"),)
    row = store_a.sessions.get(SessionId("sd-ghost"))
    assert row.ended_at is not None
    assert row.end_reason == ORPHAN_REAP_END_REASON
    assert row.archived is True


def test_reap_never_deletes_and_the_id_stays_resumable(backend, scope_a):
    """A deleted id is retired and cannot be recreated; the reap must not delete."""
    store_a = backend.open(scope_a)
    _seed(backend, scope_a, _open_draft("sd-resumable"))
    assert _reap(store_a) == (SessionId("sd-resumable"),)
    # CONTRACT: the row still exists (not deleted)...
    assert store_a.sessions.get(SessionId("sd-resumable")) is not None
    # ...and a resume revives it: the end stamp clears and the archive provenance drops.
    store_a.sessions.reopen(SessionId("sd-resumable"))
    revived = store_a.sessions.get(SessionId("sd-resumable"))
    assert revived.ended_at is None
    assert revived.end_reason is None
    assert not revived.archived


def test_reap_spares_titled_and_non_empty_rows(backend, scope_a):
    store_a = backend.open(scope_a)
    _seed(
        backend, scope_a,
        _open_draft("sd-titled"),
        {**_open_draft("sd-chatty"), "messages": [
            {"role": "user", "content": "hello", "timestamp": time.time() - 3 * _DAY}]},
    )
    store_a.sessions.set_title(SessionId("sd-titled"), "a real conversation")
    # CONTRACT: a titled row and a row holding messages are not abandoned drafts.
    assert _reap(store_a) == ()
    for sid in ("sd-titled", "sd-chatty"):
        assert store_a.sessions.get(SessionId(sid)).ended_at is None


def test_reap_spares_fresh_and_pinned_rows(backend, scope_a):
    store_a = backend.open(scope_a)
    _seed(
        backend, scope_a,
        _open_draft("sd-fresh", age=_HOUR / 2),
        _open_draft("sd-pinned"),
    )
    store_a.sessions.set_pinned(SessionId("sd-pinned"), True)
    # CONTRACT: a row inside the idle window and a pinned row are spared.
    assert _reap(store_a) == ()
    for sid in ("sd-fresh", "sd-pinned"):
        assert store_a.sessions.get(SessionId(sid)).ended_at is None


def test_reap_spares_other_sources(backend, scope_a):
    """Only ``tui`` drafts are in scope: a live ``cli`` row owns an open empty session."""
    store_a = backend.open(scope_a)
    _seed(backend, scope_a, _open_draft("sd-cli", source="cli"))
    assert _reap(store_a) == ()
    assert store_a.sessions.get(SessionId("sd-cli")).ended_at is None


def test_reap_honours_exclude_ids(backend, scope_a):
    store_a = backend.open(scope_a)
    _seed(backend, scope_a, _open_draft("sd-held"))
    # CONTRACT: an excluded id (a row this process holds) is spared.
    assert _reap(store_a, exclude_ids=(SessionId("sd-held"),)) == ()
    assert store_a.sessions.get(SessionId("sd-held")).ended_at is None


def test_reap_spares_a_row_a_live_backend_owns(backend, scope_a):
    """A live backend that started BEFORE the row could still own it."""
    store_a = backend.open(scope_a)
    now = time.time()
    _seed(backend, scope_a, _open_draft("sd-owned", age=2 * _DAY))
    store_a.maintenance.register_backend_heartbeat(
        backend_id="owner", pid=4242, started_at=now - 3 * _DAY, last_heartbeat=now, profile="p", host="h")
    # CONTRACT: a fresh heartbeat from a backend that predates the row protects it.
    assert _reap(store_a) == ()
    assert store_a.sessions.get(SessionId("sd-owned")).ended_at is None


def test_reap_ignores_a_dead_backend(backend, scope_a):
    """The negative control for the heartbeat spare: an expired heartbeat is a dead backend."""
    store_a = backend.open(scope_a)
    now = time.time()
    _seed(backend, scope_a, _open_draft("sd-dead-owner", age=2 * _DAY))
    store_a.maintenance.register_backend_heartbeat(
        backend_id="dead", pid=4242, started_at=now - 3 * _DAY, last_heartbeat=now - 4 * _DAY,
        profile="p", host="h")
    assert _reap(store_a) == (SessionId("sd-dead-owner"),)


def test_reap_degenerate_arguments_are_a_noop(backend, scope_a):
    store_a = backend.open(scope_a)
    _seed(backend, scope_a, _open_draft("sd-noop"))
    # CONTRACT: a non-positive idle window reaps nothing and touches nothing.
    assert store_a.maintenance.reap_stale_open_tui_drafts(max_idle_seconds=0) == ()
    assert store_a.sessions.get(SessionId("sd-noop")).ended_at is None


def test_reap_second_run_finds_nothing(backend, scope_a):
    store_a = backend.open(scope_a)
    _seed(backend, scope_a, _open_draft("sd-ghost"))
    # CONTRACT: the reap is idempotent.
    assert _reap(store_a) == (SessionId("sd-ghost"),)
    assert _reap(store_a) == ()
