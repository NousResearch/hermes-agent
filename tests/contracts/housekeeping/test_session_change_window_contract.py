"""Contract suite for ``SessionMaintenance.session_change_window``: the change watcher's one-snapshot read.

Runs on every registered backend. Sessions enter through the sessions repository; the window is observed only
through the verb, and fingerprints are compared with each other, never with literal digests.
"""

from __future__ import annotations

import time

import pytest

from persistence import SessionId
from persistence.conversation.sessions import NewSession
from persistence.housekeeping.maintenance import SessionChangeWindow

from tests.contracts._scopes import MEDIA_ROOT
from tests.waiting import wait_until


def _seed(store, ids: list[str]) -> None:
    """Create ``ids`` oldest first: each later id is more recently active."""
    now = time.time()
    for offset, sid in enumerate(ids):
        store.sessions.create(NewSession(session_id=SessionId(sid), source="cli", cwd="/repo"))
        store.sessions.touch_activity(SessionId(sid), now + offset, description="busy", provenance="agent")


def _window(store, **kw) -> SessionChangeWindow:
    kw.setdefault("max_rows", 10_000)
    kw.setdefault("max_outside", 64)
    window = store.maintenance.session_change_window(**kw)
    assert window is not None
    return window


def test_a_store_within_the_window_returns_every_session(backend, scope_a):
    store = backend.open(scope_a)
    # CONTRACT: an empty store is an empty window, not an unknown one.
    empty = _window(store)
    assert (dict(empty.rows), empty.outside, empty.overflow, empty.touched) == ({}, {}, False, None)
    _seed(store, ["a", "b", "c"])
    window = _window(store, named_ids=("a", "gone"))
    # CONTRACT: every session is fingerprinted by id; nothing is outside a window that holds the whole store.
    assert sorted(window.rows) == ["a", "b", "c"]
    assert (window.outside, window.overflow, window.touched) == ({}, False, None)


def test_fingerprints_separate_content_from_tree_placement(backend, scope_a):
    store = backend.open(scope_a)
    _seed(store, ["a", "b"])
    first = _window(store).rows
    store.sessions.touch_activity(SessionId("a"), time.time() + 60, description="busy", provenance="agent")
    # CONTRACT: an activity heartbeat leaves every fingerprint as it was.
    assert _window(store).rows == first
    store.sessions.set_title(SessionId("a"), "renamed")
    renamed = _window(store).rows
    # CONTRACT: a title change moves the content digest only.
    assert renamed["a"].content != first["a"].content and renamed["a"].placement == first["a"].placement
    assert renamed["b"] == first["b"]
    store.sessions.set_archived(SessionId("a"), True)
    archived = _window(store).rows
    # CONTRACT: archiving moves the placement digest.
    assert archived["a"].placement != renamed["a"].placement


def test_an_overflowing_store_windows_the_most_recently_active(backend, scope_a):
    store = backend.open(scope_a)
    _seed(store, ["old1", "old2", "new1", "new2"])
    window = _window(store, max_rows=2, named_ids=("old1", "gone"))
    # CONTRACT: past max_rows only the newest sessions by activity are in the window ...
    assert window.overflow is True and sorted(window.rows) == ["new1", "new2"]
    # ... and a named session outside it is fingerprinted when it still exists.
    assert sorted(window.outside) == ["old1"]
    store.sessions.touch_activity(SessionId("old1"), time.time() + 3600, description="busy", provenance="agent")
    assert sorted(_window(store, max_rows=2).rows) == ["new2", "old1"]


def test_too_many_outside_sessions_is_no_outside_answer(backend, scope_a):
    store = backend.open(scope_a)
    _seed(store, ["old1", "old2", "new1"])
    window = _window(store, max_rows=1, named_ids=("old1", "old2"), max_outside=1)
    # CONTRACT: more outside sessions than max_outside is None, distinct from an empty answer.
    assert window.overflow is True and window.outside is None
    assert sorted(window.rows) == ["new1"]


def test_a_deleted_named_session_is_not_outside(backend, scope_a):
    store = backend.open(scope_a)
    _seed(store, ["old1", "old2", "new1"])
    store.sessions.delete(SessionId("old1"), media_root=MEDIA_ROOT)
    window = _window(store, max_rows=1, named_ids=("old1", "old2"))
    assert window.outside is not None and sorted(window.outside) == ["old2"]


def test_the_journal_names_old_rows_since_a_revision_when_kept(backend, scope_a):
    store = backend.open(scope_a)
    _seed(store, ["old1", "old2", "new1"])
    before = _window(store, max_rows=1)
    if before.revision is None:  # a store that keeps no change journal names nothing
        assert before.touched is None
        return
    store.sessions.set_title(SessionId("old1"), "renamed")
    after = _window(store, max_rows=1, since_revision=before.revision)
    # CONTRACT: the journal names the old row a later revision touched, and the window fingerprints it.
    assert after.revision > before.revision and "old1" in after.touched
    assert sorted(after.outside) == ["old1"]
    # CONTRACT: a span the journal cannot prove is None, not an empty set.
    assert _window(store, max_rows=1, since_revision=after.revision + 5).touched is None


@pytest.mark.parametrize("max_rows", [3, 2])  # exactly at the window size, and over it
def test_touched_only_reads_the_journaled_rows_alone(backend, scope_a, max_rows):
    store = backend.open(scope_a)
    _seed(store, ["a", "b", "c"])
    before = _window(store, max_rows=max_rows, touched_only=True)
    if before.revision is None:  # a store that keeps no change journal cannot answer with its rows alone
        assert before.partial is False
        return
    store.sessions.set_title(SessionId("b"), "renamed")
    window = _window(store, max_rows=max_rows, since_revision=before.revision, touched_only=True)
    # CONTRACT: the journal names the only row that moved, and that is all that is read.
    assert window.partial is True and window.touched == frozenset({"b"})
    assert sorted(window.rows) == ["b"] and window.outside == {} and window.overflow is (max_rows < 3)
    # CONTRACT: unasked, the same span still fingerprints the whole window.
    full = _window(store, max_rows=max_rows, since_revision=before.revision)
    assert full.partial is False and len(full.rows) == max_rows
    # CONTRACT: a span the journal cannot prove, or one naming more than max_outside rows, is not a partial answer.
    assert _window(store, max_rows=max_rows, since_revision=window.revision + 5, touched_only=True).partial is False
    assert _window(store, max_rows=max_rows, since_revision=before.revision, touched_only=True, max_outside=0).partial is False


def test_negative_bounds_are_refused(backend, scope_a):
    store = backend.open(scope_a)
    _seed(store, ["a", "b"])
    # CONTRACT: a negative window or outside cap is a caller error on every backend.
    with pytest.raises(ValueError):
        store.maintenance.session_change_window(max_rows=-1, max_outside=64)
    with pytest.raises(ValueError):
        store.maintenance.session_change_window(max_rows=1, max_outside=-1)


def test_any_number_of_outside_ids_is_read(backend, scope_a):
    store = backend.open(scope_a)
    _seed(store, ["old1", "new1"])
    named = ["old1", *(f"absent-{i}" for i in range(40_000))]
    window = _window(store, max_rows=1, named_ids=named, max_outside=len(named))
    # CONTRACT: a large outside set within max_outside is answered, absent ids left out.
    assert window.outside is not None and sorted(window.outside) == ["old1"]


def test_activity_ties_go_to_the_newest_start(backend, scope_a):
    store = backend.open(scope_a)
    stamp = time.time() + 60
    for sid in ("first", "second", "third"):
        created = time.time()
        store.sessions.create(NewSession(session_id=SessionId(sid), source="cli"))
        wait_until(lambda: time.time() > created + 0.001)  # distinct started_at, in creation order
    for sid in ("first", "second", "third"):
        store.sessions.touch_activity(SessionId(sid), stamp, description="busy", provenance="agent")
    # CONTRACT: sessions tied on activity are windowed newest start first.
    assert sorted(_window(store, max_rows=1).rows) == ["third"]
    assert sorted(_window(store, max_rows=2).rows) == ["second", "third"]
