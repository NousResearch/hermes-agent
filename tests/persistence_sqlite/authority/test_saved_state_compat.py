"""Saved-state compatibility on SQLite: the owner takeover refuses saved state this build cannot read.

``runtime.begin_epoch`` is the takeover every gateway boot makes before its recovery and dispatch. Inside its write it
reads the store's feature markers and writer stamp, so a store a newer build left declaring a feature this build does
not know, or one whose stamp does not parse, is refused with the epoch and every byte of the store unchanged, while a
store whose saved state this build reads (in-flight work included) is granted and stamped with this build.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from persistence.sqlite.authority.state_compat import running_release
from session_rules.state_compat import (
    FEATURE_MARKER_PREFIX, STATE_FEATURES, WRITER_KEY, CompatStatus, IncompatibleSavedState,
)
from tests.persistence_sqlite.conftest import store_for

_ADMISSION = ("INSERT INTO session_admissions(admission_id, request_id, principal_id, target_session_id, lineage_json, "
              "payload_json, payload_digest, intent, status) VALUES(?, ?, 'p-1', 's-1', '[]', '{}', 'd', 'queue', 'queued')")
# The "newer build" premise must hold at any SCHEMA_VERSION: derive the stamp from the running
# release so a schema bump in this build never makes the stamp stale (it was pinned to 36 while
# this build was at 35, and a PR landing schema 36 made source == target -> UNVERIFIED, not DOWNGRADE).
_NEWER_SCHEMA = running_release().schema_version + 1
_NEWER_STAMP = json.dumps({"version": f"state-{_NEWER_SCHEMA}+future", "schema_version": _NEWER_SCHEMA,
                           "features": sorted(STATE_FEATURES | {"detached_worker_hold"})})


def _bytes(path: Path) -> str:
    """The durable files' bytes: the database and its WAL (the -shm index is not saved state)."""
    digest = hashlib.sha256()
    for name in (path, path.with_name(path.name + "-wal")):
        digest.update(name.read_bytes() if name.exists() else b"<absent>")
    return digest.hexdigest()


def _in_flight(holder) -> None:
    """A running worker with a journaled receipt and a queued admission, as main stores them."""
    def write(conn):
        conn.execute("INSERT OR IGNORE INTO sessions(id, source, started_at) VALUES('s-1', 'cli', 1.0)")
        conn.execute("INSERT INTO worker_executions(execution_id, session_id, kind, owner_epoch, generation, status, "
                     "adoption_digest, last_sequence) VALUES('x-1', 's-1', 'child', 1, 1, 'running', 'd', 1)")
        conn.execute("INSERT INTO worker_receipts(execution_id, sequence, payload_digest, result_json) "
                     "VALUES('x-1', 1, 'p', '{}')")
        conn.execute(_ADMISSION, ("a-1", "r-1"))
    holder._execute_write(write)


def _drop_meta(holder, key: str) -> None:
    holder._execute_write(lambda conn: conn.execute("DELETE FROM state_meta WHERE key = ?", (key,)))


@pytest.fixture
def opened(backend, scope_a):
    store = backend.open(scope_a)
    store.ready()
    return store, store.holder(), store_for(scope_a)


def test_a_normal_store_is_taken_over_and_stamped_with_this_build(opened):
    store, holder, _path = opened
    assert [store.runtime.begin_epoch(instance_id="a"), store.runtime.begin_epoch(instance_id="b")] == [1, 2]
    assert json.loads(holder.get_meta(WRITER_KEY)) == running_release().to_record()


def test_in_flight_work_this_build_reads_never_blocks_its_takeover(opened):
    store, holder, _path = opened
    _in_flight(holder)
    holder.set_meta(FEATURE_MARKER_PREFIX + "worker_receipt", "{}")
    assert store.runtime.begin_epoch(instance_id="a") == 1


def test_a_newer_writer_stamp_alone_is_granted_and_restamped(opened):
    store, holder, _path = opened
    _in_flight(holder)
    holder.set_meta(WRITER_KEY, _NEWER_STAMP)
    assert store.runtime.begin_epoch(instance_id="older") == 1
    assert json.loads(holder.get_meta(WRITER_KEY)) == running_release().to_record()


def test_a_store_a_newer_build_left_with_unknown_saved_state_is_refused_untouched(opened):
    store, holder, path = opened
    first = store.runtime.begin_epoch(instance_id="a")
    _in_flight(holder)
    holder.set_meta(FEATURE_MARKER_PREFIX + "detached_worker_hold", "{}")
    holder.set_meta(WRITER_KEY, _NEWER_STAMP)
    before = _bytes(path)

    with pytest.raises(IncompatibleSavedState) as exc:
        store.runtime.begin_epoch(instance_id="older")
    assert exc.value.reason == "incompatible_saved_state" and exc.value.field == "saved_state"
    assert exc.value.verdict.status is CompatStatus.INCOMPATIBLE_DOWNGRADE
    assert exc.value.verdict.blocking_features == ("detached_worker_hold",)
    assert store.runtime.current_epoch() == first and _bytes(path) == before

    _drop_meta(holder, FEATURE_MARKER_PREFIX + "detached_worker_hold")
    assert store.runtime.begin_epoch(instance_id="older") == first + 1


def test_an_unreadable_writer_stamp_fails_the_takeover_closed(opened):
    store, holder, path = opened
    holder.set_meta(WRITER_KEY, "{torn")
    before = _bytes(path)
    with pytest.raises(IncompatibleSavedState) as exc:
        store.runtime.begin_epoch(instance_id="a")
    assert exc.value.verdict.status is CompatStatus.UNVERIFIED and WRITER_KEY in exc.value.detail
    assert store.runtime.current_epoch() is None and _bytes(path) == before


@pytest.mark.parametrize("stored", ["NULL", "CAST(X'FF' AS TEXT)"], ids=["sql-null", "invalid-utf8"])
def test_a_present_writer_row_that_holds_no_readable_text_is_refused_until_the_row_is_gone(opened, stored):
    store, holder, path = opened
    first = [store.runtime.begin_epoch(instance_id=f"seed-{n}") for n in range(3)][-1]
    holder._execute_write(lambda conn: conn.execute(
        f"UPDATE state_meta SET value = {stored} WHERE key = ?", (WRITER_KEY,)))
    before = _bytes(path)

    with pytest.raises(IncompatibleSavedState) as exc:
        store.runtime.begin_epoch(instance_id="a")
    assert exc.value.verdict.status is CompatStatus.UNVERIFIED and WRITER_KEY in exc.value.detail
    assert store.runtime.current_epoch() == first and _bytes(path) == before

    _drop_meta(holder, WRITER_KEY)
    assert store.runtime.begin_epoch(instance_id="a") == first + 1
    assert json.loads(holder.get_meta(WRITER_KEY)) == running_release().to_record()


def test_uppercase_state_meta_tables_are_not_treated_as_absent():
    import sqlite3
    from contextlib import closing
    from persistence.sqlite.authority.state_compat import activate_for_running_build, read_state_compat_facts

    with closing(sqlite3.connect(":memory:")) as conn:
        conn.execute("CREATE TABLE STATE_META (key TEXT PRIMARY KEY, value TEXT)")
        conn.execute("CREATE TABLE SCHEMA_VERSION (version INTEGER)")
        conn.execute("CREATE TABLE RUNTIME_EPOCH (singleton INTEGER PRIMARY KEY, epoch INTEGER)")
        conn.execute("INSERT INTO SCHEMA_VERSION VALUES (36)")
        conn.execute("INSERT INTO RUNTIME_EPOCH VALUES (1, 7)")
        conn.execute("INSERT INTO STATE_META VALUES (?, '{}')", (FEATURE_MARKER_PREFIX + "detached_worker_hold",))
        conn.execute("INSERT INTO STATE_META VALUES (?, ?)", (WRITER_KEY, _NEWER_STAMP))

        facts = read_state_compat_facts(conn)
        assert facts["declared"] == frozenset({"detached_worker_hold"})
        assert facts["schema_version"] == 36
        assert facts["runtime_epoch"] == 7
        with pytest.raises(IncompatibleSavedState) as exc:
            activate_for_running_build(conn)
        assert exc.value.verdict.blocking_features == ("detached_worker_hold",)

        # Unreadable writer stamp in uppercase STATE_META is also refused as UNVERIFIED.
        conn.execute("DELETE FROM STATE_META WHERE key = ?", (FEATURE_MARKER_PREFIX + "detached_worker_hold",))
        conn.execute("UPDATE STATE_META SET value = '{torn' WHERE key = ?", (WRITER_KEY,))
        with pytest.raises(IncompatibleSavedState) as torn:
            activate_for_running_build(conn)
        assert torn.value.verdict.status is CompatStatus.UNVERIFIED
