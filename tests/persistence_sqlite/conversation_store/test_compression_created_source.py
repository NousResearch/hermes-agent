"""A managed worker's usage write heals a NULL compression child to the agent surface.

Automatic compression does not create the child again, so the worker's ``usage.main``
is the write that fills the column, and it carries the surface to the NULL root.
"""
import pytest

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.compression import publish_compression_child
from persistence.sqlite.conversation._store.messages import append_message
from persistence.sqlite.conversation._store.sessions import create_session, get_session
from persistence.sqlite.conversation._store.usage import update_token_counts
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle


def _compress(db, parent_created, child):
    parent = "parent-" + child
    create_session(db, parent, source="local")
    with db._lock:
        db._conn.execute("UPDATE sessions SET created_source=? WHERE id=?", (parent_created, parent))
        db._conn.commit()
    append_message(db, parent, role="user", content="hi")
    publish_compression_child(
        db, parent_session_id=parent, child_session_id=child, source="local",
        messages=[{"role": "user", "content": "hi"}], require_compression_lease=False)
    return child


def _created(db, sid):
    return get_session(db, sid)["created_source"]


@pytest.mark.parametrize("child_created", [None, "unknown"])
def test_desktop_worker_heals_gui_to_desktop(tmp_path, child_created):
    """A managed Desktop worker's platform is the policy label ``gui``. The healed
    column is ``desktop``, the same surface the in-process agent and the insert stamp.
    An auxiliary-usage ``unknown`` placeholder is unset too, as in the creator upsert."""
    from persistence.sqlite.authority._runtime_ends import begin_runtime_epoch
    from persistence.sqlite.workers._executions import register_worker_execution
    from persistence.sqlite.workers._receipt import mutate_worker_execution

    db = StoreHolder(db_path=tmp_path / "state.db")
    try:
        child = _compress(db, None, "desktop-child")
        with db._lock:
            db._conn.execute("UPDATE sessions SET created_source=? WHERE id=?", (child_created, child))
            db._conn.commit()
        epoch = begin_runtime_epoch(db, instance_id="owner")
        scope = dict(epoch=epoch, execution_id="w", session_id=child, generation=0)
        register_worker_execution(db, **scope, kind="compute", adoption_secret="private")
        mutate_worker_execution(db, **scope, sequence=1, operation="usage.main", payload={
            "input_tokens": 4, "output_tokens": 1, "api_call_count": 1, "model": "m",
            "billing_provider": "p", "source": "gui"})
        assert _created(db, child) == "desktop"
        assert _created(db, "parent-" + child) == "desktop"
    finally:
        db.close()


@pytest.mark.parametrize("mid_created, expected_root", [("cli", "cli"), ("tui", None)])
def test_stamp_walks_through_a_same_surface_mid_segment(tmp_path, mid_created, expected_root):
    """root(NULL) -> mid -> tip(NULL): a usage write on the tip stamps the root through a mid
    segment already on the tip's surface; a mid on another surface stops the walk."""
    db = StoreHolder(db_path=tmp_path / "state.db")
    try:
        mid = _compress(db, None, "mid")
        publish_compression_child(
            db, parent_session_id=mid, child_session_id="tip", source="local",
            messages=[{"role": "user", "content": "hi"}], require_compression_lease=False)
        with db._lock:
            db._conn.execute("UPDATE sessions SET created_source=? WHERE id=?", (mid_created, mid))
            db._conn.execute("UPDATE sessions SET created_source=NULL WHERE id='tip'")
            db._conn.commit()
        update_token_counts(db, "tip", input_tokens=1, model="m", api_call_count=1, source="cli")
        assert [_created(db, sid) for sid in ("parent-mid", mid, "tip")] == [
            expected_root, mid_created, "cli"]
    finally:
        db.close()


@pytest.mark.parametrize("root_created", [None, "unknown", "local"])
def test_compressing_a_stamped_tip_stamps_its_legacy_root(tmp_path, root_created):
    """A chain compressed before write-time stamping has an unset root and a stamped tip. The
    next compression publish copies the tip's surface to the child and stamps the root."""
    db = StoreHolder(db_path=tmp_path / "state.db")
    try:
        tip = _compress(db, root_created, "legacy-tip")
        with db._lock:
            db._conn.execute("UPDATE sessions SET created_source='cli' WHERE id=?", (tip,))
            db._conn.commit()
        publish_compression_child(
            db, parent_session_id=tip, child_session_id="new-tip", source="local",
            messages=[{"role": "user", "content": "hi"}], require_compression_lease=False)
        assert [_created(db, sid) for sid in ("parent-" + tip, tip, "new-tip")] == ["cli"] * 3
    finally:
        db.close()


def test_unset_parent_behind_a_reset_edge_takes_the_fast_path(tmp_path):
    """A stamped chain whose root was reset from a legacy NULL row has nothing to stamp: the
    ancestor stamp returns after its two lookups instead of walking the chain on every write."""
    from persistence.sqlite.conversation._store.compression import stamp_compression_ancestors

    db = StoreHolder(db_path=tmp_path / "state.db")
    try:
        create_session(db, "legacy", source="local")
        create_session(db, "reset-root", source="cli", parent_session_id="legacy",
                       model_config={"_reset_from": "legacy"})
        with db._lock:
            db._conn.execute("UPDATE sessions SET created_source=NULL, ended_at=1, "
                             "end_reason='session_reset' WHERE id='legacy'")
            db._conn.commit()
        append_message(db, "reset-root", role="user", content="hi")
        publish_compression_child(
            db, parent_session_id="reset-root", child_session_id="tip", source="cli",
            messages=[{"role": "user", "content": "hi"}], require_compression_lease=False)
        statements = []
        with db._lock:
            db._conn.set_trace_callback(statements.append)
            try:
                stamp_compression_ancestors(db._conn, "tip")
            finally:
                db._conn.set_trace_callback(None)
        assert len(statements) == 2, statements
        assert _created(db, "legacy") is None
    finally:
        db.close()


@pytest.mark.parametrize("root_created", [None, "unknown", "local"])
def test_owner_start_lists_a_legacy_compressed_chain_once(tmp_path, root_created):
    """A chain compressed before write-time stamping (unset root, stamped tip) and never written
    since is hidden from ``--source cli``. The owner's start stamps it once; a second start has
    nothing left to do."""
    from gateway.session_backfills.legacy_rows import backfill_compression_created_sources
    from hermes_cli.gateway_session_store import SurfaceLabelReader
    from persistence_assembly import open_persistence_reader

    db = StoreHolder(db_path=tmp_path / "state.db")
    try:
        mid = _compress(db, root_created, "mid")
        publish_compression_child(
            db, parent_session_id=mid, child_session_id="tip", source="local",
            messages=[{"role": "user", "content": "hi"}], require_compression_lease=False)
        with db._lock:
            db._conn.execute("UPDATE sessions SET created_source=? WHERE id=?", (root_created, mid))
            db._conn.execute("UPDATE sessions SET created_source='cli' WHERE id='tip'")
            db._conn.commit()

        def listed():
            with open_persistence_reader(db.db_path) as store:
                return [s["id"] for s in SurfaceLabelReader(store).list_sessions_rich(source="cli")]

        assert listed() == []
        assert backfill_compression_created_sources(storage_handle(tmp_path)) == 2
        assert [_created(db, sid) for sid in ("parent-mid", mid, "tip")] == ["cli"] * 3
        assert listed() == ["tip"]
        assert backfill_compression_created_sources(storage_handle(tmp_path)) == 0
    finally:
        db.close()


def test_owner_start_keeps_known_provenance(tmp_path):
    """The repair copies only along a compression continuation onto an unset row: a root on another
    surface, a branch child's surface and a chain with nothing stamped are all left as they are."""
    from gateway.session_backfills.legacy_rows import backfill_compression_created_sources

    db = StoreHolder(db_path=tmp_path / "state.db")
    try:
        _compress(db, "tui", "known")
        _compress(db, None, "unset")
        branched = _compress(db, None, "branched")
        create_session(db, "branch", source="cli", parent_session_id="parent-" + branched,
                       model_config={"_branched_from": "parent-" + branched})
        with db._lock:
            db._conn.execute("UPDATE sessions SET created_source='cli' WHERE id IN ('known', 'branch')")
            db._conn.execute("UPDATE sessions SET created_source=NULL WHERE id IN ('unset', ?)", (branched,))
            db._conn.commit()

        assert backfill_compression_created_sources(storage_handle(tmp_path)) == 0
        assert [_created(db, sid) for sid in ("parent-known", "parent-unset", "parent-branched", "branch")] == [
            "tui", None, None, "cli"]
    finally:
        db.close()


def test_owner_start_skips_a_branch_child_of_an_unset_compression_parent(tmp_path):
    """A branch child is no continuation: the stamp never follows it, so it is no repair candidate
    either, and a later start does not walk its unset compression parent again."""
    from gateway.session_backfills.legacy_rows import backfill_compression_created_sources
    from persistence.sqlite.conversation._store.compression import _UNSTAMPED_EDGE_CHILD_SQL

    db = StoreHolder(db_path=tmp_path / "state.db")
    try:
        branched = _compress(db, None, "branched")
        create_session(db, "branch", source="cli", parent_session_id="parent-" + branched,
                       model_config={"_branched_from": "parent-" + branched})
        with db._lock:
            db._conn.execute("UPDATE sessions SET created_source='cli' WHERE id='branch'")
            db._conn.execute("UPDATE sessions SET created_source=NULL WHERE id=?", (branched,))
            db._conn.commit()

        assert backfill_compression_created_sources(storage_handle(tmp_path)) == 0
        assert db._conn.execute(_UNSTAMPED_EDGE_CHILD_SQL).fetchall() == []
    finally:
        db.close()


def test_unset_ancestor_probe_reads_only_the_walked_rows(tmp_path):
    """The fast path runs on every usage write of a stamped compression child: its final lookup
    must join the walked ids to sessions by key, never scan the table (ms per write at 30k rows)."""
    from persistence.sqlite.conversation._store.compression import _CHAIN_CAP, _UNSET_ANCESTOR_SQL

    db = StoreHolder(db_path=tmp_path / "state.db")
    try:
        plan = [row[3] for row in db._conn.execute(
            "EXPLAIN QUERY PLAN " + _UNSET_ANCESTOR_SQL, ("tip", "cli", _CHAIN_CAP))]
        assert not [step for step in plan if step.startswith("SCAN") and "up" not in step.split()], plan
    finally:
        db.close()
