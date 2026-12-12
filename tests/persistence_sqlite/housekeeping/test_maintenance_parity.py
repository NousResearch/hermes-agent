"""``SQLiteSessionMaintenance`` on a store seeded through the backend's own session and SQL writes: the prune refusals of open rows and negative ages, and the projection signature the TUI change watcher reads — the trigger-maintained epoch fast path, with the full-row digest kept as the fallback for stores that predate the triggers."""

from __future__ import annotations

import sqlite3
import time
from functools import partial
from types import SimpleNamespace

import pytest

from persistence.housekeeping.maintenance import SESSION_PROJECTION_FIELDS, PruneCriteria
from persistence.sqlite.conversation._store.sessions import create_session
from persistence.sqlite.housekeeping.maintenance import PROJECTION_EPOCH_TRIGGERS

NOW = time.time()
DAY = 86400.0
OLD = NOW - 200 * DAY
MEDIA_ROOT = "/nonexistent/native-inputs"


def _sql(db, sql, params=()):
    db._execute_write(lambda conn: conn.execute(sql, params))


def _session(db, sid, *, source="cli", started=OLD, ended=OLD + DAY, **cols):
    """A session row with the given columns; ``ended=None`` leaves it open."""
    db.create_session(sid, source)
    values = {"started_at": started, "ended_at": ended, "end_reason": "user_exit" if ended else None,
              "last_activity_at": None, **cols}
    _sql(db, f"UPDATE sessions SET {', '.join(f'{k} = ?' for k in values)} WHERE id = ?", (*values.values(), sid))


def _message(db, sid, at=OLD, *, active=1):
    _sql(db, "INSERT INTO messages (session_id, role, content, timestamp, active) VALUES (?, 'user', 'x', ?, ?)",
         (sid, at, active))


@pytest.fixture
def seeded(backend, scope_a):
    """``seeded(seed)``: the backend handle over its store, the seed run on the backend's own session and SQL writes
    under the ``SessionDB`` names it calls."""
    def build(seed):
        store = backend.open(scope_a)
        holder = store.holder()
        seed(SimpleNamespace(create_session=partial(create_session, holder), _execute_write=holder._execute_write))
        return store

    return build


def _seed_selection(db):
    _session(db, "old-a", title="Alpha Report", model="GPT-X", billing_provider="OpenAI", user_id="u1", chat_id="c1",
             chat_type="dm", git_branch="feat/Login", cwd="/work/proj", input_tokens=100, output_tokens=50,
             actual_cost_usd=0.5, tool_call_count=3, message_count=4)
    _message(db, "old-a")
    _session(db, "old-b", source="telegram", title="beta", cwd="/work/proj_other", estimated_cost_usd=2.0, archived=1)
    _session(db, "old-c", pinned=1, end_reason="compression")
    _session(db, "tail-c", parent_session_id="old-c")
    _session(db, "root-d", end_reason="compression")
    _session(db, "tip-d", parent_session_id="root-d", started=NOW - DAY, ended=NOW - DAY / 2)
    _session(db, "open-e", ended=None)
    _session(db, "orphan-f", end_reason="startup_orphan_reap", ended=NOW - DAY)
    _session(db, "recent-g", started=NOW - 2 * DAY, ended=NOW - DAY)
    _session(db, "cwd-h", cwd="/work/proj/sub", title="Gamma", message_count=1)


def test_prune_refuses_open_rows_and_negative_age(seeded):
    store = seeded(_seed_selection)
    with pytest.raises(ValueError, match="include_open is archive-only"):
        store.maintenance.prune_sessions(criteria=PruneCriteria(include_open=True), media_root=MEDIA_ROOT)
    with pytest.raises(ValueError, match="older_than_days must be >= 0"):
        store.maintenance.prune_sessions(-1, media_root=MEDIA_ROOT)
    with pytest.raises(ValueError, match="older_than_days must be >= 0"):
        store.maintenance.list_prune_candidates(-1)


# ── the projection signature the change watcher reads ────────────────────────
# A migrated store answers the cheap trigger-maintained epoch; the epoch and the
# full-row digest must move on EXACTLY the same writes, or the fast path either
# goes stale (the sidebar misses a change) or flaps (a refresh on every commit).

def _epoch_and_digest(maintenance):
    return maintenance.session_projection_epoch(), maintenance.session_projection_digest()[1]


def _epoch_trigger_count(store):
    with store.holder()._read_ctx() as conn:
        return conn.execute(
            "SELECT COUNT(*) FROM sqlite_master WHERE type = 'trigger' AND name IN (?, ?, ?)",
            PROJECTION_EPOCH_TRIGGERS).fetchone()[0]


def test_migrated_store_installs_the_projection_epoch_triggers(seeded):
    store = seeded(_seed_selection)
    assert _epoch_trigger_count(store) == 3
    assert store.maintenance.session_projection_epoch() is not None


def test_projection_epoch_seeds_empty_and_moves_on_the_first_write(backend, scope_b):
    """A migrated store whose sessions were never changed carries no epoch row: the probes report the
    maintained-but-untouched state as the empty string, which is distinct from None (no counter)."""
    store = backend.open(scope_b)
    assert store.maintenance.session_projection_epoch() == ""
    store.holder()._write_sql("INSERT INTO sessions(id, source, started_at) VALUES ('first', 'cli', ?)", (NOW,))
    assert store.maintenance.session_projection_epoch() not in ("", None)


def test_watcher_signature_is_the_projection_epoch_on_a_migrated_store(seeded):
    from tui_gateway.change_watcher import _SESSION_PROJECTION_EPOCH, _session_db_content_sig

    store = seeded(_seed_selection)
    epoch = store.maintenance.session_projection_epoch()
    assert _session_db_content_sig(store.store_path) == (_SESSION_PROJECTION_EPOCH, epoch)


def test_projection_digest_probe_keeps_its_own_contract(seeded):
    """The digest stays exact and activity-blind (the watcher's fallback and the export probes use it)."""
    store = seeded(_seed_selection)
    maintenance = store.maintenance
    digest = maintenance.session_projection_digest()
    assert digest is not None and digest[0] == SESSION_PROJECTION_FIELDS
    store.holder()._write_sql("UPDATE sessions SET last_activity_at = ? WHERE id = 'old-a'", (NOW,))
    assert maintenance.session_projection_digest(busy_timeout_s=1.0) == digest
    store.holder()._write_sql("UPDATE sessions SET title = 'renamed' WHERE id = 'old-a'")
    assert maintenance.session_projection_digest() != digest


def test_projection_epoch_moves_exactly_when_the_digest_moves(seeded):
    store = seeded(_seed_selection)
    maintenance, holder = store.maintenance, store.holder()
    epoch, digest = _epoch_and_digest(maintenance)

    def moved(act):
        nonlocal epoch, digest
        act()
        next_epoch, next_digest = _epoch_and_digest(maintenance)
        changed = next_epoch != epoch
        assert changed == (next_digest != digest)
        epoch, digest = next_epoch, next_digest
        return changed

    # The heartbeat restamps the activity columns and its table shares the store; neither moves the projection.
    assert not moved(lambda: holder._write_sql(
        "UPDATE sessions SET last_activity_at = ? WHERE id = 'old-a'", (NOW,)))
    assert not moved(lambda: maintenance.register_backend_heartbeat(
        backend_id="probe", pid=1, started_at=NOW, last_heartbeat=NOW))
    assert not moved(lambda: holder._write_sql(
        "INSERT OR REPLACE INTO state_meta(key, value) VALUES ('unrelated', 'x')"))
    # The projection moves: rename, pin, a row added, a row removed.
    assert moved(lambda: holder._write_sql("UPDATE sessions SET title = 'renamed' WHERE id = 'old-a'"))
    assert moved(lambda: holder._write_sql("UPDATE sessions SET pinned = 1 WHERE id = 'old-b'"))
    assert moved(lambda: holder._write_sql(
        "INSERT INTO sessions(id, source, started_at) VALUES ('extra', 'cli', ?)", (NOW,)))
    assert moved(lambda: holder._write_sql("DELETE FROM sessions WHERE id = 'extra'"))
    # A rewrite that sets a projected value to what it already was is not a change for either probe.
    assert not moved(lambda: holder._write_sql("UPDATE sessions SET title = 'renamed' WHERE id = 'old-a'"))


# A projection column the update trigger forgets is an invalidation that silently never fires:
# every field moves both probes once, and an identical re-write moves neither.
_SENTINEL = {
    "source": "sentinel", "session_key": "sentinel-key", "display_name": "Sentinel",
    "model": "sentinel-model", "parent_session_id": "old-b", "started_at": NOW + 1,
    "ended_at": NOW + 2, "end_reason": "sentinel", "message_count": 42, "tool_call_count": 42,
    "cwd": "/sentinel", "git_branch": "sentinel/branch", "git_repo_root": "/sentinel/repo",
    "title": "sentinel-title", "title_source": "sentinel", "profile_name": "sentinel-profile",
    "archived": 1, "pinned": 1, "hidden": 1, "last_read_at": NOW + 3, "handoff_state": "sentinel",
}


@pytest.mark.parametrize("column", sorted(set(SESSION_PROJECTION_FIELDS) - {"id"}))
def test_every_projection_column_moves_both_probes_once(seeded, column):
    store = seeded(_seed_selection)
    holder, maintenance = store.holder(), store.maintenance
    before = _epoch_and_digest(maintenance)
    holder._write_sql(f"UPDATE sessions SET {column} = ? WHERE id = 'old-a'", (_SENTINEL[column],))
    after = _epoch_and_digest(maintenance)
    assert after[0] != before[0] and after[1] != before[1], column
    holder._write_sql(f"UPDATE sessions SET {column} = ? WHERE id = 'old-a'", (_SENTINEL[column],))
    assert _epoch_and_digest(maintenance) == after


def test_projection_id_rewrite_moves_both_probes(seeded):
    """``id`` rides the same WHEN clause; it gets its own case because a rewrite relocates the row."""
    store = seeded(_seed_selection)
    holder, maintenance = store.holder(), store.maintenance
    before = _epoch_and_digest(maintenance)
    holder._write_sql("UPDATE sessions SET id = 'orphan-f-renamed' WHERE id = 'orphan-f'")
    assert _epoch_and_digest(maintenance) != before


def test_bulk_delete_moves_the_epoch(seeded):
    """``DELETE ... WHERE 1`` must not skip the bump: a table with delete triggers cannot take the
    truncate optimization, so even a bare table delete fires the bump trigger row by row (pinned here).
    Children go first: session FKs are enforced on the write connection."""
    store = seeded(_seed_selection)
    holder = store.holder()
    before = store.maintenance.session_projection_epoch()
    holder._write_sql("DELETE FROM messages WHERE 1")
    holder._write_sql("DELETE FROM sessions WHERE id IN ('tail-c', 'tip-d')")
    holder._write_sql("DELETE FROM sessions WHERE 1")
    assert store.maintenance.session_projection_epoch() not in (before, None)


def test_projection_epoch_is_none_without_the_triggers(tmp_path):
    """A foreign/legacy store (sessions table, no state_meta, no triggers): no counter, and the
    watcher falls back to the digest, exactly as it did before the epoch existed."""
    from persistence_assembly import open_persistence_reader
    from tui_gateway.change_watcher import _SESSION_PROJECTION_EPOCH, _session_db_content_sig

    path = tmp_path / "state.db"
    conn = sqlite3.connect(path)
    conn.executescript(
        "CREATE TABLE sessions (id TEXT PRIMARY KEY, title TEXT, last_activity_at REAL, message_count INTEGER);"
        "INSERT INTO sessions(id, title, last_activity_at, message_count) VALUES ('s1', 'T', 100, 1);")
    conn.commit()
    conn.close()

    with open_persistence_reader(path) as persistence:
        assert persistence.maintenance.session_projection_epoch() is None
    signature = _session_db_content_sig(path)  # the digest signature, not the epoch one
    assert signature is not None and signature[0] != _SESSION_PROJECTION_EPOCH and signature[0] and signature[1]


def test_read_probes_restore_the_busy_budget(seeded):
    store = seeded(_seed_selection)
    maintenance = store.maintenance
    with store.holder()._read_ctx() as conn:
        budget = conn.execute("PRAGMA busy_timeout").fetchone()[0]
    maintenance.session_projection_digest(busy_timeout_s=0.01)
    maintenance.session_projection_epoch(busy_timeout_s=0.01)
    with store.holder()._read_ctx() as conn:
        assert conn.execute("PRAGMA busy_timeout").fetchone()[0] == budget
