"""serve's session browse routes reuse one pooled read-only store handle (t_9d198d93).

A py-spy profile of serve put 21% of the process's GIL time in ``web_server_sessions.py``, and
most of that was opening a fresh SQLite reader and re-running the schema-drift probe per request
rather than answering the list query. The browse door now borrows the pool in
``persistence_assembly``: one open per store while the file keeps its inode and its schema cookie,
so replacement, a schema change and idle expiry each cost exactly one new open. These are the
behaviour contracts, counted through a wrapper on the holder's SQLite connect factory — not by
reading the route source.
"""
from __future__ import annotations

import shutil
import sqlite3
from contextlib import closing

import pytest

from hermes_cli.web_server_sessions import _open_session_db_at_path
from persistence.conversation.sessions import SessionQuery, SessionWindow
from persistence_assembly import close_browse_readers, open_persistence, profile_scope
from tests.fixtures.storage_schema import drop_sessions_column
from tests.fixtures.storage_seed import seed_messages, seed_session


def _profile_home(tmp_path, name="browsepool"):
    home = tmp_path / "profiles" / name
    home.mkdir(parents=True)
    (home / "config.yaml").write_text("{}\n", encoding="utf-8")
    return home


def _build_store(home, *session_ids):
    """Create (or replace) the profile's store through the writable door and seed one session each."""
    with open_persistence(profile_scope(home=home)) as store:
        for session_id in session_ids:
            seed_session(store, session_id, "cli")
            seed_messages(store, session_id, {"role": "user", "content": f"hello from {session_id}"})


def _listed_ids(store):
    return [e.as_list_row()["id"]
            for e in store.sessions.list_sessions(SessionQuery(), SessionWindow(limit=50), compact_rows=True)]


@pytest.fixture
def counters(monkeypatch):
    """Count real SQLite opens of a read-only store and drift-probe runs through the holder, with
    a gate flag so only the browse windows between ``counting[0] = True``/``False`` are tallied."""
    from persistence.sqlite import _holder

    opens: list[str] = []
    probes: list[str] = []
    counting = [False]

    original_connect = _holder._connect_tracked_db

    def counting_connect(path, *args, **kwargs):
        # Count read-only (mode=ro) opens only: the test's own writable seeds/admin doors are not
        # the browse path the acceptance counts.
        if counting[0] and "mode=ro" in str(path):
            opens.append(str(path))
        return original_connect(path, *args, **kwargs)

    original_drift = _holder.declared_schema_drift

    def counting_drift(conn, home):
        if counting[0]:
            probes.append(str(home))
        return original_drift(conn, home)

    monkeypatch.setattr(_holder, "_connect_tracked_db", counting_connect)
    monkeypatch.setattr(_holder, "declared_schema_drift", counting_drift)
    return {"opens": opens, "probes": probes, "counting": counting}


def _browse_ids(path):
    store = _open_session_db_at_path(path, read_only=True)
    try:
        return _listed_ids(store)
    finally:
        store.close()


def test_fifty_sequential_list_requests_open_and_probe_the_store_once(monkeypatch, counters, tmp_path):
    """The card's acceptance line: 50 sequential ``GET /api/sessions`` for the same profile open
    the store once and run the drift probe once, and every one of them still returns the sessions."""
    try:
        from starlette.testclient import TestClient
    except ImportError:
        pytest.skip("fastapi/starlette not installed")
    from hermes_cli import profiles as profiles_mod
    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app

    home = _profile_home(tmp_path)
    _build_store(home, "kept")
    monkeypatch.setattr(profiles_mod, "profile_exists", lambda name: name == "browsepool")
    monkeypatch.setattr(profiles_mod, "get_profile_dir", lambda name: home)
    client = TestClient(app)
    client.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN

    counters["counting"][0] = True
    try:
        for _ in range(50):
            response = client.get("/api/sessions?profile=browsepool")
            assert response.status_code == 200, response.text
            assert "kept" in response.text
    finally:
        counters["counting"][0] = False

    assert len(counters["opens"]) == 1, f"expected one pooled SQLite open, saw {counters['opens']}"
    assert len(counters["probes"]) == 1, f"expected one drift probe, saw {counters['probes']}"


def test_browses_of_the_same_store_share_one_connection_until_it_changes(counters, tmp_path):
    """Door-level contract behind the HTTP one: sequential browses reuse the handle; a new row the
    writer commits between two browses is still seen (a data-only commit never trips the fence)."""
    home = _profile_home(tmp_path)
    path = home / "state.db"
    _build_store(home, "kept")

    counters["counting"][0] = True
    try:
        assert _browse_ids(path) == ["kept"]
        with open_persistence(profile_scope(home=home)) as store:
            seed_session(store, "fresh", "cli")
        assert sorted(_browse_ids(path)) == ["fresh", "kept"]
    finally:
        counters["counting"][0] = False
    assert len(counters["opens"]) == 1, counters["opens"]
    assert len(counters["probes"]) == 1, counters["probes"]


def test_replacing_the_store_file_opens_and_probes_once_more(counters, tmp_path):
    """A replaced state.db (new inode: rotation, atomic-rename update) gets exactly one new open
    and one new probe on the very next request, and that request reads the new file."""
    home = _profile_home(tmp_path)
    path = home / "state.db"
    _build_store(home, "kept")

    counters["counting"][0] = True
    try:
        assert _browse_ids(path) == ["kept"]
        assert (len(counters["opens"]), len(counters["probes"])) == (1, 1)

        shutil.move(str(path), str(tmp_path / "state.db.old"))  # same directory: a genuine new inode
        _build_store(home, "fresh")

        assert _browse_ids(path) == ["fresh"]
    finally:
        counters["counting"][0] = False
    assert len(counters["opens"]) == 2, counters["opens"]
    assert len(counters["probes"]) == 2, counters["probes"]

    # And the new file is pooled too: a third browse costs neither.
    counters["counting"][0] = True
    try:
        assert _browse_ids(path) == ["fresh"]
    finally:
        counters["counting"][0] = False
    assert (len(counters["opens"]), len(counters["probes"])) == (2, 2)


def test_schema_change_reruns_the_probe_and_reconciles(counters, tmp_path, monkeypatch):
    """DDL between two requests bumps the schema cookie, so the next browse re-runs the probe;
    the drift it finds takes today's path — reconcile the unowned store once, then serve."""
    from persistence.sqlite._state import holders as holders_mod

    # On a shared dev box another user's gateway is uninspectable (/proc/<pid>/fd is private to
    # their uid), so the legacy-holder scan conservatively names it for every store — the same
    # interference makes test_browse_schema_drift's own reconcile tests fail here. This tmp store
    # is genuinely unowned; see through the scan the way a quiet CI box is quiet by itself.
    monkeypatch.setattr(holders_mod, "foreign_state_db_holders", lambda path: [])

    home = _profile_home(tmp_path)
    path = home / "state.db"
    _build_store(home, "kept")

    counters["counting"][0] = True
    try:
        assert _browse_ids(path) == ["kept"]
        assert (len(counters["opens"]), len(counters["probes"])) == (1, 1)

        with closing(sqlite3.connect(path)) as conn:
            drop_sessions_column(conn, "pinned")
            conn.commit()

        assert _browse_ids(path) == ["kept"]  # served again: the drift was caught up, not refused
    finally:
        counters["counting"][0] = False
    # Probe ran on the warm open, on the open that found the drift, and on the retry after the
    # reconcile caught the column back up.
    assert len(counters["probes"]) == 3, counters["probes"]
    with closing(sqlite3.connect(path)) as conn:
        assert "pinned" in {row[1] for row in conn.execute("PRAGMA table_info(sessions)")}

    # The caught-up store is pooled fresh: the next browse costs no further probe.
    counters["counting"][0] = True
    try:
        assert _browse_ids(path) == ["kept"]
    finally:
        counters["counting"][0] = False
    assert len(counters["probes"]) == 3, counters["probes"]


def test_idle_expiry_opens_the_store_again(counters, tmp_path, monkeypatch):
    """An entry older than the idle TTL is closed and the next browse pays one fresh open."""
    import persistence_assembly

    home = _profile_home(tmp_path)
    path = home / "state.db"
    _build_store(home, "kept")
    monkeypatch.setattr(persistence_assembly, "BROWSE_READER_IDLE_TTL_S", 0.0)

    counters["counting"][0] = True
    try:
        assert _browse_ids(path) == ["kept"]
        assert _browse_ids(path) == ["kept"]
    finally:
        counters["counting"][0] = False
    assert len(counters["opens"]) == 2, counters["opens"]
    assert len(counters["probes"]) == 2, counters["probes"]


def test_draining_the_pool_closes_the_pooled_reader(counters, tmp_path):
    """``close_all_stores``/``close_stores_under`` (shutdown, profile delete, tests) drain the pool:
    the drain closes idle readers, and the next browse opens a fresh one."""
    home = _profile_home(tmp_path)
    path = home / "state.db"
    _build_store(home, "kept")

    assert _browse_ids(path) == ["kept"]
    assert close_browse_readers() == 1

    counters["counting"][0] = True
    try:
        assert _browse_ids(path) == ["kept"]
    finally:
        counters["counting"][0] = False
    assert len(counters["opens"]) == 1, counters["opens"]
