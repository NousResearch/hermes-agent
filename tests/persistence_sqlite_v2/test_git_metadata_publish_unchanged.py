"""``publish_git_metadata`` with the stored values writes nothing (spec 036, Fix Pack 2 item 4).

A publication whose non-empty git fields equal what the session already holds returns ``True`` as before and leaves
the store untouched: no ``git`` prefix entry, no session-list revision bump, no WAL frame. A publication that changes
a field writes exactly what it wrote before: one ``git`` prefix entry and one revision bump.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, Iterator

import pytest

from persistence import ProfileScope, SessionId
from persistence.conversation.sessions import NewSession
from persistence.sqlite_v2 import _registry
from persistence.sqlite_v2._backend import SQLiteV2Backend

SESSION = SessionId("sess-git")


@pytest.fixture(autouse=True)
def _clean_registry():
    yield
    _registry.close_all()


@pytest.fixture
def home(tmp_path: Path) -> Path:
    path = tmp_path / "profile"
    path.mkdir()
    return path


@pytest.fixture
def store(home: Path) -> Iterator[Any]:
    scope = ProfileScope(profile_dir=home, name="default")
    backend = SQLiteV2Backend({scope.hermes_home_key: home / "state.db"})
    try:
        yield backend.open(scope)
    finally:
        backend.close()


def _git_entries(store: Any) -> int:
    sql = "SELECT COUNT(*) FROM messages WHERE session_id = ? AND kind = 'prefix' AND prefix_cause = 'git'"
    return int(store.holder().write(lambda conn: conn.execute(sql, (SESSION,)).fetchone()[0]))


def _prefix_entries(store: Any) -> int:
    sql = "SELECT COUNT(*) FROM messages WHERE session_id = ? AND kind = 'prefix'"
    return int(store.holder().write(lambda conn: conn.execute(sql, (SESSION,)).fetchone()[0]))


def _reset_wal(home: Path) -> None:
    """Checkpoint and truncate the WAL so the next count is the frames written since."""
    conn = sqlite3.connect(home / "state.db")
    try:
        busy, _log, _done = conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
        assert busy == 0
    finally:
        conn.close()


def _wal_frames(home: Path) -> int:
    conn = sqlite3.connect(home / "state.db")
    try:
        _busy, log, _done = conn.execute("PRAGMA wal_checkpoint(PASSIVE)").fetchone()
        return int(log)
    finally:
        conn.close()


def _published(store: Any) -> int:
    store.sessions.create(NewSession(session_id=SESSION, source="cli", model="m"))
    generation = store.sessions.update_cwd(SESSION, "/w")
    assert store.sessions.publish_git_metadata(SESSION, "/w", generation, git_branch="dev", git_repo_root="/w")
    return generation


@pytest.mark.parametrize("fields", [
    {"git_branch": "dev", "git_repo_root": "/w"},
    {"git_branch": "dev"},
    {"git_repo_root": "/w"},
    {"git_branch": " dev ", "git_repo_root": "/w\n"},
])
def test_an_unchanged_publication_writes_nothing_and_still_reads_published(store: Any, home: Path, fields: dict):
    generation = _published(store)
    record = store.sessions.get(SESSION)
    entries, revision = _prefix_entries(store), store.maintenance.session_projection_revision()
    _reset_wal(home)
    assert store.sessions.publish_git_metadata(SESSION, "/w", generation, **fields) is True
    assert _wal_frames(home) == 0
    assert _prefix_entries(store) == entries
    assert store.maintenance.session_projection_revision() == revision
    assert store.sessions.get(SESSION) == record


@pytest.mark.parametrize("fields, expect", [
    ({"git_branch": "main", "git_repo_root": "/w"}, ("main", "/w")),
    ({"git_branch": "main"}, ("main", "/w")),
    ({"git_branch": "dev", "git_repo_root": "/other"}, ("dev", "/other")),
])
def test_a_changed_publication_appends_one_git_entry(store: Any, home: Path, fields: dict, expect: tuple):
    generation = _published(store)
    git, entries = _git_entries(store), _prefix_entries(store)
    revision, cookie = store.maintenance.session_projection_revision()
    _reset_wal(home)
    assert store.sessions.publish_git_metadata(SESSION, "/w", generation, **fields) is True
    assert _wal_frames(home) > 0
    assert (_git_entries(store), _prefix_entries(store)) == (git + 1, entries + 1)
    assert store.maintenance.session_projection_revision() == (revision + 1, cookie)
    record = store.sessions.get(SESSION)
    assert (record.git_branch, record.git_repo_root, record.cwd) == (*expect, "/w")
    assert record.git_metadata_generation == generation


def test_the_next_claim_still_fences_an_unchanged_publication(store: Any):
    """Review F1: the generation is the seq of the newest ``workspace`` entry, so it no longer counts the skipped
    ``git`` row. Within one store the next claim still returns a higher generation than the one published against,
    the old generation is refused and the new one lands (legacy counts claims only; a publish never moves it)."""
    first = _published(store)
    assert store.sessions.publish_git_metadata(SESSION, "/w", first, git_branch="dev", git_repo_root="/w")
    second = store.sessions.update_cwd(SESSION, "/w")
    assert second > first and store.sessions.get(SESSION).git_metadata_generation == second
    assert store.sessions.publish_git_metadata(SESSION, "/w", first, git_branch="stale") is False
    assert store.sessions.publish_git_metadata(SESSION, "/w", second, git_branch="fresh") is True
    assert store.sessions.get(SESSION).git_branch == "fresh"


def test_a_refused_publication_still_writes_nothing(store: Any, home: Path):
    generation = _published(store)
    entries = _prefix_entries(store)
    _reset_wal(home)
    assert store.sessions.publish_git_metadata(SESSION, "/w", generation + 1, git_branch="x") is False
    assert store.sessions.publish_git_metadata(SESSION, "/elsewhere", generation, git_branch="x") is False
    assert _wal_frames(home) == 0 and _prefix_entries(store) == entries
