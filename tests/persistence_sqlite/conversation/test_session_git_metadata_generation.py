"""Cross-process ordering for asynchronous session Git metadata probes."""

from __future__ import annotations

import sqlite3
import threading

from persistence import SessionId
from persistence_assembly import open_persistence_reader
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite._schema_ddl import SCHEMA_VERSION
from persistence.sqlite.conversation._store.sessions import (
    create_session, get_session, list_sessions_rich, publish_session_git_metadata, update_session_cwd,
)


def _open_pair(tmp_path):
    path = tmp_path / "state.db"
    first = StoreHolder(path)
    second = StoreHolder(path)
    create_session(first, "session", "desktop", cwd="/repo/A")
    return first, second


def _require_generation(value: int | None) -> int:
    assert isinstance(value, int) and not isinstance(value, bool)
    return value


def test_checkout_and_async_probe_use_the_stored_folder_text(tmp_path):
    db = StoreHolder(tmp_path / "state.db")
    try:
        create_session(db, "s", "desktop", cwd="/old")
        folder = "/repo/caf\udce9"
        generation = _require_generation(update_session_cwd(
            db, "s", folder, "branch", "/repo", git_worktree_root=folder,
        ))
        row = get_session(db, "s")
        assert row and row["cwd"] == row["git_worktree_root"] == "/repo/caf\ufffdDCE9"
        assert publish_session_git_metadata(
            db, "s", folder, generation, "next", "/repo", git_worktree_root="/repo/caf\ufffd",
        )
        row = get_session(db, "s")
        assert row and row["git_branch"] == "next" and row["git_worktree_root"] is None
    finally:
        db.close()


def test_compression_keeps_a_checkout_only_for_the_same_stored_folder(tmp_path):
    from persistence.sqlite.conversation._store.compression import publish_compression_child

    db = StoreHolder(tmp_path / "state.db")
    try:
        create_session(db, "parent", "desktop", cwd="/old")
        folder = "/repo/caf\udce9"
        update_session_cwd(db, "parent", folder, "branch", "/repo", git_worktree_root="/repo/link")
        for parent, child, cwd in [("parent", "same", folder), ("same", "moved", "/repo/caf\udcea")]:
            publish_compression_child(
                db, parent_session_id=parent, child_session_id=child, cwd=cwd, source="desktop",
                messages=[{"role": "user", "content": "continue"}], require_compression_lease=False,
            )
        same, moved = get_session(db, "same"), get_session(db, "moved")
        assert same and same["git_worktree_root"] == "/repo/link"
        assert moved and moved["git_worktree_root"] is None
    finally:
        db.close()


def test_delayed_probe_cannot_overwrite_newer_a_b_a_claim(tmp_path):
    first, second = _open_pair(tmp_path)
    release_old = threading.Event()
    old_finished = threading.Event()
    old_result = []
    try:
        old_generation = _require_generation(
            update_session_cwd(first, "session", "/repo/A")
        )

        def publish_old_probe():
            assert release_old.wait(5)
            old_result.append(
                publish_session_git_metadata(
                    first,
                    "session",
                    "/repo/A",
                    old_generation,
                    "stale-branch",
                    "/repo/stale-root",
                )
            )
            old_finished.set()

        worker = threading.Thread(target=publish_old_probe)
        worker.start()

        update_session_cwd(second, "session", "/repo/B")
        new_generation = _require_generation(
            update_session_cwd(second, "session", "/repo/A")
        )
        assert new_generation > old_generation
        assert publish_session_git_metadata(
            second,
            "session",
            "/repo/A",
            new_generation,
            "new-branch",
            "/repo/new-root",
        )

        release_old.set()
        assert old_finished.wait(5)
        worker.join(timeout=5)
        assert not worker.is_alive()
        assert old_result == [False]

        row = get_session(second, "session")
        assert row is not None
        assert row["cwd"] == "/repo/A"
        assert row["git_branch"] == "new-branch"
        assert row["git_repo_root"] == "/repo/new-root"
    finally:
        release_old.set()
        first.close()
        second.close()


def test_cwd_move_clears_metadata_in_same_claim(tmp_path):
    db = StoreHolder(tmp_path / "state.db")
    try:
        create_session(db, "session", "desktop", cwd="/repo/A")
        generation = _require_generation(
            update_session_cwd(db, "session", "/repo/A")
        )
        assert publish_session_git_metadata(
            db, "session", "/repo/A", generation, "main", "/repo/A"
        )

        moved_generation = _require_generation(
            update_session_cwd(db, "session", "/repo/B")
        )
        row = get_session(db, "session")
        assert row is not None
        assert moved_generation > generation
        assert row["cwd"] == "/repo/B"
        assert row["git_branch"] is None
        assert row["git_repo_root"] is None
    finally:
        db.close()


def test_explicit_move_replaces_metadata_and_claims_generation(tmp_path):
    db = StoreHolder(tmp_path / "state.db")
    try:
        create_session(db, "session", "desktop", cwd="/repo/A")
        initial_generation = _require_generation(
            update_session_cwd(
                db,
                "session",
                "/repo/A",
                git_branch="main",
                git_repo_root="/repo/A",
            )
        )

        moved_generation = _require_generation(
            update_session_cwd(
                db,
                "session",
                "/outside-git",
                replace_git_meta=True,
            )
        )

        row = get_session(db, "session")
        assert row is not None
        assert moved_generation > initial_generation
        assert row["cwd"] == "/outside-git"
        assert row["git_branch"] is None
        assert row["git_repo_root"] is None
    finally:
        db.close()


def test_failed_new_probe_still_invalidates_older_worker(tmp_path):
    first, second = _open_pair(tmp_path)
    try:
        baseline = _require_generation(
            update_session_cwd(first, "session", "/repo/A")
        )
        assert publish_session_git_metadata(
            first, "session", "/repo/A", baseline, "baseline", "/repo/A"
        )
        old_generation = _require_generation(
            update_session_cwd(first, "session", "/repo/A")
        )
        update_session_cwd(second, "session", "/repo/A")

        assert not publish_session_git_metadata(
            first, "session", "/repo/A", old_generation, "stale", "/repo/stale"
        )
        row = get_session(second, "session")
        assert row is not None
        assert row["git_branch"] == "baseline"
        assert row["git_repo_root"] == "/repo/A"
    finally:
        first.close()
        second.close()


def test_generation_authority_is_scoped_to_each_profile_database(tmp_path):
    first = StoreHolder(tmp_path / "profile-a.db")
    second = StoreHolder(tmp_path / "profile-b.db")
    try:
        create_session(first, "same-id", "desktop", cwd="/a")
        create_session(second, "same-id", "desktop", cwd="/b")
        first_generation = _require_generation(
            update_session_cwd(first, "same-id", "/a")
        )
        second_generation = _require_generation(
            update_session_cwd(second, "same-id", "/b")
        )

        assert publish_session_git_metadata(
            first, "same-id", "/a", first_generation, "a", "/a"
        )
        assert publish_session_git_metadata(
            second, "same-id", "/b", second_generation, "b", "/b"
        )
        first_row = get_session(first, "same-id")
        second_row = get_session(second, "same-id")
        assert first_row is not None
        assert second_row is not None
        assert first_row["git_branch"] == "a"
        assert second_row["git_branch"] == "b"
    finally:
        first.close()
        second.close()


def test_missing_checkout_column_is_optional_until_writer_reconciles(tmp_path):
    path = tmp_path / "state.db"
    db = StoreHolder(path)
    try:
        create_session(db, "s", "desktop", cwd="/repo/subdir", git_repo_root="/repo")
    finally:
        db.close()
    conn = sqlite3.connect(path)
    try:
        conn.execute("DROP INDEX idx_sessions_saved_checkouts")
        conn.execute("ALTER TABLE sessions DROP COLUMN git_worktree_root")
        conn.commit()
    finally:
        conn.close()
    with open_persistence_reader(path, check_drift=True) as reader:
        sid = SessionId("s")
        assert reader.sessions.saved_checkouts() == ()
        old = reader.sessions.get(sid)
        assert old and old.git_worktree_root is None
        saved = reader.sessions.picker_session_facts([sid], [], []).roots[sid]
        assert (saved.git_repo_root, saved.git_worktree_root) == ("/repo", None)
    writer = StoreHolder(path)
    try:
        before = get_session(writer, "s")
        assert before and before["git_worktree_root"] is None
        update_session_cwd(writer, "s", "/repo/subdir", "main", "/repo", git_worktree_root="/repo")
        after = get_session(writer, "s")
        assert after and after["git_worktree_root"] == "/repo"
    finally:
        writer.close()


def test_legacy_sessions_table_reconciles_generation_column(tmp_path):
    path = tmp_path / "state.db"
    StoreHolder(path).close()
    conn = sqlite3.connect(path)
    try:
        conn.execute("ALTER TABLE sessions DROP COLUMN git_metadata_generation")
        conn.execute("UPDATE schema_version SET version = 25")
        conn.commit()
    finally:
        conn.close()

    reopened = StoreHolder(path)
    try:
        verify = sqlite3.connect(path)
        try:
            columns = {
                row[1]
                for row in verify.execute("PRAGMA table_info('sessions')")
            }
        finally:
            verify.close()
        assert "git_metadata_generation" in columns
        assert reopened._read_one(
            "SELECT version FROM schema_version"
        )[0] == SCHEMA_VERSION
        create_session(reopened, "session", "desktop", cwd="/repo")
        assert update_session_cwd(reopened, "session", "/repo") == 1
    finally:
        reopened.close()


def test_compact_session_rows_do_not_expose_internal_generation(tmp_path):
    db = StoreHolder(tmp_path / "state.db")
    try:
        create_session(db, "session", "desktop", cwd="/repo")
        update_session_cwd(db, "session", "/repo")

        rows = list_sessions_rich(db, compact_rows=True)
        assert len(rows) == 1
        assert "git_metadata_generation" not in rows[0]
    finally:
        db.close()
