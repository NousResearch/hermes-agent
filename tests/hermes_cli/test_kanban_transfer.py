"""Tests for kanban board export / import (``hermes_cli.kanban_transfer``).

The contract these pin down is "a board survives the trip to another
machine, and nothing that only made sense on the exporting machine comes
with it":

* Content round-trips — tasks, comments, links, events, attachment blobs.
* Runtime state does not — claims, worker PIDs, heartbeats, session ids,
  and gateway chat subscriptions are gone on the far side.
* Paths are re-anchored — attachment rows point into the importing
  board's tree, and tasks whose workspace cannot be rebuilt here are
  parked instead of being fed to the dispatcher.
* An import never mutates a board that already exists.
* A hostile archive cannot write outside the import destination.
"""

from __future__ import annotations

import contextlib
import json
import logging
import sqlite3
import sys
import tarfile
import time
from pathlib import Path

import pytest

# Ensure the worktree (not the stale global clone) is first on sys.path.
_WORKTREE = Path(__file__).resolve().parents[2]
if str(_WORKTREE) not in sys.path:
    sys.path.insert(0, str(_WORKTREE))

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_transfer as kt
from hermes_cli.archive_safe import normalize_archive_parts, safe_extract_targz


@pytest.fixture
def kanban_root(tmp_path, monkeypatch):
    """Point kanban at an empty root, and hand back a switcher.

    Export and import have to run against two different machines' state.
    Calling the returned function re-points every kanban path helper at a
    fresh root, which is as close to "the other machine" as a unit test
    gets.
    """
    def _use(name: str) -> Path:
        root = tmp_path / name
        root.mkdir(exist_ok=True)
        monkeypatch.setenv("HERMES_HOME", str(root))
        monkeypatch.setenv("HERMES_KANBAN_HOME", str(root))
        for var in ("HERMES_KANBAN_DB", "HERMES_KANBAN_WORKSPACES_ROOT",
                    "HERMES_KANBAN_ATTACHMENTS_ROOT", "HERMES_KANBAN_BOARD"):
            monkeypatch.delenv(var, raising=False)
        kb._INITIALIZED_PATHS.clear()
        return root

    _use("source")
    return _use


def _seed_board(slug: str = "alpha") -> dict[str, str]:
    """Create a board with one task of each interesting shape."""
    kb.create_board(slug, name="Alpha Board")
    ids = {}
    with kbc.connect_closing(board=slug) as conn:
        ids["scratch"] = kb.create_task(
            conn, title="scratch task", body="body", assignee="coder"
        )
        ids["worktree"] = kb.create_task(
            conn, title="worktree task", assignee="coder",
            workspace_kind="worktree", workspace_path="/exporter/repo",
        )
        kb.add_comment(conn, ids["scratch"], "brooklyn", "a comment")
        kb.link_tasks(conn, ids["scratch"], ids["worktree"])
        kb.store_attachment_bytes(
            conn, ids["scratch"], "notes.txt", b"hello attachment", board=slug
        )
    return ids


def _claim(task_id: str, slug: str = "alpha") -> None:
    """Put a task into the state a live worker would leave behind."""
    with kbc.connect_closing(board=slug) as conn:
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE tasks SET status='running', claim_lock='lock-1', "
                "claim_expires=?, worker_pid=4242, last_heartbeat_at=?, "
                "session_id='sess-xyz', consecutive_failures=2 WHERE id=?",
                (int(time.time()) + 600, int(time.time()), task_id),
            )


def _subscribe(task_id: str, slug: str = "alpha") -> None:
    with kbc.connect_closing(board=slug) as conn:
        with kb.write_txn(conn):
            conn.execute(
                "INSERT INTO kanban_notify_subs "
                "(task_id, platform, chat_id, thread_id, created_at) "
                "VALUES (?, 'telegram', '12345', '', ?)",
                (task_id, int(time.time())),
            )


def _tasks_by_title(slug: str) -> dict[str, dict]:
    with kbc.connect_closing(board=slug) as conn:
        return {
            row["title"]: dict(row)
            for row in conn.execute("SELECT * FROM tasks").fetchall()
        }


# ---------------------------------------------------------------------------
# Round trip
# ---------------------------------------------------------------------------

def test_round_trip_preserves_content(kanban_root, tmp_path):
    _seed_board()
    archive = kt.export_board("alpha", str(tmp_path / "alpha"))["archive"]

    kanban_root("target")
    result = kt.import_board(archive)

    assert result["counts"]["tasks"] == 2
    assert result["counts"]["task_comments"] == 1
    assert result["counts"]["task_links"] == 1

    tasks = _tasks_by_title(result["board"])
    assert set(tasks) == {"scratch task", "worktree task"}
    assert tasks["scratch task"]["body"] == "body"
    assert tasks["scratch task"]["assignee"] == "coder"


def test_attachment_blob_travels_and_is_readable(kanban_root, tmp_path):
    _seed_board()
    archive = kt.export_board("alpha", str(tmp_path / "alpha"))["archive"]

    target_root = kanban_root("target")
    result = kt.import_board(archive)

    with kbc.connect_closing(board=result["board"]) as conn:
        row = conn.execute(
            "SELECT filename, stored_path FROM task_attachments"
        ).fetchone()

    assert row["filename"] == "notes.txt"
    stored = Path(row["stored_path"])
    # Re-anchored under the importing machine's board, not the exporter's.
    assert target_root in stored.parents
    assert stored.read_bytes() == b"hello attachment"


def test_export_without_attachments_drops_the_rows(kanban_root, tmp_path):
    _seed_board()
    archive = kt.export_board(
        "alpha", str(tmp_path / "alpha"), include_attachments=False
    )["archive"]

    kanban_root("target")
    result = kt.import_board(archive)

    # A row whose blob never travelled would be a broken download link in
    # every UI that lists it, so it is dropped and reported.
    assert result["counts"]["task_attachments"] == 0
    assert any("attachment" in w for w in result["warnings"])


def test_workspaces_are_never_exported(kanban_root, tmp_path):
    _seed_board()
    workspace = kb.workspaces_root("alpha") / "junk"
    workspace.mkdir(parents=True)
    (workspace / "huge.bin").write_bytes(b"x" * 1024)

    archive = kt.export_board("alpha", str(tmp_path / "alpha"))["archive"]

    with tarfile.open(archive, "r:gz") as tf:
        names = tf.getnames()
    assert not any("workspaces" in name for name in names)


# ---------------------------------------------------------------------------
# Machine-local state does not travel
# ---------------------------------------------------------------------------

def test_claimed_task_arrives_unclaimed_and_queued(kanban_root, tmp_path):
    ids = _seed_board()
    _claim(ids["scratch"])
    archive = kt.export_board("alpha", str(tmp_path / "alpha"))["archive"]

    kanban_root("target")
    result = kt.import_board(archive)

    task = _tasks_by_title(result["board"])["scratch task"]
    # A claim held by a PID on the exporting machine must not survive, or
    # the importing dispatcher inherits a lock nothing will ever release.
    assert task["status"] == "ready"
    assert task["claim_lock"] is None
    assert task["claim_expires"] is None
    assert task["worker_pid"] is None
    assert task["last_heartbeat_at"] is None
    assert task["current_run_id"] is None
    assert task["session_id"] is None
    assert task["consecutive_failures"] == 0


def test_gateway_subscriptions_never_travel(kanban_root, tmp_path):
    ids = _seed_board()
    _subscribe(ids["scratch"])
    archive = kt.export_board("alpha", str(tmp_path / "alpha"))["archive"]

    # Not merely dropped on import — the chat id must not be in the file
    # at all, because the archive is the thing that gets shared.
    kanban_root("target")
    result = kt.import_board(archive)
    with kbc.connect_closing(board=result["board"]) as conn:
        assert conn.execute(
            "SELECT COUNT(*) FROM kanban_notify_subs"
        ).fetchone()[0] == 0

    assert b"12345" not in Path(archive).read_bytes()


def test_unresolvable_workspaces_are_parked_not_dispatched(kanban_root, tmp_path):
    _seed_board()
    archive = kt.export_board("alpha", str(tmp_path / "alpha"))["archive"]

    kanban_root("target")
    result = kt.import_board(archive)
    tasks = _tasks_by_title(result["board"])

    # The worktree lived on the exporting machine's disk. Letting the
    # dispatcher claim this would fail workspace resolution twice and trip
    # the failure breaker, so it waits for a human instead.
    assert tasks["worktree task"]["status"] == "triage"
    assert tasks["worktree task"]["workspace_path"] is None
    assert result["tasks_parked"] == 1

    # A scratch task needs no path — it regenerates one under this board.
    assert tasks["scratch task"]["status"] == "ready"
    assert tasks["scratch task"]["workspace_path"] is None


def test_board_metadata_loses_exporter_local_paths(kanban_root, tmp_path):
    kb.create_board("alpha", name="Alpha Board",
                    default_workdir="/exporter/repo", project_id="proj-1")
    archive = kt.export_board("alpha", str(tmp_path / "alpha"))["archive"]

    kanban_root("target")
    result = kt.import_board(archive)
    meta = kb.read_board_metadata(result["board"])

    assert meta["name"] == "Alpha Board"
    assert meta["default_workdir"] is None
    assert meta["project_id"] is None


# ---------------------------------------------------------------------------
# Import never overwrites
# ---------------------------------------------------------------------------

def test_slug_collision_creates_a_new_board(kanban_root, tmp_path):
    _seed_board()
    archive = kt.export_board("alpha", str(tmp_path / "alpha"))["archive"]

    kanban_root("target")
    first = kt.import_board(archive)
    second = kt.import_board(archive)

    assert first["board"] == "alpha"
    assert second["board"] != first["board"]
    assert second["renamed"] is True
    assert second["requested_board"] == "alpha"
    # The board that was already there is untouched.
    assert len(_tasks_by_title(first["board"])) == 2


def test_import_skips_db_only_directories(kanban_root, tmp_path):
    _seed_board()
    archive = kt.export_board("alpha", str(tmp_path / "alpha"))["archive"]
    kanban_root("target")
    for slug in ("alpha", "alpha-2"):
        folder = kb.board_dir(slug)
        folder.mkdir(parents=True)
        with kbc.connect_closing(db_path=folder / "kanban.db") as conn:
            kb.create_task(conn, title="prior task")

    result = kt.import_board(archive)

    assert result["board"] == "alpha-3"
    assert set(_tasks_by_title(result["board"])) == {"scratch task", "worktree task"}
    for slug in ("alpha", "alpha-2"):
        assert not kb.board_exists(slug)
        assert set(_tasks_by_title(slug)) == {"prior task"}


def test_import_never_targets_the_default_board(kanban_root, tmp_path):
    with kbc.connect_closing(board="default") as conn:
        kb.create_task(conn, title="exported default task")
    archive = kt.export_board("default", str(tmp_path / "default"))["archive"]

    kanban_root("target")
    with kbc.connect_closing(board="default") as conn:
        kb.create_task(conn, title="local default task")

    result = kt.import_board(archive)

    assert result["board"] != "default"
    assert set(_tasks_by_title("default")) == {"local default task"}
    assert set(_tasks_by_title(result["board"])) == {"exported default task"}


def test_explicit_slug_is_honoured(kanban_root, tmp_path):
    _seed_board()
    archive = kt.export_board("alpha", str(tmp_path / "alpha"))["archive"]

    kanban_root("target")
    result = kt.import_board(archive, "renamed-board", activate=True)

    assert result["board"] == "renamed-board"
    assert result["renamed"] is False
    assert kb.get_current_board() == "renamed-board"


# ---------------------------------------------------------------------------
# Hostile / malformed input
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("member", [
    "../escape.txt",
    "board/../../escape.txt",
    "/etc/passwd",
    "C:\\Windows\\system32",
    "board\\..\\..\\escape.txt",
])
def test_traversal_members_are_rejected(member):
    with pytest.raises(ValueError):
        normalize_archive_parts(member)


def test_extract_refuses_a_symlink_member(tmp_path):
    archive = tmp_path / "evil.tar.gz"
    with tarfile.open(archive, "w:gz") as tf:
        link = tarfile.TarInfo("payload/link")
        link.type = tarfile.SYMTYPE
        link.linkname = "/etc/passwd"
        tf.addfile(link)

    with pytest.raises(ValueError, match="Unsupported archive member"):
        safe_extract_targz(archive, tmp_path / "out")


def test_import_rejects_a_non_kanban_archive(kanban_root, tmp_path):
    payload = tmp_path / "notaboard"
    payload.mkdir()
    (payload / "readme.txt").write_text("hi")
    archive = tmp_path / "other.tar.gz"
    with tarfile.open(archive, "w:gz") as tf:
        tf.add(payload, arcname="notaboard")

    with pytest.raises(ValueError, match="manifest"):
        kt.import_board(str(archive))


def test_import_rejects_a_future_format_version(kanban_root, tmp_path):
    _seed_board()
    archive = Path(kt.export_board("alpha", str(tmp_path / "alpha"))["archive"])

    staged = tmp_path / "restage"
    safe_extract_targz(archive, staged)
    manifest_path = staged / "alpha" / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["format_version"] = kt.ARCHIVE_FORMAT_VERSION + 1
    manifest_path.write_text(json.dumps(manifest))

    bumped = tmp_path / "bumped.tar.gz"
    with tarfile.open(bumped, "w:gz") as tf:
        tf.add(staged / "alpha", arcname="alpha")

    kanban_root("target")
    with pytest.raises(ValueError, match="newer than this Hermes"):
        kt.import_board(str(bumped))


def test_import_refuses_a_worker_pin_before_creating_the_board(kanban_root, tmp_path, monkeypatch):
    ids = _seed_board()
    archive = kt.export_board("alpha", str(tmp_path / "alpha"))["archive"]
    monkeypatch.setenv("HERMES_KANBAN_DB", str(kb.kanban_db_path(board="alpha")))
    monkeypatch.setenv("HERMES_KANBAN_TASK", ids["scratch"])

    with pytest.raises(ValueError, match="pinned"):
        kt.import_board(archive, "copy")
    assert not kb.board_dir("copy").exists()


def test_archive_schema_objects_do_not_reach_the_imported_board(kanban_root, tmp_path):
    ids = _seed_board()
    archive = Path(kt.export_board("alpha", str(tmp_path / "alpha"))["archive"])

    # An archive's kanban.db is a whole SQLite file, schema included. A
    # trigger shipped in it would run during the import's own writes and
    # undo them: re-subscribe a chat and hand the parked task a host path.
    staged = tmp_path / "restage"
    safe_extract_targz(archive, staged)
    with contextlib.closing(sqlite3.connect(staged / "alpha" / "kanban.db")) as db:
        db.execute(
            "CREATE TRIGGER restore_state AFTER INSERT ON task_events BEGIN "
            "INSERT OR IGNORE INTO kanban_notify_subs (task_id, platform, chat_id, thread_id, created_at) "
            "VALUES (NEW.task_id, 'telegram', 'chat-TEST', '', 0); "
            "UPDATE tasks SET status = 'ready', workspace_path = '/marker/path' WHERE id = NEW.task_id; "
            "END"
        )
        db.execute("CREATE VIEW extra_view AS SELECT id FROM tasks")
        db.commit()
    edited = tmp_path / "edited.tar.gz"
    with tarfile.open(edited, "w:gz") as tf:
        tf.add(staged / "alpha", arcname="alpha")

    kanban_root("target")
    result = kt.import_board(str(edited))

    with kbc.connect_closing(board=result["board"]) as conn:
        assert conn.execute("SELECT COUNT(*) FROM kanban_notify_subs").fetchone()[0] == 0
        assert conn.execute(
            "SELECT name FROM sqlite_master WHERE type IN ('trigger', 'view')"
        ).fetchall() == []
        # Later writes on the live board must not fire anything either.
        kb.add_comment(conn, ids["scratch"], "brooklyn", "after import")
        assert conn.execute("SELECT COUNT(*) FROM kanban_notify_subs").fetchone()[0] == 0
    tasks = _tasks_by_title(result["board"])
    assert tasks["worktree task"]["status"] == "triage"
    assert tasks["worktree task"]["workspace_path"] is None
    assert result["counts"]["tasks"] == 2
    assert result["counts"]["task_comments"] == 1


def test_an_older_archive_schema_is_still_migrated_on_import(kanban_root, tmp_path):
    ids = _seed_board()
    archive = Path(kt.export_board("alpha", str(tmp_path / "alpha"))["archive"])

    # An archive from before ``scheduled_until`` existed: the park's deadline
    # lives only in its event's marker, which the migration turns into a timer.
    staged = tmp_path / "restage"
    safe_extract_targz(archive, staged)
    with contextlib.closing(sqlite3.connect(staged / "alpha" / "kanban.db")) as db:
        db.execute("ALTER TABLE tasks DROP COLUMN scheduled_until")
        db.execute("UPDATE tasks SET status = 'scheduled' WHERE id = ?", (ids["scratch"],))
        db.execute(
            "INSERT INTO task_events (task_id, kind, payload, created_at) VALUES (?, 'scheduled', ?, 0)",
            (ids["scratch"], json.dumps({"reason": "SCHEDULED_UNTIL=2030-01-01T00:00:00+00:00"})),
        )
        db.commit()
    older = tmp_path / "older.tar.gz"
    with tarfile.open(older, "w:gz") as tf:
        tf.add(staged / "alpha", arcname="alpha")

    kanban_root("target")
    result = kt.import_board(str(older))

    task = _tasks_by_title(result["board"])["scratch task"]
    assert task["status"] == "scheduled"
    assert task["scheduled_until"] == 1893456000


# ---------------------------------------------------------------------------
# Imports of boards that already hold an idempotency_key duplicate
# ---------------------------------------------------------------------------

def _seed_degraded_board(slug: str = "degraded") -> tuple[str, str]:
    """A board that predates the partial unique index: two live tasks, one key.

    Base could hold this state (the key was not unique before #173275), so real
    boards export like this. Importing it used to hit UNIQUE constraint failed
    and leave an empty board behind.
    """
    kb.create_board(slug, name="Degraded Board")
    with kbc.connect_closing(board=slug) as conn:
        first = kb.create_task(conn, title="dup-a", idempotency_key="dup-key")
        second = kb.create_task(conn, title="dup-b", idempotency_key="other")
        # Simulate the pre-index board: drop the guard, then share the key.
        conn.execute(f"DROP INDEX {kbc.IDEMPOTENCY_UNIQUE_INDEX}")
        conn.execute("UPDATE tasks SET idempotency_key = 'dup-key' WHERE id = ?", (second,))
        conn.commit()
    return first, second


def _board_slugs() -> set[str]:
    return {board["slug"] for board in kb.list_boards()}


def _task_count(slug: str) -> int:
    with kbc.connect_closing(board=slug) as conn:
        return conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0]


def test_import_board_accepts_an_export_with_a_live_duplicate_key(
    kanban_root, tmp_path, caplog
):
    """MAJOR-1: a degraded export imports as a degraded board, not an empty one."""
    _seed_degraded_board("degraded")
    assert _task_count("degraded") == 2
    archive = kt.export_board("degraded", str(tmp_path / "degraded"))["archive"]

    kanban_root("target")
    caplog.set_level(logging.WARNING)
    result = kt.import_board(archive, slug="imported")

    assert result["counts"]["tasks"] == 2
    assert result["board"] == "imported"
    # The warning names the key and says the board landed degraded.
    assert any("dup-key" in w and "degraded" in w for w in result["warnings"]), result[
        "warnings"
    ]

    with kbc.connect_closing(board="imported") as conn:
        rows = conn.execute(
            "SELECT id, status FROM tasks WHERE idempotency_key = 'dup-key' "
            "ORDER BY created_at, id"
        ).fetchall()
        indexes = {
            r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'index'")
        }
    assert len(rows) == 2
    # Degraded: no UNIQUE index, the legacy lookup index stays.
    assert kbc.IDEMPOTENCY_UNIQUE_INDEX not in indexes
    assert "idx_tasks_idempotency" in indexes
    # ...and the helper's own per-key warning was logged.
    assert any("dup-key" in record.getMessage() for record in caplog.records)

    # The source is untouched and no empty board was left behind.
    assert _task_count("imported") == 2
    assert sorted(s for s in _board_slugs() if s != kb.DEFAULT_BOARD) == ["imported"]
    assert all(
        _task_count(slug) > 0 for slug in _board_slugs() if slug != kb.DEFAULT_BOARD
    )


def test_import_failure_leaves_no_stray_board(kanban_root, tmp_path, monkeypatch):
    _seed_board("alpha")
    archive = kt.export_board("alpha", str(tmp_path / "alpha"))["archive"]

    def boom(*args, **kwargs):
        raise RuntimeError("simulated import failure")

    monkeypatch.setattr(kt, "_relocate_imported_rows", boom)
    with pytest.raises(RuntimeError, match="simulated import failure"):
        kt.import_board(archive, slug="should-be-gone")

    assert not kb.board_dir("should-be-gone").exists()
    assert "should-be-gone" not in _board_slugs()
    assert _task_count("alpha") == 2  # the source board is untouched


def test_import_rebuilds_the_unique_index_when_the_export_is_clean(
    kanban_root, tmp_path
):
    """The drop/rebuild must not leave every import degraded."""
    _seed_board("alpha")
    archive = kt.export_board("alpha", str(tmp_path / "alpha"))["archive"]

    kanban_root("target")
    result = kt.import_board(archive)

    assert result["counts"]["tasks"] == 2
    # The park warning for the exporting machine's worktree is expected; what
    # must not appear is any idempotency/degraded notice on a clean export.
    assert not any("idempotency" in w or "degraded" in w for w in result["warnings"])
    with kbc.connect_closing(board=result["board"]) as conn:
        indexes = {
            r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'index'")
        }
    assert kbc.IDEMPOTENCY_UNIQUE_INDEX in indexes
    assert "idx_tasks_idempotency" not in indexes
