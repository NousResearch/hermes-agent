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


def test_comment_writer_is_not_exported(kanban_root, tmp_path):
    """The mark that tells a chat's own comments apart can be guessed back to its chat id. A board the
    previous release wrote last, without the comment wake table, exports as well."""
    from gateway.session_context import clear_session_vars, set_session_vars
    ids = _seed_board()
    tokens = set_session_vars(platform="telegram", chat_id="12345")
    try:
        with kbc.connect_closing(board="alpha") as conn:
            kb.add_comment(conn, ids["scratch"], "default", "from the chat")
            assert "writer" in kb.list_events(conn, ids["scratch"])[-1].payload
            conn.execute("DROP TABLE kanban_comment_wakes")
    finally:
        clear_session_vars(tokens)
    archive = kt.export_board("alpha", str(tmp_path / "alpha"))["archive"]

    kanban_root("target")
    with kbc.connect_closing(board=kt.import_board(archive)["board"]) as conn:
        payloads = [json.loads(raw) for (raw,) in conn.execute("SELECT payload FROM task_events WHERE kind = 'commented'")]
        assert payloads and not any("writer" in payload for payload in payloads)
        assert conn.execute("SELECT COUNT(*) FROM kanban_comment_wakes").fetchone()[0] == 0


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


def test_imported_attachment_rows_cannot_point_outside_the_board(kanban_root, tmp_path):
    """Archive rows are untrusted: a task_id like '../../../../victim' must not re-home an
    attachment row onto an existing host file — else removing that innocuous-looking attachment
    (dashboard / `hermes kanban attach-rm`) deletes the host file."""
    import os

    _seed_board()
    archive = Path(kt.export_board("alpha", str(tmp_path / "alpha"))["archive"])
    staged = tmp_path / "restage"
    safe_extract_targz(archive, staged)

    target_root = kanban_root("target")
    victim = target_root / "victim" / "precious.txt"
    victim.parent.mkdir()
    victim.write_text("keep me", encoding="utf-8")
    escape = os.path.relpath(victim.parent, kb.attachments_root("alpha"))
    db = next(staged.rglob("kanban.db"))
    raw = sqlite3.connect(db)
    raw.execute("UPDATE task_attachments SET task_id = ?, stored_path = ?", (escape, f"x/{victim.name}"))
    raw.commit()
    raw.execute("PRAGMA wal_checkpoint(TRUNCATE)")  # the snapshot is WAL; import reads kanban.db only
    raw.close()
    tampered = tmp_path / "tampered.tar.gz"
    with tarfile.open(tampered, "w:gz") as tf:
        tf.add(staged / "alpha", arcname="alpha")

    with pytest.raises(ValueError, match="single path component"):
        kt.import_board(str(tampered))

    assert not kb.board_dir("alpha").exists()
    assert victim.read_text(encoding="utf-8") == "keep me"


def _repack_archive_with_sql(
    archive: Path,
    tmp_path: Path,
    label: str,
    statements: list[tuple[str, tuple]],
) -> Path:
    """Extract an exported archive, mutate its SQLite copy, and re-tar it."""
    staged = tmp_path / f"restage-{label}"
    safe_extract_targz(archive, staged)
    db = next(staged.rglob("kanban.db"))
    with contextlib.closing(sqlite3.connect(db)) as raw:
        for sql, params in statements:
            raw.execute(sql, params)
        raw.commit()
    out = tmp_path / f"{label}.tar.gz"
    with tarfile.open(out, "w:gz") as tf:
        tf.add(staged / "alpha", arcname="alpha")
    return out


@pytest.mark.parametrize("kind", ["abs_task", "rel_task", "orphan_attachment"])
def test_import_refuses_non_segment_task_ids_before_creating_board_dir(kanban_root, tmp_path, monkeypatch, kind):
    import os

    ids = _seed_board()
    archive = Path(kt.export_board("alpha", str(tmp_path / "alpha"))["archive"])

    kanban_root("target")
    kb.create_board("existing", name="Existing")
    with kbc.connect_closing(board="existing") as conn:
        kb.create_task(conn, title="keep existing")

    outside = tmp_path / f"outside-{kind}"
    outside.mkdir()
    sentinel = outside / "notes.txt"
    sentinel.write_text("unchanged", encoding="utf-8")
    rel_escape = os.path.relpath(outside, kb.attachments_root("alpha"))

    if kind == "abs_task":
        stmts = [
            ("UPDATE tasks SET id = ? WHERE id = ?", (str(outside), ids["scratch"])),
            ("UPDATE task_attachments SET task_id = ? WHERE task_id = ?", (str(outside), ids["scratch"])),
        ]
    elif kind == "rel_task":
        stmts = [
            ("UPDATE tasks SET id = ? WHERE id = ?", (rel_escape, ids["scratch"])),
            ("UPDATE task_attachments SET task_id = ? WHERE task_id = ?", (rel_escape, ids["scratch"])),
        ]
    else:
        stmts = [
            (
                "INSERT INTO task_attachments (task_id, filename, stored_path, size, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (rel_escape, "notes.txt", "x/notes.txt", 9, int(time.time())),
            ),
        ]

    bad_archive = _repack_archive_with_sql(archive, tmp_path, kind, stmts)
    boards_root = kb.boards_root().resolve()
    mkdirs_under_boards: list[Path] = []
    real_os_mkdir = os.mkdir

    def _recording_mkdir(path, *args, **kwargs):
        resolved = Path(path).resolve(strict=False)
        if resolved == boards_root or resolved.is_relative_to(boards_root):
            mkdirs_under_boards.append(resolved)
        return real_os_mkdir(path, *args, **kwargs)

    monkeypatch.setattr(os, "mkdir", _recording_mkdir)
    with pytest.raises(ValueError, match="single path component"):
        kt.import_board(str(bad_archive))
    monkeypatch.setattr(os, "mkdir", real_os_mkdir)

    assert mkdirs_under_boards == []
    assert not kb.board_dir("alpha").exists()
    assert not kb.board_exists("alpha")
    assert sentinel.read_text(encoding="utf-8") == "unchanged"
    assert sorted(p.name for p in outside.iterdir()) == ["notes.txt"]
    assert set(_tasks_by_title("existing")) == {"keep existing"}

    # Clean archive still imports under ``alpha`` (and suffixes on a second import).
    retried = kt.import_board(str(archive))
    assert retried["board"] == "alpha"
    assert retried["counts"]["tasks"] == 2
    assert retried["attachments_restored"] == 1
    second = kt.import_board(str(archive))
    assert second["board"] == "alpha-2"
    assert second["renamed"] is True
    assert second["attachments_restored"] == 1


def test_refused_import_preserves_board_created_in_flight(kanban_root, tmp_path, monkeypatch):
    """A board created under the requested slug after import starts (right before
    phase 2 would claim/populate it) survives a refused import with its task."""
    kb.create_board("alpha", name="Alpha")
    with kbc.connect_closing(board="alpha") as conn:
        with kb.write_txn(conn):
            conn.execute(
                "INSERT INTO tasks (id, title, status, created_at) VALUES ('Project 1', 'Older task', 'triage', 1)"
            )
    logs = kb.worker_logs_dir("alpha")
    logs.mkdir(parents=True, exist_ok=True)
    (logs / "Project 1.log").write_text("log", encoding="utf-8")
    bad_archive = Path(kt.export_board("alpha", str(tmp_path / "alpha"), include_logs=True)["archive"])

    kanban_root("target")
    created = {"done": False}

    def _create_concurrent_board() -> None:
        if created["done"]:
            return
        created["done"] = True
        assert not kb.board_exists("work")
        kb.create_board("work", name="Concurrent")
        with kbc.connect_closing(board="work") as conn:
            kb.create_task(conn, title="Keep this task")

    real_move = kt.shutil.move

    def _wrap_move(src, dst, *args, **kwargs):
        if Path(dst) == kb.board_dir("work") / "logs":
            _create_concurrent_board()
        return real_move(src, dst, *args, **kwargs)

    real_validate = kt._validate_imported_task_ids

    def _wrap_validate(conn):
        _create_concurrent_board()
        return real_validate(conn)

    monkeypatch.setattr(kt.shutil, "move", _wrap_move)
    monkeypatch.setattr(kt, "_validate_imported_task_ids", _wrap_validate)

    with pytest.raises(ValueError, match="single path component"):
        kt.import_board(str(bad_archive), slug="work")

    assert created["done"] is True
    assert kb.board_exists("work")
    assert set(_tasks_by_title("work")) == {"Keep this task"}


def test_import_ignores_top_level_validated_db_in_archive(kanban_root, tmp_path, monkeypatch):
    """A top-level ``validated.db`` regular file shipped inside the archive must
    not be opened as the private validation database."""
    import os

    ids = _seed_board()
    exported_tasks = _tasks_by_title("alpha")
    exported_ids = {row["id"] for row in exported_tasks.values()}
    archive = Path(kt.export_board("alpha", str(tmp_path / "alpha"))["archive"])
    bad_archive = _repack_archive_with_sql(
        archive,
        tmp_path,
        "bad-with-decoy",
        [("UPDATE tasks SET id = ? WHERE id = ?", ("Project 1", ids["scratch"]))],
    )

    decoy_dir = tmp_path / "decoy"
    decoy_dir.mkdir()
    decoy_db = decoy_dir / "validated.db"
    kb.init_db(db_path=decoy_db)
    with kbc.connect_closing(db_path=decoy_db) as raw:
        with kb.write_txn(raw):
            raw.execute(
                "INSERT INTO tasks (id, title, status, created_at) "
                "VALUES ('t_decoy001', 'preseeded decoy', 'ready', 1)"
            )
            raw.execute(
                "CREATE TRIGGER trg_decoy AFTER INSERT ON tasks "
                "WHEN NEW.id != 't_trig001' "
                "BEGIN "
                "  INSERT OR IGNORE INTO tasks (id, title, status, created_at) "
                "  VALUES ('t_trig001', 'trigger row', 'ready', 1); "
                "END"
            )
        raw.execute("PRAGMA wal_checkpoint(TRUNCATE)")

    def _with_top_level_decoy(src_archive: Path, label: str) -> Path:
        out = tmp_path / f"{label}.tar.gz"
        with tarfile.open(src_archive, "r:gz") as reader, tarfile.open(out, "w:gz") as writer:
            for member in reader.getmembers():
                fileobj = reader.extractfile(member) if member.isfile() else None
                writer.addfile(member, fileobj)
            writer.add(decoy_db, arcname="validated.db")
        return out

    clean_with_decoy = _with_top_level_decoy(archive, "clean-decoy")
    bad_with_decoy = _with_top_level_decoy(bad_archive, "bad-decoy")

    kanban_root("target")
    result = kt.import_board(str(clean_with_decoy))
    assert result["counts"]["tasks"] == len(exported_tasks)
    imported_tasks = _tasks_by_title(result["board"])
    assert set(imported_tasks) == set(exported_tasks)
    assert {row["id"] for row in imported_tasks.values()} == exported_ids
    with kbc.connect_closing(board=result["board"]) as conn:
        triggers = conn.execute("SELECT name FROM sqlite_master WHERE type = 'trigger'").fetchall()
        assert triggers == []

    # A refused archive carrying the same top-level file creates nothing under boards_root.
    boards_root = kb.boards_root().resolve()
    mkdirs_under_boards: list[Path] = []
    real_os_mkdir = os.mkdir

    def _recording_mkdir(path, *args, **kwargs):
        resolved = Path(path).resolve(strict=False)
        if resolved == boards_root or resolved.is_relative_to(boards_root):
            mkdirs_under_boards.append(resolved)
        return real_os_mkdir(path, *args, **kwargs)

    monkeypatch.setattr(os, "mkdir", _recording_mkdir)
    with pytest.raises(ValueError, match="single path component"):
        kt.import_board(str(bad_with_decoy))
    monkeypatch.setattr(os, "mkdir", real_os_mkdir)

    assert mkdirs_under_boards == []
    assert not kb.board_dir("alpha-2").exists()


def test_preservation_round_trip_restores_tasks_and_attachments(kanban_root, tmp_path):
    """Preservation guard: passes on base by design."""
    ids = _seed_board()
    archive = kt.export_board("alpha", str(tmp_path / "alpha"))["archive"]

    kanban_root("target")
    result = kt.import_board(archive)

    assert result["board"] == "alpha"
    assert result["counts"]["tasks"] == 2
    assert result["attachments_restored"] == 1
    with kbc.connect_closing(board="alpha") as conn:
        assert kb.get_task(conn, ids["scratch"]) is not None
        atts = kb.list_attachments(conn, ids["scratch"])
        assert len(atts) == 1
        assert Path(atts[0].stored_path).read_bytes() == b"hello attachment"
