"""Tests for the Kanban board lifecycle fence (lifecycle epochs in ``hermes_cli.kanban_db_boards``).

Every Hermes board lifecycle operation publishes a new per-slug epoch before
touching the board's files; observers compare it with the epoch they were
admitted at. These tests pin the owner side: epochs never go back (a backup
does not carry them), and an owner that cannot take the strict lock or
publish atomically fails before mutating anything.
"""

from __future__ import annotations

import json
import sqlite3
import zipfile
from contextlib import closing
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_boards as kl
from hermes_cli import kanban_db_connect as kbc


@pytest.fixture
def kanban_root(tmp_path, monkeypatch):
    root = tmp_path / ".hermes"
    root.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(root))
    for var in ("HERMES_KANBAN_DB", "HERMES_KANBAN_WORKSPACES_ROOT",
                "HERMES_KANBAN_ATTACHMENTS_ROOT", "HERMES_KANBAN_BOARD"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb._INITIALIZED_PATHS.clear()
    kb.init_db()
    return root


def test_backup_import_never_restores_or_regresses_the_epoch(kanban_root, tmp_path):
    """T-A6: an archive that carries an older lifecycle record restores the board
    database but advances the slug's epoch; the record itself is never restored,
    and new backups do not capture it."""
    from hermes_cli.backup import _import_members, _should_exclude

    board = "restored"
    kb.create_board(board)
    with closing(kbc.connect(board=board)) as conn:
        kb.create_task(conn, title="in the backup", assignee="qa")
    archived_db = tmp_path / "archived-kanban.db"
    with closing(kbc.connect(board=board)) as live, closing(sqlite3.connect(archived_db)) as copy:
        live.backup(copy)
    kb.remove_board(board, archive=False)
    kb.create_board(board)
    before = kl.read_epoch(board)
    assert before > 1

    archive = tmp_path / "backup.zip"
    members = {
        "config.yaml": b"model: {}\n",
        "kanban/lifecycle/restored.json": json.dumps({"epoch": 1, "state": "stable"}).encode(),
        f"kanban/boards/{board}/kanban.db": archived_db.read_bytes(),
    }
    with zipfile.ZipFile(archive, "w") as zf:
        for name, data in members.items():
            zf.writestr(name, data)
    with zipfile.ZipFile(archive) as zf:
        _restored, _external, errors, skipped, _db, _kanban = _import_members(
            zf, list(members), "", kanban_root, len(members),
        )

    assert errors == []
    assert "kanban/lifecycle/restored.json" in skipped
    after = kl.read_epoch(board)
    assert after > before
    record = json.loads((kanban_root / "kanban" / "lifecycle" / f"{board}.json").read_text(encoding="utf-8-sig"))
    assert record == {"epoch": after, "state": "stable"}
    with closing(kbc.connect(board=board)) as conn:
        titles = [row["title"] for row in conn.execute("SELECT title FROM tasks")]
    assert titles == ["in the backup"]
    assert _should_exclude(Path("kanban/lifecycle/restored.json"))
    assert _should_exclude(Path("kanban/lifecycle/restored.lock"))
    assert not _should_exclude(Path(f"kanban/boards/{board}/kanban.db"))


def test_owner_operation_fails_closed_when_lock_or_publish_is_contended(kanban_root, monkeypatch):
    """T-A7: a lock held past the deadline, or a record that cannot be replaced
    atomically (a Windows sharing violation), makes the owner operation fail
    before it mutates the board. Never proceed unlocked, never copy."""
    board = "contended"
    kb.create_board(board)
    db = kb.kanban_db_path(board=board)
    epoch = kl.read_epoch(board)
    lifecycle = kanban_root / "kanban" / "lifecycle"
    record_before = (lifecycle / f"{board}.json").read_bytes()

    monkeypatch.setattr(kl, "_LOCK_TIMEOUT_SECONDS", 0.2)
    holder = (lifecycle / f"{board}.lock").open("a+b")
    try:
        assert kbc._try_lock_nb(holder)
        with pytest.raises(kl.LifecycleBusy):
            kb.remove_board(board, archive=False)
    finally:
        kbc._unlock(holder)
        holder.close()
    assert db.is_file() and kb.board_exists(board)
    assert kl.read_epoch(board) == epoch

    attempts = []

    def sharing_violation(src, dst):
        attempts.append(dst)
        raise PermissionError(13, "The process cannot access the file", str(dst))

    with monkeypatch.context() as patched:
        patched.setattr(kl.os, "replace", sharing_violation)
        with pytest.raises(kl.LifecycleError):
            kb.remove_board(board, archive=False)

    assert len(attempts) > 1
    assert db.is_file() and kb.board_exists(board)
    assert (lifecycle / f"{board}.json").read_bytes() == record_before
    assert kl.read_epoch(board) == epoch
    assert sorted(p.name for p in lifecycle.iterdir()) == [f"{board}.json", f"{board}.lock"]
