"""Import warnings for older Kanban boards (#137157)."""

import sqlite3
import zipfile
from argparse import Namespace
from contextlib import closing
from pathlib import Path

import pytest


def _write_kanban_db(path: Path, tasks: int, events: int) -> None:
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc

    # Real cards emit created events; comments add history without adding cards,
    # so a board can hold fewer cards but as many events.
    kb.init_db(path)
    with kbc.connect_closing(path) as conn:
        task_ids = [kb.create_task(conn, title=f"Task {i}", workspace_kind="scratch") for i in range(tasks)]
        for i in range(events - tasks):
            kb.add_comment(conn, task_ids[0], "operator", f"Progress {i}")


def _import_board(tmp_path, monkeypatch, board_rel: str, imported: tuple[int, int]) -> Path:
    from hermes_cli.backup import run_import

    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    live_db = home / board_rel
    _write_kanban_db(live_db, tasks=3, events=4)
    staged = tmp_path / "backup-kanban.db"
    _write_kanban_db(staged, *imported)
    zip_path = tmp_path / "backup.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("config.yaml", "model: restored\n")
        zf.write(staged, board_rel)
    # A live holder (the dispatcher) keeps the board open across the restore.
    with closing(sqlite3.connect(live_db)) as holder:
        holder.execute("SELECT COUNT(*) FROM tasks").fetchone()
        assert run_import(Namespace(zipfile=str(zip_path), force=True)) is None
    return live_db


@pytest.mark.parametrize("board_rel", ["kanban.db", "kanban/boards/project/kanban.db"])
@pytest.mark.parametrize("imported", [(2, 4), (3, 3)], ids=["fewer-tasks", "fewer-events"])
def test_import_reports_older_kanban_board(tmp_path, monkeypatch, capsys, board_rel, imported):
    live_db = _import_board(tmp_path, monkeypatch, board_rel, imported)

    out = capsys.readouterr().out
    assert "Kanban board data replaced by older backup contents" in out
    assert f"{board_rel}: 3 task(s) / 4 event(s) -> {imported[0]} / {imported[1]}" in out
    with closing(sqlite3.connect(live_db)) as conn:  # the restore itself stays permissive
        assert conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0] == imported[0]


def test_a_writer_refilling_the_board_after_the_restore_does_not_hide_the_rollback(
        tmp_path, monkeypatch, capsys):
    """The warning compares the archive's board with the pre-import one, not with whatever a
    live dispatcher wrote to the destination after the restore landed."""
    from hermes_cli import backup_restore
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc

    restore = backup_restore._safe_restore_db

    def restore_then_dispatcher_writes(src, dst):
        ok = restore(src, dst)
        with kbc.connect_closing(dst) as conn:
            for i in range(2):
                kb.create_task(conn, title=f"Concurrent {i}", workspace_kind="scratch")
        return ok

    monkeypatch.setattr(backup_restore, "_safe_restore_db", restore_then_dispatcher_writes)
    _import_board(tmp_path, monkeypatch, "kanban.db", (2, 4))

    out = capsys.readouterr().out
    assert "kanban.db: 3 task(s) / 4 event(s) -> 2 / 4" in out, out
    assert not list((tmp_path / ".hermes").glob(".kanban.db.*")), "a staged copy or its sidecar was left behind"


@pytest.mark.parametrize("imported", [(3, 4), (4, 5), (3, 5)])
def test_import_equal_or_newer_kanban_board_has_no_warning(tmp_path, monkeypatch, capsys, imported):
    _import_board(tmp_path, monkeypatch, "kanban.db", imported)

    assert "replaced by older backup contents" not in capsys.readouterr().out
