"""Tagged startup enumerates caller slugs before resolving each DB path."""

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from test_board_open import migrate


@pytest.mark.parametrize("target", ["0.20.1", "1.0.2"])
def test_default_tick_can_create_an_unlisted_pin(tmp_path: Path, target: str) -> None:
    # v2026.8.13:kanban_db.py:713-735; v1.0.2:kanban_db_connect.py:704-734.
    pin = tmp_path / "kanban/boards/orphan/kanban.db"
    pin.parent.mkdir(parents=True)
    other = tmp_path / "kanban/boards/other"
    other.mkdir()
    (other / "board.json").write_text("{}")
    with closing(sqlite3.connect(other / "kanban.db", autocommit=True)) as db:
        db.execute("CREATE TABLE fixture(x)")
    (tmp_path / ".env").write_text(f"HERMES_KANBAN_DB={pin}\n")
    assert migrate(tmp_path, target) == (False, ())
    assert pin.is_file()
    assert not (tmp_path / "kanban.db").exists()
    with closing(sqlite3.connect(other / "kanban.db")) as db:
        assert db.execute("SELECT name FROM sqlite_schema").fetchall() == [("fixture",)]


def test_invalid_metadata_falls_back_to_default(tmp_path: Path) -> None:
    # v1.0.2:gateway/kanban_watchers_common.py:37-43 discards the failed list, not just its last row.
    for slug, data in [("a", b"{}"), ("z", b"\xff")]:
        parent = tmp_path / "kanban/boards" / slug
        parent.mkdir(parents=True)
        (parent / "board.json").write_bytes(data)
    assert migrate(tmp_path, "1.0.2") == (False, ())
    assert (tmp_path / "kanban.db").is_file()
    assert not (tmp_path / "kanban/boards/a/kanban.db").exists()


def test_outside_pin_is_not_followed(tmp_path: Path) -> None:
    root = tmp_path / "home"
    root.mkdir()
    external = tmp_path / "outside.db"
    with closing(sqlite3.connect(external, autocommit=True)) as db:
        db.execute("CREATE TABLE fixture(x)")
    before = external.read_bytes()
    (root / ".env").write_text(f"HERMES_KANBAN_DB={external}\n")
    assert migrate(root, "1.0.2") == (True, ())
    assert external.read_bytes() == before
    assert not (root / "kanban.db").exists()


@pytest.mark.parametrize(("target", "created"), [("0.21.5", True), ("0.21.6", False)])
def test_canonical_board_without_metadata_is_not_resurrected(
    tmp_path: Path, target: str, created: bool
) -> None:
    # v0.21.6:kanban_db_connect.py:668-711 checks metadata at the normalized slug.
    parent = tmp_path / "kanban/boards/Zed"
    parent.mkdir(parents=True)
    (parent / "board.json").write_text("{}")
    migrate(tmp_path, target)
    assert (parent.with_name("zed") / "kanban.db").exists() is created


def test_dispatch_opens_a_board_discovered_only_through_a_directory_link(tmp_path: Path) -> None:
    # v1.0.2:hermes_cli/kanban_db_boards.py:122-143 uses Path.is_dir(), which follows the link.
    parent = tmp_path / "actual"
    parent.mkdir()
    (parent / "board.json").write_text("{}")
    boards = tmp_path / "kanban/boards"
    boards.mkdir(parents=True)
    try:
        (boards / "linked").symlink_to(parent, target_is_directory=True)
    except OSError, NotImplementedError:
        pytest.skip("directory links unavailable")
    assert migrate(tmp_path, "1.0.2") == (False, ())
    assert (parent / "kanban.db").is_file()
    assert (boards / "linked").is_symlink()


def test_implicit_start_does_not_open_an_existing_archive(tmp_path: Path) -> None:
    parent = tmp_path / "kanban/boards/archive"
    parent.mkdir(parents=True)
    (parent / "board.json").write_text('{"archived": true}')
    store = parent / "kanban.db"
    with closing(sqlite3.connect(store, autocommit=True)) as db:
        db.execute("CREATE TABLE fixture(x)")
    before = store.read_bytes(), store.stat().st_mtime_ns
    migrate(tmp_path, "1.0.2")
    assert (store.read_bytes(), store.stat().st_mtime_ns) == before
