"""K-A10: global card-id → board resolution (``hermes_cli/kanban_card_locate.py``).

Contracts pinned here:
  - a bare task id (no ``--board``, no env pin, no fence) resolves to the one
    active board holding it, exactly as ``--board <slug>`` would;
  - an id present on several boards is an explicit error listing the slugs,
    and nothing is created, moved or modified on any board;
  - an id on no board is an explicit error naming the boards searched;
  - machine pins (``HERMES_KANBAN_DB``) and the delegated-child / worker fence
    keep the call on its own board: the scan never outranks that isolation;
  - the resolved board is never materialised by a lookup.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]
if str(ROOT) not in sys.path:  # the worktree, not a stale global clone
    sys.path.insert(0, str(ROOT))

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc


@pytest.fixture
def fresh_home(tmp_path, monkeypatch):
    """Isolated HERMES_HOME with no prior kanban state (mirrors the boards tests)."""
    home = tmp_path / "hermes_home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    for var in (
        "HERMES_KANBAN_DB", "HERMES_KANBAN_WORKSPACES_ROOT", "HERMES_KANBAN_HOME",
        "HERMES_KANBAN_BOARD", "HERMES_KANBAN_TASK", "HERMES_DELEGATED_CHILD_CONTEXT",
    ):
        monkeypatch.delenv(var, raising=False)
    kb._INITIALIZED_PATHS.clear()
    return home


def _create_task(board: str, title: str) -> str:
    kb.init_db(board=board)
    with kbc.connect_closing(board=board) as conn:
        return kb.create_task(conn, title=title)


def _duplicate_task_on(board: str, task_id: str, title: str) -> None:
    """Write the same id into another board's DB (boards are separate DBs)."""
    kb.init_db(board=board)
    with kbc.connect_closing(board=board) as conn:
        conn.execute(
            "INSERT INTO tasks (id, title, body, status, priority, created_at,"
            " workspace_kind, claim_lock) VALUES (?, ?, '', 'ready', 0,"
            " strftime('%s','now'), 'scratch', NULL)", (task_id, title))
        conn.commit()


def _comments_on(board: str, task_id: str) -> list[str]:
    with kbc.connect_closing(board=board) as conn:
        return [c.body for c in kb.list_comments(conn, task_id)]


def _run_hermes(home: Path, *args: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["HERMES_HOME"] = str(home)
    env["HERMES_KANBAN_HOME"] = str(home)
    for name in ("HERMES_KANBAN_BOARD", "HERMES_KANBAN_DB", "HERMES_KANBAN_WORKSPACES_ROOT",
                 "HERMES_DELEGATED_CHILD_CONTEXT"):
        env.pop(name, None)
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run(
        [sys.executable, "-m", "hermes_cli.main", *args],
        cwd=ROOT, env=env, capture_output=True, text=True, check=False, timeout=120)


# --- The resolver itself ---

def test_locate_card_unique_board(fresh_home):
    kb.create_board("alpha")
    kb.create_board("beta")
    tid = _create_task("beta", "only on beta")
    from hermes_cli import kanban_card_locate as kcl
    loc = kcl.locate_card(tid)
    assert loc.found_in == ("beta",)
    assert loc.unique == "beta"
    slug, error = kcl.resolve_card_board(tid)
    assert error is None and slug == "beta"


def test_locate_card_ambiguous_rejects_with_slugs(fresh_home):
    """Same id on two boards: error listing both, and nothing is modified."""
    kb.create_board("alpha")
    kb.create_board("beta")
    tid = _create_task("alpha", "shared id")
    _duplicate_task_on("beta", tid, "shared id")
    from hermes_cli import kanban_card_locate as kcl
    loc = kcl.locate_card(tid)
    assert set(loc.found_in) == {"alpha", "beta"}
    assert loc.unique is None
    slug, error = kcl.resolve_card_board(tid)
    assert slug is None
    assert isinstance(error, str)
    assert "alpha" in error and "beta" in error and "nothing changed" in error


def test_locate_card_absent_lists_searched_boards(fresh_home):
    kb.create_board("alpha")
    from hermes_cli import kanban_card_locate as kcl
    slug, error = kcl.resolve_card_board("t_deadbeef")
    assert slug is None
    assert isinstance(error, str)
    assert "no such task" in error and "alpha" in error


def test_board_fallback_refused_under_db_pin(fresh_home, monkeypatch, tmp_path):
    from hermes_cli import kanban_card_locate as kcl
    assert kcl.board_fallback_allowed() is True
    monkeypatch.setenv("HERMES_KANBAN_DB", str(tmp_path / "pinned.db"))
    assert kcl.board_fallback_allowed() is False


def test_board_fallback_refused_for_worker_fence(fresh_home, monkeypatch):
    from hermes_cli import kanban_card_locate as kcl
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_abc12345")
    assert kcl.board_fallback_allowed() is False


def test_locate_never_creates_a_board(fresh_home):
    """A board with metadata but no DB is skipped, never materialised."""
    from hermes_cli import kanban_db_boards as kbb
    from hermes_cli import kanban_card_locate as kcl
    kb.init_db()  # the default board has a DB to scan
    kbb.write_board_metadata("ghost")  # dir + board.json, no kanban.db
    before = set(kb.boards_root().iterdir())
    loc = kcl.locate_card("t_deadbeef")
    assert loc.checked == ("default",)
    assert loc.unreadable == ()
    assert (kb.board_dir("ghost") / "kanban.db").exists() is False
    assert set(kb.boards_root().iterdir()) == before


# --- CLI surface ---

def _two_boards_with_cards() -> str:
    kb.create_board("alpha")
    kb.create_board("beta")
    return _create_task("beta", "card on beta")


def test_cli_show_resolves_unique_board(fresh_home):
    tid = _two_boards_with_cards()
    result = _run_hermes(fresh_home, "kanban", "show", tid)
    assert result.returncode == 0, result.stderr
    assert "card on beta" in result.stdout


def test_cli_show_ambiguous_ids_error(fresh_home):
    kb.create_board("alpha")
    kb.create_board("beta")
    tid = _create_task("alpha", "shared id")
    _duplicate_task_on("beta", tid, "shared id")
    result = _run_hermes(fresh_home, "kanban", "show", tid)
    assert result.returncode != 0
    assert "alpha" in result.stderr and "beta" in result.stderr


def test_cli_show_unknown_id_errors(fresh_home):
    kb.create_board("alpha")
    result = _run_hermes(fresh_home, "kanban", "show", "t_deadbeef")
    assert result.returncode != 0
    assert "no such task" in result.stderr


def test_cli_show_explicit_board_unchanged(fresh_home):
    tid = _two_boards_with_cards()
    missing = _run_hermes(fresh_home, "kanban", "--board", "alpha", "show", "t_deadbeef")
    assert missing.returncode != 0
    assert "no such task" in missing.stderr
    found = _run_hermes(fresh_home, "kanban", "--board", "beta", "show", tid)
    assert found.returncode == 0 and "card on beta" in found.stdout


def test_cli_show_compact_is_bounded(fresh_home):
    tid = _two_boards_with_cards()
    result = _run_hermes(fresh_home, "kanban", "show", tid, "--compact")
    assert result.returncode == 0, result.stderr
    assert "card on beta" in result.stdout
    assert "compact" in result.stdout
    # The full dump's body section is exactly what compact drops.
    assert "Body:" not in result.stdout


def test_cli_comment_resolves_board(fresh_home):
    tid = _two_boards_with_cards()
    result = _run_hermes(fresh_home, "kanban", "comment", tid, "cross-board hello")
    assert result.returncode == 0, result.stderr
    assert _comments_on("beta", tid) == ["cross-board hello"]
    assert _comments_on("alpha", tid) == []