"""Board→project scoping in kanban_db.

A kanban board can be scoped to a first-class Hermes project so every task on
it anchors to that project (deterministic worktree + branch). Covers the
metadata round-trip and the create-time inheritance.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_WORKTREE = Path(__file__).resolve().parents[2]
if str(_WORKTREE) not in sys.path:
    sys.path.insert(0, str(_WORKTREE))

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import projects_db as pdb


@pytest.fixture
def fresh_home(tmp_path, monkeypatch):
    home = tmp_path / "hermes_home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    for var in ("HERMES_KANBAN_DB", "HERMES_KANBAN_WORKSPACES_ROOT", "HERMES_KANBAN_HOME", "HERMES_KANBAN_BOARD",
                "HERMES_KANBAN_TASK", "HERMES_DELEGATED_CHILD_CONTEXT"):
        monkeypatch.delenv(var, raising=False)
    try:
        import hermes_constants
        monkeypatch.setattr(hermes_constants, "_cached_default_hermes_root", None)
    except Exception:
        pass
    kb._INITIALIZED_PATHS.clear()
    return home


def test_board_metadata_project_id_roundtrip(fresh_home):
    assert kb.read_board_metadata("default").get("project_id") is None

    kb.write_board_metadata("default", project_id="p_abc123")
    assert kb.read_board_metadata("default")["project_id"] == "p_abc123"

    # None leaves unchanged; "" clears.
    kb.write_board_metadata("default", name="Still Here")
    assert kb.read_board_metadata("default")["project_id"] == "p_abc123"
    kb.write_board_metadata("default", project_id="")
    assert kb.read_board_metadata("default")["project_id"] is None


def test_create_board_accepts_project_id(fresh_home):
    meta = kb.create_board("proj-board", name="Proj Board", project_id="p_xyz")
    assert meta["project_id"] == "p_xyz"
    assert kb.read_board_metadata("proj-board")["project_id"] == "p_xyz"


def test_create_task_inherits_board_project(fresh_home, tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    with pdb.connect_closing() as pconn:
        proj_id = pdb.create_project(pconn, name="Widget", primary_path=str(repo))

    kb.create_board("scoped", name="Scoped", project_id=proj_id)
    conn = kbc.connect(board="scoped")
    try:
        tid = kb.create_task(conn, title="inherit me", board="scoped")
        assert kb.get_task(conn, tid).project_id == proj_id
    finally:
        conn.close()


def test_create_task_explicit_project_beats_board(fresh_home, tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    with pdb.connect_closing() as pconn:
        board_proj = pdb.create_project(pconn, name="BoardProj", primary_path=str(tmp_path / "a"))
        task_proj = pdb.create_project(pconn, name="TaskProj", primary_path=str(tmp_path / "b"))

    kb.create_board("scoped2", name="Scoped2", project_id=board_proj)
    conn = kbc.connect(board="scoped2")
    try:
        tid = kb.create_task(conn, title="explicit", board="scoped2", project_id=task_proj)
        assert kb.get_task(conn, tid).project_id == task_proj
    finally:
        conn.close()


def test_session_project_board_is_workspace_fallback_and_respects_explicit_pins(fresh_home, tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    with pdb.connect_closing() as pconn:
        pdb.create_project(pconn, name="Workspace", primary_path=str(repo), board_slug="workspace-board")
    kb.create_board("workspace-board", name="Workspace Board")
    kb.create_board("explicit-board", name="Explicit Board")

    assert kb.project_board_for_path(str(repo)) == "workspace-board"
    with kb.session_project_board("workspace-board"):
        assert kb.get_current_board() == "workspace-board"
        monkeypatch.setenv("HERMES_KANBAN_BOARD", "default")
        assert kb.get_current_board() == "default"
        monkeypatch.delenv("HERMES_KANBAN_BOARD")
        with kb.scoped_current_board("explicit-board"):
            assert kb.get_current_board() == "explicit-board"


def test_tui_startup_prefers_the_project_board(fresh_home, tmp_path, monkeypatch):
    import os
    from hermes_cli.main_tui_launch import _pin_kanban_board_env

    repo = tmp_path / "repo"
    repo.mkdir()
    with pdb.connect_closing() as pconn:
        pdb.create_project(pconn, name="Workspace", primary_path=str(repo), board_slug="tui-board")
    kb.create_board("tui-board", name="TUI Board")
    monkeypatch.chdir(repo)
    monkeypatch.delenv("HERMES_KANBAN_BOARD", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_DB", raising=False)
    _pin_kanban_board_env()
    assert os.environ["HERMES_KANBAN_BOARD"] == "tui-board"


def test_tui_startup_keeps_an_explicit_database_pin(fresh_home, monkeypatch, tmp_path):
    import os
    from hermes_cli.main_tui_launch import _pin_kanban_board_env

    monkeypatch.setenv("HERMES_KANBAN_DB", str(tmp_path / "pinned.db"))
    monkeypatch.delenv("HERMES_KANBAN_BOARD", raising=False)
    _pin_kanban_board_env()
    assert "HERMES_KANBAN_BOARD" not in os.environ


def test_session_project_board_context_is_isolated_between_threads(fresh_home):
    from concurrent.futures import ThreadPoolExecutor

    kb.create_board("board-a", name="Board A")
    kb.create_board("board-b", name="Board B")

    def resolve(slug):
        with kb.session_project_board(slug):
            return kb.get_current_board()

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(resolve, ("board-a", "board-b"))) == ["board-a", "board-b"]
    assert kb.get_current_board() == "default"


def test_project_board_lookup_ignores_missing_board(fresh_home, tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    with pdb.connect_closing() as pconn:
        pdb.create_project(pconn, name="Workspace", primary_path=str(repo), board_slug="deleted-board")
    assert kb.project_board_for_path(str(repo)) is None


def test_project_board_is_suppressed_for_worker_and_delegated_context(fresh_home, monkeypatch, tmp_path):
    kb.create_board("workspace-board", name="Workspace Board")
    with kb.session_project_board("workspace-board"):
        monkeypatch.setenv("HERMES_KANBAN_DB", str(tmp_path / "worker.db"))
        assert kb.session_project_board_slug() is None
        monkeypatch.delenv("HERMES_KANBAN_DB")
        monkeypatch.setenv("HERMES_KANBAN_TASK", "task-1")
        assert kb.session_project_board_slug() is None
        monkeypatch.delenv("HERMES_KANBAN_TASK")
        monkeypatch.setenv("HERMES_DELEGATED_CHILD_CONTEXT", str(tmp_path))
        assert kb.session_project_board_slug() is None


def test_project_board_lookup_does_not_create_missing_projects_db(fresh_home, tmp_path):
    repo = tmp_path / "untracked"
    repo.mkdir()
    db_path = pdb.projects_db_path()
    if db_path.exists():
        db_path.unlink()
    assert kb.project_board_for_path(str(repo)) is None
    assert not db_path.exists()


def test_create_task_explicit_scratch_beats_board(fresh_home, tmp_path):
    """#106342: every surface (CLI --workspace scratch, dashboard workspace_kind,
    tool) funnels here; an explicit scratch on a project-scoped board must stay
    scratch, while an omitted kind still inherits the project worktree."""
    repo = tmp_path / "repo"
    repo.mkdir()
    with pdb.connect_closing() as pconn:
        proj_id = pdb.create_project(pconn, name="Widget", primary_path=str(repo))

    kb.create_board("scoped3", name="Scoped3", project_id=proj_id)
    conn = kbc.connect(board="scoped3")
    try:
        scratch = kb.get_task(conn, kb.create_task(
            conn, title="explicit scratch", board="scoped3", workspace_kind="scratch"))
        assert (scratch.workspace_kind, scratch.project_id) == ("scratch", None)
        default = kb.get_task(conn, kb.create_task(conn, title="default", board="scoped3"))
        assert (default.workspace_kind, default.project_id) == ("worktree", proj_id)
    finally:
        conn.close()

def test_policy_scope_maps_gateway_profile_home_to_projects_name(fresh_home, tmp_path, monkeypatch):
    """Exercise policy_scope with the production authority.profile_id=str(home) shape."""
    from contextlib import nullcontext
    from contextvars import ContextVar
    from types import SimpleNamespace

    import agent.runtime_cwd as runtime_cwd
    import agent.runtime_scope as runtime_scope
    import gateway.session_local_editor as session_editor
    import gateway.session_local_mcp as session_mcp
    import gateway.session_persistence as persistence
    import gateway.session_policy as session_policy
    import terminal_backends.terminal_scope as terminal_scope

    profile_home = tmp_path / "hermes" / "profiles" / "alpha"
    profile_home.mkdir(parents=True)
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(profile_home))
    import hermes_constants
    monkeypatch.setattr(hermes_constants, "_cached_default_hermes_root", None)

    with pdb.connect_closing() as pconn:
        pdb.create_project(
            pconn, name="Alpha Workspace", primary_path=str(repo), board_slug="alpha-workspace-board",
        )
    kb.create_board("alpha-workspace-board", name="Alpha Workspace Board")

    authority = SimpleNamespace(profile_id=str(profile_home))
    monkeypatch.setattr(
        persistence, "authority_persistence",
        lambda _authority: SimpleNamespace(scope=SimpleNamespace(profile_dir=profile_home)),
    )
    cwd_token = ContextVar("test_policy_scope_cwd").set(str(repo))
    monkeypatch.setattr(runtime_cwd, "set_session_cwd", lambda _cwd: cwd_token)
    monkeypatch.setattr(runtime_scope, "bind_terminal_policy", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(terminal_scope, "reset_terminal_scope", lambda _token: None)
    monkeypatch.setattr(session_editor, "editor_scope", lambda _policy: nullcontext())
    monkeypatch.setattr(session_mcp, "editor_mcp_scope", lambda *_args: nullcontext())
    monkeypatch.setattr(session_policy, "workspace_ready", lambda _policy: True)

    policy = SimpleNamespace(
        cwd=str(repo),
        terminal_json="{}",
        read_profile=lambda _authority, for_turn=True: None,
        config_secret_ref=None,
        follows_profile=False,
        ignore_user_config=False,
        client_env_scope=lambda: nullcontext(),
    )
    with session_policy.policy_scope(policy, authority=authority):
        assert kb.session_project_board_slug() == "alpha-workspace-board"
        assert kb.get_current_board() == "alpha-workspace-board"
