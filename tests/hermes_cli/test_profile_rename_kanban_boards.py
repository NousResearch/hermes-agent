"""Renaming the agent that owns a board's project keeps the board working (#165233 follow-up).

Boards are shared by every agent and record which agent's ``projects.db`` holds their project
(``project_profile``). ``hermes profile rename`` moves that store with the agent, so it must
re-point the board, or new tasks would lose the project link.
"""

from pathlib import Path
from unittest.mock import patch

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import projects_db as pdb
from hermes_cli.profiles import create_profile, rename_profile


@pytest.fixture()
def profile_env(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    default_home = tmp_path / ".hermes"
    default_home.mkdir(exist_ok=True)
    monkeypatch.setenv("HERMES_HOME", str(default_home))
    kb.init_db()
    return default_home


def test_rename_repoints_boards_owned_by_the_agent(profile_env, tmp_path):
    agent_home = create_profile("research", no_alias=True)
    repo = tmp_path / "grant-repo"
    repo.mkdir()
    with pdb.connect_closing(db_path=agent_home / "projects.db") as conn:
        pid = pdb.create_project(conn, name="Grant proposal", primary_path=str(repo))
    kb.create_board("grant", project_id=pid, project_profile="research")

    with patch("hermes_cli.profiles.check_alias_collision", return_value="skip"), \
         patch("hermes_cli.profiles._live_default_multiplexer", return_value=False):
        rename_profile("research", "lab")

    assert kb.read_board_metadata("grant")["project_profile"] == "lab"
    conn = kbc.connect(board="grant")
    try:
        task = kb.get_task(conn, kb.create_task(conn, title="draft budget", board="grant"))
    finally:
        conn.close()
    assert task.project_id == pid
    assert task.workspace_kind == "worktree"
