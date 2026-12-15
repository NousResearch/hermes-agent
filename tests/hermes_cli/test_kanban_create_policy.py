"""A board's create policy vetoes a new card before anything is written.

Every creation surface (CLI ``hermes kanban create``, the agent's
``kanban_create`` tool, the dashboard and ``create_swarm``) converges on
``kanban_db.create_task``, so the veto is a property of the board, not of one
caller. A refused swarm leaves no root, no worker and no event.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli.kanban_db_boards import CreationRefusedError
from hermes_cli.kanban_swarm import SwarmWorkerSpec, create_swarm


@pytest.fixture
def board_home(tmp_path, monkeypatch):
    home = tmp_path / "hermes_home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    for var in ("HERMES_KANBAN_DB", "HERMES_KANBAN_WORKSPACES_ROOT", "HERMES_KANBAN_HOME", "HERMES_KANBAN_BOARD"):
        monkeypatch.delenv(var, raising=False)
    kb._INITIALIZED_PATHS.clear()
    kb.create_board("research")
    meta_path = kb.board_metadata_path("research")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta_path.write_text(json.dumps(meta | {"create_policy": {"assignees": ["analyst", "reviewer"]}}),
                         encoding="utf-8")
    return home


def _row_counts(conn) -> tuple[int, int]:
    return (conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0],
            conn.execute("SELECT COUNT(*) FROM task_events").fetchone()[0])


def test_policy_refuses_card_and_whole_swarm_without_writing(board_home):
    with kb.scoped_current_board("research"), kbc.connect_closing(board="research") as conn:
        with pytest.raises(CreationRefusedError) as refused:
            kb.create_task(conn, title="Scrape the dataset", assignee="intern", board="research")
        msg = str(refused.value)
        assert "research" in msg and "intern" in msg and "analyst" in msg
        assert refused.value.revision.startswith("rev-")
        assert _row_counts(conn) == (0, 0)

        with pytest.raises(CreationRefusedError):
            create_swarm(
                conn, goal="Survey the field",
                workers=[SwarmWorkerSpec(profile="analyst", title="Read papers", body=""),
                         SwarmWorkerSpec(profile="intern", title="Scrape the dataset", body="")],
                verifier_assignee="reviewer", synthesizer_assignee="analyst", created_by="analyst",
            )
        assert _row_counts(conn) == (0, 0)

        ok = kb.create_task(conn, title="Read papers", assignee="analyst", board="research")
        created = [e.payload or {} for e in kb.list_events(conn, ok) if e.kind == "created"]
        assert created[0]["create_policy"] == refused.value.revision


def test_tool_and_policy_command_explain_the_veto(board_home, capsys):
    from hermes_cli.kanban import kanban_command
    from tools.registry import registry
    import tools.kanban_tools  # registers kanban_create

    out = json.loads(registry.dispatch("kanban_create", {
        "title": "Scrape the dataset", "assignee": "intern", "board": "research"}))
    assert "intern" in json.dumps(out) and "create policy" in json.dumps(out)
    with kbc.connect_closing(board="research") as conn:
        assert _row_counts(conn) == (0, 0)

    import argparse
    rc = kanban_command(argparse.Namespace(kanban_action="boards", boards_action="policy",
                                           slug="research", require=["skills"], assignee=None,
                                           clear=False, json=True))
    assert rc == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["create_policy"] == {"assignees": ["analyst", "reviewer"], "require": ["skills"]}
    assert shown["revision"].startswith("rev-")
