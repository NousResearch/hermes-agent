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


def test_pinned_worker_checks_the_board_it_actually_writes(board_home, monkeypatch):
    research_db = kb.kanban_db_path("research")
    with kbc.connect_closing(board="research"):
        pass
    # A dispatched worker: every board= resolves to its pinned DB, so the policy
    # must come from that DB's board, not from the slug the model typed.
    monkeypatch.setenv("HERMES_KANBAN_DB", str(research_db))
    monkeypatch.setenv("HERMES_KANBAN_BOARD", "research")
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_worker")
    with kbc.connect_closing(board="default") as conn:
        assert Path(kbc._main_db_file(conn)).resolve() == research_db.resolve()
        with pytest.raises(CreationRefusedError):
            kb.create_task(conn, title="Scrape the dataset", assignee="intern", board="default")
        assert _row_counts(conn) == (0, 0)
        assert kb.create_task(conn, title="Read papers", assignee="analyst", board="default")


def test_refused_decomposition_writes_no_children(board_home):
    from hermes_cli.kanban_db_graph import decompose_triage_task

    with kb.scoped_current_board("research"), kbc.connect_closing(board="research") as conn:
        root = kb.create_task(conn, title="Survey", assignee="analyst", triage=True, board="research")
        before = _row_counts(conn)
        with pytest.raises(CreationRefusedError):
            decompose_triage_task(conn, root, root_assignee="analyst", children=[
                {"title": "Read papers", "assignee": "analyst"},
                {"title": "Scrape the dataset", "assignee": "intern"}])
        assert _row_counts(conn) == before
        assert kb.get_task(conn, root).status == "triage"

        kids = decompose_triage_task(conn, root, root_assignee="analyst", children=[
            {"title": "Read papers", "assignee": "analyst"},
            {"title": "Review", "assignee": "reviewer", "parents": [0]}])
        for kid in kids:
            created = [e.payload or {} for e in kb.list_events(conn, kid) if e.kind == "created"]
            assert created[0]["create_policy"].startswith("rev-")


@pytest.mark.parametrize("policy", [
    "bad", {"require": False}, {"require": "body"}, {"requires": ["body"]},
    {"assignees": [None]}, {"assignees": "analyst"}, {"assignees": ["analyst", 3]},
    {"require": ["body", None]},
])
def test_malformed_policy_refuses_and_stays_inspectable(board_home, policy, capsys):
    from hermes_cli.kanban import kanban_command
    import argparse

    meta_path = kb.board_metadata_path("research")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta_path.write_text(json.dumps(meta | {"create_policy": policy}), encoding="utf-8")
    with kb.scoped_current_board("research"), kbc.connect_closing(board="research") as conn:
        with pytest.raises(CreationRefusedError) as refused:
            kb.create_task(conn, title="Read papers", assignee="analyst", body="b", board="research")
        assert "create_policy" in str(refused.value)
        assert _row_counts(conn) == (0, 0)

    def policy_cmd(**kw):
        ns = dict(kanban_action="boards", boards_action="policy", slug="research", require=None,
                  assignee=None, clear=False, json=False) | kw
        return kanban_command(argparse.Namespace(**ns))

    assert policy_cmd() == 1
    shown = capsys.readouterr()
    assert "malformed" in shown.out + shown.err and "--clear" in shown.out + shown.err
    assert policy_cmd(require=["body"]) == 2  # editing never merges over a broken value
    assert json.loads(meta_path.read_text(encoding="utf-8"))["create_policy"] == policy
    capsys.readouterr()
    assert policy_cmd(json=True) == 1
    assert json.loads(capsys.readouterr().out)["error"]
    assert policy_cmd(clear=True) == 0
