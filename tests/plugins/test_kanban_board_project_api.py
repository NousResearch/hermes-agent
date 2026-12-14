"""Kanban dashboard plugin: project listing + project-scoped boards.

Attaches the plugin router to a bare FastAPI app (as in
test_kanban_dashboard_plugin.py) and exercises the project surface:
GET /projects, board create/patch/list carrying project scope, and a task
on a scoped board inheriting the project.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import projects_db as pdb


def _load_plugin_router():
    repo_root = Path(__file__).resolve().parents[2]
    plugin_file = repo_root / "plugins" / "kanban" / "dashboard" / "plugin_api.py"
    spec = importlib.util.spec_from_file_location("hermes_kanban_plugin_proj_test", plugin_file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod.router


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


@pytest.fixture
def client(kanban_home):
    app = FastAPI()
    app.include_router(_load_plugin_router(), prefix="/api/plugins/kanban")
    return TestClient(app)


@pytest.fixture
def project(tmp_path):
    repo = tmp_path / "widget-repo"
    repo.mkdir()
    with pdb.connect_closing() as conn:
        pid = pdb.create_project(conn, name="Widget", primary_path=str(repo))
    return {"id": pid, "primary_path": str(repo)}


def test_list_projects(client, project):
    r = client.get("/api/plugins/kanban/projects")
    assert r.status_code == 200
    hit = next(p for p in r.json()["projects"] if p["id"] == project["id"])
    assert hit["name"] == "Widget"
    assert hit["primary_path"] == project["primary_path"]


def test_create_board_with_project_mirrors_workdir(client, project):
    r = client.post(
        "/api/plugins/kanban/boards",
        json={"slug": "widget", "name": "Widget", "project_id": project["id"]},
    )
    assert r.status_code == 200, r.text
    board = r.json()["board"]
    assert board["project_id"] == project["id"]
    assert board["project_name"] == "Widget"
    assert board["default_workdir"] == project["primary_path"]


def test_create_board_rejects_unknown_project(client):
    r = client.post("/api/plugins/kanban/boards", json={"slug": "bad", "project_id": "p_nope"})
    assert r.status_code == 400


def test_patch_board_set_and_clear_project(client, project):
    client.post("/api/plugins/kanban/boards", json={"slug": "widget", "name": "Widget"})

    r = client.patch("/api/plugins/kanban/boards/widget", json={"project_id": project["id"]})
    assert r.status_code == 200, r.text
    assert r.json()["board"]["project_id"] == project["id"]

    r = client.patch("/api/plugins/kanban/boards/widget", json={"project_id": ""})
    assert r.status_code == 200
    assert r.json()["board"]["project_id"] is None


def test_boards_list_surfaces_project(client, project):
    client.post(
        "/api/plugins/kanban/boards",
        json={"slug": "widget", "name": "Widget", "project_id": project["id"]},
    )
    widget = next(b for b in client.get("/api/plugins/kanban/boards").json()["boards"] if b["slug"] == "widget")
    assert widget["project_id"] == project["id"]
    assert widget["project_name"] == "Widget"


def test_task_on_scoped_board_inherits_project(client, project):
    client.post(
        "/api/plugins/kanban/boards",
        json={"slug": "widget", "name": "Widget", "project_id": project["id"]},
    )
    r = client.post("/api/plugins/kanban/tasks?board=widget", json={"title": "do the thing"})
    assert r.status_code == 200, r.text
    task_id = r.json()["task"]["id"]

    conn = kbc.connect(board="widget")
    try:
        assert kb.get_task(conn, task_id).project_id == project["id"]
    finally:
        conn.close()


def test_pathless_worktree_task_with_project_is_accepted(client, project):
    r = client.post(
        "/api/plugins/kanban/tasks",
        json={"title": "project anchors it", "workspace_kind": "worktree", "project_id": project["id"]},
    )
    assert r.status_code == 200, r.text
    assert r.json()["task"]["workspace_path"].startswith(project["primary_path"])


def test_blank_path_worktree_task_with_project_is_accepted(client, project):
    r = client.post(
        "/api/plugins/kanban/tasks",
        json={"title": "blank path", "workspace_kind": "worktree", "project_id": project["id"],
              "workspace_path": "  "},
    )
    assert r.status_code == 200, r.text
    assert r.json()["task"]["workspace_path"].startswith(project["primary_path"])


def test_pathless_worktree_task_on_scoped_board_is_accepted(client, project):
    client.post(
        "/api/plugins/kanban/boards",
        json={"slug": "widget", "name": "Widget", "project_id": project["id"]},
    )
    r = client.post(
        "/api/plugins/kanban/tasks?board=widget",
        json={"title": "board project anchors it", "workspace_kind": "worktree"},
    )
    assert r.status_code == 200, r.text


def test_pathless_worktree_task_with_unknown_project_is_422(client):
    r = client.post(
        "/api/plugins/kanban/tasks",
        json={"title": "dangling project", "workspace_kind": "worktree", "project_id": "p_nope"},
    )
    assert r.status_code == 422, r.text


@pytest.fixture
def other_agent_project(kanban_home, tmp_path):
    """A project that lives only in a second agent's (``research``) projects.db."""
    agent_home = kanban_home / "profiles" / "research"
    agent_home.mkdir(parents=True)
    (agent_home / "config.yaml").write_text("{}\n")
    repo = tmp_path / "grant-repo"
    repo.mkdir()
    with pdb.connect_closing(db_path=agent_home / "projects.db") as conn:
        pid = pdb.create_project(conn, name="Grant proposal", primary_path=str(repo))
    return {"id": pid, "primary_path": str(repo)}


def test_board_scoped_to_another_agents_project_keeps_it_for_tasks(client, other_agent_project):
    """The picker offers every agent's projects; a board bound to one resolves it in THAT agent,
    so a task added while the default agent is active keeps the project link."""
    listed = client.get("/api/plugins/kanban/projects?all_agents=1").json()["projects"]
    assert {"id": other_agent_project["id"], "name": "Grant proposal", "profile": "research"} in listed

    r = client.post("/api/plugins/kanban/boards", json={
        "slug": "grant", "name": "Grant", "project_id": other_agent_project["id"], "project_profile": "research"})
    assert r.status_code == 200, r.text
    assert r.json()["board"]["project_name"] == "Grant proposal"
    listed_board = next(b for b in client.get("/api/plugins/kanban/boards").json()["boards"] if b["slug"] == "grant")
    assert listed_board["project_name"] == "Grant proposal"

    task_id = client.post("/api/plugins/kanban/tasks?board=grant", json={"title": "draft budget"}).json()["task"]["id"]
    conn = kbc.connect(board="grant")
    try:
        task = kb.get_task(conn, task_id)
    finally:
        conn.close()
    assert task.project_id == other_agent_project["id"]
    assert task.workspace_kind == "worktree"
    assert task.workspace_path.startswith(other_agent_project["primary_path"])


def test_idempotent_retry_after_board_project_owner_vanished_is_400(client, other_agent_project, kanban_home):
    """create_task resolves the board's project before its idempotency lookup, so a retry on a
    board whose owning agent no longer has the project is refused, not answered from the key."""
    client.post("/api/plugins/kanban/boards", json={
        "slug": "grant", "name": "Grant", "project_id": other_agent_project["id"], "project_profile": "research"})
    body = {"title": "draft budget", "idempotency_key": "k-owner"}
    assert client.post("/api/plugins/kanban/tasks?board=grant", json=body).status_code == 200
    (kanban_home / "profiles" / "research" / "projects.db").unlink()
    r = client.post("/api/plugins/kanban/tasks?board=grant", json=body)
    assert r.status_code == 400, r.text


def test_repointing_a_board_without_an_owner_drops_the_old_owner(client, project, other_agent_project):
    """A legacy client sets a project with no owner: it resolves in the requesting agent again."""
    client.post("/api/plugins/kanban/boards", json={
        "slug": "grant", "project_id": other_agent_project["id"], "project_profile": "research"})
    r = client.patch("/api/plugins/kanban/boards/grant", json={"project_id": project["id"]})
    assert r.status_code == 200, r.text
    assert r.json()["board"]["project_profile"] is None
    assert r.json()["board"]["project_name"] == "Widget"
