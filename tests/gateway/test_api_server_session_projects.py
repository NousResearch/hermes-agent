"""API server sessions filed in a project (``sessions.project_id``) and runs in the project folder.

``POST /api/sessions`` files a session in a project (by id or slug) with the project folder as its
``cwd`` in the creating write; every session payload carries ``project_id`` and the ``project``
object; ``GET /api/sessions?project_id=`` lists one project's filed sessions; ``/v1/runs`` runs a
session's turn in its stored folder, so terminal/file tools and context discovery start there.
Refs #147635.
"""

import json
import os
from types import SimpleNamespace

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.config import PlatformConfig
from gateway.platforms.api_server import APIServerAdapter
from hermes_cli import projects_db as pdb
from hermes_constants import get_hermes_home
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_read import session_row
from tests.fixtures.storage_seed import seed_messages
from tests.waiting import async_wait_until


@pytest.fixture
def store(tmp_path, api_store):
    db = open_persistence(profile_scope(home=tmp_path))
    api_store(db)
    yield db
    db.close()


@pytest.fixture
def adapter(store, monkeypatch):
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.delenv("TERMINAL_CWD", raising=False)
    adapter = APIServerAdapter(PlatformConfig(enabled=True))
    adapter._home_stores[str(get_hermes_home())] = store
    yield adapter
    adapter._response_store.close()
    adapter._run_idempotency_store.close()


def _create_project(home, name, slug, folder, **extra):
    folder.mkdir(exist_ok=True)
    with pdb.connect_closing(home / "projects.db") as conn:
        return pdb.get_project(conn, pdb.create_project(conn, name=name, slug=slug, folders=[str(folder)], **extra))


@pytest.fixture
def project(tmp_path):
    (tmp_path / "otto-repo").mkdir()
    (tmp_path / "otto-repo" / "AGENTS.md").write_text("project rules\n", encoding="utf-8")
    return _create_project(tmp_path, "Otto", "otto", tmp_path / "otto-repo", icon="sparkles", color="#ff8800",
                           board_slug="otto")


def _app(adapter):
    app = web.Application()
    app.router.add_get("/v1/capabilities", adapter._handle_capabilities)
    app.router.add_get("/api/sessions", adapter._handle_list_sessions)
    app.router.add_post("/api/sessions", adapter._handle_create_session)
    app.router.add_get("/api/sessions/{session_id}", adapter._handle_get_session)
    app.router.add_patch("/api/sessions/{session_id}", adapter._handle_patch_session)
    app.router.add_post("/api/sessions/{session_id}/fork", adapter._handle_fork_session)
    app.router.add_post("/v1/runs", adapter._handle_runs)
    app.router.add_get("/v1/runs/{run_id}", adapter._handle_get_run)
    return app


def _expected_ref(project) -> dict:
    return {"id": project.id, "slug": "otto", "name": "Otto", "icon": "sparkles", "color": "#ff8800",
            "folder": project.primary_path, "board_slug": "otto"}


@pytest.mark.asyncio
async def test_capabilities_advertise_session_projects(adapter):
    async with TestClient(TestServer(_app(adapter))) as cli:
        data = await (await cli.get("/v1/capabilities")).json()
    assert data["features"]["session_projects"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["project_id", "project"])
async def test_create_files_the_session_in_the_project_and_its_folder(adapter, store, project, field):
    ref = project.id if field == "project_id" else project.slug
    async with TestClient(TestServer(_app(adapter))) as cli:
        resp = await cli.post("/api/sessions", json={"id": "s-proj", "title": "Hi", field: ref})
        assert resp.status == 201, await resp.text()
        session = (await resp.json())["session"]
    assert session["project_id"] == project.id
    assert session["project"] == _expected_ref(project)
    row = session_row(store, "s-proj")
    assert (row["project_id"], row["cwd"], row["title"]) == (project.id, project.primary_path, "Hi")


@pytest.mark.asyncio
async def test_create_records_the_project_folder_git_identity(adapter, store, project, monkeypatch):
    from tui_gateway import git_probe
    monkeypatch.setattr(git_probe, "branch", lambda cwd: "main" if cwd == project.primary_path else "")
    monkeypatch.setattr(git_probe, "common_repo_root", lambda cwd: cwd if cwd == project.primary_path else "")
    async with TestClient(TestServer(_app(adapter))) as cli:
        assert (await cli.post("/api/sessions", json={"id": "s-git", "project_id": project.id})).status == 201
    row = session_row(store, "s-git")
    assert (row["git_branch"], row["git_repo_root"]) == ("main", project.primary_path)


@pytest.mark.asyncio
@pytest.mark.parametrize("body", [{"project_id": "p_missing"}, {"project": "nope"}, {"project_id": ""}, {"project_id": 7}])
async def test_create_refuses_an_unknown_project_without_writing_a_row(adapter, store, project, body):
    async with TestClient(TestServer(_app(adapter))) as cli:
        resp = await cli.post("/api/sessions", json={"id": "s-bad", **body})
        payload = await resp.json()
    assert resp.status == 400 and payload["error"]["code"] == "invalid_project"
    assert session_row(store, "s-bad") is None


@pytest.mark.asyncio
async def test_create_refuses_an_archived_project_and_contradicting_refs(adapter, store, project, tmp_path):
    other = _create_project(tmp_path, "Other", "other", tmp_path / "other")
    with pdb.connect_closing(tmp_path / "projects.db") as conn:
        pdb.archive_project(conn, other.id)
    _create_project(tmp_path, "Third", "third", tmp_path / "third")
    async with TestClient(TestServer(_app(adapter))) as cli:
        archived = await cli.post("/api/sessions", json={"id": "s-arch", "project_id": other.id})
        contradicting = await cli.post("/api/sessions", json={"id": "s-x", "project_id": project.id, "project": "third"})
    assert (archived.status, contradicting.status) == (400, 400)
    assert session_row(store, "s-arch") is None and session_row(store, "s-x") is None


@pytest.mark.asyncio
async def test_unfiled_session_has_no_project(adapter):
    async with TestClient(TestServer(_app(adapter))) as cli:
        session = (await (await cli.post("/api/sessions", json={"id": "s-plain"})).json())["session"]
        fetched = (await (await cli.get("/api/sessions/s-plain")).json())["session"]
    assert session["project"] is None and fetched["project"] is None
    assert fetched["project_id"] is None


@pytest.mark.asyncio
async def test_get_list_patch_and_fork_carry_the_project(adapter, store, project):
    async with TestClient(TestServer(_app(adapter))) as cli:
        await cli.post("/api/sessions", json={"id": "s-filed", "project_id": project.id, "title": "Source"})
        seed_messages(store, "s-filed", {"role": "user", "content": "hello"})
        fetched = (await (await cli.get("/api/sessions/s-filed")).json())["session"]
        listed = (await (await cli.get("/api/sessions")).json())["data"]
        patched = (await (await cli.patch("/api/sessions/s-filed", json={"pinned": True})).json())["session"]
        forked = await cli.post("/api/sessions/s-filed/fork", json={"id": "s-fork"})
        assert forked.status == 201, await forked.text()
        fork = (await forked.json())["session"]
    assert fetched["project"] == patched["project"] == fork["project"] == _expected_ref(project)
    assert [s["project"] for s in listed if s["id"] == "s-filed"] == [_expected_ref(project)]
    assert session_row(store, "s-fork")["project_id"] == project.id


@pytest.mark.asyncio
@pytest.mark.parametrize("by", ["id", "slug"])
async def test_list_filters_by_project(adapter, store, project, by):
    async with TestClient(TestServer(_app(adapter))) as cli:
        await cli.post("/api/sessions", json={"id": "s-in", "project_id": project.id})
        await cli.post("/api/sessions", json={"id": "s-out"})
        for sid in ("s-in", "s-out"):
            seed_messages(store, sid, {"role": "user", "content": "hello"})
        ref = project.id if by == "id" else project.slug
        filtered = (await (await cli.get(f"/api/sessions?project_id={ref}")).json())["data"]
        unknown = (await (await cli.get("/api/sessions?project_id=p_nobody")).json())["data"]
        everything = (await (await cli.get("/api/sessions")).json())["data"]
    assert [s["id"] for s in filtered] == ["s-in"]
    assert unknown == []
    assert {s["id"] for s in everything} >= {"s-in", "s-out"}


def test_project_folder_missing_on_this_host_keeps_its_path_without_git(project):
    from gateway.platforms.api_server_session_projects import project_workspace
    os.remove(os.path.join(project.primary_path, "AGENTS.md"))
    os.rmdir(project.primary_path)
    assert project_workspace(project) == {
        "project_id": project.id, "cwd": project.primary_path, "git_branch": None, "git_repo_root": None}


def _pwd_agent(seen: dict):
    """An agent whose turn runs the REAL terminal tool (``pwd``) and records where context
    discovery resolves, then answers with the terminal output."""
    class _Agent:
        session_prompt_tokens = session_completion_tokens = session_total_tokens = 0

        def run_conversation(self, user_message=None, conversation_history=None, task_id=None, **_kw):
            from agent.runtime_cwd import resolve_context_cwd
            from tools.terminal_tool import terminal_tool
            seen["context_cwd"] = str(resolve_context_cwd() or "")
            seen["pwd"] = (json.loads(terminal_tool("pwd", task_id=task_id)).get("output") or "").strip()
            return {"final_response": seen["pwd"]}
    return _Agent()


async def _finished(cli, run_id: str) -> dict:
    status: dict = {}

    async def _done() -> bool:
        status.update(await (await cli.get(f"/v1/runs/{run_id}")).json())
        return status.get("status") in {"completed", "failed", "cancelled"}
    await async_wait_until(_done, timeout=30)
    return status


@pytest.mark.asyncio
async def test_run_terminal_pwd_and_context_are_the_project_folder(adapter, project, monkeypatch):
    seen: dict = {}
    created: dict = {}

    def _create_agent(**kwargs):
        created.update(kwargs)
        return _pwd_agent(seen)
    monkeypatch.setattr(adapter, "_create_agent", _create_agent)
    async with TestClient(TestServer(_app(adapter))) as cli:
        assert (await cli.post("/api/sessions", json={"id": "s-run", "project": "otto"})).status == 201
        started = await (await cli.post("/v1/runs", json={"input": "pwd?", "session_id": "s-run"})).json()
        status = await _finished(cli, started["run_id"])
    assert status["status"] == "completed", status
    assert seen["pwd"], "the terminal tool produced no output"
    real = os.path.realpath(project.primary_path)
    assert os.path.realpath(seen["pwd"]) == real == os.path.realpath(status["output"])
    # Context discovery (AGENTS.md / CLAUDE.md / project skills) resolves in the project folder.
    assert os.path.realpath(seen["context_cwd"]) == real
    assert created["session_cwd"] == project.primary_path


@pytest.mark.asyncio
async def test_run_without_a_stored_session_keeps_the_default_cwd(adapter, monkeypatch):
    created: dict = {}

    class _Agent:
        session_prompt_tokens = session_completion_tokens = session_total_tokens = 0

        def run_conversation(self, **_kw):
            return {"final_response": "ok"}

    def _create_agent(**kwargs):
        created.update(kwargs)
        return _Agent()
    monkeypatch.setattr(adapter, "_create_agent", _create_agent)
    async with TestClient(TestServer(_app(adapter))) as cli:
        started = await (await cli.post("/v1/runs", json={"input": "hi"})).json()
        status = await _finished(cli, started["run_id"])
    assert status["status"] == "completed"
    assert created["session_cwd"] == ""


def test_canonical_api_turn_runs_in_the_session_folder(owner, tmp_path, monkeypatch):
    """The session-authority path (admitted /v1/runs turns): the prepared execution carries the
    physical session's folder into the turn's session vars and pins its terminal there."""
    from gateway import session_api_turn
    from tools import terminal_tool as tt
    folder = tmp_path / "work"
    folder.mkdir()
    owner.persistence.sessions.create_exclusive("s-canon", source="api_server", project_id="p_x", cwd=str(folder))
    owner.sessions["s-canon"] = object()  # the live handle the stubbed check_api_turn no longer restores
    monkeypatch.setattr(session_api_turn, "check_api_turn", lambda *_a: object())
    monkeypatch.setattr(session_api_turn, "api_settings", lambda *_a: {})
    try:
        prepared = session_api_turn.prepare_api_execution(owner, SimpleNamespace(session_id="s-canon"), {"text": "hi"})
        assert prepared["session_cwd"] == str(folder)
        assert tt.resolve_task_overrides("s-canon")["cwd"] == str(folder)
        token = session_api_turn.api_execution.set(prepared)
        try:
            assert session_api_turn.api_session_vars()["cwd"] == str(folder)
        finally:
            session_api_turn.api_execution.reset(token)
    finally:
        tt.clear_task_env_overrides("s-canon")


def test_pin_run_workspace_keeps_an_agent_cd_until_the_folder_changes(tmp_path):
    from gateway.platforms.api_server_session_projects import pin_run_workspace
    from tools import terminal_tool as tt
    first, second, sub = tmp_path / "a", tmp_path / "b", tmp_path / "a" / "sub"
    sub.mkdir(parents=True)
    second.mkdir()
    task = "pin-task"
    try:
        pin_run_workspace(task, str(first))
        assert tt.get_session_cwd(task) == str(first)
        tt.record_session_cwd(task, str(sub))  # the agent cd'd during the turn
        pin_run_workspace(task, str(first))  # next turn, same folder: the cd survives
        assert tt.get_session_cwd(task) == str(sub)
        pin_run_workspace(task, str(second))  # the session moved: re-anchor
        assert tt.get_session_cwd(task) == str(second)
        pin_run_workspace(task, str(tmp_path / "missing"))  # a folder gone on this host is ignored
        assert tt.get_session_cwd(task) == str(second)
    finally:
        tt.clear_task_env_overrides(task)
