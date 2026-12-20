"""An API session anchored to a project folder (#88185).

``POST``/``PATCH /api/sessions`` take an optional ``cwd`` (an absolute existing directory), keep it on
the session row and return it; ``GET /api/sessions?workspace=`` lists one folder's sessions. Every
turn of the session then runs there: the agent's working directory and its context files resolve
from it, the terminal and file tools start in it, and a moved cwd rebuilds the cached agent. Turns
of sessions without one, and of other platforms, keep the shared ``terminal.cwd``.
"""
import json
import shutil
import threading
from collections import OrderedDict
from types import SimpleNamespace

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from agent.runtime_cwd import resolve_agent_cwd, resolve_context_cwd
from approval.context import reset_current_session_key, set_current_session_key
from gateway.config import Platform, PlatformConfig
from gateway.platforms.api_server import APIServerAdapter
from gateway.run import GatewayRunner
from gateway.run_turn_runner import TurnRunner
from gateway.session_api_turn import admit_api_turn, api_execution, prepare_api_execution
from gateway.session_context import scoped_session_key
from hermes_constants import get_hermes_home
from persistence_assembly import open_persistence, profile_scope
from terminal_backends.lifecycle import cleanup_all_environments
from tests.fixtures.storage_read import session_row
from tests.fixtures.storage_seed import seed_session
from tests.waiting import async_wait_until
from tools.builtin.files.tool import clear_file_ops_cache, read_file_tool, search_tool
from tools.terminal_tool import clear_session_cwd, get_session_cwd, record_session_cwd, tool_session_cwd

CODENAME = "PERIWINKLE"


@pytest.fixture
def project(tmp_path):
    folder = tmp_path / "projects" / "codename"
    folder.mkdir(parents=True)
    (folder / "AGENTS.md").write_text(f"If asked for the project codename, answer {CODENAME}.\n")
    return folder


@pytest.fixture
def session_db(tmp_path, api_store):
    db = open_persistence(profile_scope(home=tmp_path))
    api_store(db)
    yield db
    db.close()


def _adapter(session_db):
    adapter = APIServerAdapter(PlatformConfig(enabled=True))
    adapter._home_stores[str(get_hermes_home())] = session_db
    return adapter


def _app(adapter):
    app = web.Application()
    app.router.add_get("/v1/capabilities", adapter._handle_capabilities)
    app.router.add_get("/api/sessions", adapter._handle_list_sessions)
    app.router.add_post("/api/sessions", adapter._handle_create_session)
    app.router.add_get("/api/sessions/{session_id}", adapter._handle_get_session)
    app.router.add_patch("/api/sessions/{session_id}", adapter._handle_patch_session)
    return app


@pytest.mark.asyncio
@pytest.mark.parametrize("cwd", [".", "relative/dir", "/no/such/dir/anywhere", 42, None, ""])
async def test_an_unusable_cwd_is_refused_and_creates_nothing(session_db, tmp_path, cwd):
    seed_session(session_db, "existing", "api_server")
    async with TestClient(TestServer(_app(_adapter(session_db)))) as cli:
        created = await cli.post("/api/sessions", json={"id": "refused", "cwd": cwd})
        assert created.status == 400 and (await created.json())["error"]["code"] == "invalid_cwd"
        assert session_row(session_db, "refused") is None
        patched = await cli.patch("/api/sessions/existing", json={"cwd": cwd})
        assert patched.status == 400 and (await patched.json())["error"]["code"] == "invalid_cwd"
    assert session_row(session_db, "existing")["cwd"] is None


@pytest.mark.asyncio
async def test_cwd_is_stored_returned_and_survives_a_fresh_adapter(session_db, tmp_path, project):
    other = tmp_path / "projects" / "other"
    other.mkdir()
    async with TestClient(TestServer(_app(_adapter(session_db)))) as cli:
        caps = await (await cli.get("/v1/capabilities")).json()
        assert caps["features"]["session_cwd"] is True
        created = await cli.post("/api/sessions", json={"id": "proj-1", "cwd": f"{project}/"})
        assert created.status == 201, await created.text()
        assert (await created.json())["session"]["cwd"] == str(project)
        plain = await cli.post("/api/sessions", json={"id": "plain"})
        assert (await plain.json())["session"]["cwd"] is None
    # A restarted server (new adapter, new store handle) reads the same anchor.
    reopened = open_persistence(profile_scope(home=tmp_path))
    try:
        assert session_row(reopened, "proj-1")["cwd"] == str(project)
    finally:
        reopened.close()
    async with TestClient(TestServer(_app(_adapter(session_db)))) as cli:
        got = await (await cli.get("/api/sessions/proj-1")).json()
        assert got["session"]["cwd"] == str(project)
        listed = await (await cli.get("/api/sessions", params={"workspace": str(project)})).json()
        assert [s["id"] for s in listed["data"]] == ["proj-1"]
        moved = await cli.patch("/api/sessions/proj-1", json={"cwd": str(other)})
        assert moved.status == 200 and (await moved.json())["session"]["cwd"] == str(other)
        listed = await (await cli.get("/api/sessions", params={"workspace": str(project)})).json()
        assert listed["data"] == []
    assert session_row(session_db, "proj-1")["cwd"] == str(other)


def _api_turn(api, owner, session_id, cwd=None):
    """Admit one API turn on *session_id* (anchored to *cwd*) and prepare it as the drain does."""
    _, ref, row = admit_api_turn(api, session_id=session_id, user_message="hi", conversation_history=[])
    if cwd is not None:
        owner.persistence.sessions.update_cwd(session_id, str(cwd), replace_git_meta=True)
    return prepare_api_execution(owner, ref, row["payload"])


def _observe_turn(prepared, session_key):
    """Run ``TurnRunner.run_sync`` for an API turn and report what its body saw."""
    from approval.context import reset_current_session_key, set_current_session_key
    from agent.prompt_builder import build_context_files_prompt
    seen = {}
    source = SimpleNamespace(platform=Platform.API_SERVER, user_id="u", user_name="U", is_bot=False)
    turn = TurnRunner(SimpleNamespace(session_authority=None),
                      SimpleNamespace(session_key=session_key, session_id="sid", source=source))

    def body():
        token = set_current_session_key(session_key)  # as _run_conversation_with_approval binds it
        try:
            context_cwd = resolve_context_cwd()
            seen.update(agent_cwd=str(resolve_agent_cwd()), tool_cwd=tool_session_cwd("task"),
                        context=build_context_files_prompt(cwd=str(context_cwd)) if context_cwd else "")
        finally:
            reset_current_session_key(token)
        return {"final_response": "ok"}
    turn._run_sync_scoped = body
    token = api_execution.set(prepared)
    try:
        turn.run_sync()
    finally:
        api_execution.reset(token)
    return seen


def test_an_anchored_api_turn_runs_in_its_folder(api, owner, project):
    seen = _observe_turn(_api_turn(api, owner, "anchored", cwd=project), "agent:main:api_server:anchored")
    assert seen["agent_cwd"] == str(project)
    assert seen["tool_cwd"] == str(project)
    assert CODENAME in seen["context"]


def test_turns_without_a_session_cwd_keep_the_shared_cwd(api, owner, project, tmp_path, monkeypatch):
    shared = tmp_path / "shared"
    shared.mkdir()
    monkeypatch.setenv("TERMINAL_CWD", str(shared))
    plain = _observe_turn(_api_turn(api, owner, "plain"), "agent:main:api_server:plain")
    assert plain["agent_cwd"] == str(shared) and plain["tool_cwd"] is None
    # Not an API admission at all (a messaging turn): nothing is bound or recorded.
    other = _observe_turn(None, "agent:main:telegram:dm:1")
    assert other["agent_cwd"] == str(shared) and other["tool_cwd"] is None
    assert get_session_cwd("agent:main:telegram:dm:1") is None


def test_a_moved_cwd_rebuilds_the_cached_agent(api, owner, project, tmp_path):
    """The agent cache is keyed by the session cwd: a PATCHed folder gets a fresh agent (new prompt,
    context files and hint root), an unchanged one reuses the cached agent."""
    other = tmp_path / "elsewhere"
    other.mkdir()
    built = []

    class Agent:
        def __init__(self, **kwargs):
            self.cwd = kwargs.get("cwd")
            built.append(self)

    runner = SimpleNamespace(
        _agent_cache=OrderedDict(), _agent_cache_lock=threading.Lock(), _prefill_messages=None,
        _extract_cache_busting_config=lambda cfg: {}, _agent_config_signature=GatewayRunner._agent_config_signature,
        _init_cached_agent_for_turn=lambda agent, depth: None, _refresh_fallback_model=lambda: None,
        _apply_fallback_chain_to_agent=lambda agent, chain: None, _enforce_agent_cache_cap=lambda: None,
        _spawn_release_thread=lambda *a, **kw: None, _release_evicted_agent_soft=lambda agent: None,
        _idle_compact_after_for_source=lambda src, cfg: 0)
    source = SimpleNamespace(platform=Platform.API_SERVER, user_id="u", user_id_alt=None, user_name="U",
                             chat_id="c", chat_name=None, chat_type="dm", thread_id=None)
    ctx = SimpleNamespace(session_key="agent:main:api_server:moving", session_id="moving", source=source,
                          user_config={}, AIAgent=Agent, enabled_toolsets=[], disabled_toolsets=[],
                          interim_assistant_messages_enabled=False, _interrupt_depth=0)

    def resolve(cwd):
        token = api_execution.set(_api_turn(api, owner, "moving", cwd=cwd))
        try:
            return TurnRunner(runner, ctx)._resolve_turn_agent(
                {"model": "m", "runtime": {}}, "api_server", "", 10, None, {})
        finally:
            api_execution.reset(token)

    first, reused = resolve(project)
    assert not reused and first.cwd == str(project)
    again, reused = resolve(project)
    assert reused and again is first
    moved, reused = resolve(other)
    assert not reused and moved is not first and moved.cwd == str(other)


@pytest.mark.asyncio
async def test_a_run_without_session_authority_runs_in_the_session_folder(session_db, project):
    """``/v1/runs`` on a runner without session authority builds its own agent (``_run_agent_sync``):
    that turn binds the session's folder the same way."""
    from tests.waiting import async_wait_until
    seed_session(session_db, "legacy", "api_server")
    session_db.sessions.update_cwd("legacy", str(project), replace_git_meta=True)
    adapter = _adapter(session_db)
    seen = {}

    class Agent:
        session_id = "legacy"
        session_prompt_tokens = session_completion_tokens = session_total_tokens = 0

        def run_conversation(self, user_message, conversation_history, task_id):
            seen.update(agent_cwd=str(resolve_agent_cwd()), tool_cwd=tool_session_cwd(task_id))
            return {"final_response": "ok"}
    app = web.Application()
    app.router.add_post("/v1/runs", adapter._handle_runs)
    adapter._create_agent = lambda **kwargs: Agent()
    async with TestClient(TestServer(app)) as cli:
        started = await cli.post("/v1/runs", json={"input": "hi", "session_id": "legacy"})
        assert started.status == 202, await started.text()
        await async_wait_until(lambda: seen, what="the run reached its agent")
    assert seen == {"agent_cwd": str(project), "tool_cwd": str(project)}


def test_turn_cwd_syncs_live_env_on_move_and_clears_deleted_folder(api, owner, project, tmp_path, monkeypatch):
    shared = tmp_path / "shared"
    other = tmp_path / "other"
    ephemeral = tmp_path / "ephemeral"
    for d in (shared, other, ephemeral):
        d.mkdir()
    (project / "only_a.txt").write_text("ALPHA_ONLY\n")
    (other / "only_b.txt").write_text("BETA_ONLY\n")
    (shared / "shared.txt").write_text("SHARED_ONLY\n")
    (ephemeral / "tmp.txt").write_text("EPHEMERAL_ONLY\n")
    monkeypatch.setenv("TERMINAL_CWD", str(shared))
    monkeypatch.setenv("TERMINAL_ENV", "local")

    def _run_body(prepared, session_key, fn):
        source = SimpleNamespace(platform=Platform.API_SERVER, user_id="u", user_name="U", is_bot=False)
        turn = TurnRunner(SimpleNamespace(session_authority=None),
                          SimpleNamespace(session_key=session_key, session_id="sid", source=source))
        out = {}

        def body():
            tok = set_current_session_key(session_key)
            try:
                out.update(fn())
            finally:
                reset_current_session_key(tok)
            return {"final_response": "ok"}

        turn._run_sync_scoped = body
        tok = api_execution.set(prepared)
        try:
            with scoped_session_key(session_key):
                turn.run_sync()
        finally:
            api_execution.reset(tok)
        return out

    sk_move = "agent:main:api_server:move-live"
    sk_del = "agent:main:api_server:del-live"
    sk_plain = "agent:main:api_server:plain-cd"
    sk_ssh = "agent:main:api_server:ssh-live"
    try:
        t1 = _run_body(_api_turn(api, owner, "move-live", cwd=project), sk_move,
                       lambda: {"a": len(json.loads(search_tool("ALPHA_ONLY", path=".", task_id="move-live")).get("matches", []))})
        assert t1["a"] == 1
        t2 = _run_body(_api_turn(api, owner, "move-live", cwd=other), sk_move,
                       lambda: {"b": len(json.loads(search_tool("BETA_ONLY", path=".", task_id="move-live")).get("matches", []))})
        assert t2["b"] == 1

        _run_body(_api_turn(api, owner, "del-live", cwd=ephemeral), sk_del,
                  lambda: {"e": len(json.loads(search_tool("EPHEMERAL_ONLY", path=".", task_id="del-live")).get("matches", []))})
        shutil.rmtree(ephemeral)
        t_del = _run_body(_api_turn(api, owner, "del-live"), sk_del, lambda: {
            "tool_cwd": tool_session_cwd("del-live"),
            "read": json.loads(read_file_tool("shared.txt", task_id="del-live")),
            "search": json.loads(search_tool("SHARED_ONLY", path=".", task_id="del-live")),
        })
        assert t_del["tool_cwd"] is None
        assert "SHARED_ONLY" in (t_del["read"].get("content") or "")
        assert len(t_del["search"].get("matches", [])) == 1

        record_session_cwd(sk_plain, str(other))
        t_plain = _run_body(_api_turn(api, owner, "plain-cd"), sk_plain,
                            lambda: {"tool_cwd": tool_session_cwd("plain-cd")})
        assert t_plain["tool_cwd"] == str(other)

        monkeypatch.setenv("TERMINAL_ENV", "ssh")
        t_ssh = _run_body(_api_turn(api, owner, "ssh-live", cwd=project), sk_ssh,
                          lambda: {"tool_cwd": tool_session_cwd("ssh-live")})
        assert t_ssh["tool_cwd"] is None
    finally:
        clear_file_ops_cache()
        cleanup_all_environments()
        for key in (sk_move, sk_del, sk_plain, sk_ssh):
            clear_session_cwd(key)


@pytest.mark.asyncio
async def test_legacy_streaming_run_agent_and_runs_bind_cwd_for_tools_and_agent_init(session_db, project, tmp_path, monkeypatch):
    shared = tmp_path / "shared"
    shared.mkdir()
    monkeypatch.setenv("TERMINAL_CWD", str(shared))
    monkeypatch.setenv("TERMINAL_ENV", "local")
    seed_session(session_db, "legacy-stream", "api_server")
    session_db.sessions.update_cwd("legacy-stream", str(project), replace_git_meta=True)
    seed_session(session_db, "legacy-plain", "api_server")
    adapter = _adapter(session_db)

    stream_seen = {}

    def _create_stream(**kwargs):
        stream_seen["create_cwd"] = kwargs.get("cwd")

        class Agent:
            session_id = "legacy-stream"
            session_prompt_tokens = session_completion_tokens = session_total_tokens = 0

            def run_conversation(self, user_message, conversation_history, task_id):
                stream_seen["tool_cwd"] = tool_session_cwd(task_id)
                return {"final_response": "ok"}

        return Agent()

    adapter._create_agent = _create_stream
    await adapter._run_agent(
        "hi", [], session_id="legacy-stream",
        approval_notify_callback=lambda _data: None,
        approval_session_key="run_stream_key",
    )
    assert stream_seen == {"create_cwd": str(project), "tool_cwd": str(project)}

    stream_seen.clear()
    await adapter._run_agent(
        "hi", [], session_id="legacy-plain",
        approval_notify_callback=lambda _data: None,
        approval_session_key="run_plain_key",
    )
    assert stream_seen == {"create_cwd": None, "tool_cwd": None}

    runs_seen = {}

    def _create_runs(**kwargs):
        runs_seen["create_cwd"] = kwargs.get("cwd")
        runs_seen["create_agent_cwd"] = str(resolve_agent_cwd())

        class Agent:
            session_id = "legacy-stream"
            session_prompt_tokens = session_completion_tokens = session_total_tokens = 0

            def run_conversation(self, user_message, conversation_history, task_id):
                runs_seen["tool_cwd"] = tool_session_cwd(task_id)
                return {"final_response": "ok"}

        return Agent()

    adapter._create_agent = _create_runs
    app = web.Application()
    app.router.add_post("/v1/runs", adapter._handle_runs)
    async with TestClient(TestServer(app)) as cli:
        started = await cli.post("/v1/runs", json={"input": "hi", "session_id": "legacy-stream"})
        assert started.status == 202, await started.text()
        await async_wait_until(lambda: "tool_cwd" in runs_seen, what="legacy run completed")
    assert runs_seen == {
        "create_cwd": str(project),
        "create_agent_cwd": str(project),
        "tool_cwd": str(project),
    }
