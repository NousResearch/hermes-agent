"""Plugin tool handlers and tool hooks get a ``conversation_id`` that compaction keeps (as does an older build's
compression-rotation lineage) and a
delegated child shares with its delegator; ``session_id`` stays the physical segment id."""
import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from agent.prompt_cache_scope import conversation_id
from agent.runtime_session_store import RuntimeSessionStore
from persistence_assembly import open_persistence, profile_scope
from run_agent import AIAgent
from tests.fixtures.storage_seed import seed_session

PLUGIN = '''
import json
events = []
def record(kind, kw):
    events.append((kind, kw["session_id"], kw.get("conversation_id")))
def handle(args, **kw):
    record("handler", kw)
    return json.dumps({"ok": True})
# No **kwargs: a new payload field must not knock a narrow middleware out of the chain.
def narrow_request(tool_name, args, session_id):
    record("tool_request", {"session_id": session_id})
def narrow_execution(args, next_call, session_id):
    record("tool_execution", {"session_id": session_id})
    return next_call(args)
def register(ctx):
    ctx.register_tool(name="conv_probe", toolset="conv_probe", handler=handle, schema={
        "name": "conv_probe", "description": "probe", "parameters": {"type": "object", "properties": {}}})
    ctx.register_hook("pre_tool_call", lambda **kw: record("pre_tool_call", kw))
    ctx.register_hook("post_tool_call", lambda **kw: record("post_tool_call", kw))
    ctx.register_middleware("tool_request", narrow_request)
    ctx.register_middleware("tool_execution", narrow_execution)
'''
_GETS_CONVERSATION_ID = {"handler", "pre_tool_call", "post_tool_call"}  # the narrow middleware doesn't ask


@pytest.fixture
def probe(tmp_path, monkeypatch):
    from hermes_cli import plugins
    from tools.registry import registry

    home = tmp_path / "home"
    plugin = home / "plugins" / "conv_probe"
    plugin.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    (home / "config.yaml").write_text("plugins:\n  enabled: [conv_probe]\n")
    (plugin / "plugin.yaml").write_text("name: conv_probe\nversion: '0.1.0'\n")
    (plugin / "__init__.py").write_text(PLUGIN)
    manager = plugins.PluginManager()
    monkeypatch.setattr(plugins, "get_plugin_manager", lambda: manager)
    manager.discover_and_load()
    yield manager._hooks["pre_tool_call"][0].__globals__["events"]
    registry.deregister("conv_probe")


def _agent(db, **kw):
    return AIAgent(api_key="k", base_url="https://example.invalid/v1", model="fixture/model", quiet_mode=True,
                   session_db=db, persistence=db, enabled_toolsets=["conv_probe"], skip_context_files=True, skip_memory=True, **kw)


def _call(agent, path):
    call = SimpleNamespace(id=f"call-{len(agent.session_id)}", type="function",
                           function=SimpleNamespace(name="conv_probe", arguments="{}"))
    getattr(agent, f"_execute_tool_calls_{path}")(SimpleNamespace(content="", tool_calls=[call]), [], "task")


@pytest.mark.parametrize("path,source", [("sequential", "cli"), ("concurrent", "tool")])
def test_conversation_id_survives_compaction(path, source, tmp_path, probe):
    db = open_persistence(profile_scope(home=tmp_path))
    agent = _agent(db)
    try:
        root = agent.session_id
        seed_session(db, root, source)
        _call(agent, path)
        # Only the summary model is stubbed; the in-place commit is the real runtime's.
        compressor = MagicMock(compression_count=1, last_prompt_tokens=0, last_completion_tokens=0,
                               _last_summary_error=None, _last_compress_aborted=False)
        compressor.compress.return_value = [{"role": "user", "content": "[CONTEXT COMPACTION] summary"}]
        agent.context_compressor, agent._compression_feasibility_checked = compressor, True
        agent._compress_context([{"role": "user", "content": "history " * 200}], "sys", approx_tokens=10000)
        assert agent.session_id == root
        _call(agent, path)
        assert {sid for _, sid, _ in probe} == {root}
        assert sorted({kind for kind, _, _ in probe}) == [
            "handler", "post_tool_call", "pre_tool_call", "tool_execution", "tool_request"]
        assert {cid for kind, _, cid in probe if kind in _GETS_CONVERSATION_ID} == {root}
        # A segment an older build rotated into keeps the root's conversation; a managed worker reads the
        # same rows through its RuntimeSessionStore and must agree. (``tool``: an old rotation copied a
        # ``--source tool`` run's source, which the lineage walk reads as a fork.)
        db.sessions.end(root, "compression")
        seed_session(db, f"{root}-seg2", source, parent_session_id=root)
        scope = dict(epoch=db.runtime.begin_epoch(instance_id="fixture"), execution_id="w",
                     session_id=f"{root}-seg2", generation=0)
        db.worker_executions.register(**scope, kind="compute", adoption_secret="secret")
        store = RuntimeSessionStore(lambda method, **p: db.worker_executions.persist_operation(**p), scope,
                                    tmp_path / "outbox")
        try:
            assert conversation_id(SimpleNamespace(session_id=f"{root}-seg2", _session_db=store)) == root
        finally:
            store.close()
        assert conversation_id(SimpleNamespace(session_id=f"{root}-seg2", _session_db=db, persistence=db)) == root
        # A tool-source fork of another source's compacted session is its own conversation.
        seed_session(db, "cli-parent", "cli", end_reason="compression")
        seed_session(db, "tool-fork", "tool", parent_session_id="cli-parent")
        assert conversation_id(SimpleNamespace(session_id="tool-fork", _session_db=db, persistence=db)) == "tool-fork"
    finally:
        agent.close()
        db.close()


def test_delegated_child_reports_its_delegators_conversation(tmp_path, probe, monkeypatch):
    from agent.subagents import spawn as delegate_tool
    import agent.subagents.config as delegate_config

    monkeypatch.setattr("agent.subagents.config._load_config", dict)
    monkeypatch.setattr(delegate_config, "_load_config", dict)
    parent = _agent(None, session_id="parent-root")
    child = delegate_tool._build_child_agent(task_index=0, goal="goal", context=None, toolsets=["conv_probe"],
                                             model=None, max_iterations=2, task_count=1, parent_agent=parent)
    try:
        _call(child, "sequential")
        assert child.session_id != "parent-root"
        assert [(sid, cid) for kind, sid, cid in probe if kind in _GETS_CONVERSATION_ID] == [
            (child.session_id, "parent-root")] * 3
    finally:
        child.close()
        parent.close()


def test_lineage_walks_leave_a_running_loop_and_a_failed_rotation_walk_is_retried():
    """A Relay tool callback runs on an event loop, where WorkerRPC refuses a synchronous read
    (#139029): the walks run off it. A rotation walk that fails is not memoized as the answer."""
    class Store:
        def __init__(self):
            self.threads, self.busy = [], True

        def _note(self):
            try:
                asyncio.get_running_loop()
                self.threads.append("loop")
            except RuntimeError:
                self.threads.append("off-loop")

        def get_compression_lineage(self, sid):
            self._note()
            return [sid]

        def get_tool_rotation_root(self, sid):
            self._note()
            if self.busy:
                self.busy = False
                raise OSError("store busy")
            return "tool-root"

    agent = SimpleNamespace(session_id="tool-seg-2", _session_db=Store())

    async def from_a_callback():
        return conversation_id(agent), conversation_id(agent)

    assert asyncio.run(from_a_callback()) == ("tool-seg-2", "tool-root")
    assert set(agent._session_db.threads) == {"off-loop"}
