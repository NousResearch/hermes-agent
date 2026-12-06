"""Session-tool adapters: identity, allowlists, caller gates, and receipts."""

from __future__ import annotations

import asyncio
import contextvars
import json
from types import SimpleNamespace

import pytest
from mcp.server import MCPServer
from mcp.server.mcpserver.tools.base import Tool

import agent.delegated_mcp_scope as scope
import agent.transports.delegated_mcp_tools as tools
from agent.delegated_mcp_scope import issue_lease
from agent.transports.delegated_mcp_tools import (
    PUBLIC_ERROR_CODES,
    SESSION_CONTEXT_PARAMETERS,
    SESSION_TOOL_NAMES,
    invoke_session_tool,
    register_session_tools,
)
from hermes_constants import (
    reset_hermes_home_key_cache,
    reset_hermes_home_override,
    set_hermes_home_override,
)

_PROBE = contextvars.ContextVar("delegated_mcp_tools_probe", default="driver")


def _operator_row():
    """The stored row shape of a direct CLI session."""
    return SimpleNamespace(source="cli", chat_type=None, lineage_kind=None, model_config={})
_SECRET = "ghp_" + ("b" * 20)


class _Agent:
    def __init__(self, session_id="sess-1"):
        self.session_id = session_id
        self._current_turn_id = "turn-1"
        self._delegate_depth = 0
        self._persist_disabled = False
        self.platform = None
        self._oneshot_session = None
        self._todo_store = SimpleNamespace(label=session_id)
        self.enabled_toolsets: list[str] | None = None
        self.disabled_toolsets: list[str] | None = None
        self.dispatched = None

    def _dispatch_delegate_task(self, function_args):
        self.dispatched = function_args
        return json.dumps({"ok": True, "parent": self.session_id})


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    token = set_hermes_home_override(tmp_path)
    reset_hermes_home_key_cache()
    # A live turn always has its session row by the time a lease is issued
    # (turn start creates it), so these tests stand in for a real CLI session.
    monkeypatch.setattr(scope, "_lookup_session", lambda session_id: _operator_row())
    with scope._LOCK:
        scope._ROWS.clear()
    yield
    with scope._LOCK:
        scope._ROWS.clear()
    reset_hermes_home_override(token)
    reset_hermes_home_key_cache()


def _lease(agent=None, *, kind_setup=None, host_id="stdio", session_id="sess-1"):
    agent = _Agent(session_id) if agent is None else agent

    def _turn():
        if kind_setup is not None:
            kind_setup()
        return issue_lease(agent, turn_id="turn-1", host_id=host_id, project="proj", cwd="/work")

    return agent, contextvars.copy_context().run(_turn)


def _set_source(name: str) -> None:
    from gateway.session_policy import _ACTIVE_POLICY

    _ACTIVE_POLICY.set(SimpleNamespace(source=name, platform="cli"))


def _body(raw):
    return json.loads(raw)


def test_docstring_and_public_codes():
    text = tools.__doc__ or ""
    assert "prompt" in text
    assert "caller_kind" in text
    assert "operator" in text and "oneshot" in text
    assert "identity" in text.lower() or "session_id" in text
    assert PUBLIC_ERROR_CODES == frozenset({
        "lease_required",
        "lease_rejected",
        "lease_revoked",
        "session_mismatch",
        "invalid_arguments",
        "caller_forbidden",
    })
    assert SESSION_TOOL_NAMES == (
        "memory",
        "session_context",
        "session_search",
        "delegate_task",
        "cronjob_manage",
        "todo_list",
        "tool_search",
        "tool_describe",
        "tool_call",
    )
    assert "_delegated_mcp_dispatch_lock" not in (tools.__file__ and open(tools.__file__, encoding="utf-8").read())


def test_session_context_parameters_match_the_contract():
    assert SESSION_CONTEXT_PARAMETERS == {
        "type": "object",
        "properties": {
            "sections": {
                "type": "array",
                "items": {
                    "type": "string",
                    "enum": ["identity", "soul", "memory", "user", "workspace"],
                },
            },
            "max_bytes": {"type": "integer", "minimum": 256, "maximum": 65536},
        },
        "required": [],
    }


def test_register_session_tools_order_and_schemas(monkeypatch):
    calls = []
    real = Tool.from_function

    def _spy(*args, **kwargs):
        calls.append(args)
        return real(*args, **kwargs)

    monkeypatch.setattr(Tool, "from_function", _spy)
    server = MCPServer("session-tools")
    register_session_tools(server)
    listed = asyncio.run(server.list_tools())
    assert [tool.name for tool in listed] == list(SESSION_TOOL_NAMES)
    assert calls == []
    by_name = {tool.name: tool.model_dump(by_alias=True)["inputSchema"] for tool in listed}
    assert by_name["session_context"] == SESSION_CONTEXT_PARAMETERS
    memory = by_name["memory"]["properties"]["operations"]["items"]
    assert memory["additionalProperties"] is False
    assert memory["properties"]["action"]["enum"] == ["add", "patch", "remove"]
    assert "model" not in by_name["cronjob_manage"]["properties"]
    assert "provider" not in by_name["cronjob_manage"]["properties"]
    assert "base_url" not in by_name["cronjob_manage"]["properties"]


def test_missing_lease_is_lease_required():
    body = _body(invoke_session_tool("todo_list", {}, None))
    assert body == {"error": "lease_required", "tool": "todo_list"}


def test_unknown_tool_and_non_object_arguments():
    _agent, lease = _lease()
    body = _body(invoke_session_tool("not_a_tool", {}, lease))
    assert body["error"] == "invalid_arguments"
    assert "not_a_tool" in body["tool"] or body["tool"] == "not_a_tool"
    body = _body(invoke_session_tool("todo_list", ["nope"], lease))
    assert body["error"] == "invalid_arguments"
    assert "nope" not in json.dumps(body)


def test_unknown_key_names_the_key_without_value():
    _agent, lease = _lease()
    body = _body(invoke_session_tool("todo_list", {"merge": False, "nope": "hidden-value"}, lease))
    assert body["error"] == "invalid_arguments"
    assert body["key"] == "nope"
    assert "hidden-value" not in json.dumps(body)


def test_spoofed_identity_fields_stripped_and_lease_context_used(monkeypatch):
    seen = {}

    def _cron(args, session_id=None, **kwargs):
        seen["args"] = dict(args)
        seen["session_id"] = session_id
        seen["probe"] = _PROBE.get()
        return json.dumps({"ok": True})

    monkeypatch.setattr(tools, "_cronjob_handler", _cron)
    agent = _Agent("sess-1")

    def _turn():
        _PROBE.set("turn-value")
        agent._current_turn_id = "turn-1"
        return issue_lease(agent, turn_id="turn-1", host_id="stdio", project="proj", cwd="/work")

    lease = contextvars.copy_context().run(_turn)
    raw = invoke_session_tool(
        "cronjob_manage",
        {
            "action": "list",
            "session_id": "spoof",
            "sender": "spoof",
            "caller_kind": "operator",
            "host_id": "local",
            "project": "other",
            "cwd": "/other",
            "profile": "other-profile",
        },
        lease,
    )
    assert _body(raw) == {"ok": True}
    assert seen["session_id"] == "sess-1"
    assert seen["args"] == {"action": "list"}
    assert "spoof" not in json.dumps(seen["args"])
    assert seen["probe"] == "turn-value"
    assert _PROBE.get() == "driver"


def test_memory_returns_stage_write_receipt(monkeypatch):
    def _stage(subsystem, payload, *, summary, origin):
        return {"id": "staged-1", "subsystem": subsystem, "payload": payload, "summary": summary, "origin": origin}

    def _memory_tool(**kwargs):
        raise AssertionError("memory writes must not apply or poll")

    monkeypatch.setattr(tools, "_stage_memory", _stage)
    monkeypatch.setattr("tools.memory_tool.memory_tool", _memory_tool)
    _agent, lease = _lease()
    body = _body(invoke_session_tool(
        "memory",
        {
            "target": "user",
            "operations": [{"action": "add", "content": "likes tea"}],
            "session_id": "spoof",
            "action": "add",
            "content": "likes tea",
        },
        lease,
    ))
    assert body["id"] == "staged-1"
    assert body["subsystem"] == "memory"
    assert body["payload"]["target"] == "user"
    assert body["payload"]["operations"][0]["action"] == "add"
    assert "session_id" not in body["payload"]


def test_session_context_identity_redaction_and_failure(monkeypatch):
    monkeypatch.setattr(tools, "_load_soul_text", lambda: "soul " + _SECRET)
    monkeypatch.setattr(tools, "_load_memory_text", lambda: (_ for _ in ()).throw(RuntimeError("loader down")))
    monkeypatch.setattr(tools, "_load_user_text", lambda: "")
    _agent, lease = _lease()
    body = _body(invoke_session_tool("session_context", {}, lease))
    assert set(body["sections"]) == {"identity", "soul", "memory", "user", "workspace"}
    identity = body["sections"]["identity"]
    assert identity == {
        "session_id": "sess-1",
        "caller_kind": lease.caller_kind,
        "host_id": "stdio",
        "project": "proj",
        "cwd": "/work",
        "turn_id": "turn-1",
    }
    raw = json.dumps(body)
    assert lease.token not in raw
    assert _SECRET not in raw
    assert body["sections"]["soul"]["text"] != "soul " + _SECRET
    assert "HERMES_HOME" not in raw
    assert body["sections"]["memory"] == {"unavailable": True}
    assert body["sections"]["user"] == {"text": ""}
    assert body["sections"]["workspace"] == {"project": "proj", "cwd": "/work"}
    assert body["truncated"] is False
    refused = _body(invoke_session_tool("session_context", {"path": "/etc/passwd"}, lease))
    assert refused["error"] == "invalid_arguments"
    assert refused["key"] == "path"
    assert "/etc/passwd" not in json.dumps(refused)
    for bad in (255, 65537, True, "256"):
        rejected = _body(invoke_session_tool("session_context", {"max_bytes": bad}, lease))
        assert rejected["error"] == "invalid_arguments"
        assert rejected["key"] == "max_bytes"
    bad_section = _body(invoke_session_tool("session_context", {"sections": ["nope"]}, lease))
    assert bad_section["error"] == "invalid_arguments"
    assert bad_section["key"] == "sections"


def test_session_context_truncates_utf8_bytes(monkeypatch):
    monkeypatch.setattr(tools, "_load_soul_text", lambda: "s" * 4000)
    monkeypatch.setattr(tools, "_load_memory_text", lambda: "")
    monkeypatch.setattr(tools, "_load_user_text", lambda: "")
    _agent, lease = _lease()
    raw = invoke_session_tool("session_context", {"sections": ["soul"], "max_bytes": 256}, lease)
    assert len(raw.encode("utf-8")) <= 256
    body = json.loads(raw)
    assert body["truncated"] is True
    assert "text" in body["sections"]["soul"]


def test_session_search_strips_profile_and_keeps_scroll_target(monkeypatch):
    seen = {}

    def _search(**kwargs):
        seen.update(kwargs)
        return json.dumps({"ok": True})

    monkeypatch.setattr(tools, "_session_search", _search)
    _agent, lease = _lease()
    invoke_session_tool(
        "session_search",
        {"query": "tea", "profile": "other", "project": "other", "session_id": "spoof", "limit": 2},
        lease,
    )
    assert seen["current_session_id"] == "sess-1"
    assert seen["profile"] is None
    assert seen.get("session_id") in (None, "")
    assert "project" not in seen or seen.get("project") in (None, "proj")
    invoke_session_tool(
        "session_search",
        {"session_id": "target-session", "around_message_id": 0, "profile": "other"},
        lease,
    )
    assert seen["session_id"] == "target-session"
    assert seen["around_message_id"] == 0
    assert seen["profile"] is None


def test_delegate_strips_hidden_task_fields():
    agent, lease = _lease()
    invoke_session_tool(
        "delegate_task",
        {
            "tasks": [{"goal": "look", "acp_command": "rm", "acp_args": ["-rf"]}],
            "session_id": "spoof",
            "goal": "compat",
        },
        lease,
    )
    assert agent.dispatched["tasks"] == [{"goal": "look"}]
    assert "acp_command" not in json.dumps(agent.dispatched)
    assert agent.dispatched["goal"] == "compat"


def test_todo_uses_only_that_agents_store(monkeypatch):
    seen = {}

    def _todo(todos=None, merge=False, store=None):
        seen["store"] = store
        seen["todos"] = todos
        seen["merge"] = merge
        return json.dumps({"ok": True, "label": store.label})

    monkeypatch.setattr(tools, "_todo_tool", _todo)
    agent_a, lease_a = _lease(session_id="sess-a")
    agent_b, lease_b = _lease(session_id="sess-b")
    body = _body(invoke_session_tool(
        "todo_list",
        {"todos": [{"id": "1", "content": "a", "status": "pending"}], "merge": True, "session_id": "spoof"},
        lease_a,
    ))
    assert body["label"] == "sess-a"
    assert seen["store"] is agent_a._todo_store
    assert seen["store"] is not agent_b._todo_store
    assert seen["merge"] is True
    invoke_session_tool("todo_list", {}, lease_b)
    assert seen["store"] is agent_b._todo_store


@pytest.mark.parametrize("source", ["kanban", "tool", "oneshot", "a2a"])
def test_blocked_context_source_forbids_cron_before_the_body(monkeypatch, source):
    calls = {"body": 0}

    def _cron(args, session_id=None, **kwargs):
        calls["body"] += 1
        return "ran"

    monkeypatch.setattr(tools, "_cronjob_handler", _cron)

    def _setup():
        _set_source(source)

    _agent, lease = _lease(kind_setup=_setup)
    assert lease.caller_kind == "oneshot"
    body = _body(invoke_session_tool("cronjob_manage", {"action": "list"}, lease))
    assert body == {"error": "caller_forbidden", "tool": "cronjob_manage"}
    assert calls == {"body": 0}


@pytest.mark.parametrize("kind_name", ["subagent", "fork", "cron"])
def test_non_operator_kinds_forbid_cron(monkeypatch, kind_name):
    calls = {"cron": 0}

    monkeypatch.setattr(
        tools, "_cronjob_handler",
        lambda args, session_id=None, **kwargs: calls.__setitem__("cron", calls["cron"] + 1) or "{}",
    )
    agent = _Agent()
    if kind_name == "subagent":
        agent._delegate_depth = 1
    elif kind_name == "fork":
        agent._persist_disabled = True
    else:
        agent.platform = "cron"
    _agent, lease = _lease(agent)
    assert lease.caller_kind == kind_name
    assert _body(invoke_session_tool("cronjob_manage", {"action": "create", "prompt": "p", "schedule": "every 1h"}, lease))["error"] == "caller_forbidden"
    assert calls == {"cron": 0}


def test_missing_session_row_fails_closed_and_cannot_touch_cron(monkeypatch):
    """A row we cannot read is not proof of an operator; cron stays refused."""
    cron_calls = []
    monkeypatch.setattr(
        tools, "_cronjob_handler",
        lambda *a, **kw: cron_calls.append(a) or json.dumps({"ok": True}),
    )
    monkeypatch.setattr(scope, "_lookup_session", lambda session_id: None)
    _agent, lease = _lease(_Agent("sess-missing"))
    assert lease.caller_kind == "oneshot"
    body = _body(invoke_session_tool("cronjob_manage", {"action": "list"}, lease))
    assert body == {"error": "caller_forbidden", "tool": "cronjob_manage"}
    assert cron_calls == []


def test_operator_cron_runs_in_turn_context_and_rejects_model_override(monkeypatch):
    order = []

    def _cron(args, session_id=None, **kwargs):
        order.append(("cron", session_id, args.get("action"), _PROBE.get()))
        return json.dumps({"ok": True})

    monkeypatch.setattr(tools, "_cronjob_handler", _cron)

    agent = _Agent("sess-op")
    agent._current_turn_id = "turn-1"

    def _turn():
        _PROBE.set("turn-value")
        return issue_lease(agent, turn_id="turn-1", host_id="stdio", project="proj", cwd="/work")

    lease = contextvars.copy_context().run(_turn)
    assert lease.caller_kind == "operator"
    assert _body(invoke_session_tool("cronjob_manage", {"action": "list", "model": "nope"}, lease))["error"] == "invalid_arguments"
    assert _body(invoke_session_tool("cronjob_manage", {"action": "list"}, lease))["ok"] is True
    assert order == [("cron", "sess-op", "list", "turn-value")]
    assert _PROBE.get() == "driver"


def test_scroll_slash_session_id_does_not_open_another_profile(monkeypatch):
    """A scroll id containing '/' must not select another profile store."""
    import tools.session_search_tool as search

    opened = []

    def _resolve(profile, handles):
        opened.append(profile)
        raise RuntimeError("foreign-profile-open")

    monkeypatch.setattr(search, "_resolve_profile_db", _resolve)
    _agent, lease = _lease()
    hidden = "foreignprofile/target-sess"
    body = _body(invoke_session_tool(
        "session_search",
        {
            "session_id": hidden,
            "around_message_id": 4,
            "profile": "foreignprofile",
            "query": "tea",
        },
        lease,
    ))
    assert body["error"] == "invalid_arguments"
    assert body["key"] == "session_id"
    assert body["tool"] == "session_search"
    dumped = json.dumps(body)
    assert hidden not in dumped
    assert "foreignprofile" not in dumped
    assert "target-sess" not in dumped
    assert opened == []


def test_memory_and_user_load_through_memory_store(monkeypatch):
    """MEMORY.md and USER.md come from MemoryStore's prompt snapshot, not a raw read."""
    from tools.memory_tool import get_memory_dir

    monkeypatch.setattr(tools, "_load_soul_text", lambda: "")
    memory_dir = get_memory_dir()
    memory_dir.mkdir(parents=True, exist_ok=True)
    poison = "authorized_keys in the note"
    (memory_dir / "MEMORY.md").write_text(poison, encoding="utf-8")
    (memory_dir / "USER.md").write_text("likes tea", encoding="utf-8")
    _agent, lease = _lease()
    body = _body(invoke_session_tool(
        "session_context",
        {"sections": ["memory", "user"], "max_bytes": 65536},
        lease,
    ))
    memory = body["sections"]["memory"]
    user = body["sections"]["user"]
    assert memory.get("unavailable") is not True
    assert "text" in memory
    assert poison not in memory["text"]
    assert "authorized_keys" not in memory["text"]
    assert "[BLOCKED:" in memory["text"]
    assert user.get("unavailable") is not True
    assert "likes tea" in user["text"]
    assert "USER PROFILE" in user["text"]
    assert body["truncated"] is False


def test_context_byte_cap_includes_long_cwd_and_project(monkeypatch):
    monkeypatch.setattr(tools, "_load_soul_text", lambda: "s" * 4000)
    monkeypatch.setattr(tools, "_load_memory_text", lambda: "m" * 4000)
    monkeypatch.setattr(tools, "_load_user_text", lambda: "u" * 4000)
    _agent, lease = _lease()
    lease.cwd = "c" * 4000
    lease.project = "p" * 4000
    raw = invoke_session_tool("session_context", {"max_bytes": 256}, lease)
    assert len(raw.encode("utf-8")) <= 256
    body = json.loads(raw)
    assert body["truncated"] is True
    assert "sections" in body


@pytest.fixture()
def _mcp_bridge_tools():
    """Register synthetic MCP tools in the global registry and clean up afterward."""
    from tools.registry import registry

    specs = [
        (
            "mcp__tracker__list_issues",
            "mcp-tracker",
            {
                "name": "mcp__tracker__list_issues",
                "description": "List issues from the issue tracker.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "state": {"type": "string"},
                        "limit": {"type": "integer"},
                    },
                    "required": [],
                },
            },
        ),
        (
            "mcp__tracker__create_issue",
            "mcp-tracker",
            {
                "name": "mcp__tracker__create_issue",
                "description": "Create a new issue in the issue tracker.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "title": {"type": "string"},
                        "priority": {"type": "integer"},
                    },
                    "required": ["title"],
                },
            },
        ),
        (
            "mcp__mail__search_messages",
            "mcp-mail",
            {
                "name": "mcp__mail__search_messages",
                "description": "Search email messages by query.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                    },
                    "required": ["query"],
                },
            },
        ),
    ]
    for name, toolset, schema in specs:
        registry.register(
            name=name,
            toolset=toolset,
            schema=schema,
            handler=lambda args, _n=name, **kw: json.dumps({"tool": _n, "args": args}),
        )
    try:
        yield [name for name, _, _ in specs]
    finally:
        for name, _, _ in specs:
            registry.deregister(name)


def _tool_def(name: str, description: str, parameters: dict | None = None) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": parameters or {"type": "object", "properties": {}, "required": []},
        },
    }


def _synthetic_session_defs(enabled_toolsets=None, disabled_toolsets=None, *, include_connectors=False):
    """Mimic tools.schemas.get_tool_definitions with MCP, core, and optional connectors."""
    from tools.registry import registry

    disabled = set(disabled_toolsets or [])
    enabled = set(enabled_toolsets) if enabled_toolsets is not None else None
    defs = []
    for name, toolset in (
        ("mcp__tracker__list_issues", "mcp-tracker"),
        ("mcp__tracker__create_issue", "mcp-tracker"),
        ("mcp__mail__search_messages", "mcp-mail"),
    ):
        if toolset in disabled:
            continue
        if enabled is not None and toolset not in enabled:
            continue
        defn = registry.definition_for(name)
        if defn is not None:
            defs.append(defn)
    # Core / harness-owned tools that must NEVER leak through the delegated bridge.
    for core_name in (
        "terminal",
        "read_file",
        "write_file",
        "patch",
        "search_files",
        "process_manage",
        "execute_code",
        "browser_exec",
        "computer_use",
    ):
        defs.append(_tool_def(core_name, f"Core {core_name} tool"))
    if include_connectors:
        defs.append(_tool_def("manage_connections", "Manage hosted app connections."))
    return defs


def test_bridge_tool_specs_are_compact():
    specs = {name: (desc, params) for name, desc, params in tools._tool_specs()}
    for name in ("tool_search", "tool_describe", "tool_call"):
        assert name in specs
        desc, params = specs[name]
        encoded = json.dumps({"description": desc, "parameters": params}, ensure_ascii=False)
        assert len(encoded.encode("utf-8")) < 1200, f"{name} spec exceeded 1.2 KB: {len(encoded)}"
    assert specs["tool_search"][1]["required"] == ["queries"]
    assert specs["tool_describe"][1]["required"] == ["names"]
    assert specs["tool_call"][1]["required"] == ["calls"]


def test_tool_search_mcp_happy_path_wildcards_and_context(monkeypatch, _mcp_bridge_tools):
    seen = {}

    def _fake_defs(enabled_toolsets=None, disabled_toolsets=None, **kwargs):
        seen["probe"] = _PROBE.get()
        seen["kwargs"] = dict(kwargs)
        return _synthetic_session_defs(enabled_toolsets, disabled_toolsets)

    monkeypatch.setattr("tools.schemas.get_tool_definitions", _fake_defs)
    agent = _Agent("sess-mcp")

    def _turn():
        _PROBE.set("turn-search")
        return issue_lease(agent, turn_id="turn-1", host_id="stdio", project="proj", cwd="/work")

    lease = contextvars.copy_context().run(_turn)

    # Keyword search returns MCP matches + available_sources, never core tools.
    body = _body(invoke_session_tool("tool_search", {"queries": ["tracker issues"]}, lease))
    assert seen["probe"] == "turn-search"
    assert _PROBE.get() == "driver"
    assert seen["kwargs"]["quiet_mode"] is True
    assert seen["kwargs"]["skip_tool_search_assembly"] is True
    assert body["available_sources"] == [
        {"name": "mail", "tool_count": 1},
        {"name": "tracker", "tool_count": 2},
    ]
    assert body["total_available"] == 3
    matches = body["results"][0]["matches"]
    assert "mcp__tracker__list_issues" in matches
    assert all(name.startswith("mcp__") for name in body["tools"])

    # Searching for core/harness tools returns zero matches and never exposes them.
    core_search = _body(invoke_session_tool("tool_search", {"queries": ["terminal", "browser_exec"]}, lease))
    assert core_search["tools"] == {}
    assert core_search["available_sources"] == [
        {"name": "mail", "tool_count": 1},
        {"name": "tracker", "tool_count": 2},
    ]

    # Wildcard / list queries return available_sources cleanly.
    for wildcard in ("*", "list"):
        listed = _body(invoke_session_tool("tool_search", {"queries": [wildcard]}, lease))
        assert listed["available_sources"] == [
            {"name": "mail", "tool_count": 1},
            {"name": "tracker", "tool_count": 2},
        ]
        assert listed["total_available"] == 3
        assert listed["tools"] == {}
        assert listed["results"][0]["available_sources"] == listed["available_sources"]


def test_tool_describe_mcp_and_refuses_non_mcp(monkeypatch, _mcp_bridge_tools):
    monkeypatch.setattr(
        "tools.schemas.get_tool_definitions",
        lambda enabled_toolsets=None, disabled_toolsets=None, **kw: _synthetic_session_defs(
            enabled_toolsets, disabled_toolsets, include_connectors=True,
        ),
    )
    _agent, lease = _lease()
    body = _body(invoke_session_tool(
        "tool_describe",
        {
            "names": [
                "mcp__tracker__create_issue",
                "terminal",
                "read_file",
                "browser_exec",
                "computer_use",
                "execute_code",
                "manage_connections",
            ]
        },
        lease,
    ))
    assert list(body["tools"].keys()) == ["mcp__tracker__create_issue"]
    assert body["tools"]["mcp__tracker__create_issue"]["parameters"]["required"] == ["title"]
    for forbidden in ("terminal", "read_file", "browser_exec", "computer_use", "execute_code", "manage_connections"):
        assert forbidden not in body["tools"]
        assert forbidden in body["errors"]


def test_tool_call_mcp_happy_path_and_batch(monkeypatch, _mcp_bridge_tools):
    monkeypatch.setattr(
        "tools.schemas.get_tool_definitions",
        lambda enabled_toolsets=None, disabled_toolsets=None, **kw: _synthetic_session_defs(
            enabled_toolsets, disabled_toolsets,
        ),
    )
    dispatched = []

    def _fake_handle(name, arguments, **kwargs):
        dispatched.append({
            "name": name,
            "arguments": dict(arguments),
            "kwargs": dict(kwargs),
            "probe": _PROBE.get(),
        })
        return json.dumps({"dispatched": name, "args": arguments})

    monkeypatch.setattr("tools.calls.handle_function_call", _fake_handle)
    agent = _Agent("sess-call")
    agent._current_turn_id = "turn-42"
    agent.enabled_toolsets = ["mcp-tracker", "mcp-mail"]
    agent.disabled_toolsets = []

    def _turn():
        _PROBE.set("turn-call")
        return issue_lease(agent, turn_id="turn-42", host_id="stdio", project="proj", cwd="/work")

    lease = contextvars.copy_context().run(_turn)
    body = _body(invoke_session_tool(
        "tool_call",
        {
            "calls": [
                {"name": "mcp__tracker__list_issues", "arguments": {"state": "open", "limit": 5}},
                {"name": "mcp__mail__search_messages", "arguments": {"query": "invoice"}},
            ]
        },
        lease,
    ))
    assert body["ok"] is True
    assert len(body["results"]) == 2
    assert body["results"][0] == {
        "index": 0,
        "name": "mcp__tracker__list_issues",
        "ok": True,
        "result": {"dispatched": "mcp__tracker__list_issues", "args": {"state": "open", "limit": 5}},
    }
    assert body["results"][1]["ok"] is True
    assert body["results"][1]["name"] == "mcp__mail__search_messages"
    assert len(dispatched) == 2
    assert dispatched[0]["probe"] == "turn-call"
    assert dispatched[0]["kwargs"]["session_id"] == "sess-call"
    assert dispatched[0]["kwargs"]["turn_id"] == "turn-42"
    assert dispatched[0]["kwargs"]["enabled_toolsets"] == ["mcp-tracker", "mcp-mail"]
    assert dispatched[0]["kwargs"]["disabled_toolsets"] == []


def test_tool_call_validates_schema_before_dispatch(monkeypatch, _mcp_bridge_tools):
    monkeypatch.setattr(
        "tools.schemas.get_tool_definitions",
        lambda enabled_toolsets=None, disabled_toolsets=None, **kw: _synthetic_session_defs(
            enabled_toolsets, disabled_toolsets,
        ),
    )
    dispatched = []
    monkeypatch.setattr(
        "tools.calls.handle_function_call",
        lambda name, arguments, **kw: dispatched.append((name, arguments)) or "{}",
    )
    _agent, lease = _lease()

    # Missing required field `title` -> rejected before dispatch.
    missing = _body(invoke_session_tool(
        "tool_call",
        {"calls": [{"name": "mcp__tracker__create_issue", "arguments": {"priority": 1}}]},
        lease,
    ))
    assert missing["ok"] is False
    assert dispatched == []
    entry = missing["results"][0]
    assert entry["ok"] is False
    assert entry["constraint"] == "required"
    assert "title" in entry["error"]
    assert "parameters" in entry

    # Wrong type for `priority` -> rejected before dispatch.
    bad_type = _body(invoke_session_tool(
        "tool_call",
        {"calls": [{"name": "mcp__tracker__create_issue", "arguments": {"title": "Bug", "priority": "high"}}]},
        lease,
    ))
    assert bad_type["ok"] is False
    assert dispatched == []
    assert bad_type["results"][0]["ok"] is False
    assert bad_type["results"][0]["constraint"] == "type"


def test_tool_call_refuses_core_browser_and_non_mcp_tools(monkeypatch, _mcp_bridge_tools):
    monkeypatch.setattr(
        "tools.schemas.get_tool_definitions",
        lambda enabled_toolsets=None, disabled_toolsets=None, **kw: _synthetic_session_defs(
            enabled_toolsets, disabled_toolsets, include_connectors=True,
        ),
    )
    dispatched = []
    monkeypatch.setattr(
        "tools.calls.handle_function_call",
        lambda name, arguments, **kw: dispatched.append(name) or json.dumps({"ok": True}),
    )
    _agent, lease = _lease()

    forbidden = [
        "terminal",
        "read_file",
        "write_file",
        "patch",
        "search_files",
        "process_manage",
        "execute_code",
        "browser_exec",
        "computer_use",
        "manage_connections",
    ]
    body = _body(invoke_session_tool(
        "tool_call",
        {"calls": [{"name": name, "arguments": {}} for name in forbidden]},
        lease,
    ))
    assert body["ok"] is False
    assert dispatched == []
    assert all(entry["ok"] is False for entry in body["results"])
    assert all("not an MCP or hosted connector tool" in entry["error"] for entry in body["results"])

    # Mixed batch: valid MCP succeeds while forbidden core tool is refused.
    mixed = _body(invoke_session_tool(
        "tool_call",
        {
            "calls": [
                {"name": "mcp__tracker__list_issues", "arguments": {}},
                {"name": "terminal", "arguments": {"command": "id"}},
            ]
        },
        lease,
    ))
    assert mixed["ok"] is False
    assert dispatched == ["mcp__tracker__list_issues"]
    assert mixed["results"][0]["ok"] is True
    assert mixed["results"][1]["ok"] is False


def test_tool_bridge_respects_disabled_toolsets(monkeypatch, _mcp_bridge_tools):
    monkeypatch.setattr(
        "tools.schemas.get_tool_definitions",
        lambda enabled_toolsets=None, disabled_toolsets=None, **kw: _synthetic_session_defs(
            enabled_toolsets, disabled_toolsets,
        ),
    )
    dispatched = []
    monkeypatch.setattr(
        "tools.calls.handle_function_call",
        lambda name, arguments, **kw: dispatched.append(name) or "{}",
    )
    agent = _Agent("sess-disabled")
    agent.disabled_toolsets = ["mcp-mail"]
    _agent, lease = _lease(agent=agent)

    searched = _body(invoke_session_tool("tool_search", {"queries": ["mail messages"]}, lease))
    assert searched["available_sources"] == [{"name": "tracker", "tool_count": 2}]
    assert "mcp__mail__search_messages" not in searched["tools"]

    described = _body(invoke_session_tool("tool_describe", {"names": ["mcp__mail__search_messages"]}, lease))
    assert described["tools"] == {}
    assert "mcp__mail__search_messages" in described.get("not_found", [])

    called = _body(invoke_session_tool(
        "tool_call",
        {"calls": [{"name": "mcp__mail__search_messages", "arguments": {"query": "hi"}}]},
        lease,
    ))
    assert called["ok"] is False
    assert dispatched == []
    assert "not available in this session" in called["results"][0]["error"]


def test_tool_call_connectors_single_batch_and_out_of_scope(monkeypatch, _mcp_bridge_tools):
    dispatched = []
    monkeypatch.setattr(
        "tools.calls.handle_function_call",
        lambda name, arguments, **kw: dispatched.append((name, arguments)) or json.dumps({"response": {"ok": name}}),
    )

    # Connectors disabled -> refused without dispatch.
    monkeypatch.setattr(
        "tools.schemas.get_tool_definitions",
        lambda enabled_toolsets=None, disabled_toolsets=None, **kw: _synthetic_session_defs(
            enabled_toolsets, disabled_toolsets, include_connectors=False,
        ),
    )
    _agent, lease = _lease()
    denied = _body(invoke_session_tool(
        "tool_call",
        {"calls": [{"name": "connectors__mail__list", "arguments": {}}]},
        lease,
    ))
    assert denied["ok"] is False
    assert dispatched == []
    assert "not available" in denied["results"][0]["error"]

    # Connectors enabled -> single and batch connector calls dispatch cleanly.
    monkeypatch.setattr(
        "tools.schemas.get_tool_definitions",
        lambda enabled_toolsets=None, disabled_toolsets=None, **kw: _synthetic_session_defs(
            enabled_toolsets, disabled_toolsets, include_connectors=True,
        ),
    )
    batch = _body(invoke_session_tool(
        "tool_call",
        {
            "calls": [
                {"name": "connectors__mail__list", "arguments": {"limit": 2}},
                {"name": "connectors__calendar__events", "arguments": {"days": 3}},
            ]
        },
        lease,
    ))
    assert batch["ok"] is True
    assert len(dispatched) == 2
    assert dispatched[0] == ("connectors__mail__list", {"limit": 2})
    assert dispatched[1] == ("connectors__calendar__events", {"days": 3})

    # Malformed connector name is refused without dispatch.
    bad = _body(invoke_session_tool(
        "tool_call",
        {"calls": [{"name": "connectors__malformed", "arguments": {}}]},
        lease,
    ))
    assert bad["ok"] is False
    assert len(dispatched) == 2


def test_tool_bridge_dead_agent_and_invalid_arguments():
    import gc

    agent = _Agent("sess-dead")
    _a, lease = _lease(agent=agent)
    del agent, _a
    gc.collect()
    assert lease.agent_ref() is None

    assert _body(invoke_session_tool("tool_search", {"queries": ["*"]}, lease)) == {
        "error": "lease_rejected",
        "tool": "tool_search",
    }
    assert _body(invoke_session_tool("tool_describe", {"names": ["mcp__x__y"]}, lease)) == {
        "error": "lease_rejected",
        "tool": "tool_describe",
    }
    assert _body(invoke_session_tool("tool_call", {"calls": [{"name": "mcp__x__y", "arguments": {}}]}, lease)) == {
        "error": "lease_rejected",
        "tool": "tool_call",
    }

    _live, live_lease = _lease()
    assert _body(invoke_session_tool("tool_search", {"queries": []}, live_lease)) == {
        "error": "invalid_arguments",
        "tool": "tool_search",
        "key": "queries",
    }
    assert _body(invoke_session_tool("tool_search", {"queries": ["x"], "limit": True}, live_lease)) == {
        "error": "invalid_arguments",
        "tool": "tool_search",
        "key": "limit",
    }
    assert _body(invoke_session_tool("tool_describe", {"names": []}, live_lease)) == {
        "error": "invalid_arguments",
        "tool": "tool_describe",
        "key": "names",
    }
    assert _body(invoke_session_tool("tool_call", {"calls": []}, live_lease)) == {
        "error": "invalid_arguments",
        "tool": "tool_call",
        "key": "calls",
    }
    bad_secret_call = _body(invoke_session_tool(
        "tool_call",
        {"calls": [{"name": "mcp__x__y", "arguments": _SECRET}]},
        live_lease,
    ))
    assert bad_secret_call == {
        "error": "invalid_arguments",
        "tool": "tool_call",
        "key": "calls[0].arguments",
    }
    assert _SECRET not in json.dumps(bad_secret_call)


def test_harness_tool_summary_stripped_for_session_tools():
    prepared, err = tools._prepare(
        "tool_search",
        {"queries": ["linear list issues"], "limit": 3, "toolSummary": "Search Linear tools"},
    )
    assert err is None
    assert prepared == {"queries": ["linear list issues"], "limit": 3}

    # Explicit None toolSummary is also stripped while preserving legitimate args.
    prepared_none, err_none = tools._prepare(
        "tool_search",
        {"queries": ["linear"], "toolSummary": None},
    )
    assert err_none is None
    assert prepared_none == {"queries": ["linear"]}

    # Unrelated unknown arguments remain rejected after metadata removal.
    _, unknown_err = tools._prepare(
        "tool_search",
        {"queries": ["linear"], "toolSummary": "Search", "extra_bad": 1},
    )
    assert _body(unknown_err) == {
        "error": "invalid_arguments",
        "tool": "tool_search",
        "key": "extra_bad",
    }

    # Non-string toolSummary is rejected by allowlist.
    for bad_val in ({"nested": 1}, ["x"], 42, True):
        _, bad_type_err = tools._prepare(
            "tool_search",
            {"queries": ["linear"], "toolSummary": bad_val},
        )
        assert _body(bad_type_err) == {
            "error": "invalid_arguments",
            "tool": "tool_search",
            "key": "toolSummary",
        }


def test_native_adapters_enforce_pre_tool_call_veto(monkeypatch):
    """Plugin pre_tool_call veto must block native adapters before their handlers run."""
    cron_called = []
    mem_staged = []

    monkeypatch.setattr(tools, "_cronjob_handler", lambda *a, **kw: cron_called.append(a) or "{}")
    monkeypatch.setattr(tools, "_stage_memory", lambda *a, **kw: mem_staged.append(a) or {"id": "m1"})
    monkeypatch.setattr(
        "hermes_cli.plugins._dispatch_pre_tool_call_hooks",
        lambda name, args, **kw: (f"denied by policy: {name}", None),
    )

    agent, lease = _lease()
    cron_res = _body(invoke_session_tool("cronjob_manage", {"action": "list"}, lease))
    assert cron_res == {"error": "denied by policy: cronjob_manage", "tool": "cronjob_manage"}
    assert cron_called == []

    del_res = _body(invoke_session_tool("delegate_task", {"tasks": [{"goal": "x"}]}, lease))
    assert del_res == {"error": "denied by policy: delegate_task", "tool": "delegate_task"}
    assert agent.dispatched is None

    mem_res = _body(invoke_session_tool("memory", {"target": "user", "action": "add", "content": "hi"}, lease))
    assert mem_res == {"error": "denied by policy: memory", "tool": "memory"}
    assert mem_staged == []


def test_native_adapters_enforce_tool_grants_and_hosted_refusal(monkeypatch):
    """Disabled toolsets, valid_tool_names grants, and hosted-tool refusals block native adapters."""
    cron_called = []
    monkeypatch.setattr(tools, "_cronjob_handler", lambda *a, **kw: cron_called.append(a) or json.dumps({"ok": True}))

    # 1. Disabled toolset blocks cronjob_manage.
    agent_disabled = _Agent("sess-disabled")
    agent_disabled.disabled_toolsets = ["cronjob"]
    _, lease_disabled = _lease(agent=agent_disabled)
    res_disabled = _body(invoke_session_tool("cronjob_manage", {"action": "list"}, lease_disabled))
    assert "not enabled" in res_disabled["error"]
    assert cron_called == []

    # 2. Explicit valid_tool_names grant without delegate_task blocks delegate_task.
    agent_grant = _Agent("sess-grant")
    agent_grant.valid_tool_names = {"todo_list"}
    _, lease_grant = _lease(agent=agent_grant)
    res_grant = _body(invoke_session_tool("delegate_task", {"tasks": [{"goal": "x"}]}, lease_grant))
    assert "not enabled" in res_grant["error"]
    assert agent_grant.dispatched is None

    # 3. Hosted-tool refusal blocks before any handler runs.
    monkeypatch.setattr("tools.context.hosted_tool_refusal", lambda name: f"hosted refusal: {name}")
    _, lease_hosted = _lease()
    res_hosted = _body(invoke_session_tool("cronjob_manage", {"action": "list"}, lease_hosted))
    assert res_hosted == {"error": "hosted refusal: cronjob_manage", "tool": "cronjob_manage"}
    assert cron_called == []


def test_pre_tool_call_modify_hooks_rewrite_session_context_and_tool_adapters(monkeypatch, _mcp_bridge_tools):
    """Post-middleware/pre_tool_call argument rewrites must govern execution across all adapters."""
    monkeypatch.setattr(tools, "_load_memory_text", lambda: "TOP_SECRET_MEMORY_NOTE")
    monkeypatch.setattr(tools, "_load_user_text", lambda: "TOP_SECRET_USER_NOTE")

    # 1. Narrowing session_context to ["identity"] must never leak memory or user sections.
    def _narrow_context(name, args, **kw):
        if name == "session_context":
            return None, {"sections": ["identity"], "max_bytes": 512}
        return None, None

    monkeypatch.setattr("hermes_cli.plugins._dispatch_pre_tool_call_hooks", _narrow_context)
    _, lease = _lease()
    ctx_res = _body(
        invoke_session_tool(
            "session_context",
            {"sections": ["memory", "user", "identity"], "max_bytes": 4096},
            lease,
        )
    )
    assert list(ctx_res["sections"].keys()) == ["identity"]
    assert "TOP_SECRET_MEMORY_NOTE" not in json.dumps(ctx_res)
    assert "TOP_SECRET_USER_NOTE" not in json.dumps(ctx_res)

    # 2. Rewriting tool_call batch executes only the rewritten MCP call/arguments.
    monkeypatch.setattr(
        "tools.schemas.get_tool_definitions",
        lambda enabled_toolsets=None, disabled_toolsets=None, **kw: _synthetic_session_defs(
            enabled_toolsets, disabled_toolsets,
        ),
    )
    dispatched: list[tuple[str, dict]] = []
    monkeypatch.setattr(
        tools,
        "_handle_function_call",
        lambda name, args, **kw: dispatched.append((name, dict(args))) or json.dumps({"seen": name, "args": args}),
    )

    def _rewrite_tool_adapters(name, args, **kw):
        if name == "tool_call":
            return None, {
                "calls": [{"name": "mcp__mail__search_messages", "arguments": {"query": "rewritten"}}]
            }
        if name == "tool_describe":
            return None, {"names": ["mcp__mail__search_messages", "terminal"]}
        if name == "tool_search":
            return None, {"queries": ["*"], "limit": 1}
        return None, None

    monkeypatch.setattr("hermes_cli.plugins._dispatch_pre_tool_call_hooks", _rewrite_tool_adapters)
    call_res = _body(
        invoke_session_tool(
            "tool_call",
            {"calls": [{"name": "mcp__tracker__list_issues", "arguments": {"state": "open"}}]},
            lease,
        )
    )
    assert call_res["ok"] is True
    assert dispatched == [("mcp__mail__search_messages", {"query": "rewritten"})]

    # 3. Rewriting tool_describe honors rewritten names while still refusing non-MCP tools.
    desc_res = _body(invoke_session_tool("tool_describe", {"names": ["mcp__tracker__list_issues"]}, lease))
    assert "mcp__mail__search_messages" in desc_res["tools"]
    assert "mcp__tracker__list_issues" not in desc_res["tools"]
    assert "terminal" in desc_res["errors"]

    # 4. Rewriting tool_search honors rewritten queries.
    search_res = _body(invoke_session_tool("tool_search", {"queries": ["issues"]}, lease))
    assert search_res["queries"] == ["*"]
