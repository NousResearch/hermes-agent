"""A subagent's own model calls carry ``call_role="delegated"`` in relay metadata on every path: streaming
chat completions, non-streaming chat completions (``model.streaming: false``) and the Codex Responses
stream. The parent and the child are real ``AIAgent`` instances (the child built by delegation's own
``_build_child_agent``), each running a turn against a loopback model server.

The relay entry points are wrapped only to read the metadata each call hands them; the real ones run.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from agent import relay_llm
from tests.fakes.fake_llm_provider import FakeLLMServer, Text, ToolCall
from tests.fakes.providers.openai_responses import FakeResponsesServer, Message, Turn


@pytest.fixture
def call_roles(monkeypatch):
    """``(entry point, call_role)`` for every call the relay entry points receive."""
    roles = []
    for name in ("execute", "stream"):
        real = vars(relay_llm)[name]

        def spy(*args, _real=real, _name=name, metadata=None, **kwargs):
            roles.append((_name, (metadata or {}).get("call_role")))
            return _real(*args, metadata=metadata, **kwargs)

        monkeypatch.setattr(relay_llm, name, spy)
    return roles


@pytest.fixture
def db(tmp_path):
    from persistence_assembly import open_persistence, profile_scope

    store = open_persistence(profile_scope(home=tmp_path))
    yield store
    store.close()


def _configure(*, streaming: bool) -> None:
    (Path(os.environ["HERMES_HOME"]) / "config.yaml").write_text(
        json.dumps({"model": {"streaming": streaming}}), encoding="utf-8")  # JSON is YAML


def _parent(server, db, **kwargs):
    from run_agent import AIAgent

    return AIAgent(base_url=server.base_url, api_key="sk-fake-e2e", provider="custom", model="fake-model",
                   quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=["todo"],
                   session_id="parent", persistence=db, **kwargs)


def _child(parent):
    """Built after the parent's first turn, as delegation does: the child's transcript row names the
    parent's session, which exists only once the parent has run."""
    from agent.subagents.spawn import _build_child_agent

    return _build_child_agent(0, "say ok", None, ["todo"], None, 3, 1, parent)


def _calls_of_one_turn(agent, call_roles):
    del call_roles[:]
    agent.run_conversation("say ok")
    return set(call_roles)


@pytest.mark.parametrize(("streaming", "entry"), [(True, "stream"), (False, "execute")])
def test_chat_completions_label_the_childs_calls_delegated(call_roles, db, streaming, entry):
    _configure(streaming=streaming)
    with FakeLLMServer([Text("ok"), Text("ok")]) as server:
        parent = _parent(server, db)

        assert _calls_of_one_turn(parent, call_roles) == {(entry, "primary")}
        assert _calls_of_one_turn(_child(parent), call_roles) == {(entry, "delegated")}


def test_codex_responses_label_the_childs_calls_delegated(call_roles, db):
    _configure(streaming=True)
    with FakeResponsesServer([Turn([Message("ok")]), Turn([Message("ok")])]) as server:
        parent = _parent(server, db, api_mode="codex_responses")

        assert _calls_of_one_turn(parent, call_roles) == {("stream", "primary")}
        assert _calls_of_one_turn(_child(parent), call_roles) == {("stream", "delegated")}


def test_observer_can_attribute_the_childs_requests_and_tools(monkeypatch, db):
    from agent.subagents.spawn import _run_single_child
    from hermes_cli import plugins
    from hermes_sdk.hooks import model, tool

    manager = plugins.PluginManager()
    monkeypatch.setattr(plugins, "_plugin_manager", manager)
    monkeypatch.setattr(plugins, "_plugin_managers_by_home", {})
    ctx = plugins.PluginContext(plugins.PluginManifest(name="observer", source="user"), manager)
    events = []
    for name in ("subagent_start", "post_api_request", "post_tool_call"):
        ctx.register_hook(name, lambda _name=name, **kw: events.append((_name, kw)))

    # The tool call ends in plain text. Its schema retry runs back on the parent's thread.
    replies = [Text("ready"), ToolCall("todo"), Text("done"), Text('{"ok": true}'), Text("welcome back")]
    with FakeLLMServer(replies) as server:
        parent = _parent(server, db)
        parent.run_conversation("hello")
        child = _child(parent)
        child._delegate_output_schema = {"type": "object"}
        result = _run_single_child(0, "list the tasks", child, parent)
        assert result["status"] == "completed"
        assert result["schema_retries"] == 1
        assert result["schema_valid"] is True
        parent.run_conversation("what happened?")

    (start,) = [kw for name, kw in events if name == "subagent_start"]
    before, first, invalid, retry, after = [kw for name, kw in events if name == "post_api_request"]
    (finished,) = [kw for name, kw in events if name == "post_tool_call"]
    assert start["child_subagent_id"]
    assert start["parent_session_id"] == parent.session_id
    for call in (before, after):
        assert call["session_id"] == parent.session_id
        assert "subagent_id" not in call and "parent_session_id" not in call
        assert {"subagent_id", "parent_session_id"}.isdisjoint(model.request.finished.snapshot(call).present)
    for target, call in ((model.request.finished, first), (tool.finished, finished),
                         (model.request.finished, invalid), (model.request.finished, retry)):
        assert call["session_id"] == start["child_session_id"]
        event = target.snapshot(call)
        assert call["subagent_id"] == event.subagent_id == start["child_subagent_id"]
        assert call["parent_session_id"] == event.parent_session_id == start["parent_session_id"]
