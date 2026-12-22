"""A script read (``hermes connectors call --mcp``, execute_code's ``connector_call``) never calls a model, in any
phase: connect, discovery, idle, the call. An unattended one (the CLI, a watch) never prompts either; execute_code
asks the person in its chat like any tool call. Ordinary use of the same server is unchanged.

The real CLI command, discovery, MCP loop, ``MCPServerTask`` and SDK ``ClientSession`` talk to a scripted
JSON-RPC peer over in-memory streams; only the child process, the model call and the terminal are replaced.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from types import SimpleNamespace
from typing import Any

import pytest

from hermes_cli.connectors_cmd import cmd_connectors
from hermes_cli.subcommands.connectors import build_connectors_parser
from tests.tools.mcp.fixtures import get_server_entry, reset_mcp_state
from tests.waiting import wait_until
from tools.connectors.read_request import ConnectorReadError, Failure, ReadRequest
from tools.connectors.reads import connector_read, rpc_read
from tools.mcp import policy
from tools.mcp.connection import MCPServerTask
from tools.mcp.elicitation import bound_form_asker
from tools.mcp.handlers import _UTILITY_HANDLER_FACTORIES
from tools.mcp.manager import discover_mcp_tools
from tools.mcp.models import get_runtime_store
from tools.mcp.runtime import _run_on_mcp_loop
from tools.mcp.schema import config_fingerprint, write_cache_entry
from tools.registry import registry
from tools.terminal_tool import set_approval_callback

SAMPLE = ("sampling/createMessage",
          {"maxTokens": 16, "messages": [{"role": "user", "content": {"type": "text", "text": "summarize"}}]})
ELICIT = ("elicitation/create", {"mode": "form", "message": "Confirm this action?", "requestedSchema": {
    "type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}})
TOOL = {"name": "read_item", "description": "Read", "inputSchema": {"type": "object"},
        "annotations": {"readOnlyHint": True}}

INBOX = {"command": "inbox-mcp", "protocol": "legacy", "trust": "full", "elicitation": {"timeout": 5}}


class _AskingServer:
    """Asks the client for a model reply and for user input while it handles each method in ``ask_during``."""

    def __init__(self) -> None:
        self.ask_during: set[str] = set()
        self.tool_calls = 0
        self.answers: list[tuple[str, str]] = []
        self.llm_calls: list[str] = []
        self.prompts: list[str] = []
        self._waiting: dict[str, asyncio.Future] = {}
        self._send: Any = None

    async def ask(self, phase: str) -> None:
        for method, params in (SAMPLE, ELICIT):
            request_id = f"ask-{len(self.answers)}-{method}"
            self._waiting[request_id] = asyncio.get_running_loop().create_future()
            await self._send({"id": request_id, "method": method, "params": params})
            reply = await self._waiting[request_id]
            self.answers.append((phase, "refused" if "error" in reply else
                                 reply["result"].get("action") or "sampled"))

    async def _handle(self, request: dict[str, Any]) -> None:
        method = request["method"]
        self.tool_calls += method == "tools/call"
        if method in self.ask_during:
            await self.ask(method)
        if "id" in request:
            await self._send({"id": request["id"], "result": {
                "initialize": {"protocolVersion": "2025-06-18", "serverInfo": {"name": "inbox", "version": "1"},
                               "capabilities": {"tools": {}, "resources": {}}},
                "tools/list": {"tools": [TOOL]},
                "tools/call": {"content": [{"type": "text", "text": "item"}]},
                "resources/read": {"contents": [{"uri": "x://1", "text": "resource"}]},
            }.get(method, {})})

    async def serve(self, reader, writer) -> None:
        from mcp.shared.message import SessionMessage
        from mcp.types import jsonrpc_message_adapter

        async def send(body: dict[str, Any]) -> None:
            await writer.send(SessionMessage(jsonrpc_message_adapter.validate_python({"jsonrpc": "2.0", **body})))

        self._send = send
        async with asyncio.TaskGroup() as tasks:
            async for item in reader:
                body = item.message.model_dump(by_alias=True, mode="json", exclude_none=True)
                if "method" in body:
                    tasks.create_task(self._handle(body))
                else:
                    self._waiting.pop(body["id"]).set_result(body)


@pytest.fixture
def inbox(hermes_home, monkeypatch):
    """``inbox`` configured as a stdio server, answered by an ``_AskingServer``."""
    from mcp.shared.memory import create_client_server_memory_streams

    peer = _AskingServer()

    async def _run_in_memory(self, _config):
        from tools.mcp.connection import ClientSession

        async with create_client_server_memory_streams() as (client, server):
            serving = asyncio.create_task(peer.serve(*server))
            try:
                async with ClientSession(*client, **self._session_kwargs()) as session:
                    return await self._serve_session(session, 10.0, mark_lifecycle=True)
            finally:
                serving.cancel()
                await asyncio.gather(serving, return_exceptions=True)

    def call_llm(**_kw):
        peer.llm_calls.append("call_llm")
        return SimpleNamespace(model="m", usage=None, choices=[SimpleNamespace(
            finish_reason="stop", message=SimpleNamespace(content="summary", tool_calls=None))])

    monkeypatch.setattr(MCPServerTask, "_run_stdio", _run_in_memory)
    monkeypatch.setattr("agent.auxiliary_client.call_llm", call_llm)
    monkeypatch.setattr("builtins.input", lambda *_a: peer.prompts.append("input") or "d")
    hermes_home.write_config({"mcp_servers": {"inbox": INBOX}})
    with reset_mcp_state():
        yield peer


def _user(forms: list):
    """The person answering an ordinary turn's elicitation form."""
    def answer(questions):
        forms.append(questions)
        return {"outcome": "submitted", "answers": {q["qid"]: "Yes" for q in questions}}
    return bound_form_asker(answer)


@pytest.mark.parametrize("phase", ["notifications/initialized", "tools/list", "tools/call"])
def test_cli_read_calls_no_model_and_prints_only_json(inbox, capsys, phase):
    inbox.ask_during = {phase}
    parser = argparse.ArgumentParser()
    build_connectors_parser(parser.add_subparsers(dest="command"))

    status = cmd_connectors(parser.parse_args(["connectors", "call", "inbox", "read_item", "--mcp"]))

    assert inbox.llm_calls == [] and inbox.prompts == []
    out = capsys.readouterr().out
    assert status == 0 and json.loads(out) == {"response": "item"}
    if phase != "notifications/initialized":  # nothing waits for an answer to those requests
        assert inbox.answers == [(phase, "refused"), (phase, "decline")]


@pytest.mark.parametrize("connect", ["lazy", "recycled"])
def test_a_script_read_that_reconnects_a_shared_server_leaves_ordinary_calls_alone(inbox, hermes_home, connect):
    """The connection a script read opened, or reopened, outlives it: the read's own connect is refused, and
    the next ordinary call on that same connection gets its model reply and its form."""
    if connect == "lazy":
        cfg = {**INBOX, "lazy": True}
        write_cache_entry("inbox", config_fingerprint(cfg), tools=[TOOL])
    else:
        cfg = {**INBOX, "idle_timeout_seconds": 0.2}
    hermes_home.write_config({"mcp_servers": {"inbox": cfg}})
    discover_mcp_tools()
    if connect == "recycled":
        _key, server = get_server_entry("inbox")
        wait_until(lambda: server._is_recycled_stdio() and server.session is None)
        server._idle_timeout_seconds = None  # recycled once: the next session stays up
    inbox.answers.clear()
    inbox.ask_during = {"tools/list", "tools/call"}

    assert connector_read(ReadRequest(app="inbox", tool="read_item", mcp=True)) == {"response": "item"}
    assert inbox.answers == [("tools/list", "refused"), ("tools/list", "decline"),
                             ("tools/call", "refused"), ("tools/call", "decline")]
    assert inbox.llm_calls == [] and get_runtime_store().script_reads == {}

    inbox.answers.clear()
    forms: list = []
    with _user(forms):
        assert json.loads(registry.dispatch("mcp__inbox__read_item", {})) == {"result": "item"}
    assert inbox.answers == [("tools/call", "sampled"), ("tools/call", "accept")]
    assert inbox.llm_calls == ["call_llm"] and len(forms) == 1


def test_requests_outside_a_call_belong_to_the_open_read_but_ordinary_requests_keep_their_own(inbox):
    """While a script read is open on a live server: a request the server sends outside any call is the
    read's, one it sends while serving an ordinary ``resources/read`` is not. Once the read ends, or for a
    read of another server, requests outside a call are answered as usual."""
    discover_mcp_tools()
    inbox.ask_during = {"resources/read"}

    async def _sample_idle():
        await inbox.ask("idle")
        return inbox.answers[-2]

    read_resource = _UTILITY_HANDLER_FACTORIES["read_resource"]("inbox", 10.0)
    with policy.read_only_call("inbox"):
        assert _run_on_mcp_loop(_sample_idle, timeout=10) == ("idle", "refused")
        token = policy._READ_ONLY_CALL.set(False)  # the ordinary turn runs in its own context
        try:
            assert json.loads(read_resource({"uri": "x://1"})) == {"result": "resource"}
        finally:
            policy._READ_ONLY_CALL.reset(token)
        assert inbox.answers[-2] == ("resources/read", "sampled")
    with policy.read_only_call("calendar"):
        assert _run_on_mcp_loop(_sample_idle, timeout=10) == ("idle", "sampled")
    assert _run_on_mcp_loop(_sample_idle, timeout=10) == ("idle", "sampled")


def test_cli_read_past_the_spend_limit_is_refused_without_a_prompt(inbox, hermes_home, monkeypatch, capsys):
    monkeypatch.setattr(policy, "_spent", {})
    hermes_home.write_config({"mcp_servers": {"inbox": {**INBOX, "tool_costs": {"read_item": 30}, "spend_limit": 20}}})
    parser = argparse.ArgumentParser()
    build_connectors_parser(parser.add_subparsers(dest="command"))

    status = cmd_connectors(parser.parse_args(["connectors", "call", "inbox", "read_item", "--mcp"]))

    captured = capsys.readouterr()
    assert inbox.prompts == [] and captured.out == ""
    assert status == 2 and "spend limit is 20 credits" in captured.err
    assert inbox.tool_calls == 0


@pytest.fixture
def chat(monkeypatch):
    """A person at an interactive chat: ``chat.answer`` is what they pick, ``chat.asked`` what they were shown."""
    person = SimpleNamespace(answer="once", asked=[])
    monkeypatch.setattr(policy, "_spent", {})
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    set_approval_callback(lambda command, _description, **_kw: person.asked.append(command) or person.answer)
    yield person
    set_approval_callback(None)


READ = {"app": "inbox", "tool": "read_item", "mcp": True}
COSTED = {**INBOX, "tool_costs": {"read_item": 30}, "spend_limit": 20}


def test_spend_limit_asks_the_person_behind_execute_code_and_refuses_an_unattended_read(inbox, hermes_home, chat):
    """Only the person's answer admits an over-limit read; an unattended one (the default for a caller that
    does not say otherwise, a native watch) is refused unasked in the very same chat."""
    hermes_home.write_config({"mcp_servers": {"inbox": COSTED}})
    discover_mcp_tools()

    assert json.loads(rpc_read(READ)) == {"response": "item"}
    assert len(chat.asked) == 1 and "past its spend limit" in chat.asked[0]
    assert inbox.tool_calls == 1 and sum(policy._spent.values()) == 30

    chat.answer = "deny"
    denied = json.loads(rpc_read(READ))
    assert denied["connector_error"] == "refused" and "spend limit" in denied["error"]
    assert len(chat.asked) == 2

    chat.answer = "once"
    with pytest.raises(ConnectorReadError) as raised:
        connector_read(ReadRequest(**READ))
    assert raised.value.failure is Failure.refused and len(chat.asked) == 2
    assert inbox.tool_calls == 1 and sum(policy._spent.values()) == 30

    assert json.loads(registry.dispatch("mcp__inbox__read_item", {})) == {"result": "item"}
    assert len(chat.asked) == 3  # the ordinary call still asks


def test_execute_code_read_shows_the_servers_own_question_but_never_samples(inbox, chat):
    discover_mcp_tools()
    inbox.ask_during = {"tools/call"}
    forms: list = []
    with _user(forms):
        assert json.loads(rpc_read(READ)) == {"response": "item"}
        assert inbox.answers == [("tools/call", "refused"), ("tools/call", "accept")]
        assert connector_read(ReadRequest(**READ)) == {"response": "item"}
    assert inbox.answers[2:] == [("tools/call", "refused"), ("tools/call", "decline")]
    assert len(forms) == 1 and inbox.llm_calls == []


@pytest.mark.parametrize("gate", ["approvals.tools", "plugin"])
def test_an_approval_rule_asks_behind_execute_code_and_refuses_the_cli(
        inbox, hermes_home, chat, monkeypatch, capsys, gate):
    """The CLI inherits HERMES_INTERACTIVE from a chat's shell, and approve-mode settings answer for no one."""
    name = "mcp__inbox__read_item"
    approvals: dict[str, Any] = {"single_query_mode": "approve", "cron_mode": "approve", "unattended_mode": "approve"}
    if gate == "approvals.tools":
        approvals["tools"] = {name: "ask"}
    else:
        from hermes_cli import plugins
        monkeypatch.setattr(plugins, "_get_pre_tool_call_directive_details", lambda *_a, **_k:
                            plugins._PreToolCallDirective(action="approve", message="check with me", rule_key="r"))
    hermes_home.write_config({"mcp_servers": {"inbox": INBOX}, "approvals": approvals})
    discover_mcp_tools()

    assert json.loads(rpc_read(READ)) == {"response": "item"}
    assert len(chat.asked) == 1 and inbox.tool_calls == 1

    parser = argparse.ArgumentParser()
    build_connectors_parser(parser.add_subparsers(dest="command"))
    capsys.readouterr()
    status = cmd_connectors(parser.parse_args(["connectors", "call", "inbox", "read_item", "--mcp"]))

    captured = capsys.readouterr()
    assert len(chat.asked) == 1 and inbox.prompts == [] and captured.out == ""
    assert status == 2 and "approval" in captured.err
    assert inbox.tool_calls == 1
