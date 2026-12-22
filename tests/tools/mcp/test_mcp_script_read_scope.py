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
import os
import subprocess
import sys
import threading
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from approval import preapproved
from approval.context import get_current_session_key
from hermes_cli.connectors_cmd import cmd_connectors
from hermes_cli.subcommands.connectors import build_connectors_parser
from tests.tools.mcp.fixtures import (
    RunningFakeHttpMcpServer,
    RunningFakeOAuthServer,
    get_server_entry,
    reset_mcp_state,
)
from tests.waiting import wait_until
from tools import code_execution_rpc
from tools.code_execution_tool import _sandbox_tools_for
from tools.code_kernel import execute_in_session_kernel, shutdown_all_kernels
from tools.code_kernel_remote import execute_in_remote_kernel, shutdown_all_remote_kernels
from tools.connectors.read_request import ConnectorReadError, Failure, ReadRequest
from tools.connectors.reads import connector_read, rpc_read
from tools.mcp import policy
from tools.mcp.connection import MCPServerTask
from tools.mcp.elicitation import bound_form_asker
from tools.mcp.handlers import _UTILITY_HANDLER_FACTORIES
from tools.mcp.manager import discover_mcp_tools
from tools.mcp.models import get_runtime_store
from tools.mcp.runtime import _run_on_mcp_loop, shutdown_mcp_servers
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


class _LocalShell:
    """A remote terminal backend's contract (run one command to completion) over this machine's shell."""

    def __init__(self, temp_dir) -> None:
        self._temp_dir = str(temp_dir)

    def get_temp_dir(self) -> str:
        return self._temp_dir

    def execute(self, command, cwd=None, timeout=None, stdin_data=None):
        done = subprocess.run(["bash", "-c", command], cwd=cwd, timeout=timeout, env=dict(os.environ),
                              input=stdin_data or "", capture_output=True, text=True, encoding="utf-8", check=False)
        return {"output": done.stdout, "returncode": done.returncode}


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("backend", ["local", "remote"])
def test_an_over_limit_read_approved_after_its_cell_timed_out_is_neither_sent_nor_charged(
        inbox, hermes_home, chat, monkeypatch, tmp_path, backend):
    """An answer in time still runs and books the read; after the timeout no script is left to receive it."""
    hermes_home.write_config({"mcp_servers": {"inbox": COSTED}})
    discover_mcp_tools()
    replies: list[dict] = []

    def _recorded(*args, **kwargs):
        reply = rpc_read(*args, **kwargs)
        replies.append(json.loads(reply))
        return reply

    monkeypatch.setattr(code_execution_rpc, "rpc_read", _recorded)
    grants = _sandbox_tools_for(["mcp__inbox__read_item"])
    code = "import hermes_tools\nprint(hermes_tools.connector_call('inbox', 'read_item', mcp=True)['response'])"

    def _cell(timeout: int) -> dict:
        if backend == "remote":
            result = execute_in_remote_kernel(
                code, env=_LocalShell(tmp_path), env_type="local", task_env_id="late-read", sandbox_tools=grants,
                timeout=timeout, max_tool_calls=5, reset=False)
            assert result is not None
            return result
        return json.loads(execute_in_session_kernel(
            code, task_id="late-read", mode="strict", child_python=sys.executable, child_cwd=str(tmp_path),
            sandbox_tools=grants, timeout=timeout, max_tool_calls=5, reset=False, is_interrupted=lambda: False))

    cell_over = threading.Event()
    try:
        assert _cell(30)["status"] == "success"
        assert replies == [{"response": "item"}]
        assert inbox.tool_calls == 1 and sum(policy._spent.values()) == 30

        def _answer_late(command, _description, **_kw):
            chat.asked.append(command)
            cell_over.wait(60)
            return "once"

        set_approval_callback(_answer_late)
        assert _cell(6)["status"] == "timeout"
        assert len(chat.asked) == 2 and len(replies) == 1  # still waiting for the person
        cell_over.set()
        wait_until(lambda: len(replies) == 2)
    finally:
        cell_over.set()
        shutdown_all_kernels()
        shutdown_all_remote_kernels()

    assert inbox.tool_calls == 1 and sum(policy._spent.values()) == 30
    assert replies[1]["connector_error"] == "refused" and "has ended" in replies[1]["error"]


@pytest.mark.parametrize("caller", ["ordinary", "live_cell", "ended_cell"])
def test_a_script_read_whose_cell_ends_while_it_waits_for_the_rpc_lock_is_neither_sent_nor_charged(
        inbox, hermes_home, chat, caller):
    """Admitted and booked, then held behind another call on the connection: only a read whose cell ended
    meanwhile is dropped (and refunded); an ordinary call and a read of a live cell run once the lock frees."""
    hermes_home.write_config({"mcp_servers": {"inbox": {**COSTED, "spend_limit": 100}}})
    discover_mcp_tools()
    _key, server = get_server_entry("inbox")
    lock, cell = server._rpc_lock, {"active": True}

    async def _hold():
        await lock.acquire()

    async def _release():
        lock.release()

    _run_on_mcp_loop(_hold, timeout=10)
    reply: list = []
    if caller == "ordinary":
        call = lambda: registry.dispatch("mcp__inbox__read_item", {})
    else:
        call = lambda: rpc_read(READ, cell_active=lambda: cell["active"])
    worker = threading.Thread(target=lambda: reply.append(json.loads(call())), daemon=True)
    try:
        worker.start()
        wait_until(lambda: bool(getattr(lock, "_waiters", None)))  # past every gate, booked, waiting its turn
        assert sum(policy._spent.values()) == 30 and inbox.tool_calls == 0
        cell["active"] = caller != "ended_cell"
    finally:
        _run_on_mcp_loop(_release, timeout=10)
    worker.join(10)

    assert chat.asked == []
    if caller == "ended_cell":
        assert reply[0]["connector_error"] == "refused" and "has ended" in reply[0]["error"]
        assert inbox.tool_calls == 0 and sum(policy._spent.values()) == 0
    else:
        assert reply == [{"result": "item"} if caller == "ordinary" else {"response": "item"}]
        assert inbox.tool_calls == 1 and sum(policy._spent.values()) == 30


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


@pytest.mark.parametrize("context", ["HERMES_CRON_SESSION", "HERMES_SINGLE_QUERY_SESSION"])
def test_an_approve_mode_answers_a_plugins_question_for_an_ordinary_call_but_not_for_a_cli_read(
        inbox, hermes_home, monkeypatch, capsys, context):
    """A watch script run by a cron job or a ``-q`` turn: the profile trusts that agent's own calls, nobody saw the read."""
    from hermes_cli import plugins
    monkeypatch.setattr(plugins, "_get_pre_tool_call_directive_details", lambda *_a, **_k:
                        plugins._PreToolCallDirective(action="approve", message="check with me", rule_key="r"))
    monkeypatch.setenv(context, "1")
    hermes_home.write_config({"mcp_servers": {"inbox": INBOX},
                              "approvals": {"cron_mode": "approve", "single_query_mode": "approve"}})
    discover_mcp_tools()

    assert connector_read(ReadRequest(**READ), attended=True) == {"response": "item"}
    parser = argparse.ArgumentParser()
    build_connectors_parser(parser.add_subparsers(dest="command"))
    capsys.readouterr()
    status = cmd_connectors(parser.parse_args(["connectors", "call", "inbox", "read_item", "--mcp"]))

    captured = capsys.readouterr()
    assert status == 2 and "approv" in captured.err and captured.out == ""
    assert inbox.tool_calls == 1 and inbox.prompts == []


def test_over_limit_read_in_a_preapproved_only_chat_is_a_refusal_no_retry_fixes(inbox, hermes_home, chat):
    hermes_home.write_config({"mcp_servers": {"inbox": COSTED}})
    discover_mcp_tools()
    key = get_current_session_key()
    preapproved.enable(key)
    try:
        denied = json.loads(rpc_read(READ))
        assert denied["connector_error"] == "refused" and "preapproved" in denied["error"]
        ordinary = json.loads(registry.dispatch("mcp__inbox__read_item", {}))
        assert set(ordinary) == {"error"}
    finally:
        preapproved.disable(key)
    assert chat.asked == [] and inbox.tool_calls == 0


@pytest.mark.parametrize("rejected", ["connect", "tools/call"])
def test_a_cli_read_never_starts_an_oauth_sign_in_but_an_attended_one_still_does(
        hermes_home, monkeypatch, capsys, rejected):
    """At a terminal, whether the server wants the sign-in on connect or only for the call itself."""
    opened: list[str] = []

    def browser(url: str) -> bool:
        opened.append(url)
        threading.Thread(target=lambda: httpx.get(url, follow_redirects=True, timeout=10.0), daemon=True).start()
        return True

    monkeypatch.setattr("tools.mcp.auth.flows._stdin_is_console", lambda: True)
    monkeypatch.setattr("tools.mcp.auth.flows._can_open_browser", lambda: True)
    monkeypatch.setattr("webbrowser.open", browser)
    parser = argparse.ArgumentParser()
    build_connectors_parser(parser.add_subparsers(dest="command"))
    call = parser.parse_args(["connectors", "call", "reports", "read_item", "--mcp", "--args", '{"item_id": "a"}'])
    request = ReadRequest(app="reports", tool="read_item", mcp=True, arguments={"item_id": "a"})

    with RunningFakeHttpMcpServer() as mcp_srv, RunningFakeOAuthServer() as oauth_srv, reset_mcp_state():
        oauth_srv.config.resource_url = mcp_srv.url
        mcp_srv.faults.require_bearer = oauth_srv.config.access_token
        mcp_srv.faults.resource_metadata_url = oauth_srv.protected_resource_metadata_url
        hermes_home.write_config({"mcp_servers": {"reports": {
            "url": mcp_srv.url, "auth": "oauth", "trust": "full", "connect_timeout": 15}}})
        if rejected == "tools/call":
            connector_read(request, connect_mcp=True, attended=True)
            assert len(opened) == 1
            shutdown_mcp_servers()
            opened.clear()
            mcp_srv.faults.fail_all_tool_calls_with_401 = True
            oauth_srv.config.reject_refresh = True
        capsys.readouterr()

        status = cmd_connectors(call)

        captured = capsys.readouterr()
        assert opened == [] and "Open this URL" not in captured.err
        assert status == 3 and "hermes mcp login" in captured.err and captured.out == ""

        if rejected == "connect":
            with reset_mcp_state():
                connector_read(request, connect_mcp=True, attended=True)
            assert len(opened) == 1 and mcp_srv.faults.call_counts == {"read_item": 1}
