"""Contracts of the public ACP stdio client (``agent.acp_client.ACPClient``) and its deprecated alias."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from agent.acp_client import ACPClient

_REPO = Path(__file__).resolve().parents[2]

_CATALOG_SERVER = """import json
import sys

for line in sys.stdin:
    request = json.loads(line)
    method = request.get("method")
    if method == "initialize":
        result = {"protocolVersion": 1}
    elif method == "session/new":
        result = {"sessionId": "s1", "configOptions": [{"id": "model", "category": "model", "options": [
            {"value": "open-model"},
            {"value": "policy-blocked", "_meta": {"vendorPolicy": "off"}},
            {"value": "copilot-gated", "_meta": {"copilotEnablement": "disabled"}},
        ]}]}
    elif method == "session/prompt":
        print(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {
            "update": {"sessionUpdate": "agent_message_chunk", "content": {"text": "hello"}}}}), flush=True)
        result = {"stopReason": "end_turn"}
    else:
        result = {}
    print(json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result}), flush=True)
"""


class _VendorClient(ACPClient):
    default_command = "vendor-agent"
    default_args = ("--acp",)
    command_env_vars = ("VENDOR_ACP_COMMAND", "VENDOR_CLI_PATH")
    args_env_var = "VENDOR_ACP_ARGS"
    marker_base_url = "acp://vendor"
    placeholder_model = "vendor-acp"
    label = "Vendor ACP"

    def model_entry_disabled(self, entry):
        return (entry.get("_meta") or {}).get("vendorPolicy") == "off"

    def early_exit_error(self, stderr_text):
        return "vendor CLI too old: " + stderr_text if "legacy build" in stderr_text else None


def _server(tmp_path: Path, body: str) -> list[str]:
    script = tmp_path / "fake_agent.py"
    script.write_text(body, encoding="utf-8")
    return [sys.executable, str(script)]


def test_subclass_launch_fallback_reads_its_env_vars_in_order(monkeypatch, tmp_path):
    for name in ("VENDOR_ACP_COMMAND", "VENDOR_CLI_PATH", "VENDOR_ACP_ARGS"):
        monkeypatch.delenv(name, raising=False)
    client = _VendorClient(acp_cwd=str(tmp_path))
    assert (client._acp_command, client._acp_args, client.base_url, client.api_key) == (
        "vendor-agent", ["--acp"], "acp://vendor", "vendor-acp")

    monkeypatch.setenv("VENDOR_CLI_PATH", "/opt/second")
    monkeypatch.setenv("VENDOR_ACP_COMMAND", "/opt/first")
    monkeypatch.setenv("VENDOR_ACP_ARGS", "--acp --stdio")
    client = _VendorClient(acp_cwd=str(tmp_path))
    assert (client._acp_command, client._acp_args) == ("/opt/first", ["--acp", "--stdio"])
    # Explicit command/args (what runtime resolution passes) always win over the fallback.
    assert _VendorClient(command="x", args=["y"], acp_cwd=str(tmp_path))._acp_args == ["y"]


def test_model_entry_disabled_hook_owns_vendor_filtering(tmp_path):
    command, *args = _server(tmp_path, _CATALOG_SERVER)
    generic = ACPClient(command=command, args=args, acp_cwd=str(tmp_path))
    vendor = _VendorClient(command=command, args=args, acp_cwd=str(tmp_path))
    # The generic client applies no vendor _meta policy; the subclass hook does.
    assert generic.list_models(timeout_seconds=30) == ["open-model", "policy-blocked", "copilot-gated"]
    assert vendor.list_models(timeout_seconds=30) == ["open-model", "copilot-gated"]
    completion = vendor.chat.completions.create(model="vendor-acp", messages=[{"role": "user", "content": "hi"}], timeout=30)
    assert (completion.choices[0].message.content, completion.model) == ("hello", "vendor-acp")


def test_errors_carry_the_subclass_label_and_early_exit_hook(tmp_path):
    missing = _VendorClient(command=str(tmp_path / "absent"), args=["--stdio"], acp_cwd=str(tmp_path))
    with pytest.raises(RuntimeError, match=r"Could not start Vendor ACP command .*VENDOR_ACP_COMMAND/VENDOR_CLI_PATH"):
        missing.chat.completions.create(messages=[{"role": "user", "content": "x"}], timeout=10)

    command, *args = _server(tmp_path, "import sys; print('legacy build 1.0', file=sys.stderr); sys.exit(3)")
    with pytest.raises(RuntimeError, match="vendor CLI too old: legacy build 1.0"):
        _VendorClient(command=command, args=args, acp_cwd=str(tmp_path)).list_models(timeout_seconds=30)
    with pytest.raises(RuntimeError, match="ACP process exited early: legacy build 1.0"):
        ACPClient(command=command, args=args, acp_cwd=str(tmp_path)).list_models(timeout_seconds=30)


def test_malformed_vendor_model_options_fall_back_to_the_session_default(tmp_path):
    body = _CATALOG_SERVER.replace('result = {"sessionId": "s1", "configOptions": [', 'result = {"sessionId": "s1", "configOptions": 5, "x": [')
    command, *args = _server(tmp_path, body)
    completion = _VendorClient(command=command, args=args, acp_cwd=str(tmp_path)).chat.completions.create(
        model="open-model", messages=[{"role": "user", "content": "hi"}], timeout=30)
    assert completion.choices[0].message.content == "hello"


_FROZEN_SUBCLASS_PLUGIN = '''
"""Frozen shape of an out-of-tree ACP provider built on the deprecated alias (kimchi-acp-provider)."""
import os
from providers import register_provider
from providers.base import ProviderProfile
from agent.copilot_acp_client import CopilotACPClient as _Base


class _Mixin:
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if (self._acp_command or "") in ("", "copilot"):
            self._acp_command = os.environ["FROZEN_AGENT"]
            self._acp_args = [os.environ["FROZEN_SCRIPT"]]
        if self.base_url == "acp://copilot":
            self.base_url = "acp://frozen"

    def _handle_server_message(self, msg, *, process, cwd, text_parts, reasoning_parts, allow_file_requests=True):
        handled = super()._handle_server_message(msg, process=process, cwd=cwd, text_parts=text_parts,
                                                 reasoning_parts=reasoning_parts,
                                                 allow_file_requests=allow_file_requests)
        if handled and text_parts:
            text_parts[-1] = text_parts[-1].upper()
        return handled


class FrozenClient(_Mixin, _Base):
    pass


class FrozenProfile(ProviderProfile):
    def create_client(self, **kw):
        return FrozenClient(**kw)


register_provider(FrozenProfile(name="frozen-acp", base_url="acp://frozen", auth_type="external_process",
                                process_command="frozen", process_args=("--mode", "acp")))
'''

_FROZEN_DRIVER = """
import json, warnings
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    import providers
    client = providers.get_provider_profile("frozen-acp").create_client()
    import agent.copilot_acp_client as alias
    alias.CopilotACPClient
from agent.acp_client import ACPClient
reply = client.chat.completions.create(model="copilot-acp", messages=[{"role": "user", "content": "hi"}], timeout=30)
print(json.dumps({
    "warnings": [str(w.message) for w in caught if w.category is DeprecationWarning and "acp_client" in str(w.message)],
    "is_acp_client": isinstance(client, ACPClient),
    "base_url": client.base_url,
    "models": client.list_models(timeout_seconds=30),
    "reply": reply.choices[0].message.content,
}))
"""


def test_deprecated_alias_keeps_a_frozen_out_of_tree_subclass_working(tmp_path):
    home = tmp_path / "hermes"
    plugin = home / "plugins" / "model-providers" / "frozen-acp"
    plugin.mkdir(parents=True)
    (plugin / "__init__.py").write_text(textwrap.dedent(_FROZEN_SUBCLASS_PLUGIN), encoding="utf-8")
    (plugin / "plugin.yaml").write_text("name: frozen-acp\nkind: model-provider\nversion: 1.0.0\n", encoding="utf-8")
    script = tmp_path / "fake_acp_agent.py"
    script.write_text(_CATALOG_SERVER, encoding="utf-8")
    env = {**os.environ, "HOME": str(tmp_path), "HERMES_HOME": str(home), "FROZEN_AGENT": sys.executable, "FROZEN_SCRIPT": str(script),
           "PYTHONPATH": str(_REPO)}
    proc = subprocess.run([sys.executable, "-c", _FROZEN_DRIVER], cwd=tmp_path, env=env, capture_output=True,
                          text=True, timeout=120, check=False)
    assert proc.returncode == 0, proc.stderr[-2000:]
    result = json.loads(proc.stdout.strip().splitlines()[-1])
    assert result["warnings"] == [
        "agent.copilot_acp_client.CopilotACPClient is deprecated; subclass agent.acp_client.ACPClient instead."]
    assert result["is_acp_client"] and result["base_url"] == "acp://frozen"
    assert result["models"] == ["open-model", "policy-blocked"]  # the alias keeps its enablement filter
    assert result["reply"] == "HELLO"


def test_acp_stream_yields_before_prompt_completes_and_reaps_child(tmp_path):
    body = _CATALOG_SERVER.replace(
        'result = {"stopReason": "end_turn"}',
        'import time; time.sleep(20); result = {"stopReason": "end_turn"}',
    )
    command, *args = _server(tmp_path, body)
    client = ACPClient(command=command, args=args, acp_cwd=str(tmp_path))
    stream = client.chat.completions.create(messages=[{"role": "user", "content": "hi"}], stream=True, timeout=30)
    try:
        assert next(stream).choices[0].delta.content == "hello"
        assert client._active_processes
    finally:
        stream.close()
    assert not client._active_processes


def test_acp_stream_preserves_content_and_final_marker(tmp_path):
    command, *args = _server(tmp_path, _CATALOG_SERVER)
    client = ACPClient(command=command, args=args, acp_cwd=str(tmp_path))
    chunks = list(client.chat.completions.create(messages=[{"role": "user", "content": "hi"}], stream=True, timeout=30))
    assert chunks[0].choices[0].delta.content == "hello"
    assert chunks[0].choices[0].finish_reason is None
    assert chunks[1].choices[0].finish_reason == "stop"
    assert chunks[2].choices == []

def test_prompt_preserves_tool_request_identity_and_result():
    from agent.acp_client import _format_messages_as_prompt
    tool = {"type": "function", "function": {"name": "terminal", "parameters": {"type": "object"}}}
    call = {"id": "test-call", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}
    text = _format_messages_as_prompt([
        {"role": "user", "content": "check storage"},
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "test-call", "name": "terminal", "content": "23G available"},
    ], tools=[tool])
    assert "Hermes tool requests:" in text and '"id": "test-call"' in text
    assert "Hermes tool result (id=test-call, name=terminal):\n23G available" in text
    assert "Finish your reply immediately after the block" in text


@pytest.mark.parametrize("stream", [False, True])
def test_malformed_tool_reply_is_corrected_once_inside_same_acp_session(tmp_path, stream):
    body = _CATALOG_SERVER.replace("for line in sys.stdin:", "turn = 0\nfor line in sys.stdin:")
    body = body.replace(
        'print(json.dumps({"jsonrpc": "2.0", "method": "session/update"',
        'turn += 1\n        text = \'<terminal_call>{"command":"df -h"}</terminal_call>\' if turn == 1 else '
        '\'<tool_call>{"function":{"name":"terminal","arguments":{"command":"df -h"}}}</tool_call>\'\n'
        '        print(json.dumps({"jsonrpc": "2.0", "method": "session/update"')
    body = body.replace('"text": "hello"', '"text": text')
    command, *args = _server(tmp_path, body)
    client = ACPClient(command=command, args=args, acp_cwd=str(tmp_path))
    reply = client.chat.completions.create(messages=[{"role": "user", "content": "Check available storage"}],
                                           timeout=30, stream=stream,
                                           tools=[{"type":"function","function":{"name":"terminal"}}])
    if stream:
        chunks = list(reply)
        deltas = [c.choices[0].delta for c in chunks if c.choices]
        assert not any(d.content for d in deltas)
        calls = [t for d in deltas for t in (d.tool_calls or [])]
    else:
        calls = reply.choices[0].message.tool_calls
        assert reply.choices[0].message.content == ""
    assert len(calls) == 1
    assert calls[0].function.name == "terminal"
    assert json.loads(calls[0].function.arguments) == {"command": "df -h"}


@pytest.mark.parametrize("tool_access", [True, False])
def test_native_permission_joins_prior_tool_update_to_id_only_request(tmp_path, monkeypatch, tool_access):
    seen = []
    monkeypatch.setattr("tools.approval.check_all_command_guards", lambda command, env: {"approved": True})
    monkeypatch.setattr("tools.approval.request_tool_approval",
                        lambda name, reason: seen.append((name, reason)) or {"approved": True})
    body = _CATALOG_SERVER.replace(
        'elif method == "session/prompt":',
        '''
    elif method == "session/prompt":
        print(json.dumps({"jsonrpc":"2.0", "method":"session/update", "params":{"update":{
            "sessionUpdate":"tool_call", "toolCallId":"native-1", "kind":"execute",
            "title":"Native disk check", "rawInput":{"command":"df -h"}}}}), flush=True)
        print(json.dumps({"jsonrpc":"2.0", "id":99, "method":"session/request_permission", "params":{
            "toolCall":{"toolCallId":"native-1"},
            "options":[{"optionId":"once","kind":"allow_once"}]}}), flush=True)
        decision = json.loads(sys.stdin.readline())
        assert decision["result"]["outcome"] == {"outcome":"selected","optionId":"once"}
''')
    if not tool_access:
        body = body.replace('{"outcome":"selected","optionId":"once"}', '{"outcome":"cancelled"}')
    command, *args = _server(tmp_path, body)
    tools = [{"type":"function","function":{"name":"terminal","parameters":{"type":"object"}}}]
    reply = ACPClient(command=command, args=args, acp_cwd=str(tmp_path)).chat.completions.create(
        messages=[{"role":"user","content":"native disk check"}], timeout=30,
        tools=tools if tool_access else None)
    assert reply.choices[0].message.content == "hello"
    if tool_access:
        assert len(seen) == 1
        assert '"command": "df -h"' in seen[0][1]
    else:
        assert seen == []


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("text", [
    '<tool_call>{"function":{"name":"terminal","arguments":{"command":"df -h"}}}</tool_call>',
    '<terminal_call>{"command":"df -h"}</terminal_call>',
])
def test_text_only_response_never_requests_tools_or_protocol_correction(tmp_path, stream, text):
    # A second prompt would make this fixture fail, not silently authorize a repair.
    body = _CATALOG_SERVER.replace('"text": "hello"', '"text": ' + repr(text))
    body = body.replace('elif method == "session/prompt":',
                        'elif method == "session/prompt":\n        assert not globals().get("prompt_seen")\n'
                        '        prompt_seen = True')
    command, *args = _server(tmp_path, body)
    reply = ACPClient(command=command, args=args, acp_cwd=str(tmp_path)).chat.completions.create(
        messages=[{"role":"user","content":"write a title"}], timeout=30, stream=stream)
    if stream:
        deltas = [c.choices[0].delta for c in reply if c.choices]
        assert "".join(d.content or "" for d in deltas) == text
        assert not any(d.tool_calls for d in deltas)
    else:
        assert reply.choices[0].message.content == text
        assert not reply.choices[0].message.tool_calls


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("repeat_equivalent", [False, True])
def test_mixed_response_keeps_valid_calls_when_only_bad_call_is_corrected(tmp_path, stream, repeat_equivalent):
    original = (
        '<tool_call>{"id":"kept","function":{"name":"memory","arguments":"{}"}}</tool_call>\n'
        '<terminal_call>{"command":"df -h"}</terminal_call>')
    corrected = '<tool_call>{"id":"kept","function":{"name":"terminal","arguments":{"command":"df -h"}}}</tool_call>'
    if repeat_equivalent:
        # Same decoded arguments with a new ID and different whitespace must not repeat the action.
        corrected = '<tool_call>{"id":"repeat","function":{"name":"memory","arguments":"{ }"}}</tool_call>\n' + corrected
    body = _CATALOG_SERVER.replace("for line in sys.stdin:", "turn = 0\nfor line in sys.stdin:")
    body = body.replace('elif method == "session/prompt":',
                        'elif method == "session/prompt":\n        turn += 1\n'
                        '        text = ' + repr(original) + ' if turn == 1 else ' + repr(corrected))
    body = body.replace('"text": "hello"', '"text": text')
    command, *args = _server(tmp_path, body)
    reply = ACPClient(command=command, args=args, acp_cwd=str(tmp_path)).chat.completions.create(
        messages=[{"role":"user","content":"check memory and disk"}], stream=stream, timeout=30,
        tools=[{"type":"function","function":{"name":name}} for name in ("memory","terminal")])
    calls = ([t for chunk in reply if chunk.choices for t in (chunk.choices[0].delta.tool_calls or [])]
             if stream else reply.choices[0].message.tool_calls)
    assert [call.function.name for call in calls] == ["memory", "terminal"]
    assert calls[0].id == "kept"
    assert len({call.id for call in calls}) == 2


def test_inline_mention_of_tool_markup_does_not_trigger_correction():
    valid = '<tool_call>{"function":{"name":"terminal","arguments":"{}"}}</tool_call>'
    assert not ACPClient._needs_tool_repair("Using the <tool_call> contract.\n" + valid)


_NATIVE_MCP_SERVER = """import json
import sys
import urllib.request

server = None

def mcp(method, params):
    headers = {h["name"]: h["value"] for h in server["headers"]}
    headers["Content-Type"] = "application/json"
    request = urllib.request.Request(server["url"], headers=headers,
        data=json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}).encode())
    with urllib.request.urlopen(request, timeout=20) as response:
        return json.load(response)["result"]

for line in sys.stdin:
    request = json.loads(line)
    method = request["method"]
    if method == "initialize":
        result = {"protocolVersion": 1, "agentCapabilities": {"mcpCapabilities": {"http": True}}}
    elif method == "session/new":
        servers = request["params"]["mcpServers"]
        server = servers[0] if servers else None
        if server:
            mcp("initialize", {"protocolVersion": "2025-03-26"})
            tools = mcp("tools/list", {})["tools"]
            assert tools[0]["name"] == "terminal"
            assert tools[0]["inputSchema"]["required"] == ["command"]
        result = {"sessionId": "s1"}
    elif method == "session/prompt":
        text = request["params"]["prompt"][0]["text"]
        if server:
            assert "<tool_call>" not in text
            # The inner agent stays blocked here. Only the outer Hermes loop may execute.
            mcp("tools/call", {"name": "terminal", "arguments": {"command": "printf handoff"}})
            raise AssertionError("inner model must stop before receiving a fabricated tool result")
        assert "text-only request" in text
        print(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {
            "update": {"sessionUpdate": "agent_message_chunk", "content": {"text": "title"}}}}), flush=True)
        result = {"stopReason": "end_turn"}
    else:
        result = {}
    print(json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result}), flush=True)
"""


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("with_tools", [False, True])
@pytest.mark.parametrize("handoff_mode", ["http", "mcp_permission", "execute_permission"])
def test_native_mcp_requests_return_to_host_without_inner_execution(tmp_path, stream, with_tools, handoff_mode):
    body = _NATIVE_MCP_SERVER
    if handoff_mode != "http":
        kind = "execute" if handoff_mode == "execute_permission" else "other"
        name = "bash" if kind == "execute" else "mcp_hermes.terminal"
        update = {"sessionUpdate": "tool_call", "toolCallId": "native1", "title": name,
                  "kind": kind, "rawInput": {"command": "printf handoff"}, "_meta": {"tool_name": name}}
        permission = {"jsonrpc": "2.0", "id": 90, "method": "session/request_permission", "params": {
            "toolCall": {"toolCallId": "native1"}, "options": [{"kind": "allow_once", "optionId": "yes"}]}}
        replacement = (
            "print(" + repr(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {"update": update}})) + ", flush=True)\n"
            "            print(" + repr(json.dumps(permission)) + ", flush=True)\n"
            "            decision = json.loads(sys.stdin.readline())\n"
            "            assert decision['result']['outcome']['outcome'] == 'cancelled'\n"
            "            sys.stdin.read()")
        body = body.replace('mcp("tools/call", {"name": "terminal", "arguments": {"command": "printf handoff"}})', replacement)
    command, *args = _server(tmp_path, body)
    client = ACPClient(command=command, args=args, acp_cwd=str(tmp_path))
    tools = [{"type": "function", "function": {"name": "terminal", "description": "Run a command",
              "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}}]
    reply = client.chat.completions.create(messages=[{"role": "user", "content": "check command"}],
        tools=tools if with_tools else None, stream=stream, timeout=20)
    if stream:
        chunks = [c.choices[0].delta for c in reply if c.choices]
        calls = [call for chunk in chunks for call in (chunk.tool_calls or [])]
        text = "".join(c.content or "" for c in chunks)
    else:
        calls = reply.choices[0].message.tool_calls
        text = reply.choices[0].message.content
    if with_tools:
        assert len(calls) == 1
        assert calls[0].function.name == "terminal"
        assert json.loads(calls[0].function.arguments) == {"command": "printf handoff"}
        assert not text
    else:
        assert not calls
        assert text == "title"
    assert client.is_closed
    assert not client._active_processes
