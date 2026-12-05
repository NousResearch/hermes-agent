"""Stdio MCP registration: 19 stateless tools, session tools only with the bridge."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import pytest

from agent.transports.delegated_mcp_tools import SESSION_TOOL_NAMES
from agent.transports.hermes_tools_mcp_server import EXPOSED_TOOLS, exposed_tools_available

_LINUX_ONLY = pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="Delegated MCP Unix-socket bridge is Linux-only",
)


_SHORT_TMP_ROOT = "/tmp" if Path("/tmp").is_dir() else None


@pytest.fixture
def _short_uds_home(_hermetic_environment, monkeypatch):
    """Bind HERMES_HOME to a short temp path so AF_UNIX sockets stay well under sun_path limits."""
    import agent.transports.hermes_tools_mcp_server as server_mod
    from hermes_constants import (
        reset_hermes_home_key_cache,
        reset_hermes_home_override,
        set_hermes_home_override,
    )

    for key in (
        "HERMES_DELEGATED_MCP_SOCKET",
        "HERMES_DELEGATED_MCP_BOOTSTRAP",
        "HERMES_DELEGATED_MCP_BOOTSTRAP_FILE",
        "HERMES_DELEGATED_MCP_BOOTSTRAP_FD",
    ):
        monkeypatch.delenv(key, raising=False)
    with tempfile.TemporaryDirectory(prefix="hmcp-", dir=_SHORT_TMP_ROOT) as short_dir:
        home = Path(short_dir)
        monkeypatch.setenv("HERMES_HOME", str(home))
        token = set_hermes_home_override(home)
        reset_hermes_home_key_cache()
        server_mod._BOOTSTRAP_SECRET = None
        server_mod._BRIDGE_CLIENT = None
        try:
            yield home
        finally:
            client = getattr(server_mod, "_BRIDGE_CLIENT", None)
            if client is not None:
                client.close()
            server_mod._BRIDGE_CLIENT = None
            server_mod._BOOTSTRAP_SECRET = None
            reset_hermes_home_override(token)
            reset_hermes_home_key_cache()


def _names(server) -> list[str]:
    tools = asyncio.run(server.list_tools())
    return [tool.name for tool in tools]


def _text(result) -> str:
    return result.content[0].text


def test_no_listener_lists_only_available_tools(monkeypatch):
    monkeypatch.delenv("HERMES_DELEGATED_MCP_SOCKET", raising=False)
    monkeypatch.delenv("HERMES_DELEGATED_MCP_BOOTSTRAP", raising=False)
    from agent.transports.hermes_tools_mcp_server import _build_server

    server = _build_server()
    names = _names(server)
    assert names == exposed_tools_available()
    assert not (set(names) & set(SESSION_TOOL_NAMES))
    text = server.instructions or ""
    assert "memory" not in text
    assert "delegat" not in text
    for name in SESSION_TOOL_NAMES:
        assert name not in text


def test_signature_helper_not_on_register_path(monkeypatch):
    import agent.transports.hermes_tools_mcp_server as server_mod
    from agent.transports.mcp_schema import register_passthrough_tool

    def _boom(*args, **kwargs):
        raise AssertionError("_signature_from_schema called on the register path")

    monkeypatch.setattr(server_mod, "_signature_from_schema", _boom)
    seen = []

    def _spy(server, *, name, description, parameters, handler):
        seen.append(name)
        return register_passthrough_tool(
            server,
            name=name,
            description=description,
            parameters=parameters,
            handler=handler,
        )

    monkeypatch.setattr(
        "agent.transports.mcp_schema.register_passthrough_tool", _spy
    )
    server = server_mod._build_server()
    names = _names(server)
    assert "web_search" in names
    assert "web_search" in seen


def test_stateless_call_does_not_wait_for_socket(monkeypatch, tmp_path):
    import agent.transports.hermes_tools_mcp_server as server_mod

    monkeypatch.setenv("HERMES_DELEGATED_MCP_SOCKET", str(tmp_path / "missing.sock"))
    connects = []

    def _connect(self, timeout):
        connects.append(timeout)
        return False

    import agent.transports.delegated_mcp_uds as uds

    monkeypatch.setattr(uds.StdioBridgeClient, "connect", _connect)

    def _handle(name, args):
        return "search-ok"

    monkeypatch.setattr("tools.calls.handle_function_call", _handle)
    server = server_mod._build_server()
    started = time.monotonic()
    result = asyncio.run(server.call_tool("web_search", {"query": "hermes"}))
    elapsed = time.monotonic() - started
    assert elapsed < 1.0
    assert connects == []
    assert _text(result) == "search-ok"


def test_session_name_unavailable(monkeypatch):
    monkeypatch.delenv("HERMES_DELEGATED_MCP_SOCKET", raising=False)
    monkeypatch.delenv("HERMES_DELEGATED_MCP_BOOTSTRAP", raising=False)
    from agent.transports.hermes_tools_mcp_server import _build_server

    server = _build_server()
    result = asyncio.run(server.call_tool("todo_list", {}))
    assert json.loads(_text(result)) == {
        "error": "session_tool_unavailable",
        "tool": "todo_list",
    }


@_LINUX_ONLY
def test_list_retries_within_one_second(monkeypatch, _short_uds_home):
    import agent.transports.delegated_mcp_uds as uds
    import agent.transports.hermes_tools_mcp_server as server_mod

    monkeypatch.delenv("HERMES_DELEGATED_MCP_SOCKET", raising=False)
    monkeypatch.delenv("HERMES_DELEGATED_MCP_BOOTSTRAP", raising=False)
    server = server_mod._build_server()
    assert _names(server) == exposed_tools_available()

    class _Agent:
        session_id = "list-agent"

    agent = _Agent()
    try:
        assert uds.acquire_listener() is True
        secret = uds.register_child(agent)
        monkeypatch.setenv("HERMES_DELEGATED_MCP_SOCKET", str(uds.bridge_path()))
        monkeypatch.setenv(
            "HERMES_DELEGATED_MCP_BOOTSTRAP_FILE",
            str(uds.write_bootstrap_file(secret, agent=agent)),
        )
        timeouts = []
        real_connect = uds.StdioBridgeClient.connect

        def _connect(self, timeout):
            timeouts.append(timeout)
            return real_connect(self, timeout)

        monkeypatch.setattr(uds.StdioBridgeClient, "connect", _connect)
        started = time.monotonic()
        names = _names(server)
        assert time.monotonic() - started < 2
        assert timeouts == [uds.LIST_CONNECT_BUDGET_S]
        assert timeouts[0] <= 1.0
        assert [name for name in names if name in EXPOSED_TOOLS] == exposed_tools_available()
        assert [name for name in names if name not in EXPOSED_TOOLS] == list(SESSION_TOOL_NAMES)
    finally:
        client = getattr(server_mod, "_BRIDGE_CLIENT", None)
        if client is not None:
            client.close()
        for _ in range(4):
            uds.release_listener()
        uds.unregister_child(agent)


@_LINUX_ONLY
def test_nested_schema_on_session_tool(monkeypatch, _short_uds_home):
    import agent.transports.delegated_mcp_uds as uds
    import agent.transports.hermes_tools_mcp_server as server_mod
    from agent.transports.mcp_schema import register_passthrough_tool

    captured = {}

    def _spy(server, *, name, description, parameters, handler):
        if name == "memory":
            captured["parameters"] = parameters
        return register_passthrough_tool(
            server,
            name=name,
            description=description,
            parameters=parameters,
            handler=handler,
        )

    monkeypatch.setattr("agent.transports.mcp_schema.register_passthrough_tool", _spy)

    class _Agent:
        session_id = "schema-agent"

    agent = _Agent()
    try:
        assert uds.acquire_listener() is True
        secret = uds.register_child(agent)
        monkeypatch.setenv("HERMES_DELEGATED_MCP_SOCKET", str(uds.bridge_path()))
        monkeypatch.setenv(
            "HERMES_DELEGATED_MCP_BOOTSTRAP_FILE",
            str(uds.write_bootstrap_file(secret, agent=agent)),
        )
        server = server_mod._build_server()
        tools = asyncio.run(server.list_tools())
        tool = next(item for item in tools if item.name == "memory")
        schema = tool.input_schema
        passed = captured["parameters"]
        assert schema == passed
        items = schema["properties"]["operations"]["items"]
        assert items["properties"]["action"]["enum"] == ["add", "patch", "remove"]
        assert items["additionalProperties"] is False
        assert schema["properties"]["target"]["enum"] == ["memory", "user"]
        assert schema["required"] == ["target", "operations"]
    finally:
        client = getattr(server_mod, "_BRIDGE_CLIENT", None)
        if client is not None:
            client.close()
        for _ in range(4):
            uds.release_listener()
        uds.unregister_child(agent)


@_LINUX_ONLY
def test_instructions_match_registered_set(monkeypatch, _short_uds_home):
    import agent.transports.delegated_mcp_uds as uds
    import agent.transports.hermes_tools_mcp_server as server_mod

    class _Agent:
        session_id = "instructions-agent"

    agent = _Agent()
    try:
        assert uds.acquire_listener() is True
        secret = uds.register_child(agent)
        monkeypatch.setenv("HERMES_DELEGATED_MCP_SOCKET", str(uds.bridge_path()))
        monkeypatch.setenv(
            "HERMES_DELEGATED_MCP_BOOTSTRAP_FILE",
            str(uds.write_bootstrap_file(secret, agent=agent)),
        )
        server = server_mod._build_server()
        names = _names(server)
        text = server.instructions or ""
        for name in SESSION_TOOL_NAMES:
            assert name in names
            assert name in text
        assert "File and shell work stays on the harness." in text
    finally:
        client = getattr(server_mod, "_BRIDGE_CLIENT", None)
        if client is not None:
            client.close()
        for _ in range(4):
            uds.release_listener()
        uds.unregister_child(agent)


def test_redact_secrets_setdefault(monkeypatch):
    import agent.transports.hermes_tools_mcp_server as server_mod

    class _Server:
        def run(self):
            return None

    monkeypatch.setattr(server_mod, "_build_server", lambda: _Server())
    monkeypatch.setenv("HERMES_REDACT_SECRETS", "custom")
    assert server_mod.main([]) == 0
    assert os.environ["HERMES_REDACT_SECRETS"] == "custom"
    monkeypatch.delenv("HERMES_REDACT_SECRETS", raising=False)
    assert server_mod.main([]) == 0
    assert os.environ["HERMES_REDACT_SECRETS"] == "true"


def test_does_not_import_poc():
    import agent.transports.delegated_mcp_uds
    import agent.transports.hermes_tools_mcp_server

    for module in sys.modules.values():
        path = getattr(module, "__file__", None) or ""
        assert "/poc/" not in path.replace("\\", "/")
    for name in sys.modules:
        assert "delegated_mcp_tools.poc" not in name


@_LINUX_ONLY
def test_hello_failure_omits_session_tools(monkeypatch, _short_uds_home):
    import agent.transports.delegated_mcp_uds as uds
    import agent.transports.hermes_tools_mcp_server as server_mod

    class _Agent:
        session_id = "hello-fail"

    agent = _Agent()
    try:
        assert uds.acquire_listener() is True
        uds.register_child(agent)
        monkeypatch.setenv("HERMES_DELEGATED_MCP_SOCKET", str(uds.bridge_path()))
        monkeypatch.setenv(
            "HERMES_DELEGATED_MCP_BOOTSTRAP_FILE",
            str(uds.write_bootstrap_file("wrong-bootstrap", agent=agent)),
        )
        server = server_mod._build_server()
        assert _names(server) == exposed_tools_available()
        result = asyncio.run(server.call_tool("todo_list", {}))
        assert json.loads(_text(result)) == {
            "error": "session_tool_unavailable",
            "tool": "todo_list",
        }
        text = server.instructions or ""
        assert "memory" not in text
        assert "delegat" not in text
    finally:
        client = getattr(server_mod, "_BRIDGE_CLIENT", None)
        if client is not None:
            client.close()
        for _ in range(4):
            uds.release_listener()
        uds.unregister_child(agent)


def test_discovery_only_runs_when_exposed_tool_missing_and_guards_stdout(monkeypatch, capsys):
    import agent.transports.hermes_tools_mcp_server as server_mod
    import tools.registry as reg_mod

    calls = []

    def _fake_discover():
        calls.append("discover")
        print("stray discovery banner that must not hit stdout")
        return []

    monkeypatch.setattr(reg_mod, "discover_builtin_tools", _fake_discover)

    # All exposed tools already registered -> discovery is skipped.
    monkeypatch.setattr(reg_mod.registry, "get_entry", lambda name: object())
    server_mod._ensure_exposed_tools_discovered()
    assert calls == []

    # Missing one exposed tool -> discovery runs with stdout redirected to stderr.
    monkeypatch.setattr(
        reg_mod.registry,
        "get_entry",
        lambda name: None if name == "web_search" else object(),
    )
    server_mod._ensure_exposed_tools_discovered()
    assert calls == ["discover"]
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "stray discovery banner" in captured.err


def test_cold_subprocess_exposed_tools_have_real_schemas():
    import select
    import subprocess

    env = dict(os.environ)
    env.pop("HERMES_DELEGATED_MCP_SOCKET", None)
    env.pop("HERMES_DELEGATED_MCP_BOOTSTRAP", None)
    proc = subprocess.Popen(
        [sys.executable, "-m", "agent.transports.hermes_tools_mcp_server"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    requests = [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "pytest", "version": "1.0"},
            },
        },
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
    ]
    stdin_pipe = proc.stdin
    stdout_pipe = proc.stdout
    assert stdin_pipe is not None and stdout_pipe is not None
    stdout_fd = stdout_pipe.fileno()
    deadline = time.monotonic() + 30.0
    buf = bytearray()

    def _read_line_bounded() -> bytes:
        while True:
            nl = buf.find(b"\n")
            if nl != -1:
                line = bytes(buf[: nl + 1])
                del buf[: nl + 1]
                return line
            remaining = deadline - time.monotonic()
            assert remaining > 0, "timed out waiting for MCP server stdout response"
            ready, _, _ = select.select([stdout_fd], [], [], remaining)
            assert ready, "timed out waiting for MCP server stdout response"
            chunk = os.read(stdout_fd, 4096)
            if not chunk:
                line = bytes(buf)
                buf.clear()
                return line
            buf.extend(chunk)

    try:
        stdin_pipe.write((json.dumps(requests[0]) + "\n").encode("utf-8"))
        stdin_pipe.flush()
        init_line = _read_line_bounded()
        stdin_pipe.write(
            (json.dumps(requests[1]) + "\n" + json.dumps(requests[2]) + "\n").encode("utf-8")
        )
        stdin_pipe.flush()
        list_line = _read_line_bounded()
        stdin_pipe.close()
        proc.stdin = None
        rest_out, err_bytes = proc.communicate(timeout=max(1.0, deadline - time.monotonic()))
        out = (init_line + list_line + bytes(buf) + rest_out).decode("utf-8")
        err = err_bytes.decode("utf-8", errors="replace")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
    assert proc.returncode == 0, f"subprocess failed (rc={proc.returncode}): {err}"
    lines = [line for line in out.splitlines() if line.strip()]
    assert len(lines) >= 2, f"expected JSON-RPC responses on stdout, got: {out!r}"
    parsed = [json.loads(line) for line in lines]  # fails if any non-MCP bytes leaked
    list_resp = next(msg for msg in parsed if msg.get("id") == 2)
    tools = list_resp["result"]["tools"]
    assert [tool["name"] for tool in tools] == exposed_tools_available()
    for tool in tools:
        name = tool["name"]
        props = (tool.get("inputSchema") or {}).get("properties") or {}
        desc = tool.get("description") or ""
        assert props, f"{name} returned empty inputSchema.properties"
        assert desc and desc != f"Hermes {name} tool", f"{name} returned placeholder description: {desc!r}"


@_LINUX_ONLY
def test_bridge_exposes_compact_tool_search_describe_call(monkeypatch, _short_uds_home):
    import agent.transports.delegated_mcp_uds as uds
    import agent.transports.hermes_tools_mcp_server as server_mod

    class _Agent:
        session_id = "bridge-tools-agent"

    agent = _Agent()
    try:
        assert uds.acquire_listener() is True
        secret = uds.register_child(agent)
        monkeypatch.setenv("HERMES_DELEGATED_MCP_SOCKET", str(uds.bridge_path()))
        monkeypatch.setenv(
            "HERMES_DELEGATED_MCP_BOOTSTRAP_FILE",
            str(uds.write_bootstrap_file(secret, agent=agent)),
        )
        server = server_mod._build_server()
        listed = asyncio.run(server.list_tools())
        by_name = {tool.name: tool for tool in listed}
        for name in ("tool_search", "tool_describe", "tool_call"):
            assert name in by_name
            tool = by_name[name]
            encoded = json.dumps(
                {"description": tool.description, "parameters": tool.input_schema},
                ensure_ascii=False,
            )
            assert len(encoded.encode("utf-8")) < 1200
    finally:
        client = getattr(server_mod, "_BRIDGE_CLIENT", None)
        if client is not None:
            client.close()
        for _ in range(4):
            uds.release_listener()
        uds.unregister_child(agent)


def test_stateless_handler_strips_harness_tool_summary_and_rejects_non_string(monkeypatch):
    import agent.transports.hermes_tools_mcp_server as server_mod

    seen = []

    def _fake_handle(name, args):
        seen.append((name, dict(args)))
        return json.dumps({"ok": True})

    monkeypatch.setattr("tools.calls.handle_function_call", _fake_handle)
    handler = server_mod._stateless_handler("skill_view")

    # String and None harness toolSummary are stripped cleanly.
    assert json.loads(handler(name="grok", toolSummary="View grok skill")) == {"ok": True}
    assert json.loads(handler(name="grok", toolSummary=None)) == {"ok": True}
    assert seen == [("skill_view", {"name": "grok"}), ("skill_view", {"name": "grok"})]

    # Non-string harness toolSummary is rejected before calling handle_function_call.
    seen.clear()
    for bad_val in ({"nested": 1}, ["x"], 123, True):
        out = json.loads(handler(name="grok", toolSummary=bad_val))
        assert out == {"error": "invalid_arguments", "tool": "skill_view", "key": "toolSummary"}
    assert seen == []

    # If a tool's own schema declares toolSummary, preserve it.
    declared_handler = server_mod._stateless_handler(
        "custom_tool", declared_params=frozenset({"toolSummary", "name"})
    )
    assert json.loads(declared_handler(name="x", toolSummary="keep me")) == {"ok": True}
    assert seen == [("custom_tool", {"name": "x", "toolSummary": "keep me"})]


@_LINUX_ONLY
def test_bridge_session_tool_call_strips_harness_tool_summary_over_uds(
    monkeypatch, _short_uds_home
):
    from agent.delegated_mcp_scope import issue_lease
    import agent.transports.delegated_mcp_uds as uds
    import agent.transports.hermes_tools_mcp_server as server_mod

    class _Agent:
        session_id = "bridge-tool-summary-agent"
        _current_turn_id: object = None
        _delegated_mcp_lease: object = None
        platform = None
        _delegate_depth = 0
        _persist_disabled = False
        _cached_system_prompt = ""

    agent = _Agent()
    try:
        assert uds.acquire_listener() is True
        secret = uds.register_child(agent)
        monkeypatch.setenv("HERMES_DELEGATED_MCP_SOCKET", str(uds.bridge_path()))
        monkeypatch.setenv(
            "HERMES_DELEGATED_MCP_BOOTSTRAP_FILE",
            str(uds.write_bootstrap_file(secret, agent=agent)),
        )
        server = server_mod._build_server()
        asyncio.run(server.list_tools())
        lease = issue_lease(agent, turn_id="turn-1", host_id="stdio")
        agent._delegated_mcp_lease = lease
        agent._current_turn_id = lease.turn_id
        uds._notify_stdio_lease_set(agent, lease)
        client = server_mod._BRIDGE_CLIENT
        assert client is not None
        deadline = time.monotonic() + 2.0
        while client.lease_token != lease.token and time.monotonic() < deadline:
            time.sleep(0.01)
        assert client.lease_token == lease.token

        res = asyncio.run(
            server.call_tool(
                "tool_search",
                {"queries": ["*"], "toolSummary": "List available MCP sources"},
            )
        )
        body = json.loads(_text(res))
        assert "error" not in body
        assert "available_sources" in body

        bad_res = asyncio.run(
            server.call_tool(
                "tool_search",
                {"queries": ["*"], "toolSummary": {"bad": 1}},
            )
        )
        assert json.loads(_text(bad_res)) == {
            "error": "invalid_arguments",
            "tool": "tool_search",
            "key": "toolSummary",
        }
    finally:
        client = getattr(server_mod, "_BRIDGE_CLIENT", None)
        if client is not None:
            client.close()
        server_mod._BRIDGE_CLIENT = None
        for _ in range(4):
            uds.release_listener()
        uds.unregister_child(agent)


@_LINUX_ONLY
def test_inherited_bootstrap_fd_is_consumed_and_closed_at_startup(monkeypatch, _short_uds_home):
    """MCP server drains and closes HERMES_DELEGATED_MCP_BOOTSTRAP_FD at build time."""
    import agent.transports.delegated_mcp_uds as uds
    import agent.transports.hermes_tools_mcp_server as server_mod

    class _Agent:
        session_id = "fd-bootstrap-agent"

    agent = _Agent()
    r_fd = None
    try:
        assert uds.acquire_listener() is True
        secret = uds.register_child(agent)
        r_fd, w_fd = os.pipe()
        os.write(w_fd, secret.encode("ascii"))
        os.close(w_fd)
        monkeypatch.setenv("HERMES_DELEGATED_MCP_SOCKET", str(uds.bridge_path()))
        monkeypatch.delenv("HERMES_DELEGATED_MCP_BOOTSTRAP", raising=False)
        monkeypatch.setenv("HERMES_DELEGATED_MCP_BOOTSTRAP_FD", str(r_fd))

        server = server_mod._build_server()
        assert "HERMES_DELEGATED_MCP_BOOTSTRAP_FD" not in os.environ
        with pytest.raises(OSError):
            os.fstat(r_fd)
        r_fd = None

        names = _names(server)
        for name in SESSION_TOOL_NAMES:
            assert name in names
    finally:
        if r_fd is not None:
            try:
                os.close(r_fd)
            except OSError:
                pass
        client = getattr(server_mod, "_BRIDGE_CLIENT", None)
        if client is not None:
            client.close()
        server_mod._BRIDGE_CLIENT = None
        server_mod._BOOTSTRAP_SECRET = None
        for _ in range(4):
            uds.release_listener()
        uds.unregister_child(agent)


@_LINUX_ONLY
def test_bootstrap_file_survives_multiple_spawns_and_unlinks_on_teardown(monkeypatch, _short_uds_home):
    """MCP server validates (0600/euid/regular) and pops env var across multiple spawns; parent unlinks on teardown."""
    import stat
    import agent.transports.delegated_mcp_uds as uds
    import agent.transports.hermes_tools_mcp_server as server_mod

    class _Agent:
        session_id = "file-bootstrap-agent"

    agent = _Agent()
    token_path = None
    try:
        assert uds.acquire_listener() is True
        secret = uds.register_child(agent)
        token_path = uds.write_bootstrap_file(secret, agent=agent)
        st = os.lstat(token_path)
        assert stat.S_ISREG(st.st_mode)
        assert stat.S_IMODE(st.st_mode) == 0o600
        assert stat.S_IMODE(os.lstat(token_path.parent).st_mode) == 0o700

        monkeypatch.setenv("HERMES_DELEGATED_MCP_SOCKET", str(uds.bridge_path()))
        monkeypatch.delenv("HERMES_DELEGATED_MCP_BOOTSTRAP", raising=False)

        # Two sequential MCP child builds (matching Codex spawning MCP for thread + discovery)
        # must both authenticate while popping the env var from each child's os.environ.
        for _ in range(2):
            server_mod._BOOTSTRAP_SECRET = None
            if server_mod._BRIDGE_CLIENT is not None:
                server_mod._BRIDGE_CLIENT.close()
                server_mod._BRIDGE_CLIENT = None
            monkeypatch.setenv("HERMES_DELEGATED_MCP_BOOTSTRAP_FILE", str(token_path))
            server = server_mod._build_server()
            assert "HERMES_DELEGATED_MCP_BOOTSTRAP_FILE" not in os.environ
            assert token_path.exists()
            names = _names(server)
            for name in SESSION_TOOL_NAMES:
                assert name in names

        # Parent teardown unlinks the token file; any subsequent spawn fails closed.
        uds.unregister_child(agent)
        assert not token_path.exists()
        server_mod._BOOTSTRAP_SECRET = None
        if server_mod._BRIDGE_CLIENT is not None:
            server_mod._BRIDGE_CLIENT.close()
            server_mod._BRIDGE_CLIENT = None
        monkeypatch.setenv("HERMES_DELEGATED_MCP_BOOTSTRAP_FILE", str(token_path))
        server = server_mod._build_server()
        assert all(name not in _names(server) for name in SESSION_TOOL_NAMES)
    finally:
        uds.cleanup_bootstrap_file(token_path)
        client = getattr(server_mod, "_BRIDGE_CLIENT", None)
        if client is not None:
            client.close()
        server_mod._BRIDGE_CLIENT = None
        server_mod._BOOTSTRAP_SECRET = None
        for _ in range(4):
            uds.release_listener()
        uds.unregister_child(agent)


@_LINUX_ONLY
def test_bootstrap_file_fails_closed_on_missing_symlink_or_bad_mode(monkeypatch, _short_uds_home):
    """Invalid or missing bootstrap files must fail closed without advertising session tools."""
    import agent.transports.delegated_mcp_uds as uds
    import agent.transports.hermes_tools_mcp_server as server_mod

    class _Agent:
        session_id = "bad-file-bootstrap-agent"

    agent = _Agent()
    try:
        assert uds.acquire_listener() is True
        secret = uds.register_child(agent)
        bridge_dir = uds.bridge_path().parent

        # 1. Missing bootstrap file fails closed; a plain-env secret is not a channel.
        monkeypatch.setenv("HERMES_DELEGATED_MCP_SOCKET", str(uds.bridge_path()))
        monkeypatch.setenv("HERMES_DELEGATED_MCP_BOOTSTRAP", secret)
        monkeypatch.setenv("HERMES_DELEGATED_MCP_BOOTSTRAP_FILE", str(bridge_dir / "missing.tok"))
        server_mod._BOOTSTRAP_SECRET = None
        server_mod._BRIDGE_CLIENT = None
        server = server_mod._build_server()
        names = _names(server)
        assert all(name not in names for name in SESSION_TOOL_NAMES)

        # 2. World-readable (0o644) bootstrap file fails closed; parent cleanup removes it.
        bad_mode = uds.write_bootstrap_file(secret, agent=agent)
        try:
            os.chmod(bad_mode, 0o644)
            monkeypatch.setenv("HERMES_DELEGATED_MCP_BOOTSTRAP_FILE", str(bad_mode))
            server_mod._BOOTSTRAP_SECRET = None
            server_mod._BRIDGE_CLIENT = None
            server = server_mod._build_server()
            names = _names(server)
            assert all(name not in names for name in SESSION_TOOL_NAMES)
        finally:
            uds.cleanup_bootstrap_file(bad_mode)
            assert not bad_mode.exists()

        # 3. Symlink bootstrap file fails closed and target is untouched.
        target = uds.write_bootstrap_file(secret, agent=agent)
        link = bridge_dir / "symlink.tok"
        os.symlink(target, link)
        try:
            monkeypatch.setenv("HERMES_DELEGATED_MCP_BOOTSTRAP_FILE", str(link))
            server_mod._BOOTSTRAP_SECRET = None
            server_mod._BRIDGE_CLIENT = None
            server = server_mod._build_server()
            names = _names(server)
            assert all(name not in names for name in SESSION_TOOL_NAMES)
            assert target.exists()
        finally:
            link.unlink(missing_ok=True)
            uds.cleanup_bootstrap_file(target)

        # 4. unregister_child unlinks any token file owned by the agent.
        unread = uds.write_bootstrap_file(secret, agent=agent)
        assert unread.exists()
        uds.unregister_child(agent)
        assert not unread.exists()
    finally:
        client = getattr(server_mod, "_BRIDGE_CLIENT", None)
        if client is not None:
            client.close()
        server_mod._BRIDGE_CLIENT = None
        server_mod._BOOTSTRAP_SECRET = None
        for _ in range(4):
            uds.release_listener()
        uds.unregister_child(agent)


@_LINUX_ONLY
def test_bootstrap_fifo_fails_closed_fast_in_subprocess_server_startup(_short_uds_home):
    """Subprocess _build_server() against a 0600 FIFO in a 0700 dir fails closed fast with zero session tools."""
    import stat
    import subprocess
    import agent.transports.delegated_mcp_uds as uds

    class _Agent:
        session_id = "fifo-server-startup-agent"

    agent = _Agent()
    fifo_path = None
    try:
        assert uds.acquire_listener() is True
        secret = uds.register_child(agent)
        bridge_dir = uds.bridge_path().parent
        fifo_path = bridge_dir / "fifo-server.tok"
        os.mkfifo(fifo_path, 0o600)
        os.chmod(fifo_path, 0o600)
        assert stat.S_IMODE(os.lstat(bridge_dir).st_mode) == 0o700
        assert stat.S_ISFIFO(os.lstat(fifo_path).st_mode)
        assert stat.S_IMODE(os.lstat(fifo_path).st_mode) == 0o600

        probe = (
            "import asyncio, json, os, time\n"
            "import agent.transports.hermes_tools_mcp_server as srv\n"
            "real_consume = srv._consume_bootstrap_secret\n"
            "consume_times = []\n"
            "def timed_consume():\n"
            "    t0 = time.monotonic()\n"
            "    try:\n"
            "        return real_consume()\n"
            "    finally:\n"
            "        consume_times.append(time.monotonic() - t0)\n"
            "srv._consume_bootstrap_secret = timed_consume\n"
            "server = srv._build_server()\n"
            "tools = asyncio.run(server.list_tools())\n"
            "print(json.dumps({\n"
            "    'bootstrap_calls': len(consume_times),\n"
            "    'bootstrap_elapsed': sum(consume_times),\n"
            "    'env_popped': 'HERMES_DELEGATED_MCP_BOOTSTRAP_FILE' not in os.environ,\n"
            "    'tool_names': [t.name for t in tools],\n"
            "}))\n"
        )
        env = dict(os.environ)
        env["HERMES_HOME"] = str(_short_uds_home)
        env["HERMES_DELEGATED_MCP_SOCKET"] = str(uds.bridge_path())
        env["HERMES_DELEGATED_MCP_BOOTSTRAP_FILE"] = str(fifo_path)
        # Keep a valid legacy env secret present to verify FIFO rejection fails closed without fallback.
        env["HERMES_DELEGATED_MCP_BOOTSTRAP"] = secret
        env["PYTHONDONTWRITEBYTECODE"] = "1"

        t0 = time.monotonic()
        proc = subprocess.run(
            [sys.executable, "-c", probe],
            capture_output=True,
            text=True,
            env=env,
            timeout=15.0,
            check=False,
        )
        wall = time.monotonic() - t0
        assert proc.returncode == 0, proc.stderr
        payload = json.loads(proc.stdout.strip())
        assert payload["env_popped"] is True
        assert payload["bootstrap_calls"] >= 1
        assert payload["bootstrap_elapsed"] < 1.0
        assert wall < 15.0
        tool_names = payload["tool_names"]
        assert tool_names == exposed_tools_available()
        assert not (set(tool_names) & set(SESSION_TOOL_NAMES))
        assert fifo_path.exists()
    finally:
        if fifo_path is not None:
            fifo_path.unlink(missing_ok=True)
        for _ in range(4):
            uds.release_listener()
        uds.unregister_child(agent)


def test_plain_env_bootstrap_is_not_a_channel(monkeypatch, _short_uds_home):
    """A secret exported as a plain env var must not authenticate the child."""
    import agent.transports.hermes_tools_mcp_server as server_mod

    monkeypatch.setenv("HERMES_DELEGATED_MCP_SOCKET", "unused.sock")
    monkeypatch.setenv("HERMES_DELEGATED_MCP_BOOTSTRAP", "b" * 43)
    server_mod._BOOTSTRAP_SECRET = None
    assert server_mod._consume_bootstrap_secret() == ""
    server = server_mod._build_server()
    assert all(name not in _names(server) for name in SESSION_TOOL_NAMES)
