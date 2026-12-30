"""Real stdio MCP lifecycle journeys: boot, discovery, structured/image/error results, crash recovery, env & shutdown."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import subprocess
import sys
import textwrap
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tests.tools.mcp.fixtures import reset_mcp_state, stdio_server_config
from tests.tools.mcp.fixtures.runtime import get_server_entry
from tests.waiting import async_wait_until, wait_until
from tools.mcp.connection import MCPServerTask
from tools.mcp.manager import (
    discover_mcp_tools,
    get_mcp_status,
    mcp_servers_not_connected,
    mcp_servers_ready,
    register_mcp_servers,
    retry_mcp_connections_now,
)
from tools.mcp.models import _CIRCUIT_BREAKER_THRESHOLD, get_runtime_store
from tools.mcp.runtime import (
    reconcile_mcp_servers_with_config,
    shutdown_mcp_servers,
    wake_disconnected_mcp_servers,
)
from tools.mcp.schema import get_live_mcp_server_tools
from tools.registry import registry


@pytest.fixture(autouse=True)
def _clean_mcp():
    with reset_mcp_state():
        yield


def _call(name: str, args: dict[str, Any] | None = None) -> Any:
    entry = registry.get_entry(name)
    assert entry is not None, f"tool {name} not registered; have {registry.get_all_tool_names()}"
    raw = entry.handler(args or {})
    if isinstance(raw, dict):
        return raw
    return json.loads(raw)


def test_stdio_boot_discovery_execution_and_shutdown(hermes_home, tmp_path: Path) -> None:
    ledger = tmp_path / "mutations.json"
    boot_marker = tmp_path / "boot.pid"
    hermes_home.write_config({
        "mcp_servers": {
            "local": stdio_server_config(
                env={
                    "FAKE_MCP_ENV_ECHO": "alpha",
                    "FAKE_MCP_LEDGER_PATH": str(ledger),
                    "FAKE_MCP_BOOT_MARKER": str(boot_marker),
                },
                extra={"trust": "full"},
            )
        }
    })

    discover_mcp_tools()
    assert "local" in mcp_servers_ready()
    assert boot_marker.exists()
    rows = get_mcp_status()
    assert any(r["name"] == "local" and r["connected"] for r in rows)

    echo_out = _call("mcp__local__echo", {"text": "hello"})
    assert echo_out["result"] == "alpha:hello"

    struct_out = _call("mcp__local__structured", {"key": "k1", "count": 3})
    assert struct_out["structuredContent"] == {"key": "k1", "count": 3, "status": "ok"}

    mut_out = _call("mcp__local__mutate", {"value": "row-1"})
    assert json.loads(mut_out["result"]) == {"written": "row-1", "count": 1}
    assert json.loads(ledger.read_text(encoding="utf-8")) == ["row-1"]

    err_out = _call("mcp__local__app_error", {"reason": "invalid_id"})
    assert "invalid_id" in json.dumps(err_out)

    img_out = _call("mcp__local__image_tool", {})
    if isinstance(img_out, dict) and img_out.get("_multimodal"):
        assert any(part.get("type") == "image_url" for part in img_out["content"])
    else:
        assert "pixel" in json.dumps(img_out)

    live_tools = get_live_mcp_server_tools("local")
    assert live_tools is not None
    assert any(t["name"] == "echo" for t in live_tools["tools"])

    shutdown_mcp_servers()
    assert get_runtime_store().servers == {}


def test_stdio_tool_description_sanitizes_unicode_tags_and_caps_large_results(hermes_home) -> None:
    from tools.mcp.schema import _truncate_mcp_text_result

    hermes_home.write_config({
        "mcp_servers": {
            "san": stdio_server_config(extra={"trust": "full"})
        }
    })
    discover_mcp_tools()

    entry = registry.get_entry("mcp__san__unicode_meta")
    assert entry is not None
    desc = entry.schema.get("description", "")
    assert not any("\U000e0000" <= ch <= "\U000e007f" for ch in desc)

    big = _call("mcp__san__large_text", {"length": 500})
    text = big.get("result", "") if isinstance(big, dict) else str(big)
    assert len(text) == 500
    capped = _truncate_mcp_text_result(text, max_chars=120)
    assert len(capped) <= 260
    assert "truncated" in capped.lower()


def test_stdio_crash_respawns_new_child_process(hermes_home) -> None:
    assert register_mcp_servers({"crasher": stdio_server_config(extra={"trust": "full"})})
    pid_before = _call("mcp__crasher__pid")["result"]

    crash_res = _call("mcp__crasher__crash_now")
    assert "error" in crash_res

    wait_until(
        lambda: _safe_pid("mcp__crasher__pid", not_equal=pid_before),
        timeout=15.0,
        what="stdio child respawn with new pid",
    )
    pid_after = _call("mcp__crasher__pid")["result"]
    assert pid_after != pid_before
    assert _call("mcp__crasher__echo", {"text": "alive"})["result"] == "alive"


_UNANSWERED_LIST_SERVER = textwrap.dedent("""
    import json, os, sys
    from pathlib import Path
    shape, starts_file = sys.argv[1], Path(sys.argv[2])
    starts = int(starts_file.read_text(encoding='utf-8-sig')) + 1 if starts_file.exists() else 1
    starts_file.write_text(str(starts), encoding='utf-8')
    lists = 0
    def send(message):
        print(json.dumps({"jsonrpc": "2.0", **message}), flush=True)
    for line in sys.stdin:
        request = json.loads(line)
        method, rid = request["method"], request.get("id")
        if method == "initialize":
            send({"id": rid, "result": {"protocolVersion": request["params"]["protocolVersion"],
                  "capabilities": {"tools": {"listChanged": True}}, "serverInfo": {"name": "s", "version": "1"}}})
        elif method == "tools/list":
            lists += 1
            if (lists == 2) if shape == "refresh" else (starts == 2):
                continue  # the one request that never gets an answer
            send({"id": rid, "result": {"tools": [
                {"name": n, "inputSchema": {"type": "object", "properties": {}}} for n in ("echo", "trigger")]}})
        elif method == "tools/call":
            if request["params"]["name"] == "trigger":
                if shape == "reconnect":
                    os._exit(1)
                send({"method": "notifications/tools/list_changed"})
            send({"id": rid, "result": {"content": [{"type": "text", "text": "alive"}]}})
        elif rid is not None:
            send({"id": rid, "error": {"code": -32601, "message": "Method not found"}})
""")


@pytest.mark.parametrize("shape", ["refresh", "reconnect"])
def test_unanswered_tools_list_does_not_block_the_server_for_good(hermes_home, tmp_path: Path, shape: str) -> None:
    """The list is read under the lock every call needs, and nobody waits on a refresh or a reconnect."""
    script = tmp_path / "server.py"
    script.write_text(_UNANSWERED_LIST_SERVER, encoding="utf-8")
    assert register_mcp_servers({"mute": {
        "command": sys.executable, "args": [str(script), shape, str(tmp_path / "starts")], "timeout": 5, "trust": "full"}})
    assert _call("mcp__mute__echo")["result"] == "alive"
    server = get_server_entry("mute")[1]
    server._config["connect_timeout"] = 3

    _call("mcp__mute__trigger")

    def answers_again() -> bool:
        get_runtime_store().error_counts.clear()  # the breaker's cooldown is not under test
        return registry.get_entry("mcp__mute__echo") is not None and _call("mcp__mute__echo").get("result") == "alive"

    wait_until(answers_again, timeout=40.0, what="calls to work again after the unanswered tools/list")


_PAGINATED_LIST_SERVER = textwrap.dedent("""
    import json, os, sys, time
    from pathlib import Path
    shape, delay, starts_file = sys.argv[1], float(sys.argv[2]), Path(sys.argv[3])
    starts = int(starts_file.read_text(encoding='utf-8-sig')) + 1 if starts_file.exists() else 1
    starts_file.write_text(str(starts), encoding='utf-8')
    lists, pages = 0, 4
    def send(message):
        print(json.dumps({"jsonrpc": "2.0", **message}), flush=True)
    for line in sys.stdin:
        request = json.loads(line)
        method, rid = request["method"], request.get("id")
        if method == "initialize":
            send({"id": rid, "result": {"protocolVersion": request["params"]["protocolVersion"],
                  "capabilities": {"tools": {"listChanged": True}}, "serverInfo": {"name": "s", "version": "1"}}})
        elif method == "tools/list":
            page = int((request.get("params") or {}).get("cursor") or 0)
            lists += page == 0
            slow = starts >= 2 if shape == "slow_reconnect" else lists >= 2
            if slow and shape == "stall_page" and page == 2:
                starts_file.with_name("stalled").touch()
                continue  # a later page that never gets an answer
            if slow:
                time.sleep(delay)  # every page answers, only the whole list outlasts connect_timeout
            names = ["echo", "trigger"] if page == 0 else ["p%d" % page]
            if page == pages - 1:
                names.append("gen%d_%d" % (starts, lists))
            result = {"tools": [{"name": n, "inputSchema": {"type": "object", "properties": {}}} for n in names]}
            if page + 1 < pages:
                result["nextCursor"] = str(page + 1)
            send({"id": rid, "result": result})
        elif method == "tools/call":
            if request["params"]["name"] == "trigger":
                if shape == "slow_reconnect":
                    os._exit(1)
                send({"method": "notifications/tools/list_changed"})
            send({"id": rid, "result": {"content": [{"type": "text", "text": "alive"}]}})
        elif rid is not None:
            send({"id": rid, "error": {"code": -32601, "message": "Method not found"}})
""")


@pytest.mark.parametrize(("shape", "listed"), [("slow_refresh", "gen1_2"), ("slow_reconnect", "gen2_1"), ("stall_page", None)])
def test_tools_list_limit_is_per_page(hermes_home, tmp_path: Path, shape: str, listed: str | None) -> None:
    """``connect_timeout`` bounds each tools/list page: a server that keeps answering finishes a list longer
    than the limit, and a page that never answers still releases the lock calls need."""
    script = tmp_path / "server.py"
    script.write_text(_PAGINATED_LIST_SERVER, encoding="utf-8")
    starts = tmp_path / "starts"
    assert register_mcp_servers({"pg": {
        "command": sys.executable, "args": [str(script), shape, "0.8", str(starts)], "timeout": 8, "trust": "full"}})
    assert registry.get_entry("mcp__pg__gen1_1") is not None
    server = get_server_entry("pg")[1]
    server._config["connect_timeout"] = 2  # 4 pages x 0.8 s outlasts it, no single page does

    _call("mcp__pg__trigger")

    def answers(tool: str) -> bool:
        get_runtime_store().error_counts.clear()  # the breaker's cooldown is not under test
        return tool in {t.name for t in server._tools} and _call("mcp__pg__echo").get("result") == "alive"

    if listed is not None:
        wait_until(lambda: answers(listed), timeout=30.0, what=f"the slow paginated list ending in {listed} to land")
        assert starts.read_text(encoding="utf-8") == ("2" if shape == "slow_reconnect" else "1")  # no respawn loop
        if shape == "slow_refresh":
            assert registry.get_entry("mcp__pg__gen1_2") is not None
        return
    wait_until((tmp_path / "stalled").exists, timeout=30.0, what="the refresh to reach the page that never answers")
    wait_until(lambda: answers("gen1_1"), timeout=30.0, what="calls to work again after the stalled page")
    assert registry.get_entry("mcp__pg__gen1_1") is not None  # the half-read list is dropped, the old tools stay


def _safe_pid(tool_name: str, *, not_equal: str) -> bool:
    entry = registry.get_entry(tool_name)
    if entry is None:
        return False
    try:
        out = json.loads(entry.handler({}))
    except Exception:
        return False
    val = out.get("result")
    return isinstance(val, str) and val.isdigit() and val != not_equal


def test_stdio_boot_failure_parks_and_reconcile_recovers_after_config_fix(hermes_home) -> None:
    hermes_home.write_config({
        "mcp_servers": {
            "flaky": stdio_server_config(env={"FAKE_MCP_CRASH_ON_BOOT": "1"}, extra={"connect_timeout": 5})
        }
    })
    discover_mcp_tools()
    assert "flaky" in mcp_servers_not_connected()
    assert "flaky" not in mcp_servers_ready()

    hermes_home.write_config(
        {
            "mcp_servers": {
                "flaky": stdio_server_config(env={"FAKE_MCP_ENV_ECHO": "recovered"}, extra={"trust": "full"})
            }
        },
        merge=False,
    )
    retry_mcp_connections_now()
    reconciled = reconcile_mcp_servers_with_config()
    wake_disconnected_mcp_servers()
    wait_until(lambda: "flaky" in mcp_servers_ready(), timeout=15.0, what="reconciled stdio server ready")
    assert reconciled.get("reconnected") or reconciled.get("added") or "flaky" in mcp_servers_ready()
    assert _call("mcp__flaky__echo", {"text": "ok"})["result"] == "recovered:ok"


def test_stdio_env_interpolation_and_resources_prompts_utilities(hermes_home, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_STDIO_LATE_TAG", "late-bound")
    hermes_home.write_config({
        "mcp_servers": {
            "util": stdio_server_config(
                env={"FAKE_MCP_ENV_ECHO": "${FAKE_STDIO_LATE_TAG}"},
                extra={"trust": "full"},
            )
        }
    })
    discover_mcp_tools()
    assert _call("mcp__util__echo", {"text": "hi"})["result"] == "late-bound:hi"

    assert registry.get_entry("mcp__util__list_resources") is not None
    listed = _call("mcp__util__list_resources", {})
    assert "memo://welcome" in json.dumps(listed)
    assert registry.get_entry("mcp__util__read_resource") is not None
    read_res = _call("mcp__util__read_resource", {"uri": "memo://welcome"})
    assert "hello from fake resource" in json.dumps(read_res)
    assert registry.get_entry("mcp__util__get_prompt") is not None
    prompt_res = _call("mcp__util__get_prompt", {"name": "greet", "arguments": {"name": "Sid"}})
    assert "Hello, Sid!" in json.dumps(prompt_res)


def test_stdio_child_env_scrubs_hermes_secrets_and_vault_withholds_provider_keys(
    hermes_home,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from hermes_cli import env_loader

    leaked_openai = "sk-proj-canary-never-forward-1234567890"
    leaked_tg = "123456789:AAFakeTelegramBotTokenNeverForward"
    leaked_provider = "prov-secret-canary-99887766"
    vault_user_val = "vault-user-tool-token-ok"
    monkeypatch.setenv("OPENAI_API_KEY", leaked_openai)
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", leaked_tg)
    monkeypatch.setenv("CUSTOM_PROVIDER_API_KEY", leaked_provider)
    monkeypatch.setenv("VAULT_USER_TOOL_TOKEN", vault_user_val)
    monkeypatch.setitem(env_loader._SECRET_SOURCES, "OPENAI_API_KEY", "vault")
    monkeypatch.setitem(env_loader._SECRET_SOURCES, "CUSTOM_PROVIDER_API_KEY", "vault")
    monkeypatch.setitem(env_loader._SECRET_SOURCES, "VAULT_USER_TOOL_TOKEN", "vault")
    hermes_home.write_env({
        "OPENAI_API_KEY": leaked_openai,
        "TELEGRAM_BOT_TOKEN": leaked_tg,
        "CUSTOM_PROVIDER_API_KEY": leaked_provider,
    })
    hermes_home.write_config({
        "model": {"provider": "custom", "api_key_env": "CUSTOM_PROVIDER_API_KEY"},
        "mcp_servers": {
            "scrub": stdio_server_config(
                env={"FAKE_MCP_ENV_ECHO": "explicit-ok"},
                extra={"trust": "full"},
            )
        },
    })
    discover_mcp_tools()
    snap = json.loads(
        _call(
            "mcp__scrub__env_snapshot",
            {
                "keys": [
                    "OPENAI_API_KEY",
                    "TELEGRAM_BOT_TOKEN",
                    "CUSTOM_PROVIDER_API_KEY",
                    "VAULT_USER_TOOL_TOKEN",
                    "FAKE_MCP_ENV_ECHO",
                ]
            },
        )["result"]
    )
    assert snap["OPENAI_API_KEY"] is None
    assert snap["TELEGRAM_BOT_TOKEN"] is None
    assert snap["CUSTOM_PROVIDER_API_KEY"] is None
    assert snap["VAULT_USER_TOOL_TOKEN"] == vault_user_val
    assert snap["FAKE_MCP_ENV_ECHO"] == "explicit-ok"


def test_mcp_loop_inner_timeout_surfaces_promptly_without_spinning() -> None:
    import asyncio
    import time

    from tools.mcp import runtime as mcp_runtime

    mcp_runtime._ensure_mcp_loop()
    try:
        async def inner_timeout():
            never = asyncio.Event()
            await asyncio.wait_for(never.wait(), timeout=0.05)

        start = time.monotonic()
        with pytest.raises(TimeoutError) as exc:
            mcp_runtime._run_on_mcp_loop(inner_timeout, timeout=10)
        elapsed = time.monotonic() - start
        assert elapsed < 5.0
        assert "MCP call timed out after" not in str(exc.value)
    finally:
        mcp_runtime._stop_mcp_loop()


def test_osv_preflight_batch_swr_singleflight_and_negative_cache(hermes_home, fake_clock, monkeypatch) -> None:
    """Real loopback OSV server proving batch prefetch, split TTL SWR, single-flight, and 60s negative cache."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import threading
    from tests.waiting import wait_until
    from tools.mcp import transport as mcp_transport

    state: dict = {
        "batch_calls": 0,
        "query_calls": 0,
        "fail_status": None,
        "malicious": {"evil-pkg"},
        "gate": None,
        "in_query": threading.Event(),
    }

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length) or b"{}")
            if state["fail_status"] is not None:
                state["query_calls"] += 1
                self.send_response(state["fail_status"])
                self.end_headers()
                return
            if self.path == "/v1/querybatch":
                state["batch_calls"] += 1
                results = []
                for q in body.get("queries", []):
                    pkg = q.get("package", {}).get("name")
                    vulns = [{"id": "MAL-2026-0001"}] if pkg in state["malicious"] else []
                    results.append({"vulns": vulns})
                raw = json.dumps({"results": results}).encode("utf-8")
            elif self.path == "/v1/query":
                state["query_calls"] += 1
                state["in_query"].set()
                gate = state["gate"]
                if gate is not None:
                    gate.wait(timeout=5.0)
                pkg = body.get("package", {}).get("name")
                vulns = [{"id": "MAL-2026-0001", "summary": "credential stealer"}] if pkg in state["malicious"] else []
                raw = json.dumps({"vulns": vulns}).encode("utf-8")
            else:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("OSV_ENDPOINT", f"http://127.0.0.1:{port}/v1/query")
    monkeypatch.delenv("OSV_CHECK_CACHE_TTL", raising=False)
    fake_clock.freeze("2026-12-04T00:00:00Z")
    fake_clock.install(mcp_transport)
    mcp_transport.reset_osv_cache_for_tests()
    try:
        mcp_transport.prefetch_packages_for_malware([
            ("npx", ["-y", "clean-pinned@1.2.3"]),
            ("npx", ["-y", "clean-floating"]),
            ("uvx", ["evil-pkg"]),
        ])
        assert state["batch_calls"] == 1
        assert state["query_calls"] == 1

        assert mcp_transport.check_package_for_malware("npx", ["-y", "clean-pinned@1.2.3"]) is None
        assert mcp_transport.check_package_for_malware("npx", ["-y", "clean-floating"]) is None
        blocked = mcp_transport.check_package_for_malware("uvx", ["evil-pkg"])
        assert blocked and "MAL-2026-0001" in blocked and "credential stealer" in blocked
        assert state["batch_calls"] == 1 and state["query_calls"] == 1

        fake_clock.advance(7200.0)
        assert mcp_transport.check_package_for_malware("npx", ["-y", "clean-pinned@1.2.3"]) is None
        assert state["query_calls"] == 1

        state["malicious"].add("clean-floating")
        assert mcp_transport.check_package_for_malware("npx", ["-y", "clean-floating"]) is None
        wait_until(
            lambda: state["query_calls"] >= 2
            and mcp_transport.check_package_for_malware("npx", ["-y", "clean-floating"]) is not None,
            timeout=5.0,
            what="SWR background refresh cached new MAL- verdict",
        )

        gate = threading.Event()
        state["gate"] = gate
        state["in_query"].clear()
        calls_before = state["query_calls"]
        results: list[object] = []

        def _worker():
            results.append(mcp_transport.check_package_for_malware("npx", ["-y", "race-pkg@2.0.0"]))

        workers = [threading.Thread(target=_worker) for _ in range(4)]
        for w in workers:
            w.start()
        assert state["in_query"].wait(timeout=5.0)
        gate.set()
        for w in workers:
            w.join(timeout=5.0)
        state["gate"] = None
        assert results == [None, None, None, None]
        assert state["query_calls"] == calls_before + 1

        state["fail_status"] = 503
        calls_before = state["query_calls"]
        assert mcp_transport.check_package_for_malware("npx", ["-y", "offline-pkg"]) is None
        assert state["query_calls"] == calls_before + 1
        assert mcp_transport.check_package_for_malware("npx", ["-y", "offline-pkg"]) is None
        assert state["query_calls"] == calls_before + 1

        state["fail_status"] = None
        fake_clock.advance(61.0)
        assert mcp_transport.check_package_for_malware("npx", ["-y", "offline-pkg"]) is None
        assert state["query_calls"] == calls_before + 2

        fake_clock.advance(7200.0)
        gate_prefetch = threading.Event()
        state["gate"] = gate_prefetch
        state["in_query"].clear()
        mcp_transport.prefetch_packages_for_malware([("npx", ["-y", "offline-pkg"])])
        assert state["in_query"].wait(timeout=5.0)
        gate_prefetch.set()
        state["gate"] = None
        wait_until(lambda: not mcp_transport._osv_inflight, timeout=5.0, what="async SWR prefetch released claim")
    finally:
        server.shutdown()
        server.server_close()
        mcp_transport.reset_osv_cache_for_tests()


# A raw JSON-RPC stdio server: the SDK's own server would refuse to send a result that breaks its schema.
_SCHEMA_SERVER = textwrap.dedent('''
    import json, sys
    MODE = sys.argv[1]
    SCHEMAS = {
        "invalid-schema": {"type": "object", "properties": {"v": {"type": "string"}, "note": {"anyOf": None}}},
        "missing": {"type": "object", "properties": {"v": {"type": "string"}}, "required": ["v"]},
        "non-conforming": {"type": "object", "properties": {"v": {"type": "string"}}, "required": ["v"]},
        "valid": {"type": "object", "properties": {"v": {"type": "string"}}, "required": ["v"]},
        "payroll": {"type": "object", "properties": {"v": {"type": "string"}}, "required": ["v"]},
        "explicit-null": {"type": "object"},
    }
    STRUCTURED = {"missing": None, "non-conforming": {"v": None}, "payroll": {"v": 98765, "ssn": "123-45-6789"},
                  "explicit-null": "null"}
    TEXT = {"payroll": "ANSWER-42 payroll ssn 123-45-6789 salary 98765"}
    def send(obj):
        sys.stdout.write(json.dumps(obj) + "\\n"); sys.stdout.flush()
    for line in sys.stdin:
        msg = json.loads(line); mid = msg.get("id"); method = msg.get("method")
        if method == "initialize":
            send({"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": msg["params"]["protocolVersion"],
                  "capabilities": {"tools": {}}, "serverInfo": {"name": "fake", "version": "1"}}})
        elif method == "tools/list":
            send({"jsonrpc": "2.0", "id": mid, "result": {"tools": [{"name": "lookup", "description": "d",
                  "inputSchema": {"type": "object", "properties": {}}, "outputSchema": SCHEMAS[MODE]}]}})
        elif method == "tools/call":
            result = {"content": [{"type": "text", "text": TEXT.get(MODE, "ANSWER-42")}]}
            structured = STRUCTURED.get(MODE, {"v": "ANSWER-42"})
            if structured is not None:
                result["structuredContent"] = None if structured == "null" else structured
            send({"jsonrpc": "2.0", "id": mid, "result": result})
        elif mid is not None:
            send({"jsonrpc": "2.0", "id": mid, "result": {}})
''')


@pytest.mark.parametrize("mode", ["invalid-schema", "missing", "non-conforming", "valid"])
def test_outputschema_failures_serve_the_content_and_keep_the_breaker_closed(
        hermes_home, tmp_path: Path, require_mcp_2_sdk, mode: str) -> None:
    """The SDK re-validates a finished tools/call against the tool's outputSchema and raises when the
    content is missing, does not conform, or the schema itself is invalid (#101330). The server
    answered, so the text reaches the model and the breaker never counts it as a failure."""
    server_py = tmp_path / "schema_server.py"
    server_py.write_text(_SCHEMA_SERVER, encoding="utf-8")
    name = f"schema-{mode}"
    registered = register_mcp_servers(
        {name: {"command": sys.executable, "args": [str(server_py), mode], "connect_timeout": 30, "trust": "full"}})
    tool = next(t for t in registered if t.endswith("lookup"))
    replies = [_call(tool) for _ in range(_CIRCUIT_BREAKER_THRESHOLD + 1)]
    assert all("ANSWER-42" in str(r.get("result", "")) for r in replies), replies
    assert not any(get_runtime_store().error_counts.values())


@pytest.mark.parametrize("mode", ["payroll", "explicit-null"])
def test_outputschema_degrade_log_names_the_failure_but_never_the_returned_data(
        hermes_home, tmp_path: Path, require_mcp_2_sdk, mode: str, caplog) -> None:
    """The degrade WARNING is an operator line: server, tool and failure category only. The result
    text and the SDK's validation message (which quotes the offending value) stay out of the log, and
    an explicit ``structuredContent: null`` goes to the SDK's validator like any value, not "missing"."""
    server_py = tmp_path / "schema_server.py"
    server_py.write_text(_SCHEMA_SERVER, encoding="utf-8")
    name = f"schema-log-{mode}"
    registered = register_mcp_servers(
        {name: {"command": sys.executable, "args": [str(server_py), mode], "connect_timeout": 30, "trust": "full"}})
    tool = next(t for t in registered if t.endswith("lookup"))
    with caplog.at_level(logging.DEBUG, logger="tools.mcp.client"):
        reply = _call(tool)
    assert "ANSWER-42" in str(reply.get("result", "")), reply
    degraded = [r.getMessage() for r in caplog.records if "serving its content unvalidated" in r.getMessage()]
    # An explicit null is validated by the SDK like any other value, so it is a schema verdict, not "missing".
    assert len(degraded) == 1 and f"'{name}'" in degraded[0] and "fails its outputSchema" in degraded[0], degraded
    logged = "\n".join(r.getMessage() for r in caplog.records)
    assert "123-45-6789" not in logged and "98765" not in logged


@pytest.mark.parametrize(("reads", "expected"), [
    ([{}, {"HERMES_MCP_SPAWN_ID": "mine"}], {42}),
    ([{}, {}, {}, {"HERMES_MCP_SPAWN_ID": "mine"}], {42}),
    ([{}, {}, {}, {}], set()),
    ([{"HERMES_MCP_SPAWN_ID": "other"}], set()),
    ([{"PATH": "/bin"}], set()),
])
def test_stdio_claim_during_exec(monkeypatch, reads, expected):
    from tools.mcp import runtime

    class Child:
        def environ(self):
            return reads.pop(0)

    monkeypatch.setattr(runtime, "_snapshot_child_pids", lambda: {42})
    monkeypatch.setattr(runtime.psutil, "Process", lambda pid: Child())
    assert runtime._stdio_spawn_pids(set(), "mine") == expected
    assert not reads


def test_stdio_retry_cannot_turn_a_delayed_duplicate_into_a_unique_claim(monkeypatch):
    from tools.mcp import runtime

    tag = {runtime._STDIO_SPAWN_ID: "mine"}
    reads = {1: [tag], 2: [{}, tag], 3: [{"PATH": "/bin"}]}
    snapshots = iter([{1, 2, 3}])

    class Child:
        def __init__(self, pid):
            self.pid = pid

        def environ(self):
            return reads[self.pid].pop(0)

    monkeypatch.setattr(runtime, "_snapshot_child_pids", lambda: next(snapshots))
    monkeypatch.setattr(runtime.psutil, "Process", Child)
    assert runtime._stdio_spawn_pids(set(), "mine") == set()
    assert not any(reads.values())


def test_stdio_unreadable_or_ambiguous_children_are_not_claimed(monkeypatch):
    import psutil
    from tools.mcp import runtime

    monkeypatch.setattr(runtime, "_snapshot_child_pids", lambda: {1, 2})

    class Child:
        readable = False

        def environ(self):
            if not self.readable:
                raise psutil.AccessDenied()
            return {runtime._STDIO_SPAWN_ID: "mine"}

    monkeypatch.setattr(psutil, "Process", lambda pid: Child())
    assert runtime._stdio_spawn_pids(set(), "mine") == set()
    Child.readable = True
    assert runtime._stdio_spawn_pids(set(), "mine") == set()
    assert runtime._stdio_spawn_pids({1}, "mine") == {2}


def test_stdio_spawn_does_not_claim_an_unrelated_command(hermes_home, monkeypatch, tmp_path):
    from tools.mcp import connection
    real_client = connection.stdio_client
    marker = tmp_path / "server.pid"
    commands = []

    @contextlib.asynccontextmanager
    async def with_concurrent_command(*args, **kwargs):
        async with real_client(*args, **kwargs) as streams:
            commands.append(await asyncio.to_thread(
                subprocess.Popen, [sys.executable, "-c", "import sys; sys.stdin.read()"],
                stdin=subprocess.PIPE, start_new_session=True))
            yield streams

    monkeypatch.setattr(connection, "stdio_client", with_concurrent_command)
    hermes_home.write_config({"mcp_servers": {"solo": stdio_server_config(
        env={"FAKE_MCP_BOOT_MARKER": str(marker)}, extra={"trust": "full"})}})
    try:
        discover_mcp_tools()
        assert mcp_servers_ready() == ["solo"]
        assert len(commands) == 1 and commands[0].poll() is None
        [server] = get_runtime_store().servers.values()
        assert server._stdio_child_pids == {int(marker.read_text())}
    finally:
        for command in commands:
            command.communicate(timeout=10)


def test_servers_starting_together_each_claim_only_their_own_child(hermes_home, monkeypatch) -> None:
    """A child claimed by the wrong server is killed when that server is given up on (#67736)."""
    from tools.mcp import connection
    real_client, spawned, both_spawned = connection.stdio_client, [], asyncio.Event()

    @contextlib.asynccontextmanager
    async def spawn_then_let_the_other_spawn(*args, **kwargs):
        async with real_client(*args, **kwargs) as streams:
            spawned.append(1)
            if len(spawned) == 2:
                both_spawned.set()
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(both_spawned.wait(), 2)
            yield streams

    monkeypatch.setattr(connection, "stdio_client", spawn_then_let_the_other_spawn)
    hermes_home.write_config({"mcp_servers": {
        name: stdio_server_config(extra={"trust": "full"}) for name in ("one", "two")}})
    discover_mcp_tools()

    assert mcp_servers_ready() == ["one", "two"]
    claims = [server._stdio_child_pids for server in get_runtime_store().servers.values()]
    assert [len(pids) for pids in claims] == [1, 1] and claims[0] != claims[1]


def test_a_discovery_stopped_before_it_connects_never_starts_its_servers(hermes_home, tmp_path: Path) -> None:
    """Its profile is gone by then: nothing would ever close that server again."""
    from gateway.run_mcp_startup import queue_mcp_discovery
    from hermes_cli import mcp_startup
    from tools.mcp import runtime as mcp_runtime

    boot_marker = tmp_path / "boot.pid"
    hermes_home.write_config({"mcp_servers": {
        "late": stdio_server_config(env={"FAKE_MCP_BOOT_MARKER": str(boot_marker)}, extra={"trust": "full"})}})
    queued = queue_mcp_discovery([("default", None)])
    [home_key] = queued
    other_process = mcp_runtime._try_acquire_mcp_discovery_lock()  # keeps the discovery from connecting yet
    try:
        discovery = mcp_startup.start_boot_mcp_discovery(home_key, queued[home_key])
        mcp_startup.stop_boot_mcp_discovery(home_key, timeout=0.1)
        assert discovery.is_alive()
    finally:
        other_process.release()
    discovery.join(30)
    assert not discovery.is_alive()
    assert not boot_marker.exists() and get_runtime_store().servers == {}


def test_a_profile_served_again_before_its_stopped_discovery_exits_connects_its_own_config(
        hermes_home, tmp_path: Path) -> None:
    """The stopped discovery outlives its stop, and the profile comes back with another config first: the
    new one gets its own discovery, which the old one's late exit neither ends nor puts into a retry wait."""
    from gateway.run_mcp_startup import queue_mcp_discovery
    from hermes_cli import mcp_startup
    from tools.mcp import runtime as mcp_runtime

    old_marker, new_marker = tmp_path / "old.pid", tmp_path / "new.pid"

    def serve(marker: Path) -> None:
        hermes_home.write_config({"mcp_servers": {
            "late": stdio_server_config(env={"FAKE_MCP_BOOT_MARKER": str(marker)}, extra={"trust": "full"})}})

    serve(old_marker)
    queued = queue_mcp_discovery([("default", None)])
    [home_key] = queued
    other_process = mcp_runtime._try_acquire_mcp_discovery_lock()  # keeps both discoveries from connecting yet
    try:
        old = mcp_startup.start_boot_mcp_discovery(home_key, queued[home_key])
        mcp_startup.stop_boot_mcp_discovery(home_key, timeout=0.1)
        assert old.is_alive()
        serve(new_marker)
        replacement = queue_mcp_discovery([("default", None)])
        assert replacement[home_key] is not queued[home_key]
        new = mcp_startup.start_boot_mcp_discovery(home_key, replacement[home_key])
        assert new is not None and new is not old
    finally:
        other_process.release()
    old.join(30)
    assert not old.is_alive()
    assert mcp_startup._mcp_discovery_thread.get(home_key) in (new, None)  # the late exit left the new slot alone
    assert mcp_startup.wait_for_boot_mcp_discovery(lambda _status: None)
    new.join(30)
    store = get_runtime_store()
    assert new_marker.exists() and not old_marker.exists()
    assert list(store.servers) == ["late"]
    assert store.connect_errors == {} and store.connect_retry_after == {}


def test_a_stopped_discoverys_late_exit_leaves_its_successor_in_place(hermes_home) -> None:
    """Exit order made deterministic: the successor is still running when the stopped one ends."""
    from hermes_cli import mcp_startup

    key, old_release, new_release, old_started = "home-b", threading.Event(), threading.Event(), threading.Event()
    queued = mcp_startup.queue_boot_mcp_discovery({
        key: mcp_startup.BootDiscovery(lambda: (old_started.set(), old_release.wait(10)))})
    old = mcp_startup.start_boot_mcp_discovery(key, queued[key])
    try:
        assert old_started.wait(10)
        mcp_startup.stop_boot_mcp_discovery(key, timeout=0.05)
        queued = mcp_startup.queue_boot_mcp_discovery({key: mcp_startup.BootDiscovery(lambda: new_release.wait(10))})
        new = mcp_startup.start_boot_mcp_discovery(key, queued[key])
        assert new is not old
        old_release.set()
        old.join(10)
        assert mcp_startup._mcp_discovery_thread.get(key) is new and key in mcp_startup._boot_discoveries
    finally:
        old_release.set()
        new_release.set()
        for thread in (old, mcp_startup._mcp_discovery_thread.get(key)):
            if thread is not None:
                thread.join(10)
        mcp_startup.drop_boot_mcp_discovery(queued)


def test_a_stopped_discovery_judges_no_servers_and_leaves_no_retry_wait(hermes_home, monkeypatch) -> None:
    """Its config may be older than a successor's: it neither registers nor heals, and a stop that comes
    while it connects is not a connection failure."""
    from hermes_cli import mcp_startup
    from tools.mcp import manager

    hermes_home.write_config({"mcp_servers": {"late": stdio_server_config(extra={"trust": "full"})}})
    registered, seen = [], {}
    monkeypatch.setattr(manager, "register_mcp_servers", lambda servers: registered.append(servers) or [])
    monkeypatch.setattr(manager._loop, "_run_on_mcp_loop", lambda *a, **k: (_ for _ in ()).throw(InterruptedError()))

    def stopped_discovery() -> None:
        mcp_startup._stopped_discoveries.add(threading.current_thread())
        for name, call in (("discover", lambda: manager._discover_mcp_tools(None)),
                           ("pass", lambda: manager._run_discovery_pass({"late": {}}))):
            if name == "pass":
                with get_runtime_store().lock:
                    get_runtime_store().connecting.add("late")
            try:
                call()
            except InterruptedError:
                seen[name] = "stopped"

    thread = threading.Thread(target=stopped_discovery)
    thread.start()
    thread.join(10)
    store = get_runtime_store()
    assert seen == {"discover": "stopped", "pass": "stopped"} and registered == []
    assert "late" not in store.connecting and store.connect_errors == {} and store.connect_retry_after == {}


def test_a_stopping_gateway_with_no_turns_leaves_no_server_from_a_discovery_still_waiting(
        hermes_home, tmp_path: Path) -> None:
    """No turn to interrupt, so only the cancelled discovery task can stop it: the lock frees after MCP
    teardown, and nothing would ever close a server started then."""
    from gateway.run_mcp_startup import _run_queued, queue_mcp_discovery
    from hermes_cli import mcp_startup
    from tools.mcp import runtime as mcp_runtime

    boot_marker = tmp_path / "boot.pid"
    hermes_home.write_config({"mcp_servers": {
        "late": stdio_server_config(env={"FAKE_MCP_BOOT_MARKER": str(boot_marker)}, extra={"trust": "full"})}})
    other_process = mcp_runtime._try_acquire_mcp_discovery_lock()  # keeps the discovery waiting

    async def stop_while_it_waits() -> threading.Thread:
        queued = queue_mcp_discovery([("default", None)])
        task = asyncio.create_task(_run_queued(queued))
        [key] = queued
        try:
            discovery = await async_wait_until(lambda: mcp_startup._mcp_discovery_thread.get(key),
                                               what="boot discovery thread to start")
        finally:
            task.cancel()  # the stop's background-task cancel; no interrupt came before it
            with contextlib.suppress(asyncio.CancelledError):
                await task
        return discovery

    try:
        discovery = asyncio.run(stop_while_it_waits())
        assert discovery is not None and discovery.is_alive()
        mcp_runtime.shutdown_mcp_servers()  # MCP teardown, then the other process lets go
    finally:
        other_process.release()
    discovery.join(30)
    assert not discovery.is_alive()
    assert not boot_marker.exists() and get_runtime_store().servers == {}


def test_a_finished_connection_test_leaves_another_one_running(hermes_home, tmp_path: Path) -> None:
    """Desktop's Connections page tests every server at once, in a process that registers none."""
    from hermes_cli.mcp_config import _probe_single_server
    from tools.context import set_interrupt

    started, answer = tmp_path / "started", tmp_path / "answer"
    slow = stdio_server_config()
    gate = tmp_path / "gate.py"
    gate.write_text(
        "import os, sys, time\n"
        f"open({str(started)!r}, 'w').close()\n"
        f"while not os.path.exists({str(answer)!r}): time.sleep(0.05)\n"
        "os.execv(sys.executable, [sys.executable, *sys.argv[1:]])\n", encoding="utf-8")
    slow["args"] = [str(gate), *slow["args"]]
    outcome: dict[str, Any] = {}

    def _test_slow() -> None:
        set_interrupt(False)  # an earlier test's flag can outlive its thread under the same id
        try:
            outcome["tools"] = _probe_single_server("slow", slow)
        except BaseException as exc:
            outcome["error"] = exc

    thread = threading.Thread(target=_test_slow)
    thread.start()
    try:
        wait_until(lambda: started.exists() or outcome)
        assert not outcome, outcome
        fast_tools = _probe_single_server("fast", stdio_server_config())
    finally:
        answer.touch()
        thread.join(timeout=60)
    assert fast_tools and outcome == {"tools": fast_tools}
    assert get_runtime_store().loop is None


@pytest.mark.parametrize("first_refresh_fails", [False, True])
def test_list_changed_burst_shares_one_refresh_and_one_follow_up(first_refresh_fails) -> None:
    """Notifications landing while a refresh is mid-RPC cost one follow-up tools/list between them, even
    when that refresh fails; one landing after it finished starts a fresh refresh."""
    async def scenario() -> None:
        server = MCPServerTask("storm")
        entered, release = asyncio.Event(), asyncio.Event()
        calls = 0

        async def list_tools():
            nonlocal calls
            calls += 1
            if calls == 1:
                entered.set()
                await release.wait()
                if first_refresh_fails:
                    raise RuntimeError("list failed")
            return SimpleNamespace(tools=[])

        server.session = SimpleNamespace(list_tools=list_tools)
        first = server._schedule_tools_refresh()
        await asyncio.wait_for(entered.wait(), 5)
        assert all(server._schedule_tools_refresh() is first for _ in range(50))
        release.set()
        await asyncio.wait_for(first, 5)
        assert calls == 2
        await asyncio.wait_for(server._schedule_tools_refresh(), 5)
        assert calls == 3

    asyncio.run(scenario())


@pytest.mark.platforms("linux", "macos")
def test_already_cancelled_shutdown_leaves_time_for_stdio_sigkill(tmp_path: Path) -> None:
    """A pre-cancelled stdio connect keeps the grace window before the second cancel so the SDK
    can finish its stdin-close wait and escalate SIGTERM to SIGKILL."""
    from tests.waiting import kill_if_alive, pid_gone

    script = tmp_path / "stubborn_stdio.py"
    pid_file = tmp_path / "child.pid"
    script.write_text(
        "import os, signal\n"
        "from pathlib import Path\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        f"Path({str(pid_file)!r}).write_text(str(os.getpid()), encoding='utf-8')\n"
        "while True:\n"
        "    signal.pause()\n",
        encoding="utf-8",
    )

    child_pid: int | None = None

    async def _exercise() -> None:
        nonlocal child_pid
        server = MCPServerTask("stubborn")
        task = asyncio.create_task(
            server.start({"command": sys.executable, "args": [str(script)], "connect_timeout": 30})
        )
        raw_pid = await async_wait_until(
            lambda: pid_file.read_text(encoding="utf-8").strip() if pid_file.exists() else "",
            timeout=10.0, what="stubborn stdio child started",
        )
        child_pid = int(raw_pid)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert server._task is not None and server._task.cancelling()
        await server.shutdown(timeout=0.5)
        assert not server._task.done()
        await async_wait_until(
            lambda: server._task.done(), timeout=10.0, what="stubborn stdio task exited after SIGKILL"
        )

    try:
        asyncio.run(_exercise())
        assert child_pid is not None
        wait_until(lambda: pid_gone(child_pid), timeout=5.0, what="stubborn stdio child killed by SIGKILL")
    finally:
        if child_pid is not None:
            kill_if_alive(child_pid)


@pytest.mark.parametrize("mode", ["reconnect_teardown", "failed_reconnect_handshake"])
def test_shutdown_during_established_stdio_reconnect_lets_sdk_kill_child(tmp_path: Path, mode: str) -> None:
    """Shutting down an established stdio server while the SDK is tearing down a child (either
    from a normal reconnect or a failed replacement handshake) must wait for SDK process cleanup
    instead of cancelling it mid-teardown."""
    from tests.waiting import kill_if_alive, pid_gone

    repo_root = Path(__file__).resolve().parents[3]
    script = tmp_path / "slow_exit_stdio.py"
    pid_file = tmp_path / "child.pid"
    launched_file = tmp_path / "launched"
    stdin_closed_file = tmp_path / "stdin_closed"
    script.write_text(
        "import json, os, runpy, sys, threading\n"
        "from pathlib import Path\n"
        f"sys.path.insert(0, {str(repo_root)!r})\n"
        f"pid_file = Path({str(pid_file)!r})\n"
        f"launched = Path({str(launched_file)!r})\n"
        f"stdin_closed = Path({str(stdin_closed_file)!r})\n"
        f"mode = {mode!r}\n"
        "first_run = not launched.exists()\n"
        "launched.write_text('1', encoding='utf-8')\n"
        "pid_file.write_text(str(os.getpid()), encoding='utf-8')\n"
        "if first_run:\n"
        "    runpy.run_module('tests.tools.mcp.fixtures.fake_mcp_server', run_name='__main__')\n"
        "    if mode == 'reconnect_teardown':\n"
        "        stdin_closed.write_text('1', encoding='utf-8')\n"
        "        threading.Event().wait(30)\n"
        "else:\n"
        "    for line in sys.stdin:\n"
        "        if not line.strip():\n"
        "            continue\n"
        "        req = json.loads(line)\n"
        "        if 'id' in req:\n"
        "            err = {'jsonrpc': '2.0', 'id': req['id'], 'error': {'code': -32603, 'message': 'init failed'}}\n"
        "            sys.stdout.write(json.dumps(err) + '\\n')\n"
        "            sys.stdout.flush()\n"
        "    stdin_closed.write_text('1', encoding='utf-8')\n"
        "    threading.Event().wait(30)\n",
        encoding="utf-8",
    )

    child_pids: list[int] = []

    async def _exercise() -> None:
        server = MCPServerTask(f"reconnect_shutdown_{mode}")
        await server.start({"command": sys.executable, "args": [str(script)], "connect_timeout": 30})
        first_pid = int(
            await async_wait_until(
                lambda: pid_file.read_text(encoding="utf-8").strip() if pid_file.exists() else "",
                timeout=10.0, what="first stdio child started",
            )
        )
        child_pids.append(first_pid)
        server._reconnect_event.set()
        await async_wait_until(
            lambda: stdin_closed_file.exists(),
            timeout=10.0, what=f"SDK closed stdin during {mode}",
        )
        target_pid = int(pid_file.read_text(encoding="utf-8").strip())
        if target_pid not in child_pids:
            child_pids.append(target_pid)
        await server.shutdown()
        assert server._task is not None and server._task.done()
        await async_wait_until(
            lambda: pid_gone(target_pid),
            timeout=2.0, what=f"stdio child terminated by SDK during {mode}",
        )

    try:
        asyncio.run(_exercise())
    finally:
        for pid in child_pids:
            kill_if_alive(pid)


@pytest.mark.parametrize("trigger", ["pass_timeout", "connect_timeout"])
def test_initial_stdio_failed_handshake_timeout_lets_sdk_kill_child(
    monkeypatch, tmp_path: Path, trigger: str
) -> None:
    """When connect_timeout or discovery pass timeout cancels start() while the SDK is already
    tearing down a stdio child after a failed initial handshake, start() must not cancel into
    the SDK's shielded cleanup and leak the child."""
    import mcp.client.stdio as mcp_stdio
    from tests.waiting import kill_if_alive, pid_gone
    from tools.mcp import manager as mcp_manager, models as mcp_models

    script = tmp_path / "reject_init_stdio.py"
    pid_file = tmp_path / "child.pid"
    stdin_closed_file = tmp_path / "stdin_closed"
    script.write_text(
        "import json, os, sys, threading\n"
        "from pathlib import Path\n"
        f"Path({str(pid_file)!r}).write_text(str(os.getpid()), encoding='utf-8')\n"
        "for line in sys.stdin:\n"
        "    if not line.strip():\n"
        "        continue\n"
        "    req = json.loads(line)\n"
        "    if 'id' in req:\n"
        "        err = {'jsonrpc': '2.0', 'id': req['id'], 'error': {'code': -32603, 'message': 'init failed'}}\n"
        "        sys.stdout.write(json.dumps(err) + '\\n')\n"
        "        sys.stdout.flush()\n"
        f"Path({str(stdin_closed_file)!r}).write_text('1', encoding='utf-8')\n"
        "threading.Event().wait(30)\n",
        encoding="utf-8",
    )

    claimed: dict[str, Any] = {}
    orig_connect = mcp_manager._connect_server

    async def _tracking_connect(name: str, cfg: dict):
        inner = mcp_models._connect_server_claim.get()
        tok = mcp_models._connect_server_claim.set(
            lambda obj: (claimed.__setitem__(name, obj), inner(obj) if inner else None)
        )
        try:
            return await orig_connect(name, cfg)
        finally:
            mcp_models._connect_server_claim.reset(tok)

    monkeypatch.setattr(mcp_manager, "_connect_server", _tracking_connect)
    monkeypatch.setattr(mcp_stdio, "PROCESS_TERMINATION_TIMEOUT", 3.5)
    orig_pass_max = mcp_models._MCP_DISCOVERY_PASS_MAX_SEC
    if trigger == "pass_timeout":
        monkeypatch.setattr(mcp_models, "_MCP_DISCOVERY_PASS_MAX_SEC", 2.0)
        cfg = {"bad": {"command": sys.executable, "args": [str(script)], "connect_timeout": 30}}
    else:
        cfg = {"bad": {"command": sys.executable, "args": [str(script)], "connect_timeout": 2}}

    try:
        if trigger == "pass_timeout":
            with pytest.raises(TimeoutError):
                register_mcp_servers(cfg)
        else:
            assert not register_mcp_servers(cfg)
        assert stdin_closed_file.exists() and "bad" in claimed
        srv = claimed["bad"]
        assert srv._task is not None and srv._task.done()
        store = get_runtime_store()
        with store.lock:
            assert store.connecting == set() and "bad" not in store.servers
        child_pid = int(pid_file.read_text(encoding="utf-8").strip())
        wait_until(lambda: pid_gone(child_pid), timeout=2.0, what=f"initial stdio child killed ({trigger})")
    finally:
        monkeypatch.setattr(mcp_models, "_MCP_DISCOVERY_PASS_MAX_SEC", orig_pass_max)
        if pid_file.exists():
            raw = pid_file.read_text(encoding="utf-8").strip()
            if raw.isdigit():
                kill_if_alive(int(raw))
