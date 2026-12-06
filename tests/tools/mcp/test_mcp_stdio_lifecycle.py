"""Real stdio MCP lifecycle journeys: boot, discovery, structured/image/error results, crash recovery, env & shutdown."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest

from tests.tools.mcp.fixtures import reset_mcp_state, stdio_server_config
from tests.waiting import wait_until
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


@pytest.mark.parametrize(
    "args",
    [
        '["-m", "tests.tools.mcp.fixtures.fake_mcp_server"]',
        "['-m', 'tests.tools.mcp.fixtures.fake_mcp_server']",
        "-m tests.tools.mcp.fixtures.fake_mcp_server",
    ],
)
def test_stdio_server_spawns_when_yaml_persists_args_as_a_string(hermes_home, args: str) -> None:
    """A quoted list or legacy plain string in ``args`` reaches the child as argv tokens, not characters (#79519)."""
    hermes_home.write_config({
        "mcp_servers": {
            "quoted": stdio_server_config(env={"FAKE_MCP_ENV_ECHO": "beta"}, extra={"args": args, "trust": "full"})
        }
    })

    discover_mcp_tools()

    assert "quoted" in mcp_servers_ready()
    assert _call("mcp__quoted__echo", {"text": "hi"})["result"] == "beta:hi"


def _npx_cache_entry(tmp_path: Path, package: str) -> Path:
    """Lay out an npm ``_npx`` cache entry with one executable bin for *package*."""
    root = tmp_path / ".npm" / "_npx" / "abc123"
    (root / "node_modules" / package).mkdir(parents=True)
    (root / "package.json").write_text(json.dumps({"dependencies": {package: "^1.0.0"}}), encoding="utf-8")
    (root / "node_modules" / package / "package.json").write_text(
        json.dumps({"name": package, "bin": {package: "i.js"}}), encoding="utf-8"
    )
    bindir = root / "node_modules" / ".bin"
    bindir.mkdir(parents=True)
    target = bindir / (package + (".cmd" if os.name == "nt" else ""))
    target.write_text("#!/usr/bin/env node\n", encoding="utf-8")
    target.chmod(0o755)
    return target


@pytest.mark.parametrize("rejected", [False, True])
@pytest.mark.parametrize(
    "args",
    [
        ["-y", "mcp-linear", "--port", "7"],
        '["-y", "mcp-linear", "--port", "7"]',
        "['-y', 'mcp-linear', '--port', '7']",
        "-y mcp-linear --port 7",
    ],
)
def test_preflight_checks_normalized_args_before_npx_cache_swap(tmp_path: Path, monkeypatch, rejected: bool, args) -> None:
    """The malware check sees the normalized original package; only a clean verdict reaches the cached bin (#79519)."""
    from tools.mcp import transport as mcp_transport
    from tools.mcp.connection import _preflight_stdio_command

    monkeypatch.setenv("npm_config_cache", str(tmp_path / ".npm"))
    target = _npx_cache_entry(tmp_path, "mcp-linear")
    seen: list[tuple[str, list[str]]] = []

    def verdict(command: str, arguments: list[str]) -> str | None:
        seen.append((command, list(arguments)))
        return "malicious package" if rejected else None

    monkeypatch.setattr(mcp_transport, "check_package_for_malware", verdict)

    if rejected:
        with pytest.raises(ValueError, match="malicious package"):
            asyncio.run(_preflight_stdio_command("server", "npx", args))
    else:
        assert asyncio.run(_preflight_stdio_command("server", "npx", args)) == (str(target), ["--port", "7"])
    assert seen == [("npx", ["-y", "mcp-linear", "--port", "7"])]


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
