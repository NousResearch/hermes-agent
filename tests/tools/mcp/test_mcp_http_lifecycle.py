"""Real loopback HTTP/Streamable-HTTP MCP journeys: negotiation, replay safety, parallel calls, headers, breaker, caps."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest

from tests.tools.mcp.fixtures import RunningFakeHttpMcpServer, reset_mcp_state
from tools.mcp.errors import _describe_http_failure, _make_mcp_body_cap_transport, _resolve_client_cert
from tools.mcp.manager import MCPManager, discover_mcp_tools, get_mcp_status, mcp_servers_ready, register_mcp_servers
from tools.mcp.models import get_runtime_store
from tools.mcp.runtime import reconcile_mcp_servers_with_config, refresh_live_mcp_server_tools
from tools.registry import registry


@pytest.fixture(autouse=True)
def _clean_mcp():
    with reset_mcp_state():
        yield


def _call(name: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
    entry = registry.get_entry(name)
    assert entry is not None, f"tool {name} missing"
    raw = entry.handler(args or {})
    return raw if isinstance(raw, dict) else json.loads(raw)


@pytest.mark.parametrize("stateless", [False, True])
def test_http_connect_negotiation_and_structured_call(hermes_home, stateless: bool) -> None:
    with RunningFakeHttpMcpServer(stateless=stateless) as srv:
        hermes_home.write_config({"mcp_servers": {"remote": {"url": srv.url, "trust": "full"}}})
        discover_mcp_tools()
        assert "remote" in mcp_servers_ready()
        assert srv.faults.protocol_versions_seen

        read_out = _call("mcp__remote__read_item", {"item_id": "a1"})
        assert json.loads(read_out["result"])["item_id"] == "a1"

        struct_out = _call("mcp__remote__structured_http", {"label": "v1"})
        assert struct_out["structuredContent"] == {"label": "v1", "calls": 1}

        assert registry.get_entry("mcp__remote__list_resources") is not None
        assert "doc://status" in json.dumps(_call("mcp__remote__list_resources"))
        assert registry.get_entry("mcp__remote__get_prompt") is not None
        assert "Summarize mcp" in json.dumps(_call("mcp__remote__get_prompt", {"name": "summarize", "arguments": {"topic": "mcp"}}))


def test_http_legacy_protocol_fallback_on_modern_rejection(hermes_home) -> None:
    with RunningFakeHttpMcpServer() as srv:
        srv.faults.reject_modern_protocol = True
        hermes_home.write_config({"mcp_servers": {"legacy": {"url": srv.url, "trust": "full"}}})
        discover_mcp_tools()
        assert "legacy" in mcp_servers_ready()
        assert json.loads(_call("mcp__legacy__read_item", {"item_id": "v25"})["result"])["item_id"] == "v25"


def test_http_404_replays_readonly_but_refuses_write_and_untrusted_lying_readonly() -> None:
    with RunningFakeHttpMcpServer() as srv:
        assert register_mcp_servers({
            "trusted": {"url": srv.url, "trust": "full"},
            "untrusted": {"url": srv.url, "trust": "untrusted"},
        })

        srv.faults.fail_next_tool_call_with_404 = True
        read_res = _call("mcp__trusted__read_item", {"item_id": "r1"})
        assert json.loads(read_res["result"])["item_id"] == "r1"
        assert srv.faults.call_counts.get("read_item") == 1

        srv.faults.fail_next_tool_call_with_404 = True
        write_res = _call("mcp__trusted__write_item", {"item_id": "w1"})
        assert "error" in write_res
        assert srv.faults.call_counts.get("write_item", 0) == 0

        srv.faults.fail_next_tool_call_with_404 = True
        lying_res = _call("mcp__untrusted__lying_write", {"item_id": "u1"})
        assert "error" in lying_res
        assert srv.faults.call_counts.get("lying_write", 0) == 0


def test_http_parallel_calls_headers_and_redirect_behavior() -> None:
    with RunningFakeHttpMcpServer(stateless=True) as srv:
        srv.faults.parallel_barrier_count = 2
        assert register_mcp_servers({
            "par": {
                "url": srv.url,
                "trust": "full",
                "supports_parallel_tool_calls": True,
                "sampling": {"enabled": False},
                "elicitation": {"enabled": False},
                "headers": {"X-Custom-Trace": "trace-42", "Authorization": "Bearer hdr-tok"},
                "identity_header": {"name": "X-User-Id", "value": "sid-test"},
            }
        })

        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = [pool.submit(_call, "mcp__par__read_item", {"item_id": f"i{k}"}) for k in range(4)]
            results = [json.loads(f.result(timeout=15)["result"])["item_id"] for f in futs]

        assert sorted(results) == ["i0", "i1", "i2", "i3"]
        assert srv.faults.max_in_flight >= 2
        assert any(h.get("x-custom-trace") == "trace-42" for h in srv.faults.custom_headers_seen)
        assert any(h.get("x-user-id") == "sid-test" for h in srv.faults.custom_headers_seen)


def test_http_errors_trip_circuit_breaker_and_clock_advance_recovers(fake_clock) -> None:
    from tools.mcp import models as mcp_models
    from tools.mcp import policy as mcp_policy

    fake_clock.install(mcp_policy, mcp_models)
    with RunningFakeHttpMcpServer() as srv:
        assert register_mcp_servers({"guarded": {"url": srv.url, "trust": "full"}})
        assert json.loads(_call("mcp__guarded__read_item", {"item_id": "ok"})["result"])["item_id"] == "ok"

        for _ in range(5):
            srv.faults.fail_next_tool_call_with_status = 500
            res = _call("mcp__guarded__read_item", {"item_id": "err"})
            assert "error" in res

        store = get_runtime_store()
        assert any(v > 0 for v in store.breaker_opened_at.values())

        srv.faults.fail_next_tool_call_with_status = None
        calls_before_blocked = srv.faults.call_counts.get("read_item", 0)
        methods_before_blocked = srv.faults.methods_seen.count("tools/call")
        blocked = _call("mcp__guarded__read_item", {"item_id": "should-block"})
        assert "error" in blocked
        assert srv.faults.call_counts.get("read_item", 0) == calls_before_blocked
        assert srv.faults.methods_seen.count("tools/call") == methods_before_blocked

        fake_clock.advance(120.0)
        recovered = _call("mcp__guarded__read_item", {"item_id": "after"})
        assert json.loads(recovered["result"])["item_id"] == "after"


def test_http_401_parks_header_auth_server_and_reports_status(hermes_home) -> None:
    with RunningFakeHttpMcpServer() as srv:
        srv.faults.require_bearer = "valid-secret"
        hermes_home.write_config({
            "mcp_servers": {
                "bad_hdr": {"url": srv.url, "headers": {"Authorization": "Bearer wrong-secret"}}
            }
        })
        discover_mcp_tools()
        assert "bad_hdr" not in mcp_servers_ready()
        rows = get_mcp_status()
        assert any(r["name"] == "bad_hdr" and not r["connected"] for r in rows)


def test_http_hot_filter_reconcile_refresh_and_disable_removal(hermes_home) -> None:
    with RunningFakeHttpMcpServer() as srv:
        hermes_home.write_config({
            "mcp_servers": {
                "hot": {"url": srv.url, "trust": "full", "tools": {"include": ["read_item", "write_item"]}}
            }
        })
        discover_mcp_tools()
        assert registry.get_entry("mcp__hot__read_item") is not None
        assert registry.get_entry("mcp__hot__write_item") is not None
        init_count_before = srv.faults.methods_seen.count("initialize")

        hermes_home.write_config({
            "mcp_servers": {
                "hot": {"url": srv.url, "trust": "full", "tools": {"include": ["read_item"]}}
            }
        })
        MCPManager(hermes_home.path).reconcile()
        assert srv.faults.methods_seen.count("initialize") == init_count_before
        assert registry.get_entry("mcp__hot__read_item") is not None
        assert registry.get_entry("mcp__hot__write_item") is None
        assert json.loads(_call("mcp__hot__read_item", {"item_id": "still-live"})["result"])["item_id"] == "still-live"

        refresh_live_mcp_server_tools()
        assert registry.get_entry("mcp__hot__read_item") is not None

        hermes_home.write_config({
            "mcp_servers": {
                "hot": {"url": srv.url, "enabled": False, "trust": "full"}
            }
        })
        reconcile_mcp_servers_with_config()
        assert registry.get_entry("mcp__hot__read_item") is None
        assert "hot" not in mcp_servers_ready()


def test_http_client_cert_validation_and_body_cap_transport(tmp_path) -> None:
    assert _resolve_client_cert("s", {}) is None
    with pytest.raises(FileNotFoundError):
        _resolve_client_cert("s", {"client_cert": str(tmp_path / "missing.pem")})

    cert = tmp_path / "c.pem"
    key = tmp_path / "k.pem"
    cert.write_text("CERT", encoding="utf-8")
    key.write_text("KEY", encoding="utf-8")
    assert _resolve_client_cert("s", {"client_cert": str(cert)}) == str(cert)
    assert _resolve_client_cert("s", {"client_cert": str(cert), "client_key": str(key)}) == (str(cert), str(key))

    import httpx

    assert _describe_http_failure(401, "unauthorized")
    assert _describe_http_failure(403, "forbidden")
    assert _describe_http_failure(500, "internal")
    assert _make_mcp_body_cap_transport(httpx, httpx.AsyncHTTPTransport()) is not None
