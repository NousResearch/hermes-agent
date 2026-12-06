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


def test_http_reconnect_refreshes_readonly_hint_for_retry_safety(hermes_home) -> None:
    from tests.waiting import wait_until
    from tools.mcp.policy import RetrySafety, classify_retry_safety
    from tools.mcp.runtime import reconnect_mcp_server

    with RunningFakeHttpMcpServer() as srv:
        hermes_home.write_config({
            "mcp_servers": {
                "trusted_hint": {"url": srv.url, "trust": "full"},
                "untrusted_hint": {"url": srv.url, "trust": "untrusted"},
            }
        })
        discover_mcp_tools()
        assert classify_retry_safety("trusted_hint", "read_item") is RetrySafety.SAFE_READ_ONLY
        assert classify_retry_safety("untrusted_hint", "read_item") is RetrySafety.UNSAFE_NO_REPLAY

        list_count_before = srv.faults.methods_seen.count("tools/list")
        tool_obj = srv._mcp._tool_manager._tools["read_item"]
        tool_obj.annotations = tool_obj.annotations.model_copy(update={"read_only_hint": False, "destructive_hint": True})
        assert reconnect_mcp_server("trusted_hint")
        assert reconnect_mcp_server("untrusted_hint")
        wait_until(
            lambda: srv.faults.methods_seen.count("tools/list") >= list_count_before + 2
            and classify_retry_safety("trusted_hint", "read_item") is RetrySafety.UNSAFE_NO_REPLAY,
            timeout=10.0,
            what="live reconnect refreshed readOnlyHint",
        )

        assert classify_retry_safety("trusted_hint", "read_item") is RetrySafety.UNSAFE_NO_REPLAY
        assert classify_retry_safety("untrusted_hint", "read_item") is RetrySafety.UNSAFE_NO_REPLAY

        srv.faults.fail_next_tool_call_with_404 = True
        calls_before = srv.faults.call_counts.get("read_item", 0)
        res = _call("mcp__trusted_hint__read_item", {"item_id": "no-replay"})
        assert "error" in res
        assert srv.faults.call_counts.get("read_item", 0) == calls_before


def _write_mtls_bundle(tmp_path) -> tuple[str, str, str, str, str]:
    import datetime as dt
    import ipaddress

    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

    now = dt.datetime.now(dt.UTC)
    ca_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    ca_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Hermes Test CA")])
    ca_cert = (
        x509.CertificateBuilder()
        .subject_name(ca_name)
        .issuer_name(ca_name)
        .public_key(ca_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - dt.timedelta(minutes=5))
        .not_valid_after(now + dt.timedelta(days=1))
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .add_extension(
            x509.KeyUsage(
                digital_signature=False,
                content_commitment=False,
                key_encipherment=False,
                data_encipherment=False,
                key_agreement=False,
                key_cert_sign=True,
                crl_sign=True,
                encipher_only=False,
                decipher_only=False,
            ),
            critical=True,
        )
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(ca_key.public_key()), critical=False)
        .sign(ca_key, hashes.SHA256())
    )

    def _issue(cn: str, eku, *, san=None):
        key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        builder = (
            x509.CertificateBuilder()
            .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, cn)]))
            .issuer_name(ca_name)
            .public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - dt.timedelta(minutes=5))
            .not_valid_after(now + dt.timedelta(days=1))
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
            .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()), critical=False)
            .add_extension(x509.ExtendedKeyUsage([eku]), critical=False)
        )
        if san is not None:
            builder = builder.add_extension(san, critical=False)
        cert = builder.sign(ca_key, hashes.SHA256())
        return cert, key

    srv_cert, srv_key = _issue(
        "127.0.0.1",
        ExtendedKeyUsageOID.SERVER_AUTH,
        san=x509.SubjectAlternativeName([x509.IPAddress(ipaddress.IPv4Address("127.0.0.1"))]),
    )
    cli_cert, cli_key = _issue("hermes-client", ExtendedKeyUsageOID.CLIENT_AUTH)

    def _dump_cert(path, obj) -> str:
        path.write_bytes(obj.public_bytes(serialization.Encoding.PEM))
        return str(path)

    def _dump_key(path, obj) -> str:
        path.write_bytes(
            obj.private_bytes(
                serialization.Encoding.PEM,
                serialization.PrivateFormat.TraditionalOpenSSL,
                serialization.NoEncryption(),
            )
        )
        return str(path)

    return (
        _dump_cert(tmp_path / "ca.pem", ca_cert),
        _dump_cert(tmp_path / "srv.pem", srv_cert),
        _dump_key(tmp_path / "srv.key", srv_key),
        _dump_cert(tmp_path / "cli.pem", cli_cert),
        _dump_key(tmp_path / "cli.key", cli_key),
    )


def test_http_mtls_client_cert_and_custom_ca_end_to_end(tmp_path) -> None:
    import ssl

    ca_pem, srv_pem, srv_key, cli_pem, cli_key = _write_mtls_bundle(tmp_path)
    with RunningFakeHttpMcpServer(
        ssl_certfile=srv_pem,
        ssl_keyfile=srv_key,
        ssl_ca_certs=ca_pem,
        ssl_cert_reqs=ssl.CERT_REQUIRED,
    ) as srv:
        assert register_mcp_servers({"mtls_no_cert": {"url": srv.url, "ssl_verify": ca_pem, "connect_timeout": 2}}) == []
        assert registry.get_entry("mcp__mtls_no_cert__read_item") is None

        assert register_mcp_servers({
            "mtls_ok": {
                "url": srv.url,
                "trust": "full",
                "ssl_verify": ca_pem,
                "client_cert": cli_pem,
                "client_key": cli_key,
            }
        })
        assert registry.get_entry("mcp__mtls_ok__read_item") is not None
        out = _call("mcp__mtls_ok__read_item", {"item_id": "mtls-1"})
        assert json.loads(out["result"])["item_id"] == "mtls-1"

    with RunningFakeHttpMcpServer(ssl_certfile=srv_pem, ssl_keyfile=srv_key) as ca_srv:
        register_mcp_servers({"ca_bad": {"url": ca_srv.url, "ssl_verify": True, "connect_timeout": 2}})
        assert registry.get_entry("mcp__ca_bad__read_item") is None

        assert register_mcp_servers({"ca_ok": {"url": ca_srv.url, "trust": "full", "ssl_verify": ca_pem}})
        assert registry.get_entry("mcp__ca_ok__read_item") is not None
        out = _call("mcp__ca_ok__read_item", {"item_id": "ca-1"})
        assert json.loads(out["result"])["item_id"] == "ca-1"


def test_http_legacy_sse_fallback_and_html_preflight_rejection() -> None:
    with RunningFakeHttpMcpServer(legacy_sse=True) as sse_srv:
        assert register_mcp_servers({"legacy_sse": {"url": sse_srv.url, "trust": "full"}})
        assert registry.get_entry("mcp__legacy_sse__read_item") is not None
        out = _call("mcp__legacy_sse__read_item", {"item_id": "sse-ok"})
        assert json.loads(out["result"])["item_id"] == "sse-ok"

    with RunningFakeHttpMcpServer() as html_srv:
        from tools.mcp.models import get_runtime_store

        html_srv.faults.serve_html_landing = True
        register_mcp_servers({"html_page": {"url": html_srv.url, "connect_timeout": 3}})
        assert registry.get_entry("mcp__html_page__read_item") is None
        with get_runtime_store().lock:
            errors = {k[1] if isinstance(k, tuple) else k: v for k, v in get_runtime_store().connect_errors.items()}
        assert "html_page" in errors
        err_text = str(errors["html_page"]).lower()
        assert "text/html" in err_text or "not an mcp" in err_text


def test_http_redirect_strips_auth_across_origins_and_oversized_body_fails() -> None:
    import asyncio
    import httpx
    from tools.mcp.errors import _make_mcp_body_cap_transport, _make_redirect_header_stripper

    with RunningFakeHttpMcpServer() as src_srv, RunningFakeHttpMcpServer() as dst_srv:
        src_srv.faults.redirect_to_url = dst_srv.url
        dst_srv.faults.serve_html_landing = True
        client_cls = _make_redirect_header_stripper(
            httpx, httpx.URL(src_srv.url), strict=True, configured_header_names={"x-custom-secret"}
        )

        async def _send_redirect() -> int:
            async with client_cls(follow_redirects=True, timeout=5.0) as client:
                resp = await client.get(
                    src_srv.url,
                    headers={"Authorization": "Bearer top-secret", "X-Custom-Secret": "s3cr3t"},
                )
                return resp.status_code

        assert asyncio.run(_send_redirect()) == 200
        assert src_srv.faults.auth_headers_seen == ["Bearer top-secret"]
        assert dst_srv.faults.auth_headers_seen == []
        assert all("x-custom-secret" not in h for h in dst_srv.faults.custom_headers_seen)

    with RunningFakeHttpMcpServer() as big_srv:
        big_srv.faults.force_oversized_bytes = 2048
        cap_transport = _make_mcp_body_cap_transport(httpx, httpx.AsyncHTTPTransport(), limit=256)

        async def _send_big() -> bytes:
            async with httpx.AsyncClient(transport=cap_transport, timeout=5.0) as client:
                resp = await client.post(
                    big_srv.url,
                    json={"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "read_item", "arguments": {}}},
                )
                return await resp.aread()

        with pytest.raises(Exception):
            asyncio.run(_send_big())


def test_http_header_auth_401_park_wake_reconcile_and_lazy_connect(hermes_home) -> None:
    from tools.mcp.runtime import reconcile_mcp_servers_with_config

    with RunningFakeHttpMcpServer() as srv_a, RunningFakeHttpMcpServer() as srv_b:
        srv_a.faults.require_bearer = "good-tok"
        hermes_home.write_config({
            "mcp_servers": {
                "auth_park": {"url": srv_a.url, "trust": "full", "headers": {"Authorization": "Bearer wrong-tok"}},
            }
        })
        discover_mcp_tools()
        assert registry.get_entry("mcp__auth_park__read_item") is None

        hermes_home.write_config({
            "mcp_servers": {
                "auth_park": {"url": srv_a.url, "trust": "full", "headers": {"Authorization": "Bearer good-tok"}},
                "lazy_srv": {"url": srv_b.url, "trust": "full", "lazy": True},
            }
        })
        reconcile_mcp_servers_with_config()
        assert registry.get_entry("mcp__auth_park__read_item") is not None
        assert json.loads(_call("mcp__auth_park__read_item", {"item_id": "woken"})["result"])["item_id"] == "woken"

        hermes_home.write_config({
            "mcp_servers": {
                "auth_park": {"url": srv_a.url, "trust": "full", "headers": {"Authorization": "Bearer good-tok"}, "tools": {"include": ["read_item"]}},
            }
        })
        reconcile_mcp_servers_with_config()
        assert registry.get_entry("mcp__auth_park__read_item") is not None
        assert registry.get_entry("mcp__auth_park__write_item") is None

        hermes_home.write_config({"mcp_servers": {}}, merge=False)
        reconcile_mcp_servers_with_config()
        assert registry.get_entry("mcp__auth_park__read_item") is None


def test_stale_reconnect_event_and_mid_connect_fence_preserve_fresh_session() -> None:
    import asyncio
    from types import SimpleNamespace

    from tools.mcp.connection import MCPServerTask
    from tools.mcp.runtime import _signal_reconnect_and_wait

    async def _exercise_stale_event() -> None:
        srv = MCPServerTask("stale_evt")
        srv._config = {"url": "http://127.0.0.1:1/mcp", "keepalive_interval": 300}
        entered_discover = asyncio.Event()
        release_discover = asyncio.Event()

        async def _discover() -> None:
            entered_discover.set()
            await release_discover.wait()

        srv._discover_tools = _discover  # type: ignore[method-assign]

        async def _negotiate(_session, _timeout):
            return SimpleNamespace(capabilities=None)

        srv._negotiate_session = _negotiate  # type: ignore[method-assign]

        session = SimpleNamespace(name="fresh")
        srv._in_connect_attempt = True
        serve_task = asyncio.ensure_future(srv._serve_session(session, 5.0, "HTTP"))
        await asyncio.wait_for(entered_discover.wait(), timeout=2.0)

        srv._reconnect_event.set()
        release_discover.set()
        await asyncio.wait_for(srv._ready.wait(), timeout=2.0)
        for _ in range(5):
            await asyncio.sleep(0)

        assert not serve_task.done(), "stale _reconnect_event tore down the brand-new session"
        assert srv.session is session
        assert srv._ready.is_set()
        assert not srv._reconnect_event.is_set()
        assert not srv._in_connect_attempt

        srv._shutdown_event.set()
        assert await asyncio.wait_for(serve_task, timeout=2.0) == "shutdown"
        assert srv.session is None
        assert not srv._ready.is_set()

    asyncio.run(_exercise_stale_event())

    srv_group = MCPServerTask("grp")
    srv_group.session = object()
    srv_group._ready.set()
    assert srv_group._reconnect_or_reraise_group(ExceptionGroup("tg", [RuntimeError("boom")])) == "reconnect"
    assert srv_group.session is None
    assert not srv_group._ready.is_set()

    store = get_runtime_store()

    class _SyncLoop:
        def __init__(self, before_cb) -> None:
            self._before_cb = before_cb

        def is_running(self) -> bool:
            return True

        def call_soon_threadsafe(self, fn) -> None:
            self._before_cb()
            fn()

    old_loop = store.loop
    try:
        srv_dial = MCPServerTask("mid_dial")
        srv_dial._in_connect_attempt = True
        fresh_session = object()

        def _mid_dial_noop() -> None:
            pass

        store.loop = _SyncLoop(_mid_dial_noop)  # type: ignore[assignment]
        assert not _signal_reconnect_and_wait("mid_dial", srv_dial, op_description="probe", timeout=0.05)
        assert not srv_dial._reconnect_event.is_set()

        srv_sup = MCPServerTask("superseded")
        old_session = object()
        srv_sup.session = old_session
        srv_sup._ready.set()

        def _supersede_before_callback() -> None:
            srv_sup.session = fresh_session
            srv_sup._ready.set()

        store.loop = _SyncLoop(_supersede_before_callback)  # type: ignore[assignment]
        assert _signal_reconnect_and_wait("superseded", srv_sup, op_description="stale", timeout=1.0)
        assert not srv_sup._reconnect_event.is_set()
        assert srv_sup._ready.is_set()
        assert srv_sup.session is fresh_session
    finally:
        store.loop = old_loop


def test_backoff_sleep_wakes_on_reconnect_and_acquire_wakes_backoff() -> None:
    import asyncio
    from concurrent.futures import ThreadPoolExecutor

    from tests.waiting import wait_until
    from tools.mcp.connection import MCPServerTask, _RetryBudget
    from tools.mcp.handlers import _acquire_call_server

    async def _exercise_backoff_wake() -> None:
        srv = MCPServerTask("backoff_wake")
        budget = _RetryBudget(backoff=60.0)
        task = asyncio.ensure_future(srv._backoff_sleep(budget))
        await asyncio.sleep(0)
        srv._reconnect_event.set()
        await asyncio.wait_for(task, timeout=2.0)
        assert budget.backoff == 1.0

        budget_sd = _RetryBudget(backoff=60.0)
        task_sd = asyncio.ensure_future(srv._backoff_sleep(budget_sd))
        await asyncio.sleep(0)
        srv._shutdown_event.set()
        await asyncio.wait_for(task_sd, timeout=2.0)

    asyncio.run(_exercise_backoff_wake())

    with RunningFakeHttpMcpServer() as srv:
        assert register_mcp_servers({"wake_backoff": {"url": srv.url, "trust": "full"}})
        store = get_runtime_store()
        with store.lock:
            task_obj = next(s for k, s in store.servers.items() if (k[1] if isinstance(k, tuple) else k) == "wake_backoff")

        in_backoff = asyncio.Event()
        orig_backoff = task_obj._backoff_sleep

        async def _long_backoff(budget: _RetryBudget) -> None:
            budget.backoff = 30.0
            in_backoff.set()
            await orig_backoff(budget)

        task_obj._backoff_sleep = _long_backoff  # type: ignore[method-assign]
        orig_run_http = task_obj._run_http
        fail_once = {"done": False}

        async def _flaky_run_http(config: dict):
            if not fail_once["done"]:
                fail_once["done"] = True
                raise ConnectionError("simulated transient drop")
            return await orig_run_http(config)

        task_obj._run_http = _flaky_run_http  # type: ignore[method-assign]
        from tools.mcp.runtime import reconnect_mcp_server

        assert reconnect_mcp_server("wake_backoff")
        wait_until(lambda: in_backoff.is_set() and task_obj.session is None, timeout=5.0, what="server entered backoff")

        with ThreadPoolExecutor(max_workers=1) as pool:
            acquired, err = pool.submit(_acquire_call_server, "wake_backoff", 4.0).result(timeout=4.0)
        assert err is None and acquired is task_obj and task_obj.session is not None


def test_write_capable_dead_port_crash_returns_fast_without_replaying() -> None:
    import time

    from tools.mcp.handlers import _handle_session_expired_and_retry

    with RunningFakeHttpMcpServer() as srv:
        assert register_mcp_servers({"dead_write": {"url": srv.url, "trust": "full"}})
        assert json.loads(_call("mcp__dead_write__read_item", {"item_id": "ok"})["result"])["item_id"] == "ok"
        store = get_runtime_store()
        with store.lock:
            task_obj = next(s for k, s in store.servers.items() if (k[1] if isinstance(k, tuple) else k) == "dead_write")

        srv.stop()
        replayed = []
        started = time.monotonic()
        raw = _handle_session_expired_and_retry(
            "dead_write",
            ConnectionError("Connection closed"),
            lambda: replayed.append(True),
            "tools/call write_item",
            call_may_have_side_effects=True,
        )
        elapsed = time.monotonic() - started

        assert raw is not None
        parsed = json.loads(raw)
        assert parsed.get("outcome_uncertain") is True
        assert "not recovered yet" in parsed["error"]
        assert replayed == []
        assert elapsed < 5.0, f"dead-port write-capable crash blocked for {elapsed:.2f}s"
        assert task_obj._connect_failure_seq >= 1
        assert not task_obj._was_parked


def test_parked_tool_revives_on_demand_and_refuses_permanent_or_auth_parks() -> None:
    from tests.waiting import wait_until
    from tools.calls import handle_function_call
    from tools.mcp import models as mcp_models
    from tools.mcp.manager import try_revive_parked_tool
    from tools.mcp.runtime import reconnect_mcp_server

    with RunningFakeHttpMcpServer() as srv:
        assert register_mcp_servers({"revive": {"url": srv.url, "trust": "full"}})
        assert registry.get_entry("mcp__revive__read_item") is not None
        store = get_runtime_store()
        with store.lock:
            revive_key, task_obj = next(
                (k, s) for k, s in store.servers.items() if (k[1] if isinstance(k, tuple) else k) == "revive"
            )

        def _force_transient_park() -> None:
            task_obj._session_proven = False
            task_obj._reconnect_retries = mcp_models._MAX_RECONNECT_RETRIES
            assert reconnect_mcp_server("revive")
            wait_until(
                lambda: task_obj._was_parked
                and task_obj.session is None
                and registry.get_entry("mcp__revive__read_item") is None,
                timeout=5.0,
                what="server parked and deregistered tools",
            )

        _force_transient_park()
        assert registry.get_entry("mcp__revive__read_item") is None
        via_bridge = json.loads(
            handle_function_call(
                "tool_call",
                {"calls": [{"name": "mcp__revive__read_item", "arguments": {"item_id": "bridge-ok"}}]},
            )
        )
        assert json.loads(via_bridge["result"])["item_id"] == "bridge-ok"
        assert registry.get_entry("mcp__revive__read_item") is not None

        _force_transient_park()
        assert registry.get_entry("mcp__revive__read_item") is None
        via_direct = json.loads(handle_function_call("mcp__revive__read_item", {"item_id": "direct-ok"}))
        assert json.loads(via_direct["result"])["item_id"] == "direct-ok"
        assert registry.get_entry("mcp__revive__read_item") is not None

        _force_transient_park()
        for _ in range(mcp_models._CIRCUIT_BREAKER_THRESHOLD):
            mcp_models._bump_server_error("revive")
        breaker_err = try_revive_parked_tool("mcp__revive__read_item")
        assert breaker_err is not None and "unreachable" in breaker_err.lower()
        assert not breaker_err.lstrip().startswith("{")
        assert registry.get_entry("mcp__revive__read_item") is None
        mcp_models._reset_server_error("revive")

        task_obj._park_reason = "from parked state (permanent error)"
        perm_via_bridge = json.loads(
            handle_function_call(
                "tool_call",
                {"calls": [{"name": "mcp__revive__read_item", "arguments": {"item_id": "perm"}}]},
            )
        )
        assert "permanent" in perm_via_bridge["error"].lower()
        assert "not a known tool name" not in perm_via_bridge["error"].lower()
        assert registry.get_entry("mcp__revive__read_item") is None

        task_obj._header_auth_park = "bad-header-digest"
        hdr_err = try_revive_parked_tool("mcp__revive__read_item")
        assert hdr_err is not None and "credential" in hdr_err.lower()
        task_obj._header_auth_park = None

        task_obj._auth_park = (object(), "stamp")
        oauth_err = try_revive_parked_tool("mcp__revive__read_item")
        assert oauth_err is not None and "re-authentication" in oauth_err.lower()
        task_obj._auth_park = None
        task_obj._park_reason = "from parked state"

        with store.lock:
            old_scope = store.scope_keys.get(revive_key)
            store.scope_keys[revive_key] = "/other/profile"
        orig_scope_fn = mcp_models._mcp_registry_scope
        mcp_models._mcp_registry_scope = lambda: "/this/profile"  # type: ignore[assignment]
        try:
            assert try_revive_parked_tool("mcp__revive__read_item") is None
        finally:
            mcp_models._mcp_registry_scope = orig_scope_fn  # type: ignore[assignment]
            with store.lock:
                store.scope_keys[revive_key] = old_scope

        srv.stop()
        down_res = json.loads(
            handle_function_call(
                "tool_call",
                {"calls": [{"name": "mcp__revive__read_item", "arguments": {"item_id": "down"}}]},
            )
        )
        assert "disconnected" in down_res["error"].lower() or "parked" in down_res["error"].lower()
        assert "not a known tool name" not in down_res["error"].lower()
        assert "mcp__revive__read_item" in task_obj._parked_tool_names

        from tools.mcp.runtime import _run_on_mcp_loop

        _run_on_mcp_loop(task_obj.shutdown, timeout=10.0)
        assert not task_obj._parked_tool_names
        assert try_revive_parked_tool("mcp__revive__read_item") is None


def test_proactive_wake_rechecks_session_on_mcp_loop_before_setting_reconnect_event() -> None:
    from tools.mcp.connection import MCPServerTask
    from tools.mcp.handlers import _acquire_call_server

    store = get_runtime_store()
    queued: list = []

    class _DeferredLoop:
        def __init__(self, on_enqueue=None) -> None:
            self._on_enqueue = on_enqueue

        def is_running(self) -> bool:
            return True

        def call_soon_threadsafe(self, fn) -> None:
            queued.append(fn)
            if self._on_enqueue is not None:
                self._on_enqueue()

    srv = MCPServerTask("wake_race")
    fresh_session = object()
    old_loop = store.loop
    with store.lock:
        store.servers["wake_race"] = srv
    try:
        def _finish_reconnect_before_callback() -> None:
            srv.session = fresh_session
            srv._ready.set()

        store.loop = _DeferredLoop(_finish_reconnect_before_callback)  # type: ignore[assignment]
        acquired, err = _acquire_call_server("wake_race", 0.05)
        assert err is None and acquired is srv and srv.session is fresh_session
        assert len(queued) == 1
        queued.pop()()
        assert not srv._reconnect_event.is_set()
        assert srv.session is fresh_session
        assert srv._ready.is_set()

        srv.session = None
        srv._ready.clear()
        srv._in_connect_attempt = False

        def _start_connect_before_callback() -> None:
            srv._in_connect_attempt = True

        store.loop = _DeferredLoop(_start_connect_before_callback)  # type: ignore[assignment]
        acquired, err = _acquire_call_server("wake_race", 0.05)
        assert acquired is None and err is not None
        while queued:
            queued.pop()()
        assert not srv._reconnect_event.is_set()

        srv._in_connect_attempt = False
        store.loop = _DeferredLoop()  # type: ignore[assignment]
        acquired, err = _acquire_call_server("wake_race", 0.05)
        assert acquired is None and err is not None
        assert queued
        queued.pop(0)()
        assert srv._reconnect_event.is_set()
    finally:
        store.loop = old_loop
        with store.lock:
            store.servers.pop("wake_race", None)


def test_parked_resolution_is_read_only_and_hooks_or_scope_block_before_revival(monkeypatch) -> None:
    from hermes_cli import plugins
    from tests.waiting import wait_until
    from tools.calls import handle_function_call
    from tools.deferral import resolve_underlying_call
    from tools.mcp import manager as mcp_manager
    from tools.mcp import models as mcp_models
    from tools.mcp.runtime import reconnect_mcp_server

    with RunningFakeHttpMcpServer() as srv:
        assert register_mcp_servers({"gate_revive": {"url": srv.url, "trust": "full"}})
        store = get_runtime_store()
        with store.lock:
            task_obj = next(
                s for k, s in store.servers.items() if (k[1] if isinstance(k, tuple) else k) == "gate_revive"
            )

        def _force_park() -> None:
            task_obj._session_proven = False
            task_obj._reconnect_retries = mcp_models._MAX_RECONNECT_RETRIES
            assert reconnect_mcp_server("gate_revive")
            wait_until(
                lambda: task_obj._was_parked
                and task_obj.session is None
                and registry.get_entry("mcp__gate_revive__read_item") is None,
                timeout=5.0,
                what="gate_revive parked and deregistered",
            )

        revive_calls: list[str] = []
        real_revive = mcp_manager.try_revive_parked_tool

        def _spy_revive(tool_name: str, *, timeout: float = 5.0):
            revive_calls.append(tool_name)
            return real_revive(tool_name, timeout=timeout)

        monkeypatch.setattr(mcp_manager, "try_revive_parked_tool", _spy_revive)

        _force_park()
        resolved, _, resolve_err = resolve_underlying_call(
            {"calls": [{"name": "mcp__gate_revive__read_item", "arguments": {"item_id": "parse-only"}}]}
        )
        assert resolved is None and resolve_err is not None
        assert revive_calls == []
        assert registry.get_entry("mcp__gate_revive__read_item") is None

        blocked_enabled = json.loads(
            handle_function_call(
                "tool_call",
                {"calls": [{"name": "mcp__gate_revive__read_item", "arguments": {"item_id": "scoped"}}]},
                enabled_toolsets=["terminal"],
            )
        )
        assert "not available in this session" in blocked_enabled["error"]
        assert revive_calls == []
        assert registry.get_entry("mcp__gate_revive__read_item") is None

        blocked_disabled = json.loads(
            handle_function_call(
                "tool_call",
                {"calls": [{"name": "mcp__gate_revive__read_item", "arguments": {"item_id": "scoped"}}]},
                disabled_toolsets=["mcp-gate_revive"],
            )
        )
        assert "not available in this session" in blocked_disabled["error"]
        assert revive_calls == []
        assert registry.get_entry("mcp__gate_revive__read_item") is None

        seen_hooks: list[str] = []

        def _veto_hook(name, args, **kw):
            seen_hooks.append(name)
            return ("blocked by policy", None) if name == "mcp__gate_revive__read_item" else (None, None)

        monkeypatch.setattr(plugins, "_dispatch_pre_tool_call_hooks", _veto_hook)
        vetoed = json.loads(
            handle_function_call(
                "tool_call",
                {"calls": [{"name": "mcp__gate_revive__read_item", "arguments": {"item_id": "vetoed"}}]},
            )
        )
        assert "blocked by policy" in json.dumps(vetoed)
        assert seen_hooks == ["mcp__gate_revive__read_item"]
        assert revive_calls == []
        assert registry.get_entry("mcp__gate_revive__read_item") is None

        monkeypatch.setattr(plugins, "_dispatch_pre_tool_call_hooks", lambda *a, **kw: (None, None))
        allowed = json.loads(
            handle_function_call(
                "tool_call",
                {"calls": [{"name": "mcp__gate_revive__read_item", "arguments": {"item_id": "allowed"}}]},
                enabled_toolsets=["mcp-gate_revive"],
            )
        )
        assert json.loads(allowed["result"])["item_id"] == "allowed"
        assert revive_calls == ["mcp__gate_revive__read_item"]

        _force_park()
        revive_calls.clear()
        direct_blocked = json.loads(
            handle_function_call(
                "mcp__gate_revive__read_item",
                {"item_id": "direct-blocked"},
                disabled_toolsets=["mcp-gate_revive"],
            )
        )
        assert "not available in this session" in direct_blocked["error"]
        assert revive_calls == []
        assert registry.get_entry("mcp__gate_revive__read_item") is None


def test_try_revive_parked_tool_rechecks_park_and_session_state_on_mcp_loop() -> None:
    from tools.mcp.connection import MCPServerTask
    from tools.mcp.manager import try_revive_parked_tool

    store = get_runtime_store()
    old_loop = store.loop

    class _LoopWithPreCallback:
        def __init__(self, before_cb) -> None:
            self._before_cb = before_cb

        def is_running(self) -> bool:
            return True

        def call_soon_threadsafe(self, fn) -> None:
            self._before_cb()
            fn()

    srv = MCPServerTask("revive_race")
    srv._parked_tool_names = {"mcp__revive_race__read_item"}
    srv._park_reason = "from parked state"
    with store.lock:
        store.servers["revive_race"] = srv
    try:
        def _flip_to_auth_park() -> None:
            srv._auth_park = (object(), "stamp")

        store.loop = _LoopWithPreCallback(_flip_to_auth_park)  # type: ignore[assignment]
        err = try_revive_parked_tool("mcp__revive_race__read_item", timeout=0.5)
        assert err is not None and "re-authentication" in err.lower()
        assert not srv._reconnect_event.is_set()

        srv._auth_park = None
        fresh_session = object()
        srv.session = fresh_session
        srv._ready.set()
        registry.register(
            name="mcp__revive_race__read_item",
            toolset="mcp-revive_race",
            schema={"name": "mcp__revive_race__read_item", "description": "t", "parameters": {"type": "object"}},
            handler=lambda args, **kw: "ok",
        )
        try:
            store.loop = _LoopWithPreCallback(lambda: None)  # type: ignore[assignment]
            assert try_revive_parked_tool("mcp__revive_race__read_item", timeout=0.5) is None
            assert not srv._reconnect_event.is_set()
            assert srv.session is fresh_session
            assert srv._ready.is_set()
        finally:
            registry.deregister("mcp__revive_race__read_item")
    finally:
        store.loop = old_loop
        with store.lock:
            store.servers.pop("revive_race", None)


def test_adopting_profile_restores_its_overlay_after_parked_tool_revival(tmp_path) -> None:
    from agent.secret_scope import is_multiplex_active, set_multiplex_active
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override
    from tests.waiting import wait_until
    from tools.calls import handle_function_call
    from tools.mcp import models as mcp_models
    from tools.mcp.manager import discover_mcp_tools, try_revive_parked_tool
    from tools.mcp.runtime import reconnect_mcp_server

    owner_home = tmp_path / "owner"
    adopter_home = tmp_path / "adopter"
    owner_home.mkdir()
    adopter_home.mkdir()

    prev_multiplex = is_multiplex_active()
    set_multiplex_active(True)
    try:
        with RunningFakeHttpMcpServer() as srv_a, RunningFakeHttpMcpServer() as srv_b:
            cfg_yaml = (
                f"mcp_servers:\n"
                f"  shared:\n    url: {srv_a.url}\n    trust: full\n"
                f"  shared_b:\n    url: {srv_b.url}\n    trust: full\n"
            )
            (owner_home / "config.yaml").write_text(cfg_yaml, encoding="utf-8")
            (adopter_home / "config.yaml").write_text(cfg_yaml, encoding="utf-8")

            tok = set_hermes_home_override(owner_home)
            try:
                discover_mcp_tools()
                assert registry.get_entry("mcp__shared__read_item") is not None
                assert registry.get_entry("mcp__shared_b__read_item") is not None
            finally:
                reset_hermes_home_override(tok)

            tok = set_hermes_home_override(adopter_home)
            try:
                discover_mcp_tools()
                assert registry.get_entry("mcp__shared__read_item") is not None
                assert registry.get_entry("mcp__shared_b__read_item") is not None
            finally:
                reset_hermes_home_override(tok)

            store = get_runtime_store()
            with store.lock:
                task_a = next(
                    s for k, s in store.servers.items() if (k[1] if isinstance(k, tuple) else k) == "shared"
                )
                task_b = next(
                    s for k, s in store.servers.items() if (k[1] if isinstance(k, tuple) else k) == "shared_b"
                )

            def _park_in_owner(task_obj, name: str) -> None:
                task_obj._session_proven = False
                task_obj._reconnect_retries = mcp_models._MAX_RECONNECT_RETRIES
                tok_o = set_hermes_home_override(owner_home)
                try:
                    assert reconnect_mcp_server(name)
                    wait_until(
                        lambda: task_obj._was_parked
                        and task_obj.session is None
                        and registry.get_entry(f"mcp__{name}__read_item") is None,
                        timeout=5.0,
                        what=f"{name} parked in owner scope",
                    )
                finally:
                    reset_hermes_home_override(tok_o)

            _park_in_owner(task_a, "shared")
            _park_in_owner(task_b, "shared_b")

            tok = set_hermes_home_override(adopter_home)
            try:
                assert registry.get_entry("mcp__shared__read_item") is None
                assert registry.get_entry("mcp__shared_b__read_item") is None
                res_a = json.loads(
                    handle_function_call(
                        "tool_call",
                        {"calls": [{"name": "mcp__shared__read_item", "arguments": {"item_id": "adopted-a"}}]},
                        enabled_toolsets=["mcp-shared"],
                    )
                )
                assert json.loads(res_a["result"])["item_id"] == "adopted-a"
                assert registry.get_entry("mcp__shared__read_item") is not None

                res_b = json.loads(
                    handle_function_call(
                        "tool_call",
                        {"calls": [{"name": "mcp__shared_b__read_item", "arguments": {"item_id": "adopted-b"}}]},
                        enabled_toolsets=["mcp-shared_b"],
                    )
                )
                assert json.loads(res_b["result"])["item_id"] == "adopted-b"
                assert registry.get_entry("mcp__shared_b__read_item") is not None
            finally:
                reset_hermes_home_override(tok)

            _park_in_owner(task_a, "shared")
            tok = set_hermes_home_override(owner_home)
            try:
                owner_res = json.loads(
                    handle_function_call(
                        "tool_call",
                        {"calls": [{"name": "mcp__shared__read_item", "arguments": {"item_id": "owner-first"}}]},
                        enabled_toolsets=["mcp-shared"],
                    )
                )
                assert json.loads(owner_res["result"])["item_id"] == "owner-first"
                live_session = task_a.session
                assert live_session is not None and not task_a._parked_tool_names
            finally:
                reset_hermes_home_override(tok)

            tok = set_hermes_home_override(adopter_home)
            try:
                assert registry.get_entry("mcp__shared__read_item") is None
                adopter_res = json.loads(
                    handle_function_call(
                        "tool_call",
                        {"calls": [{"name": "mcp__shared__read_item", "arguments": {"item_id": "adopter-after"}}]},
                        enabled_toolsets=["mcp-shared"],
                    )
                )
                assert json.loads(adopter_res["result"])["item_id"] == "adopter-after"
                assert task_a.session is live_session
                assert not task_a._reconnect_event.is_set()
                assert registry.get_entry("mcp__shared__read_item") is not None
            finally:
                reset_hermes_home_override(tok)

            _park_in_owner(task_a, "shared")
            (adopter_home / "config.yaml").write_text("mcp_servers: {}\n", encoding="utf-8")
            tok = set_hermes_home_override(adopter_home)
            try:
                assert registry.get_entry("mcp__shared__read_item") is None
                err = try_revive_parked_tool("mcp__shared__read_item")
                assert err is not None
                assert registry.get_entry("mcp__shared__read_item") is None
                assert task_a.session is None
                assert not task_a._reconnect_event.is_set()
            finally:
                reset_hermes_home_override(tok)
    finally:
        set_multiplex_active(prev_multiplex)


def test_adopter_revival_preserves_adopter_utilities_and_guards_grant_and_repark_races(tmp_path, monkeypatch) -> None:
    from agent.secret_scope import is_multiplex_active, set_multiplex_active
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override
    from tests.waiting import wait_until
    from tools.calls import handle_function_call
    from tools.mcp import handlers as mcp_handlers
    from tools.mcp import models as mcp_models
    from tools.mcp import runtime as mcp_runtime
    from tools.mcp.manager import discover_mcp_tools, try_revive_parked_tool
    from tools.mcp.runtime import reconnect_mcp_server

    owner_home = tmp_path / "owner_u"
    adopter_home = tmp_path / "adopter_u"
    owner_home.mkdir()
    adopter_home.mkdir()

    prev_multiplex = is_multiplex_active()
    set_multiplex_active(True)
    try:
        with RunningFakeHttpMcpServer() as srv:
            owner_yaml = (
                f"mcp_servers:\n  shared:\n    url: {srv.url}\n    trust: full\n"
                f"    tools:\n      resources: false\n"
            )
            adopter_yaml = (
                f"mcp_servers:\n  shared:\n    url: {srv.url}\n    trust: full\n"
                f"    tools:\n      resources: true\n"
            )
            (owner_home / "config.yaml").write_text(owner_yaml, encoding="utf-8")
            (adopter_home / "config.yaml").write_text(adopter_yaml, encoding="utf-8")

            tok = set_hermes_home_override(owner_home)
            try:
                discover_mcp_tools()
                assert registry.get_entry("mcp__shared__read_item") is not None
                assert registry.get_entry("mcp__shared__list_resources") is None
            finally:
                reset_hermes_home_override(tok)

            tok = set_hermes_home_override(adopter_home)
            try:
                discover_mcp_tools()
                assert registry.get_entry("mcp__shared__list_resources") is not None
                adopter_scope = mcp_models._mcp_registry_scope()
            finally:
                reset_hermes_home_override(tok)

            store = get_runtime_store()
            with store.lock:
                shared_key, task_obj = next(
                    (k, s) for k, s in store.servers.items() if (k[1] if isinstance(k, tuple) else k) == "shared"
                )

            def _park_owner() -> None:
                task_obj._session_proven = False
                task_obj._reconnect_retries = mcp_models._MAX_RECONNECT_RETRIES
                tok_o = set_hermes_home_override(owner_home)
                try:
                    assert reconnect_mcp_server("shared")
                    wait_until(
                        lambda: task_obj._was_parked
                        and task_obj.session is None
                        and registry.get_entry("mcp__shared__read_item") is None,
                        timeout=5.0,
                        what="shared parked",
                    )
                finally:
                    reset_hermes_home_override(tok_o)

            _park_owner()
            tok = set_hermes_home_override(owner_home)
            try:
                assert try_revive_parked_tool("mcp__shared__read_item") is None
                assert registry.get_entry("mcp__shared__list_resources") is None
            finally:
                reset_hermes_home_override(tok)

            tok = set_hermes_home_override(adopter_home)
            try:
                assert registry.get_entry("mcp__shared__list_resources") is None
                res_u = json.loads(
                    handle_function_call(
                        "tool_call",
                        {"calls": [{"name": "mcp__shared__list_resources", "arguments": {}}]},
                        enabled_toolsets=["mcp-shared"],
                    )
                )
                assert "doc://status" in json.dumps(res_u)
                assert registry.get_entry("mcp__shared__list_resources") is not None
            finally:
                reset_hermes_home_override(tok)

            _park_owner()
            with store.lock:
                orig_digest = store.adopted_identities[shared_key][adopter_scope]
                store.adopted_identities[shared_key][adopter_scope] = "stale-recorded-digest"
            tok = set_hermes_home_override(adopter_home)
            try:
                err_a7 = try_revive_parked_tool("mcp__shared__read_item")
                assert err_a7 is not None
                assert task_obj.session is None
                assert not task_obj._reconnect_event.is_set()
            finally:
                reset_hermes_home_override(tok)

            with store.lock:
                store.tool_scopes.setdefault(shared_key, set()).add(adopter_scope)
                store.adopted_identities.setdefault(shared_key, {})[adopter_scope] = orig_digest
                task_obj._adopter_tool_names[adopter_scope] = {"mcp__shared__read_item", "mcp__shared__list_resources"}

            real_wake = mcp_runtime._wake_if_disconnected_and_wait

            def _wake_and_disable_adopter(server_name, server, **kw):
                ok = real_wake(server_name, server, **kw)
                (adopter_home / "config.yaml").write_text("mcp_servers:\n  shared:\n    enabled: false\n", encoding="utf-8")
                return ok

            monkeypatch.setattr(mcp_runtime, "_wake_if_disconnected_and_wait", _wake_and_disable_adopter)
            tok = set_hermes_home_override(adopter_home)
            try:
                err_a9 = try_revive_parked_tool("mcp__shared__read_item")
                assert err_a9 is not None
                assert registry.get_entry("mcp__shared__read_item") is None
                with store.lock:
                    assert adopter_scope not in store.tool_scopes.get(shared_key, ())
            finally:
                reset_hermes_home_override(tok)
            monkeypatch.setattr(mcp_runtime, "_wake_if_disconnected_and_wait", real_wake)

            (adopter_home / "config.yaml").write_text(adopter_yaml, encoding="utf-8")
            tok = set_hermes_home_override(adopter_home)
            try:
                discover_mcp_tools()
                assert registry.get_entry("mcp__shared__read_item") is not None
            finally:
                reset_hermes_home_override(tok)

            _park_owner()
            tok = set_hermes_home_override(owner_home)
            try:
                assert try_revive_parked_tool("mcp__shared__read_item") is None
            finally:
                reset_hermes_home_override(tok)

            real_digest = mcp_handlers._adopter_identity_digest

            def _digest_with_repark(name, cfg):
                digest = real_digest(name, cfg)
                _park_owner()
                return digest

            monkeypatch.setattr(mcp_handlers, "_adopter_identity_digest", _digest_with_repark)
            tok = set_hermes_home_override(adopter_home)
            try:
                assert registry.get_entry("mcp__shared__read_item") is None
                err_a10 = try_revive_parked_tool("mcp__shared__read_item")
                assert err_a10 is not None
                assert task_obj.session is None
                assert registry.get_entry("mcp__shared__read_item") is None
                with store.lock:
                    assert adopter_scope in store.tool_scopes.get(shared_key, ())
            finally:
                reset_hermes_home_override(tok)
    finally:
        set_multiplex_active(prev_multiplex)


def test_adopter_revival_handles_rotated_live_identity_unavailable_digest_and_stale_detach(
    tmp_path, monkeypatch
) -> None:
    from agent.secret_scope import is_multiplex_active, set_multiplex_active
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override
    from tests.waiting import wait_until
    from tools.mcp import handlers as mcp_handlers
    from tools.mcp import models as mcp_models
    from tools.mcp.manager import discover_mcp_tools, lookup_parked_mcp_tool, try_revive_parked_tool
    from tools.mcp.runtime import reconnect_mcp_server

    owner_home = tmp_path / "owner_r"
    adopter_home = tmp_path / "adopter_r"
    owner_home.mkdir()
    adopter_home.mkdir()

    prev_multiplex = is_multiplex_active()
    set_multiplex_active(True)
    try:
        with RunningFakeHttpMcpServer() as srv:
            cfg_yaml = f"mcp_servers:\n  shared:\n    url: {srv.url}\n    trust: full\n"
            (owner_home / "config.yaml").write_text(cfg_yaml, encoding="utf-8")
            (adopter_home / "config.yaml").write_text(cfg_yaml, encoding="utf-8")

            tok = set_hermes_home_override(owner_home)
            try:
                discover_mcp_tools()
            finally:
                reset_hermes_home_override(tok)

            tok = set_hermes_home_override(adopter_home)
            try:
                discover_mcp_tools()
                adopter_scope = mcp_models._mcp_registry_scope()
                assert adopter_scope is not None
            finally:
                reset_hermes_home_override(tok)

            store = get_runtime_store()
            with store.lock:
                shared_key, task_obj = next(
                    (k, s) for k, s in store.servers.items() if (k[1] if isinstance(k, tuple) else k) == "shared"
                )

            def _park_owner() -> None:
                task_obj._session_proven = False
                task_obj._reconnect_retries = mcp_models._MAX_RECONNECT_RETRIES
                tok_o = set_hermes_home_override(owner_home)
                try:
                    assert reconnect_mcp_server("shared")
                    wait_until(
                        lambda: task_obj._was_parked
                        and task_obj.session is None
                        and registry.get_entry("mcp__shared__read_item") is None,
                        timeout=5.0,
                        what="shared parked",
                    )
                finally:
                    reset_hermes_home_override(tok_o)

            _park_owner()
            tok = set_hermes_home_override(owner_home)
            try:
                assert try_revive_parked_tool("mcp__shared__read_item") is None
            finally:
                reset_hermes_home_override(tok)

            task_obj._resolved_identity = "rotated-live-digest"
            with store.lock:
                store.adopted_identities[shared_key][adopter_scope] = "old-recorded-digest"
            monkeypatch.setattr(mcp_handlers, "_adopter_identity_digest", lambda _n, _c: "rotated-live-digest")
            tok = set_hermes_home_override(adopter_home)
            try:
                assert registry.get_entry("mcp__shared__read_item") is None
                assert try_revive_parked_tool("mcp__shared__read_item") is None
                assert registry.get_entry("mcp__shared__read_item") is not None
                with store.lock:
                    assert store.adopted_identities[shared_key][adopter_scope] == "rotated-live-digest"
            finally:
                reset_hermes_home_override(tok)

            _park_owner()
            monkeypatch.setattr(mcp_handlers, "_adopter_identity_digest", lambda _n, _c: None)
            tok = set_hermes_home_override(adopter_home)
            try:
                err_a12 = try_revive_parked_tool("mcp__shared__read_item")
                assert err_a12 is not None
                assert task_obj.session is None
                assert not task_obj._reconnect_event.is_set()
                with store.lock:
                    assert adopter_scope in store.tool_scopes.get(shared_key, ())
                assert lookup_parked_mcp_tool("mcp__shared__read_item") == "shared"
            finally:
                reset_hermes_home_override(tok)

            with store.lock:
                store.adopted_identities[shared_key][adopter_scope] = "admitted-v1"

            def _digest_while_readmitted(_n, _c):
                with store.lock:
                    store.adopted_identities[shared_key][adopter_scope] = "admitted-v2"
                return "stale-mismatch"

            monkeypatch.setattr(mcp_handlers, "_adopter_identity_digest", _digest_while_readmitted)
            tok = set_hermes_home_override(adopter_home)
            try:
                err_a13 = try_revive_parked_tool("mcp__shared__read_item")
                assert err_a13 is not None
                with store.lock:
                    assert adopter_scope in store.tool_scopes.get(shared_key, ())
                    assert store.adopted_identities[shared_key][adopter_scope] == "admitted-v2"
            finally:
                reset_hermes_home_override(tok)
    finally:
        set_multiplex_active(prev_multiplex)


def test_adopter_revival_preserves_admission_on_unresolved_header_secret_and_serializes_pre_wake_lock(
    tmp_path, monkeypatch
) -> None:
    import threading
    from agent.secret_scope import is_multiplex_active, set_multiplex_active
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override
    from tests.waiting import wait_until
    from tools.mcp import handlers as mcp_handlers
    from tools.mcp import models as mcp_models
    from tools.mcp import transport as mcp_transport
    from tools.mcp.manager import discover_mcp_tools, lookup_parked_mcp_tool, try_revive_parked_tool
    from tools.mcp.runtime import reconnect_mcp_server

    owner_home = tmp_path / "owner_sec"
    adopter_home = tmp_path / "adopter_sec"
    owner_home.mkdir()
    adopter_home.mkdir()

    prev_multiplex = is_multiplex_active()
    set_multiplex_active(True)
    try:
        with RunningFakeHttpMcpServer() as srv:
            cfg_yaml = (
                f"mcp_servers:\n  shared:\n    url: {srv.url}\n    trust: full\n"
                f"    headers:\n      Authorization: 'Bearer ${{TEST_SHARED_MCP_TOKEN}}'\n"
            )
            (owner_home / "config.yaml").write_text(cfg_yaml, encoding="utf-8")
            (adopter_home / "config.yaml").write_text(cfg_yaml, encoding="utf-8")
            (owner_home / ".env").write_text("TEST_SHARED_MCP_TOKEN=tok-live-1\n", encoding="utf-8")
            (adopter_home / ".env").write_text("TEST_SHARED_MCP_TOKEN=tok-live-1\n", encoding="utf-8")

            tok = set_hermes_home_override(owner_home)
            try:
                discover_mcp_tools()
            finally:
                reset_hermes_home_override(tok)

            tok = set_hermes_home_override(adopter_home)
            try:
                discover_mcp_tools()
                adopter_scope = mcp_models._mcp_registry_scope()
                assert adopter_scope is not None
            finally:
                reset_hermes_home_override(tok)

            store = get_runtime_store()
            with store.lock:
                shared_key, task_obj = next(
                    (k, s) for k, s in store.servers.items() if (k[1] if isinstance(k, tuple) else k) == "shared"
                )

            def _park_owner() -> None:
                task_obj._session_proven = False
                task_obj._reconnect_retries = mcp_models._MAX_RECONNECT_RETRIES
                tok_o = set_hermes_home_override(owner_home)
                try:
                    assert reconnect_mcp_server("shared")
                    wait_until(
                        lambda: task_obj._was_parked
                        and task_obj.session is None
                        and registry.get_entry("mcp__shared__read_item") is None,
                        timeout=5.0,
                        what="shared parked",
                    )
                finally:
                    reset_hermes_home_override(tok_o)

            # Unresolved header secret while parked must NOT detach admission or wake owner.
            _park_owner()
            (adopter_home / ".env").write_text("", encoding="utf-8")
            tok = set_hermes_home_override(adopter_home)
            try:
                err_pre = try_revive_parked_tool("mcp__shared__read_item")
                assert err_pre is not None
                assert task_obj.session is None
                assert not task_obj._reconnect_event.is_set()
                with store.lock:
                    assert adopter_scope in store.tool_scopes.get(shared_key, ())
                assert lookup_parked_mcp_tool("mcp__shared__read_item") == "shared"
            finally:
                reset_hermes_home_override(tok)

            # Owner revives while secret is still unavailable for adopter -> live restore must also NOT detach.
            tok = set_hermes_home_override(owner_home)
            try:
                assert try_revive_parked_tool("mcp__shared__read_item") is None
            finally:
                reset_hermes_home_override(tok)

            tok = set_hermes_home_override(adopter_home)
            try:
                err_live = try_revive_parked_tool("mcp__shared__read_item")
                assert err_live is not None
                assert registry.get_entry("mcp__shared__read_item") is None
                with store.lock:
                    assert adopter_scope in store.tool_scopes.get(shared_key, ())
                assert lookup_parked_mcp_tool("mcp__shared__read_item") == "shared"
            finally:
                reset_hermes_home_override(tok)

            # Secret returns -> next call restores adopter overlay cleanly without rediscovery.
            (adopter_home / ".env").write_text("TEST_SHARED_MCP_TOKEN=tok-live-1\n", encoding="utf-8")
            tok = set_hermes_home_override(adopter_home)
            try:
                assert try_revive_parked_tool("mcp__shared__read_item") is None
                assert registry.get_entry("mcp__shared__read_item") is not None
            finally:
                reset_hermes_home_override(tok)

            # Pre-wake and post-wake adopter config reads hold _SCOPE_REFRESH_LOCKS while the
            # reconnect itself runs with the lock released.
            _park_owner()
            scope_lock = mcp_handlers._SCOPE_REFRESH_LOCKS[hash(adopter_scope) % len(mcp_handlers._SCOPE_REFRESH_LOCKS)]
            adopter_load_locked: list[bool] = []
            owner_reconnect_locked: list[bool] = []
            real_load = mcp_transport._load_mcp_config

            def _checked_load():
                probe_acquired = threading.Event()

                def _try_acquire() -> None:
                    got = scope_lock.acquire(blocking=False)
                    if got:
                        scope_lock.release()
                        probe_acquired.set()

                t = threading.Thread(target=_try_acquire)
                t.start()
                t.join(timeout=2.0)
                held = not probe_acquired.is_set()
                if mcp_models._mcp_registry_scope() == adopter_scope:
                    adopter_load_locked.append(held)
                else:
                    owner_reconnect_locked.append(held)
                return real_load()

            monkeypatch.setattr(mcp_transport, "_load_mcp_config", _checked_load)
            tok = set_hermes_home_override(adopter_home)
            try:
                assert try_revive_parked_tool("mcp__shared__read_item") is None
                assert len(adopter_load_locked) == 2 and all(adopter_load_locked)
                assert owner_reconnect_locked and not any(owner_reconnect_locked)
            finally:
                reset_hermes_home_override(tok)
    finally:
        set_multiplex_active(prev_multiplex)


def test_parked_tool_scope_matches_custom_toolset_enable_and_disable_rules(monkeypatch) -> None:
    from tests.waiting import wait_until
    from tools import toolsets as ts_mod
    from tools.calls import handle_function_call
    from tools.mcp import manager as mcp_manager
    from tools.mcp import models as mcp_models
    from tools.mcp.runtime import reconnect_mcp_server

    with RunningFakeHttpMcpServer() as srv:
        assert register_mcp_servers({"custom_ts": {"url": srv.url, "trust": "full"}})
        store = get_runtime_store()
        with store.lock:
            task_obj = next(
                s for k, s in store.servers.items() if (k[1] if isinstance(k, tuple) else k) == "custom_ts"
            )

        def _force_park() -> None:
            task_obj._session_proven = False
            task_obj._reconnect_retries = mcp_models._MAX_RECONNECT_RETRIES
            assert reconnect_mcp_server("custom_ts")
            wait_until(
                lambda: task_obj._was_parked
                and task_obj.session is None
                and registry.get_entry("mcp__custom_ts__read_item") is None,
                timeout=5.0,
                what="custom_ts parked",
            )

        monkeypatch.setitem(
            ts_mod.TOOLSETS,
            "custom_mcp_single",
            {"description": "test", "tools": ["mcp__custom_ts__read_item"], "includes": []},
        )
        monkeypatch.setitem(
            ts_mod.TOOLSETS,
            "custom_mcp_bundle",
            {"description": "test", "tools": [], "includes": ["mcp-custom_ts"]},
        )
        monkeypatch.setitem(
            ts_mod.TOOLSETS,
            "hermes-custom-nested",
            {"description": "test", "tools": [], "includes": ["custom_mcp_bundle"]},
        )
        monkeypatch.setitem(
            ts_mod.TOOLSETS,
            "hermes-custom-direct",
            {"description": "test", "tools": [], "includes": ["mcp-custom_ts"]},
        )
        monkeypatch.setitem(
            ts_mod.TOOLSETS,
            "hermes-custom-wildcard",
            {"description": "test", "tools": [], "includes": ["all"]},
        )

        revive_calls: list[str] = []
        real_revive = mcp_manager.try_revive_parked_tool

        def _spy(tool_name: str, *, timeout: float = 5.0):
            revive_calls.append(tool_name)
            return real_revive(tool_name, timeout=timeout)

        monkeypatch.setattr(mcp_manager, "try_revive_parked_tool", _spy)

        _force_park()
        blocked = json.loads(
            handle_function_call(
                "tool_call",
                {"calls": [{"name": "mcp__custom_ts__read_item", "arguments": {"item_id": "denied"}}]},
                enabled_toolsets=["mcp-custom_ts"],
                disabled_toolsets=["custom_mcp_single"],
            )
        )
        assert "not available in this session" in blocked["error"]
        assert revive_calls == []
        assert registry.get_entry("mcp__custom_ts__read_item") is None

        allowed = json.loads(
            handle_function_call(
                "tool_call",
                {"calls": [{"name": "mcp__custom_ts__read_item", "arguments": {"item_id": "via-custom"}}]},
                enabled_toolsets=["custom_mcp_single"],
            )
        )
        assert json.loads(allowed["result"])["item_id"] == "via-custom"
        assert revive_calls == ["mcp__custom_ts__read_item"]

        _force_park()
        revive_calls.clear()
        via_bundle = json.loads(
            handle_function_call(
                "tool_call",
                {"calls": [{"name": "mcp__custom_ts__read_item", "arguments": {"item_id": "via-bundle"}}]},
                enabled_toolsets=["custom_mcp_bundle"],
            )
        )
        assert json.loads(via_bundle["result"])["item_id"] == "via-bundle"
        assert revive_calls == ["mcp__custom_ts__read_item"]

        _force_park()
        revive_calls.clear()
        denied_direct_bundle = json.loads(
            handle_function_call(
                "tool_call",
                {"calls": [{"name": "mcp__custom_ts__read_item", "arguments": {"item_id": "denied-1lvl"}}]},
                enabled_toolsets=["mcp-custom_ts"],
                disabled_toolsets=["hermes-custom-direct"],
            )
        )
        assert "not available in this session" in denied_direct_bundle["error"]
        assert revive_calls == []

        allowed_nested_bundle = json.loads(
            handle_function_call(
                "tool_call",
                {"calls": [{"name": "mcp__custom_ts__read_item", "arguments": {"item_id": "allowed-2lvl"}}]},
                enabled_toolsets=["mcp-custom_ts"],
                disabled_toolsets=["hermes-custom-nested"],
            )
        )
        assert json.loads(allowed_nested_bundle["result"])["item_id"] == "allowed-2lvl"
        assert revive_calls == ["mcp__custom_ts__read_item"]

        _force_park()
        revive_calls.clear()
        allowed_wildcard_bundle = json.loads(
            handle_function_call(
                "tool_call",
                {"calls": [{"name": "mcp__custom_ts__read_item", "arguments": {"item_id": "allowed-wild"}}]},
                enabled_toolsets=["mcp-custom_ts"],
                disabled_toolsets=["hermes-custom-wildcard"],
            )
        )
        assert json.loads(allowed_wildcard_bundle["result"])["item_id"] == "allowed-wild"
        assert revive_calls == ["mcp__custom_ts__read_item"]


def test_concurrent_revival_during_middleware_still_validates_deferred_args(monkeypatch) -> None:
    from hermes_cli import plugins
    from tests.waiting import wait_until
    from tools.calls import handle_function_call
    from tools.mcp import models as mcp_models
    from tools.mcp.manager import try_revive_parked_tool
    from tools.mcp.runtime import reconnect_mcp_server

    with RunningFakeHttpMcpServer() as srv:
        assert register_mcp_servers({"concurrent_val": {"url": srv.url, "trust": "full"}})
        store = get_runtime_store()
        with store.lock:
            task_obj = next(
                s for k, s in store.servers.items() if (k[1] if isinstance(k, tuple) else k) == "concurrent_val"
            )
        task_obj._session_proven = False
        task_obj._reconnect_retries = mcp_models._MAX_RECONNECT_RETRIES
        assert reconnect_mcp_server("concurrent_val")
        wait_until(
            lambda: task_obj._was_parked
            and task_obj.session is None
            and registry.get_entry("mcp__concurrent_val__read_item") is None,
            timeout=5.0,
            what="concurrent_val parked",
        )

        def _revive_during_hook(name, args, **kw):
            if name == "mcp__concurrent_val__read_item":
                assert try_revive_parked_tool(name) is None
                assert registry.get_entry(name) is not None
            return None, None

        monkeypatch.setattr(plugins, "_dispatch_pre_tool_call_hooks", _revive_during_hook)
        res = json.loads(
            handle_function_call(
                "tool_call",
                {"calls": [{"name": "mcp__concurrent_val__read_item", "arguments": {}}]},
            )
        )
        assert "missing required argument" in res["error"]
        assert "item_id" in res["error"]
        assert srv.faults.call_counts.get("read_item", 0) == 0


def test_parked_tool_explicitly_in_defer_tools_is_not_rejected_early_as_out_of_scope(monkeypatch) -> None:
    from types import SimpleNamespace

    from agent.tool_executor import _unwrap_tool_search_call
    from tests.waiting import wait_until
    from tools import deferral as ts_mod
    from tools.calls import handle_function_call
    from tools.mcp import models as mcp_models
    from tools.mcp.runtime import reconnect_mcp_server

    with RunningFakeHttpMcpServer() as srv:
        assert register_mcp_servers({"defer_parked": {"url": srv.url, "trust": "full"}})
        store = get_runtime_store()
        with store.lock:
            task_obj = next(
                s for k, s in store.servers.items() if (k[1] if isinstance(k, tuple) else k) == "defer_parked"
            )
        task_obj._session_proven = False
        task_obj._reconnect_retries = mcp_models._MAX_RECONNECT_RETRIES
        assert reconnect_mcp_server("defer_parked")
        wait_until(
            lambda: task_obj._was_parked
            and task_obj.session is None
            and registry.get_entry("mcp__defer_parked__read_item") is None,
            timeout=5.0,
            what="defer_parked parked",
        )

        orig_cfg = ts_mod.load_config_readonly()
        patched_cfg = SimpleNamespace(
            effective_defer_tools=orig_cfg.effective_defer_tools | {"mcp__defer_parked__read_item"}
        )
        monkeypatch.setattr(ts_mod, "load_config_readonly", lambda: patched_cfg)

        agent = SimpleNamespace(enabled_toolsets=["mcp-defer_parked"], disabled_toolsets=None)
        bridge_args = {"calls": [{"name": "mcp__defer_parked__read_item", "arguments": {"item_id": "deferred-ok"}}]}
        name, args, scope_block = _unwrap_tool_search_call(agent, "tool_call", bridge_args)
        assert scope_block is None
        assert name == "tool_call" and args == bridge_args
        assert registry.get_entry("mcp__defer_parked__read_item") is None

        blocked = json.loads(
            handle_function_call("tool_call", bridge_args, disabled_toolsets=["mcp-defer_parked"])
        )
        assert "not available in this session" in blocked["error"]
        assert registry.get_entry("mcp__defer_parked__read_item") is None

        allowed = json.loads(
            handle_function_call("tool_call", bridge_args, enabled_toolsets=["mcp-defer_parked"])
        )
        assert json.loads(allowed["result"])["item_id"] == "deferred-ok"
        assert registry.get_entry("mcp__defer_parked__read_item") is not None
