"""Real loopback HTTP/Streamable-HTTP MCP journeys: negotiation, replay safety, parallel calls, headers, breaker, caps."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest

from hermes_constants import hermes_home_key
from tests.tools.mcp.fixtures import (
    RunningFakeHttpMcpServer,
    call_mcp_tool,
    connect_shared_http_server,
    multiplex_profiles,
    reset_mcp_state,
    scoped_home,
)
from tools.mcp.errors import _describe_http_failure, _make_mcp_body_cap_transport, _resolve_client_cert
from tools.mcp.manager import MCPManager, discover_mcp_tools, get_mcp_status, mcp_servers_ready, register_mcp_servers
from tools.mcp.models import _CIRCUIT_BREAKER_THRESHOLD, get_runtime_store, rekey_unscoped_connections
from tools.mcp.runtime import reconcile_mcp_servers_with_config, refresh_live_mcp_server_tools
from tools.registry import registry
from tools.toolsets import resolve_toolset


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


def _read(name: str, item_id: str) -> str:
    return json.loads(_call(name, {"item_id": item_id})["result"])["item_id"]


def test_http_rejected_tools_pause_alone_while_siblings_answer() -> None:
    """Rejections (isError) still open the breaker (#10447), but only on the tools the server rejected
    (#47851): it answered every call, so its other tools stay the model's way to recover, and a success
    there closes the breaker. Every struck tool stays paused, so two broken tools cannot unblock each
    other; one transport failure in the streak pauses the whole server again."""
    with RunningFakeHttpMcpServer() as srv:
        assert register_mcp_servers({"vault": {"url": srv.url, "trust": "full"}})
        for _ in range(_CIRCUIT_BREAKER_THRESHOLD):
            assert "bad_input" in _call("mcp__vault__app_error")["error"]
        paused = _call("mcp__vault__app_error")["error"]
        assert "'app_error'" in paused and "paused" in paused and "unreachable" not in paused, paused
        assert srv.faults.call_counts["app_error"] == _CIRCUIT_BREAKER_THRESHOLD   # never sent

        assert "bad_input" in _call("mcp__vault__other_app_error")["error"]          # not struck yet: sent
        assert "paused" in _call("mcp__vault__app_error")["error"]
        assert "paused" in _call("mcp__vault__other_app_error")["error"]
        assert _read("mcp__vault__read_item", "a") == "a"                           # the healthy sibling

        assert "bad_input" in _call("mcp__vault__app_error")["error"]               # its success closed it
        srv.faults.fail_next_tool_call_with_status = 500
        assert "error" in _call("mcp__vault__read_item", {"item_id": "b"})
        assert "bad_input" in _call("mcp__vault__app_error")["error"]
        assert "unreachable" in _call("mcp__vault__read_item", {"item_id": "c"})["error"]


def test_http_retried_rejection_strikes_its_own_tool() -> None:
    """A rejection answered by the session-expired retry is recorded against its tool, like a first
    attempt's: the recovery paths pass the tool's name on, so the tool it struck is the one paused.
    The reconnect before the retry clears the count, so the retried strike opens a fresh streak."""
    with RunningFakeHttpMcpServer() as srv:
        assert register_mcp_servers({"vault": {"url": srv.url, "trust": "full"}})
        srv.faults.fail_next_tool_call_with_404 = True
        assert "bad_input" in _call("mcp__vault__app_error")["error"]
        assert srv.faults.call_counts["app_error"] == 1                             # answered by the retry
        for _ in range(_CIRCUIT_BREAKER_THRESHOLD - 1):
            assert "bad_input" in _call("mcp__vault__other_app_error")["error"]
        assert "paused" in _call("mcp__vault__app_error")["error"]
        assert _read("mcp__vault__read_item", "a") == "a"


def test_rekeyed_connection_keeps_its_breaker_scoped(hermes_home) -> None:
    """A process that starts multiplexing moves its connections' state under the launch profile's key
    (``rekey_unscoped_connections``); the paused tools move with the rest of the breaker, or the
    rekeyed open state would pause every tool on the server."""
    with RunningFakeHttpMcpServer() as srv:
        assert register_mcp_servers({"vault": {"url": srv.url, "trust": "full"}})
        for _ in range(_CIRCUIT_BREAKER_THRESHOLD):
            _call("mcp__vault__app_error")
        with multiplex_profiles(), scoped_home(hermes_home.path):
            rekey_unscoped_connections(hermes_home_key(hermes_home.path))
            assert "paused" in _call("mcp__vault__app_error")["error"]
            assert _read("mcp__vault__read_item", "a") == "a"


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


def test_shared_reconcile_updates_only_the_borrowers_utilities(tmp_path) -> None:
    with multiplex_profiles(), RunningFakeHttpMcpServer() as srv:
        base = f"mcp_servers:\n  shared:\n    url: {srv.url}\n    trust: full\n"
        cfg = base + "    tools: {prompts: false}\n"
        owner, borrower, _, key, task = connect_shared_http_server(tmp_path, cfg, cfg, prefix="utilities")
        session = task.session
        with scoped_home(borrower):
            assert registry.get_entry("mcp__shared__list_resources") is not None
            assert registry.get_entry("mcp__shared__get_prompt") is None
            (borrower / "config.yaml").write_text(base + "    tools: {resources: false}\n", encoding="utf-8")
            reconcile_mcp_servers_with_config()
            assert registry.get_entry("mcp__shared__list_resources") is None
            assert registry.get_entry("mcp__shared__read_resource") is None
            assert "Summarize mcp" in json.dumps(_call("mcp__shared__get_prompt", {"name": "summarize"}))
        with scoped_home(owner):
            assert get_runtime_store().servers == {key: task}
            assert task.session is session
            assert registry.get_entry("mcp__shared__get_prompt") is None
            assert "doc://status" in json.dumps(_call("mcp__shared__list_resources"))


def test_shared_reconcile_empty_borrower_preserves_owner_alias(tmp_path) -> None:
    with multiplex_profiles(), RunningFakeHttpMcpServer() as srv:
        base = f"mcp_servers:\n  shared:\n    url: {srv.url}\n    trust: full\n"
        cfg = base + "    tools: {include: [], prompts: false}\n"
        owner, borrower, *_ = connect_shared_http_server(tmp_path, cfg, cfg, prefix="alias")
        resources = {"mcp__shared__list_resources", "mcp__shared__read_resource"}
        with scoped_home(owner):
            assert set(resolve_toolset("shared")) == resources
        with scoped_home(borrower):
            assert set(resolve_toolset("shared")) == resources
            updated = base + "    tools: {include: [], prompts: false, resources: false}\n"
            (borrower / "config.yaml").write_text(updated, encoding="utf-8")
            reconcile_mcp_servers_with_config()
            assert not registry.get_tool_names_for_toolset("mcp-shared")
        with scoped_home(owner):
            assert set(resolve_toolset("shared")) == resources


def test_shared_reconcile_filters_natives_alongside_utilities(tmp_path) -> None:
    with multiplex_profiles(), RunningFakeHttpMcpServer() as srv:
        base = f"mcp_servers:\n  shared:\n    url: {srv.url}\n    trust: full\n"
        cfg = base + "    tools: {prompts: false}\n"
        owner, borrower, *_ = connect_shared_http_server(tmp_path, cfg, cfg, prefix="filters")
        with scoped_home(borrower):
            assert registry.get_entry("mcp__shared__write_item") is not None
            updated = base + "    tools: {include: [], resources: false}\n"
            (borrower / "config.yaml").write_text(updated, encoding="utf-8")
            reconcile_mcp_servers_with_config()
            result = call_mcp_tool("mcp__shared__write_item", {"item_id": "borrower"})
            assert result == {"error": "Unknown tool: mcp__shared__write_item"}
            assert set(resolve_toolset("shared")) == {"mcp__shared__get_prompt", "mcp__shared__list_prompts"}
        with scoped_home(owner):
            assert json.loads(_call("mcp__shared__write_item", {"item_id": "owner"})["result"])["written"] == "owner"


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
