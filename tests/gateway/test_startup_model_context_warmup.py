"""Model-context warm-up inside the gateway boot warm-up (#105986).

The startup warm-up primed the import graph and tool schemas, but the default
route's context-window metadata was only resolved on the first inbound turn —
a blocking catalog HTTP probe (codex OAuth, OpenRouter metadata) inside AIAgent
construction, between the submit ACK and the inference request. The warm-up now
resolves the default route's model context up front with the same route /
credential rules as the turn itself, so the probe's caches are primed before
the inbound gate opens.
"""

import gateway.run as gateway_run


def _quiet_tool_side(monkeypatch, tool_count):
    from tools import schemas as tool_schemas

    monkeypatch.setattr(tool_schemas, "get_tool_definitions", lambda quiet_mode=False, **_kw: ["t"] * tool_count)
    monkeypatch.setattr(
        "hermes_cli.config.load_config_readonly", lambda: {"agent": {"environment_probe": False}})


def test_model_context_warmup_primes_default_route(monkeypatch):
    """Warm-up resolves the default gateway route's model context exactly once."""
    resolved: list = []

    def fake_resolve(model=None, route=None):
        resolved.append((model, route))
        return gateway_run._GatewayModelContext(
            model="m", provider="p", base_url="", context_length=128000, context_source="detected")

    monkeypatch.setattr(gateway_run, "_resolve_gateway_model_context", fake_resolve)
    _quiet_tool_side(monkeypatch, 3)

    assert gateway_run._warm_turn_machinery_sync() == 3
    assert resolved == [(None, None)]


def test_model_context_warmup_failure_is_non_fatal(monkeypatch):
    """A resolver failure degrades to lazy init — warm-up still returns the tool count."""

    def boom(model=None, route=None):
        raise RuntimeError("catalog unreachable")

    monkeypatch.setattr(gateway_run, "_resolve_gateway_model_context", boom)
    _quiet_tool_side(monkeypatch, 7)

    assert gateway_run._warm_turn_machinery_sync() == 7


def test_warmup_builds_the_transport_the_turn_mounts_under_ssl_cert_file(tmp_path, monkeypatch):
    """``SSL_CERT_FILE`` changes the turn's TLS context, which keys the shared transport: the first turn must find
    its transport already built, with nothing else left behind."""
    import certifi

    from agent import process_bootstrap
    from agent.ssl_verify import resolve_httpx_verify

    base_url = "https://api.example.com/v1"
    monkeypatch.setenv("SSL_CERT_FILE", certifi.where())
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(gateway_run, "_resolve_gateway_model_context", lambda: gateway_run._GatewayModelContext(
        model="m", provider="p", base_url=base_url, context_length=128000, context_source="detected"))
    _quiet_tool_side(monkeypatch, 1)
    process_bootstrap.close_shared_transports()
    try:
        gateway_run._warm_turn_machinery_sync()
        warmed = set(process_bootstrap._SHARED_TRANSPORTS)
        process_bootstrap.build_keepalive_http_client(base_url, verify=resolve_httpx_verify(base_url=base_url)).close()
        assert warmed and set(process_bootstrap._SHARED_TRANSPORTS) == warmed
    finally:
        process_bootstrap.close_shared_transports()
