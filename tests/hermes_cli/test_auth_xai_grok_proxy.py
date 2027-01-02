"""xAI OAuth subscription inference through the Grok Build proxy origin (issue #137690)."""

import base64
import json
import time

import pytest

from hermes_cli.auth import (
    AuthError,
    DEFAULT_XAI_OAUTH_BASE_URL,
    resolve_xai_oauth_runtime_credentials,
)
from tests.hermes_cli.test_auth_xai_oauth_provider import _setup_hermes_auth


def test_default_xai_oauth_base_url_and_escape_hatch(monkeypatch):
    from hermes_cli.auth import PROVIDER_REGISTRY
    from hermes_cli.auth_xai import _xai_oauth_inference_base_url

    assert DEFAULT_XAI_OAUTH_BASE_URL == "https://cli-chat-proxy.grok.com/v1"
    assert PROVIDER_REGISTRY["xai-oauth"].inference_base_url == "https://cli-chat-proxy.grok.com/v1"
    assert PROVIDER_REGISTRY["xai"].inference_base_url == "https://api.x.ai/v1"

    monkeypatch.delenv("HERMES_XAI_BASE_URL", raising=False)
    monkeypatch.delenv("XAI_BASE_URL", raising=False)
    assert _xai_oauth_inference_base_url() == "https://cli-chat-proxy.grok.com/v1"

    monkeypatch.setenv("HERMES_XAI_BASE_URL", "https://api.x.ai/v1")
    assert _xai_oauth_inference_base_url() == "https://api.x.ai/v1"


def test_grok_proxy_origin_guard_and_oidc_pinning():
    from hermes_cli.auth_xai import _xai_validate_inference_base_url, _xai_validate_oauth_endpoint

    fb = "https://api.x.ai/v1"
    assert _xai_validate_inference_base_url("https://cli-chat-proxy.grok.com/v1", fallback=fb) == "https://cli-chat-proxy.grok.com/v1"
    assert _xai_validate_inference_base_url("https://cli-chat-proxy.grok.com:443/v1", fallback=fb) == "https://cli-chat-proxy.grok.com:443/v1"
    assert _xai_validate_inference_base_url("https://api.x.ai/v1", fallback=fb) == "https://api.x.ai/v1"

    for bad in (
        "http://cli-chat-proxy.grok.com/v1",
        "https://user:pass@cli-chat-proxy.grok.com/v1",
        "https://evil\\@cli-chat-proxy.grok.com/v1",
        "https://cli-chat-proxy.grok.com:8443/v1",
        "https://grok.com/v1",
        "https://evil.grok.com/v1",
        "https://sub.cli-chat-proxy.grok.com/v1",
        "https://evil.example.com/v1",
    ):
        assert _xai_validate_inference_base_url(bad, fallback=fb) == fb, bad

    # OIDC discovery must stay strictly pinned to x.ai / *.x.ai.
    with pytest.raises(AuthError):
        _xai_validate_oauth_endpoint("https://cli-chat-proxy.grok.com/oauth2/token", field="token_endpoint")


def test_xai_grok_proxy_headers_origin_scoped_and_add_only():
    from hermes_cli.auth import (
        XAI_GROK_PROXY_REQUIRED_HEADERS,
        apply_xai_grok_proxy_headers,
        xai_grok_proxy_headers_for,
    )

    h = xai_grok_proxy_headers_for("https://cli-chat-proxy.grok.com/v1")
    assert h == {
        "X-XAI-Token-Auth": "xai-grok-cli",
        "x-authenticateresponse": "authenticate-response",
        "x-grok-client-mode": "headless",
        "x-grok-client-version": "1.0.67",
        "x-grok-client-identifier": "grok-shell",
    }
    assert set(h) == set(XAI_GROK_PROXY_REQUIRED_HEADERS)
    assert xai_grok_proxy_headers_for("https://cli-chat-proxy.grok.com:443/v1") == h

    for other in (
        "https://api.x.ai/v1",
        "https://grok.com/v1",
        "https://evil.grok.com/v1",
        "http://cli-chat-proxy.grok.com/v1",
        "https://cli-chat-proxy.grok.com:8443/v1",
        "https://u:p@cli-chat-proxy.grok.com/v1",
        "",
    ):
        assert xai_grok_proxy_headers_for(other) == {}, other

    kwargs = {
        "base_url": "https://cli-chat-proxy.grok.com/v1",
        "default_headers": {"X-Grok-Client-Version": "1.0.99", "X-Custom": "keep"},
    }
    apply_xai_grok_proxy_headers(kwargs)
    assert kwargs["default_headers"]["X-Grok-Client-Version"] == "1.0.99"
    assert "x-grok-client-version" not in kwargs["default_headers"]
    assert kwargs["default_headers"]["X-XAI-Token-Auth"] == "xai-grok-cli"
    assert kwargs["default_headers"]["X-Custom"] == "keep"


_EXPECTED_GROK_PROXY_HEADERS = {
    "X-XAI-Token-Auth": "xai-grok-cli",
    "x-authenticateresponse": "authenticate-response",
    "x-grok-client-mode": "headless",
    "x-grok-client-version": "1.0.67",
    "x-grok-client-identifier": "grok-shell",
}


def test_primary_aux_sync_and_async_clients_inject_grok_proxy_headers(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from agent.agent_init import _host_default_headers_factory
    from agent.agent_runtime_helpers import create_openai_client
    from agent.auxiliary_client import _create_openai_client, _resolve_xai_oauth_for_aux, _to_async_client
    from agent.credential_pool import AUTH_TYPE_OAUTH, PooledCredential, load_pool

    factory = _host_default_headers_factory("https://cli-chat-proxy.grok.com/v1")
    assert factory is not None
    assert factory("tok", "https://cli-chat-proxy.grok.com/v1") == _EXPECTED_GROK_PROXY_HEADERS

    captured: list[dict] = []

    class _StubClient:
        def __init__(self, **kw):
            self.api_key = kw.get("api_key", "")
            self.base_url = kw.get("base_url", "")
            self._custom_headers = dict(kw.get("default_headers") or {})
            captured.append(kw)

    # 1. Primary client chokepoint (add-only, origin-scoped).
    agent = SimpleNamespace(
        provider="xai-oauth",
        model="grok-4.7",
        _build_keepalive_http_client=lambda *_a, **_kw: None,
        _client_log_context=lambda: "",
    )
    monkeypatch.setattr("agent.process_bootstrap.OpenAI", _StubClient)
    create_openai_client(
        agent,
        {"api_key": "tok", "base_url": "https://cli-chat-proxy.grok.com/v1"},
        reason="test",
        shared=True,
    )
    assert captured[-1]["default_headers"] == _EXPECTED_GROK_PROXY_HEADERS

    create_openai_client(
        agent,
        {"api_key": "tok", "base_url": "https://api.x.ai/v1"},
        reason="test",
        shared=True,
    )
    assert not captured[-1].get("default_headers")

    # 2. Aux sync + _to_async_client (with mixed-case config model.default_headers version override).
    import httpx
    from openai import OpenAI
    from agent.auxiliary_client import _endpoint_default_headers
    from agent.client_lifecycle import ClientLifecycleMixin
    from hermes_cli.auth_xai import apply_xai_grok_proxy_headers

    monkeypatch.setattr("agent.auxiliary_client._openai_http_client_kwargs", lambda *_a, **_kw: {})
    monkeypatch.setattr(
        "hermes_cli.config.load_config",
        lambda: {"model": {"default_headers": {"X-Grok-Client-Version": "1.0.99"}}},
    )

    # Primary header merge: mixed-case user override replaces default with zero duplicates.
    primary_holder = SimpleNamespace(
        api_mode="codex_responses",
        provider="xai-oauth",
        _client_kwargs={
            "base_url": "https://cli-chat-proxy.grok.com/v1",
            "default_headers": factory("tok", "https://cli-chat-proxy.grok.com/v1"),
        },
    )
    ClientLifecycleMixin._apply_user_default_headers(primary_holder)
    apply_xai_grok_proxy_headers(primary_holder._client_kwargs)
    assert httpx.Headers(primary_holder._client_kwargs["default_headers"]).get_list("x-grok-client-version") == ["1.0.99"]

    # Real sync OpenAI client -> _to_async_client: both emit a single x-grok-client-version header.
    sync_headers = _endpoint_default_headers("https://cli-chat-proxy.grok.com/v1", "xai-oauth", xai=True)
    sync_client = _create_openai_client(
        api_key="tok", base_url="https://cli-chat-proxy.grok.com/v1", default_headers=sync_headers,
    )
    assert isinstance(sync_client, OpenAI)
    assert httpx.Headers(sync_client._custom_headers).get_list("x-grok-client-version") == ["1.0.99"]

    monkeypatch.setattr("openai.AsyncOpenAI", _StubClient)
    _to_async_client(sync_client, "grok-4.7")
    async_headers = captured[-1]["default_headers"]
    assert async_headers["X-XAI-Token-Auth"] == "xai-grok-cli"
    assert async_headers["x-grok-client-identifier"] == "grok-shell"
    assert httpx.Headers(async_headers).get_list("x-grok-client-version") == ["1.0.99"]

    # Non-proxy sync client -> async client must NOT leak proxy headers.
    api_sync = _create_openai_client(api_key="tok", base_url="https://api.x.ai/v1")
    _to_async_client(api_sync, "grok-4.7")
    assert "X-XAI-Token-Auth" not in (captured[-1].get("default_headers") or {})

    # 3. _resolve_xai_oauth_for_aux migrates legacy api.x.ai pool rows unless overridden.
    hermes_home = tmp_path / "hermes"
    hermes_home.mkdir(parents=True, exist_ok=True)
    (hermes_home / "auth.json").write_text(json.dumps({"version": 1, "providers": {}}))
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.delenv("HERMES_XAI_BASE_URL", raising=False)
    monkeypatch.delenv("XAI_BASE_URL", raising=False)
    pool = load_pool("xai-oauth")
    pool.add_entry(PooledCredential(
        provider="xai-oauth", id="legacy1", label="legacy", auth_type=AUTH_TYPE_OAUTH,
        priority=0, source="manual:xai_pkce", access_token="pool-tok",
        refresh_token="pool-rt", base_url="https://api.x.ai/v1",
    ))
    assert _resolve_xai_oauth_for_aux() == ("pool-tok", "https://cli-chat-proxy.grok.com/v1")
    monkeypatch.setenv("HERMES_XAI_BASE_URL", "https://api.x.ai/v1")
    assert _resolve_xai_oauth_for_aux() == ("pool-tok", "https://api.x.ai/v1")


def test_xai_proxy_adapter_attaches_origin_scoped_grok_headers(tmp_path, monkeypatch):
    from hermes_cli.proxy.adapters.xai import XAIGrokAdapter

    hermes_home = tmp_path / "hermes"
    hermes_home.mkdir(parents=True, exist_ok=True)
    (hermes_home / "auth.json").write_text(json.dumps({
        "version": 1,
        "providers": {},
        "credential_pool": {"xai-oauth": [{
            "id": "xai1", "label": "legacy", "auth_type": "oauth", "priority": 0,
            "source": "manual:xai_pkce", "access_token": "tok-1",
            "refresh_token": "rt-1", "base_url": "https://api.x.ai/v1",
        }]},
    }))
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.delenv("HERMES_XAI_BASE_URL", raising=False)
    monkeypatch.delenv("XAI_BASE_URL", raising=False)

    cred = XAIGrokAdapter().get_credential()
    assert cred.base_url == "https://cli-chat-proxy.grok.com/v1"
    assert dict(cred.extra_headers) == _EXPECTED_GROK_PROXY_HEADERS

    monkeypatch.setenv("HERMES_XAI_BASE_URL", "https://api.x.ai/v1")
    escaped = XAIGrokAdapter().get_credential()
    assert escaped.base_url == "https://api.x.ai/v1"
    assert escaped.extra_headers == ()

    # Configured mixed-case x-grok-client-version in profile config applies to proxy requests,
    # unrelated headers are NOT forwarded, and an explicit inbound header remains authoritative.
    import asyncio
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, patch
    import httpx
    from hermes_cli.proxy.server import _open_upstream

    monkeypatch.delenv("HERMES_XAI_BASE_URL", raising=False)
    (hermes_home / "config.yaml").write_text(
        'model:\n  default_headers:\n    X-Grok-Client-Version: "1.0.99"\n    X-Unrelated: "do-not-forward"\n'
    )
    overridden = XAIGrokAdapter().get_credential()
    extra = dict(overridden.extra_headers)
    assert extra["x-grok-client-version"] == "1.0.99"
    assert "X-Unrelated" not in extra

    from aiohttp import web

    sess = SimpleNamespace(request=AsyncMock(), closed=False)
    fake_aiohttp = SimpleNamespace(
        ClientSession=lambda **_kw: sess,
        ClientTimeout=lambda **_kw: None,
        DummyCookieJar=lambda: None,
        ClientError=OSError,
    )
    app = web.Application()
    with patch("hermes_cli.proxy.server.aiohttp", fake_aiohttp):
        asyncio.run(_open_upstream(SimpleNamespace(headers={}, method="POST", query_string="", app=app), "/responses", b"{}", overridden))
        sent = httpx.Headers(sess.request.await_args.kwargs["headers"])
        assert sent.get_list("x-grok-client-version") == ["1.0.99"]
        assert "x-unrelated" not in sent

        asyncio.run(_open_upstream(
            SimpleNamespace(headers={"X-Grok-Client-Version": "2.0.0"}, method="POST", query_string="", app=app),
            "/responses", b"{}", overridden,
        ))
        sent_inbound = httpx.Headers(sess.request.await_args.kwargs["headers"])
        assert sent_inbound.get_list("x-grok-client-version") == ["2.0.0"]


def test_xai_oauth_inference_base_url_honors_profile_scope_and_model_base_url(tmp_path, monkeypatch):
    """Singleton/refresh resolution matches pool_row_route_override: profile secret scope beats
    launch os.environ under multiplexing, and configured staging model.base_url survives refresh."""
    from agent.secret_scope import (
        reset_multiplex_context,
        reset_secret_scope,
        set_multiplex_context,
        set_secret_scope,
    )

    hermes_home = tmp_path / "hermes"
    _setup_hermes_auth(hermes_home, access_token="tok-1", refresh_token="rt-1")
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.delenv("HERMES_XAI_BASE_URL", raising=False)
    monkeypatch.delenv("XAI_BASE_URL", raising=False)

    # Configured non-legacy model.base_url (staging.x.ai) is preserved; legacy api.x.ai still migrates.
    (hermes_home / "config.yaml").write_text("model:\n  provider: xai-oauth\n  base_url: https://staging.x.ai/v1\n")
    assert resolve_xai_oauth_runtime_credentials(refresh_if_expiring=False)["base_url"] == "https://staging.x.ai/v1"
    (hermes_home / "config.yaml").write_text("model:\n  provider: xai-oauth\n  base_url: https://api.x.ai/v1\n")
    assert resolve_xai_oauth_runtime_credentials(refresh_if_expiring=False)["base_url"] == DEFAULT_XAI_OAUTH_BASE_URL

    # Under multiplexing, the bound profile's secret scope wins over the launch process's os.environ.
    (hermes_home / "config.yaml").write_text("model:\n  provider: xai-oauth\n")
    monkeypatch.setenv("HERMES_XAI_BASE_URL", "https://api.x.ai/v1")
    mux_tok = set_multiplex_context(True)
    scope_tok = set_secret_scope({}, profile_home=str(hermes_home))
    try:
        assert resolve_xai_oauth_runtime_credentials(refresh_if_expiring=False)["base_url"] == DEFAULT_XAI_OAUTH_BASE_URL
    finally:
        reset_secret_scope(scope_tok)
        reset_multiplex_context(mux_tok)

    monkeypatch.delenv("HERMES_XAI_BASE_URL", raising=False)
    mux_tok = set_multiplex_context(True)
    scope_tok = set_secret_scope({"HERMES_XAI_BASE_URL": "https://api.x.ai/v1"}, profile_home=str(hermes_home))
    try:
        assert resolve_xai_oauth_runtime_credentials(refresh_if_expiring=False)["base_url"] == "https://api.x.ai/v1"
    finally:
        reset_secret_scope(scope_tok)
        reset_multiplex_context(mux_tok)


def _jwt(sub: str, exp_offset: float) -> str:
    def seg(obj):
        return base64.urlsafe_b64encode(json.dumps(obj).encode()).decode().rstrip("=")
    return f"{seg({'alg': 'none'})}.{seg({'sub': sub, 'exp': int(time.time() + exp_offset)})}.sig"


def test_xai_oauth_token_refresh_keeps_configured_staging_route(tmp_path, monkeypatch):
    """A 401/403 singleton refresh adopts the new token without moving a staging.x.ai session onto the Grok proxy."""
    import run_agent

    monkeypatch.setattr("tools.schemas.get_tool_definitions", lambda **kwargs: [])
    monkeypatch.setattr("tools.schemas.check_toolset_requirements", dict)
    hermes_home = tmp_path / "hermes"
    fresh = _jwt("acct-1", 3600)
    _setup_hermes_auth(hermes_home, access_token=fresh, refresh_token="rt-1")
    (hermes_home / "config.yaml").write_text("model:\n  provider: xai-oauth\n  base_url: https://staging.x.ai/v1\n")
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.delenv("HERMES_XAI_BASE_URL", raising=False)
    monkeypatch.delenv("XAI_BASE_URL", raising=False)

    agent = run_agent.AIAgent(
        model="grok-4.5", provider="xai-oauth", api_mode="codex_responses",
        base_url="https://staging.x.ai/v1", api_key=_jwt("acct-1", -3600), quiet_mode=True,
        skip_context_files=True, skip_memory=True,
    )
    monkeypatch.setattr(agent, "_replace_primary_openai_client", lambda **_kw: True)
    assert agent._try_refresh_codex_client_credentials(force=True) is True
    assert agent.api_key == fresh
    assert agent.base_url == "https://staging.x.ai/v1"
    assert agent._client_kwargs["base_url"] == "https://staging.x.ai/v1"
    assert "X-XAI-Token-Auth" not in (agent._client_kwargs.get("default_headers") or {})
