"""Credential rotation must not carry route-scoped TLS policy."""

from types import MethodType, SimpleNamespace
from unittest.mock import MagicMock, patch

from run_agent import AIAgent


def test_credential_rotation_replaces_route_scoped_tls_settings():
    agent = SimpleNamespace(
        api_mode="chat_completions",
        provider="custom",
        model="shared-model",
        api_key="old",
        base_url="https://a.example/v1",
        _client_kwargs={
            "api_key": "old",
            "base_url": "https://a.example/v1",
            "ssl_verify": False,
            "ssl_ca_cert": "/a.pem",
        },
        _apply_client_headers_for_base_url=MagicMock(),
        _replace_primary_openai_client=MagicMock(),
    )
    agent._reapply_route_client_config = MethodType(
        AIAgent._reapply_route_client_config,
        agent,
    )
    entry = SimpleNamespace(
        runtime_api_key="new",
        access_token="",
        runtime_base_url="https://b.example/v1",
        base_url="https://b.example/v1",
    )
    config = {
        "custom_providers": [
            {
                "name": "b",
                "base_url": "https://b.example/v1",
                "ssl_verify": True,
            }
        ]
    }

    with patch("hermes_cli.config.load_config_readonly", return_value=config):
        AIAgent._swap_credential(agent, entry)

    assert agent._client_kwargs["ssl_verify"] is True
    assert "ssl_ca_cert" not in agent._client_kwargs
    agent._replace_primary_openai_client.assert_called_once_with(
        reason="credential_rotation"
    )


def test_credential_rotation_does_not_carry_global_headers_across_routes():
    agent = SimpleNamespace(
        api_mode="chat_completions",
        provider="custom",
        model="shared-model",
        api_key="old",
        base_url="https://a.example/v1",
        _client_kwargs={
            "api_key": "old",
            "base_url": "https://a.example/v1",
            "default_headers": {"Authorization": "old-secret"},
        },
        _replace_primary_openai_client=MagicMock(),
    )
    agent._apply_client_headers_for_base_url = MethodType(
        AIAgent._apply_client_headers_for_base_url,
        agent,
    )
    agent._apply_user_default_headers = MethodType(
        AIAgent._apply_user_default_headers,
        agent,
    )
    agent._reapply_route_client_config = MethodType(
        AIAgent._reapply_route_client_config,
        agent,
    )
    entry = SimpleNamespace(
        runtime_api_key="new",
        access_token="",
        runtime_base_url="https://b.example/v1",
        base_url="https://b.example/v1",
    )
    config = {
        "model": {
            "default_headers": {"Authorization": "global-secret"},
        },
        "custom_providers": [
            {
                "name": "b",
                "base_url": "https://b.example/v1",
                "extra_headers": {"X-Route": "b"},
            }
        ],
    }

    with (
        patch("hermes_cli.config.load_config_readonly", return_value=config),
        patch(
            "hermes_cli.config.get_compatible_custom_providers",
            return_value=config["custom_providers"],
        ),
    ):
        AIAgent._swap_credential(agent, entry)

    headers = agent._client_kwargs["default_headers"]
    assert "Authorization" not in headers
    assert headers["X-Route"] == "b"


def test_codex_rotation_keeps_proxy_override(monkeypatch):
    """#40913: a 401/429 rotation adopts the pool row, whose stored URL is the canonical ChatGPT
    endpoint; with HERMES_CODEX_BASE_URL set the rotated client must keep targeting the proxy."""
    from agent.credential_pool import PooledCredential

    monkeypatch.setenv("HERMES_CODEX_BASE_URL", "http://127.0.0.1:8787/backend-api/codex/")
    entry = PooledCredential(provider="openai-codex", id="second", label="second", auth_type="oauth",
                             priority=1, source="manual:device_code", access_token="tok-second",
                             base_url="https://chatgpt.com/backend-api/codex")
    agent = SimpleNamespace(
        api_mode="codex_responses", provider="openai-codex", model="gpt-5.3-codex", api_key="tok-first",
        base_url="http://127.0.0.1:8787/backend-api/codex",
        _client_kwargs={"api_key": "tok-first", "base_url": "http://127.0.0.1:8787/backend-api/codex"},
        _reapply_route_client_config=MagicMock(), _replace_primary_openai_client=MagicMock(),
    )

    assert AIAgent._swap_credential(agent, entry) is True
    assert agent.base_url == "http://127.0.0.1:8787/backend-api/codex"
    assert agent._client_kwargs["base_url"] == "http://127.0.0.1:8787/backend-api/codex"
    assert agent.api_key == "tok-second"


def test_credential_rotation_to_another_endpoint_drops_the_old_endpoints_rejections():
    """A pool entry on a different base URL is a different route: what the old endpoint rejected
    (stream_options, reasoning fields) must not shape requests to the new one. Same URL keeps them."""
    from agent.route_verdicts import ROUTE_REJECTION_FIELDS

    def rotate(new_base_url):
        agent = SimpleNamespace(
            api_mode="chat_completions", provider="custom", model="shared-model", api_key="old",
            base_url="https://a.example/v1", _client_kwargs={"api_key": "old", "base_url": "https://a.example/v1"},
            _apply_client_headers_for_base_url=MagicMock(), _replace_primary_openai_client=MagicMock(),
            **dict.fromkeys(ROUTE_REJECTION_FIELDS, True),
        )
        agent._reapply_route_client_config = MethodType(AIAgent._reapply_route_client_config, agent)
        entry = SimpleNamespace(runtime_api_key="new", access_token="", runtime_base_url=new_base_url, base_url=new_base_url)
        with patch("hermes_cli.config.load_config_readonly", return_value={}):
            AIAgent._swap_credential(agent, entry)
        return {name: getattr(agent, name) for name in ROUTE_REJECTION_FIELDS}

    assert rotate("https://b.example/v1") == dict.fromkeys(ROUTE_REJECTION_FIELDS, False)
    assert rotate("https://a.example/v1") == dict.fromkeys(ROUTE_REJECTION_FIELDS, True)


def test_anthropic_credential_rotation_to_another_endpoint_drops_the_old_endpoints_rejections():
    """Native Messages rotation rebuilds its own client and skips ``_reapply_route_client_config``,
    so it resets the verdicts itself; the same URL keeps them."""
    from agent.route_verdicts import ROUTE_REJECTION_FIELDS

    def rotate(new_base_url):
        agent = SimpleNamespace(
            api_mode="anthropic_messages", provider="custom", model="shared-model", api_key="old",
            base_url="https://a.example/v1", _anthropic_client=MagicMock(),
            _build_direct_anthropic_client=MagicMock(), _anthropic_oauth_flag=lambda _key: False,
            **dict.fromkeys(ROUTE_REJECTION_FIELDS, True),
        )
        entry = SimpleNamespace(runtime_api_key="new", access_token="", runtime_base_url=new_base_url, base_url=new_base_url)
        assert AIAgent._swap_credential(agent, entry) is True
        return {name: getattr(agent, name) for name in ROUTE_REJECTION_FIELDS}

    assert rotate("https://b.example/v1") == dict.fromkeys(ROUTE_REJECTION_FIELDS, False)
    assert rotate("https://a.example/v1") == dict.fromkeys(ROUTE_REJECTION_FIELDS, True)


def test_xai_oauth_rotation_keeps_grok_proxy_route_and_recomputes_headers(monkeypatch):
    """Rotating xai-oauth onto a persisted legacy api.x.ai pool row keeps cli-chat-proxy.grok.com
    and its headers; explicit env opt-in or per-credential staging origin swaps route and clears them."""
    from agent.credential_pool import PooledCredential

    expected_headers = {
        "X-XAI-Token-Auth": "xai-grok-cli",
        "x-authenticateresponse": "authenticate-response",
        "x-grok-client-mode": "headless",
        "x-grok-client-version": "1.0.67",
        "x-grok-client-identifier": "grok-shell",
    }

    def _make_agent():
        agent = SimpleNamespace(
            api_mode="codex_responses",
            provider="xai-oauth",
            model="grok-4.7",
            api_key="tok-1",
            base_url="https://cli-chat-proxy.grok.com/v1",
            _client_kwargs={
                "api_key": "tok-1",
                "base_url": "https://cli-chat-proxy.grok.com/v1",
                "default_headers": dict(expected_headers),
            },
            _replace_primary_openai_client=MagicMock(),
        )
        agent._apply_client_headers_for_base_url = MethodType(AIAgent._apply_client_headers_for_base_url, agent)
        agent._apply_user_default_headers = MethodType(AIAgent._apply_user_default_headers, agent)
        agent._reapply_route_client_config = MethodType(AIAgent._reapply_route_client_config, agent)
        return agent

    monkeypatch.delenv("HERMES_XAI_BASE_URL", raising=False)
    monkeypatch.delenv("XAI_BASE_URL", raising=False)
    legacy_row = PooledCredential(
        provider="xai-oauth", id="legacy-2", label="legacy-2", auth_type="oauth",
        priority=1, source="manual:device_code", access_token="tok-2",
        base_url="https://api.x.ai/v1",
    )

    with patch("hermes_cli.config.load_config_readonly", return_value={}), \
         patch("hermes_cli.config.load_config", return_value={}):
        # Default: legacy api.x.ai row stays on the Grok subscription proxy with headers intact.
        agent = _make_agent()
        assert AIAgent._swap_credential(agent, legacy_row) is True
        assert agent.base_url == "https://cli-chat-proxy.grok.com/v1"
        assert agent._client_kwargs["default_headers"] == expected_headers

        # Explicit per-credential staging route is preserved and proxy headers are cleared.
        staging_row = PooledCredential(
            provider="xai-oauth", id="staging-3", label="staging-3", auth_type="oauth",
            priority=2, source="manual:device_code", access_token="tok-3",
            base_url="https://staging.x.ai/v1",
        )
        assert AIAgent._swap_credential(agent, staging_row) is True
        assert agent.base_url == "https://staging.x.ai/v1"
        assert "X-XAI-Token-Auth" not in (agent._client_kwargs.get("default_headers") or {})

        # Explicit HERMES_XAI_BASE_URL=https://api.x.ai/v1 escape hatch opts out and clears headers.
        monkeypatch.setenv("HERMES_XAI_BASE_URL", "https://api.x.ai/v1")
        agent2 = _make_agent()
        assert AIAgent._swap_credential(agent2, legacy_row) is True
        assert agent2.base_url == "https://api.x.ai/v1"
        assert "X-XAI-Token-Auth" not in (agent2._client_kwargs.get("default_headers") or {})


def test_xai_oauth_rotation_reapplies_client_version_without_duplicates_or_leaks(monkeypatch):
    """Mixed-case model.default_headers overrides x-grok-client-version without duplicates on
    same-origin rotation and survives rotate-away -> rotate-back without leaking unrelated headers."""
    import httpx
    from agent.credential_pool import PooledCredential

    cfg = {"model": {"default_headers": {"X-Grok-Client-Version": "1.0.99", "X-Other-Route": "no-leak"}}}
    agent = SimpleNamespace(
        api_mode="codex_responses",
        provider="xai-oauth",
        model="grok-4.7",
        api_key="tok-1",
        base_url="https://cli-chat-proxy.grok.com/v1",
        _client_kwargs={"api_key": "tok-1", "base_url": "https://cli-chat-proxy.grok.com/v1"},
        _replace_primary_openai_client=MagicMock(),
    )
    agent._apply_client_headers_for_base_url = MethodType(AIAgent._apply_client_headers_for_base_url, agent)
    agent._apply_user_default_headers = MethodType(AIAgent._apply_user_default_headers, agent)
    agent._reapply_route_client_config = MethodType(AIAgent._reapply_route_client_config, agent)
    row = PooledCredential(
        provider="xai-oauth", id="r1", label="r1", auth_type="oauth",
        priority=0, source="manual:xai_pkce", access_token="tok-2", base_url="https://api.x.ai/v1",
    )
    monkeypatch.delenv("HERMES_XAI_BASE_URL", raising=False)
    monkeypatch.delenv("XAI_BASE_URL", raising=False)

    with patch("hermes_cli.config.load_config_readonly", return_value=cfg), \
         patch("hermes_cli.config.load_config", return_value=cfg):
        assert AIAgent._swap_credential(agent, row) is True
        assert httpx.Headers(agent._client_kwargs["default_headers"]).get_list("x-grok-client-version") == ["1.0.99"]

        monkeypatch.setenv("XAI_BASE_URL", "https://api.x.ai/v1")
        assert AIAgent._swap_credential(agent, row) is True
        away_headers = httpx.Headers(agent._client_kwargs.get("default_headers") or {})
        assert away_headers.get_list("x-grok-client-version") == []
        assert "x-xai-token-auth" not in away_headers
        assert "x-other-route" not in away_headers

        monkeypatch.delenv("XAI_BASE_URL", raising=False)
        assert AIAgent._swap_credential(agent, row) is True
        back_headers = httpx.Headers(agent._client_kwargs["default_headers"])
        assert back_headers.get_list("x-grok-client-version") == ["1.0.99"]
        assert back_headers["x-xai-token-auth"] == "xai-grok-cli"
        assert "x-other-route" not in back_headers


def test_adopt_openai_credentials_recomputes_headers_when_route_moves():
    """Singleton refresh adopting a new origin recomputes route headers (clears Grok proxy headers
    when leaving cli-chat-proxy.grok.com, attaches them when moving onto it)."""
    agent = SimpleNamespace(
        api_mode="codex_responses",
        provider="xai-oauth",
        model="grok-4.7",
        api_key="tok-1",
        base_url="https://cli-chat-proxy.grok.com/v1",
        _client_kwargs={
            "api_key": "tok-1",
            "base_url": "https://cli-chat-proxy.grok.com/v1",
            "default_headers": {"X-XAI-Token-Auth": "xai-grok-cli"},
        },
        _replace_primary_openai_client=MagicMock(return_value=True),
    )
    agent._sync_client_kwargs_credentials = MethodType(AIAgent._sync_client_kwargs_credentials, agent)
    agent._apply_client_headers_for_base_url = MethodType(AIAgent._apply_client_headers_for_base_url, agent)
    agent._apply_user_default_headers = MethodType(AIAgent._apply_user_default_headers, agent)
    agent._reapply_route_client_config = MethodType(AIAgent._reapply_route_client_config, agent)

    with patch("hermes_cli.config.load_config_readonly", return_value={}), \
         patch("hermes_cli.config.load_config", return_value={}):
        assert AIAgent._adopt_openai_credentials(agent, "tok-2", "https://api.x.ai/v1", reason="refresh") is True
        assert "X-XAI-Token-Auth" not in (agent._client_kwargs.get("default_headers") or {})

        assert AIAgent._adopt_openai_credentials(
            agent, "tok-3", "https://cli-chat-proxy.grok.com/v1", reason="refresh"
        ) is True
        assert agent._client_kwargs["default_headers"]["X-XAI-Token-Auth"] == "xai-grok-cli"
