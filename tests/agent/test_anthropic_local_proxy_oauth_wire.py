"""Regression for #148400: the ``anthropic`` provider's OAuth token behind a local proxy.

``anthropic_route_is_oauth`` already shapes the request BODY as OAuth for this route, so the client
the agent builds must carry the matching wire identity (Bearer + Claude Code user agent) instead of
``x-api-key``. A third-party provider's key on the same proxy URL keeps ``x-api-key``.
"""

from types import SimpleNamespace

import pytest

from agent.agent_init import _init_anthropic_client


def _headers(client) -> dict:
    from anthropic._models import FinalRequestOptions

    raw = client._build_headers(FinalRequestOptions(method="post", url="/v1/messages", json_data={}))
    return {k.lower(): v for k, v in dict(raw).items()}


@pytest.mark.parametrize(("provider", "oauth"), [("anthropic", True), ("custom", False)])
def test_agent_client_for_local_proxy_oauth_token_matches_the_body_shape(monkeypatch, provider, oauth):
    pytest.importorskip("anthropic")
    monkeypatch.setattr("agent.anthropic_adapter._claude_code_version_cache", "0.0.0")
    token = "sk-" + "ant-" + "oat01-" + "X" * 24
    agent = SimpleNamespace(provider=provider, model="claude-test", quiet_mode=True)
    _init_anthropic_client(agent, token, "http://127.0.0.1:8787", None)
    headers = _headers(agent._anthropic_client)
    assert agent._is_anthropic_oauth is oauth
    assert (headers.get("authorization") == "Bearer " + token) is oauth
    assert (headers.get("x-api-key") == token) is (not oauth)
    assert ("claude-code/" in headers.get("user-agent", "")) is oauth


def test_auxiliary_client_for_local_proxy_oauth_token_matches_the_body_shape(monkeypatch, tmp_path):
    """The aux path accepts the same bare loopback proxy URL the agent client does; a foreign host
    is still refused before any client is built."""
    pytest.importorskip("anthropic")
    from agent.auxiliary_client import _try_anthropic

    monkeypatch.setattr("agent.anthropic_adapter._claude_code_version_cache", "0.0.0")
    token = "sk-" + "ant-" + "oat01-" + "X" * 24
    client, _model = _try_anthropic(explicit_api_key=token, explicit_base_url="http://127.0.0.1:8787")
    assert client is not None
    assert str(client._real_client.base_url).startswith("http://127.0.0.1:8787")
    headers = _headers(client._real_client)
    assert headers.get("authorization") == "Bearer " + token
    assert "x-api-key" not in headers
    assert "claude-code/" in headers.get("user-agent", "")
    assert _try_anthropic(explicit_api_key=token, explicit_base_url="https://openrouter.ai/api/v1") == (None, None)
    # The primary strips a trailing /v1, so that spelling is the same proxy; another protocol's path is not.
    assert _try_anthropic(explicit_api_key=token, explicit_base_url="http://127.0.0.1:8787/v1")[0] is not None
    assert _try_anthropic(explicit_api_key=token, explicit_base_url="http://127.0.0.1:8787/openai/v1") == (None, None)
    # The same proxy set only in config.yaml (no explicit URL) is the route too, not api.anthropic.com.
    hermes_home = tmp_path / "hermes"
    hermes_home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    for cfg_url, expected in (("http://127.0.0.1:8787/openai/v1", "https://api.anthropic.com"),
                              ("http://127.0.0.1:8787", "http://127.0.0.1:8787")):
        (hermes_home / "config.yaml").write_text(f"model:\n  provider: anthropic\n  base_url: {cfg_url}\n")
        client, _model = _try_anthropic(explicit_api_key=token)
        assert str(client._real_client.base_url).startswith(expected)
    assert "claude-code/" in _headers(client._real_client).get("user-agent", "")
