"""Regression tests for MCP OAuth device-flow DCR response_types and RFC 8707 resource opt-out."""
from __future__ import annotations

import asyncio
import types

import pytest

from tools.mcp.auth import coordinator, flows


class _FakeStorage:
    def record_configured_client_evidence(self):
        return None


class _FakeContext:
    def __init__(self, client_metadata, registration_endpoint, auth_server_url):
        self.client_metadata = client_metadata
        self.oauth_metadata = types.SimpleNamespace(
            registration_endpoint=registration_endpoint,
            issuer=auth_server_url,
        )
        self.auth_server_url = auth_server_url
        self.storage = _FakeStorage()
        self.client_info = None


class _FakeProvider:
    def __init__(self, context):
        self.context = context
        self._hermes_configured_client_refused = False

    def _hermes_discovered_issuer(self):
        return self.context.auth_server_url

    def _coerce_client_secret_post(self):
        return None


class _FakeResponse:
    def __init__(self, payload, status_code=201):
        self._payload = payload
        self.status_code = status_code

    def json(self):
        return dict(self._payload)


class _FakeClient:
    def __init__(self, payload):
        self._payload = payload
        self.posts = []

    async def post(self, url, json=None, data=None, headers=None):
        self.posts.append((url, json))
        return _FakeResponse(self._payload)


def _registration_payload():
    return {
        "client_id": "test-client-id",
        "client_name": "Hermes Agent",
        "redirect_uris": ["http://127.0.0.1:41917/callback"],
        "grant_types": [
            "authorization_code",
            "refresh_token",
            flows.DEVICE_GRANT,
        ],
        "response_types": ["code"],
        "token_endpoint_auth_method": "none",
    }


def test_device_registration_keeps_response_types():
    """DCR must not send an empty ``response_types`` (strict endpoints answer HTTP 400)."""
    mcp_auth = pytest.importorskip("mcp.shared.auth")

    client_metadata = mcp_auth.OAuthClientMetadata.model_validate({
        "client_name": "Hermes Agent",
        "redirect_uris": ["http://127.0.0.1:41917/callback"],
        "grant_types": ["authorization_code", "refresh_token"],
        "response_types": ["code"],
        "token_endpoint_auth_method": "none",
    })
    context = _FakeContext(
        client_metadata,
        "https://login.semgrep.dev/oauth2/register",
        "https://login.semgrep.dev",
    )
    provider = _FakeProvider(context)
    client = _FakeClient(_registration_payload())

    asyncio.run(flows._register(client, provider, {}))

    assert len(client.posts) == 1
    url, body = client.posts[0]
    assert url == "https://login.semgrep.dev/oauth2/register"
    assert body["response_types"] == ["code"]
    assert body["grant_types"] == [
        "authorization_code",
        "refresh_token",
        flows.DEVICE_GRANT,
    ]
    assert body["redirect_uris"] == ["http://127.0.0.1:41917/callback"]


def test_resource_param_opt_out_reaches_the_context(monkeypatch):
    """``oauth.resource_param: false`` must silence the context rule the SDK consults."""
    pytest.importorskip("mcp.client.auth.oauth2")

    def _fake_sdk_init(self, *args, **kwargs):
        self.context = types.SimpleNamespace(
            protected_resource_metadata=object(),
            client_metadata=types.SimpleNamespace(scope=None),
            should_include_resource_param=lambda protocol_version=None: True,
        )

    monkeypatch.setattr(coordinator._SDKOAuthClientProvider, "__init__", _fake_sdk_init)

    opted_out = coordinator.HermesMCPOAuthProvider(resource_param=False)
    assert opted_out.context.should_include_resource_param() is False
    assert opted_out.should_include_resource_param() is False

    default = coordinator.HermesMCPOAuthProvider()
    assert default.context.should_include_resource_param() is True
    assert default.should_include_resource_param() is True
