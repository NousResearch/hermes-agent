"""Regression tests for SSRF always-blocked floor on provider probes and MCP clients (#172416)."""

import httpx
import pytest

from hermes_cli.web_models import EnvVarUpdate
from hermes_cli.web_routers import config_env
from tools.mcp.transport import _build_mcp_http_client
from utils.url_safety import SSRFConnectionBlocked, is_always_blocked_url
from hermes_cli.web_models import CustomEndpointUpdate, EnvVarUpdate


@pytest.mark.asyncio
async def test_probe_openai_compatible_models_skips_metadata_url(monkeypatch):
    calls: list[str] = []

    class _RecordingClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def get(self, url, headers=None):
            calls.append(url)
            raise AssertionError(f"Unexpected GET to blocked URL: {url}")

    monkeypatch.setattr(
        config_env,
        "_endpoint_probe_client",
        lambda *_args, **_kwargs: _RecordingClient(),
    )

    resolved, resp = await config_env._probe_openai_compatible_models(
        "http://169.254.169.254/latest/meta-data",
        headers=None,
    )
    assert resp is None
    assert calls == []
    assert "169.254.169.254" in resolved


@pytest.mark.parametrize(
    "url",
    [
        "http://169.254.169.254/latest/meta-data/",
        "http://[fd00:ec2::254]/latest/meta-data/",
        "http://metadata.google.internal/computeMetadata/v1/",
    ],
)
def test_build_mcp_http_client_blocks_metadata_urls(url):
    with pytest.raises(SSRFConnectionBlocked):
        _build_mcp_http_client(
            httpx,
            url,
            headers=None,
            timeout=5.0,
            ssl_verify=True,
            client_cert=None,
        )


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1:11434/v1",
        "http://localhost:1234/v1",
    ],
)
def test_local_providers_not_blocked_by_floor(url):
    assert is_always_blocked_url(url) is False


@pytest.mark.asyncio
async def test_validate_provider_credential_blocks_metadata_url(monkeypatch):
    monkeypatch.setattr(config_env, "_require_token", lambda _req: None)
    body = EnvVarUpdate(
        key="OPENAI_BASE_URL",
        value="http://169.254.169.254/latest/meta-data/",
    )
    result = await config_env.validate_provider_credential(body, request=None)
    assert result["ok"] is False
    assert "blocked" in result["message"].lower()


@pytest.mark.asyncio
async def test_probe_openai_compatible_models_skips_metadata_url():
    resolved, resp = await config_env._probe_openai_compatible_models(
        "http://169.254.169.254/latest/meta-data",
        headers=None,
    )
    assert resp is None
    assert "169.254.169.254" in resolved

@pytest.mark.asyncio
async def test_validate_custom_endpoint_blocks_metadata_url():
    body = CustomEndpointUpdate(
        name="test-endpoint",
        base_url="http://169.254.169.254/latest/meta-data/",
        model="gpt-4o-mini",
    )
    result = await config_env.validate_custom_endpoint(body)
    assert result["ok"] is False
    assert result["reachable"] is True
    assert "blocked" in result["message"].lower()
    assert result["models"] == []