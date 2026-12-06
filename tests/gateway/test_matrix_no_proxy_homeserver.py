"""NO_PROXY must bypass the proxy for the Matrix homeserver (#164320).

The adapter resolves its proxy once, at construction, with resolve_proxy_url(). Without the
homeserver as target_hosts, NO_PROXY is never consulted: a self-hosted homeserver listed in
NO_PROXY (for example a container on the same Docker network) is still dialled through
HTTPS_PROXY.
"""

import os

import pytest

from gateway.config import PlatformConfig

HOMESERVER = "http://synapse:8008"
PROXY = "http://proxy.corp:3128"


@pytest.fixture
def proxy_env(monkeypatch):
    for name in list(os.environ):
        if name.lower().endswith("_proxy"):
            monkeypatch.delenv(name)
    monkeypatch.setenv("HTTPS_PROXY", PROXY)
    monkeypatch.setattr("gateway.platforms.base.gateway_trust_env", lambda: True)
    monkeypatch.setattr("gateway.platforms.base._detect_macos_system_proxy", lambda: None)
    return monkeypatch


def _make_adapter(homeserver=HOMESERVER):
    from plugins.platforms.matrix.adapter import MatrixAdapter
    return MatrixAdapter(PlatformConfig(
        enabled=True, token="dummy", extra={"homeserver": homeserver, "user_id": "@bot:example.org"}))


def test_homeserver_in_no_proxy_bypasses_env_proxy(proxy_env):
    proxy_env.setenv("NO_PROXY", "synapse")
    assert _make_adapter()._proxy_url is None


def test_homeserver_not_in_no_proxy_keeps_env_proxy(proxy_env):
    proxy_env.setenv("NO_PROXY", "other.internal")
    assert (_make_adapter()._proxy_url or "").startswith("http://proxy.corp:3128")


def test_homeserver_in_no_proxy_bypasses_matrix_proxy_too(proxy_env):
    proxy_env.setenv("MATRIX_PROXY", "http://matrix-proxy.corp:3128")
    proxy_env.setenv("NO_PROXY", "synapse")
    assert _make_adapter()._proxy_url is None
