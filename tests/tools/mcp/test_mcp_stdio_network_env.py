"""Stdio MCP servers get the CA setting that only adds trust, and no proxy password or bypass list."""

from __future__ import annotations

import pytest

from tools.mcp.transport import _build_safe_env, _interpolate_env_vars


def test_stdio_server_gets_extra_ca_but_the_rest_only_when_its_env_names_it(monkeypatch: pytest.MonkeyPatch) -> None:
    parent = {"NODE_EXTRA_CA_CERTS": "/etc/corp.pem", "SSL_CERT_FILE": "/etc/bundle.pem",
              "HTTPS_PROXY": "http://user:pw@proxy.corp:3128", "NO_PROXY": "git.corp"}
    for key, value in parent.items():
        monkeypatch.setenv(key, value)

    env = _build_safe_env(None)
    assert {key: env[key] for key in parent if key in env} == {"NODE_EXTRA_CA_CERTS": "/etc/corp.pem"}

    named = _build_safe_env(_interpolate_env_vars({key: f"${{{key}}}" for key in parent}))
    assert {key: named.get(key) for key in parent} == parent
