"""Reaching saved connections from the Webapp's relay: auth-proxy credentials and their limits."""

from __future__ import annotations

import pytest

from hermes_cli import gateway_connections as store
from hermes_cli import gateway_connections_reach as reach


@pytest.fixture
def home(monkeypatch, tmp_path):
    root = tmp_path / "root"
    (root / "profiles" / "coder").mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(root / "profiles" / "coder"))
    return root.resolve()


def test_a_cookie_only_proxy_target_is_refused_with_desktop_guidance(home):
    saved, _registry = store.save_connection(
        {
            "kind": "remote",
            "label": "Proxy",
            "url": "https://proxy.example/hermes",
            "authMode": "proxy",
        }
    )
    with pytest.raises(store.ConnectionStoreError, match="proxy session cookie") as exc:
        reach.resolve_target(saved["id"])
    assert "Hermes Desktop" in str(exc.value)


def test_a_proxy_target_with_a_captured_token_dials_with_the_session_token_header(home):
    saved, _registry = store.save_connection(
        {
            "kind": "remote",
            "label": "Proxy token",
            "url": "https://proxy.example/hermes",
            "authMode": "proxy",
            "token": "captured-token-123456",
            "headers": {"CF-Access-Client-Id": "id"},
        }
    )
    url, headers = reach.resolve_target(saved["id"])
    assert url == "https://proxy.example/hermes"
    assert headers == {
        "CF-Access-Client-Id": "id",
        "X-Hermes-Session-Token": "captured-token-123456",
    }


def test_token_mode_reach_is_unchanged(home):
    saved, _registry = store.save_connection(
        {
            "kind": "remote",
            "label": "Token",
            "url": "https://token.example",
            "token": "session-token",
        }
    )
    url, headers = reach.resolve_target(saved["id"])
    assert url == "https://token.example"
    assert headers == {"X-Hermes-Session-Token": "session-token"}
