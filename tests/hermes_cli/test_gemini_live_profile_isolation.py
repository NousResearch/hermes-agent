"""Gemini Live at the dashboard HTTP boundary resolves the permanent key from the REQUESTED profile.

Two real profile homes under a temp ``HERMES_HOME`` with their own ``.env`` files; only the vendor
HTTP call is stubbed. A profile without a Gemini key must not borrow the launch profile's key, and
its status must report the engine unavailable.
"""

from __future__ import annotations

import io
import json

import pytest

pytest.importorskip("fastapi")
from starlette.testclient import TestClient

# Built at runtime so no credential-shaped literal sits in the tree.
_LAUNCH_KEY = "AIza" + "-launch-0123456789abcdef"
_ALPHA_KEY = "AIza" + "-alpha-0123456789abcdef"
_TOKEN_URL = "/api/audio/voice-live/gemini/token"
_STATUS_URL = "/api/audio/voice-live/status"
_KEY_ENV_VARS = ("GEMINI_LIVE_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY")


class _VendorResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()
        return False


@pytest.fixture
def homes(tmp_path, monkeypatch):
    root = tmp_path / "hermes_home"
    alpha = root / "profiles" / "alpha"
    beta = root / "profiles" / "beta"
    for home in (root, alpha, beta):
        home.mkdir(parents=True, exist_ok=True)
        (home / "config.yaml").write_text("model:\n  default: openai/gpt-4o-mini\n", encoding="utf-8")
    (root / ".env").write_text(f"GEMINI_API_KEY={_LAUNCH_KEY}\n", encoding="utf-8")
    (alpha / ".env").write_text(f"GEMINI_LIVE_API_KEY={_ALPHA_KEY}\n", encoding="utf-8")
    (beta / ".env").write_text("", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(root))
    for name in _KEY_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", _LAUNCH_KEY)  # the dashboard process loaded its own .env
    from agent import secret_scope
    from tui_gateway import launch_profile_policy as lpp
    monkeypatch.setattr(secret_scope, "_MULTIPLEX_ACTIVE", False)
    monkeypatch.setattr(lpp, "_snapshot", None)
    from hermes_cli import config as cfg_mod
    for attr in ("_CONFIG_CACHE", "_config_cache"):
        if hasattr(cfg_mod, attr):
            monkeypatch.setattr(cfg_mod, attr, None if not isinstance(getattr(cfg_mod, attr), dict) else {})
    return root, alpha, beta


@pytest.fixture
def vendor_keys(monkeypatch):
    """Stub ONLY the vendor HTTP call; records the API key header of every outbound request."""
    seen: list[str] = []

    def fake_open(req, timeout=None, follow_redirects=True, **_kw):
        seen.append(req.get_header("X-goog-api-key"))
        return _VendorResponse(json.dumps({"name": "auth_tokens/t"}).encode("utf-8"))

    monkeypatch.setattr("speech.voice.gemini_live.open_credentialed_url", fake_open)
    return seen


@pytest.fixture
def client(homes):
    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app
    c = TestClient(app)
    c.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN
    return c


def test_mint_sends_the_requested_profiles_key(client, vendor_keys):
    resp = client.post(f"{_TOKEN_URL}?profile=alpha", json={})
    assert resp.status_code == 200, resp.text
    assert resp.json()["token"] == "auth_tokens/t"
    assert vendor_keys == [_ALPHA_KEY]
    assert _ALPHA_KEY not in resp.text and _LAUNCH_KEY not in resp.text


def test_mint_without_a_profile_key_never_borrows_the_launch_key(client, vendor_keys):
    from agent.secret_scope import is_multiplex_active

    # Hosting a second profile flips the process to fail-closed: beta has no key of its own.
    assert client.post(f"{_TOKEN_URL}?profile=alpha", json={}).status_code == 200
    assert is_multiplex_active()
    vendor_keys.clear()

    resp = client.post(f"{_TOKEN_URL}?profile=beta", json={})
    assert resp.status_code == 503, resp.text
    assert resp.headers["cache-control"] == "no-store"
    assert vendor_keys == []
    assert _LAUNCH_KEY not in resp.text and _ALPHA_KEY not in resp.text


def test_status_reports_availability_per_profile(client, vendor_keys):
    def gemini(profile):
        resp = client.get(_STATUS_URL, params={"profile": profile})
        assert resp.status_code == 200, resp.text
        assert _LAUNCH_KEY not in resp.text and _ALPHA_KEY not in resp.text
        return resp.json()["engines"]["gemini-live"]

    assert gemini("alpha")["available"] is True
    beta = gemini("beta")
    assert beta["available"] is False
    assert beta["reason"]
    assert vendor_keys == []  # status never calls the vendor
