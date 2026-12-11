"""Dashboard Gemini Live routes: token mint contract, status passthrough, and config validation.

The token response carries only the token and non-secret session facts; a vendor failure reaches
neither the response body nor the log with a credential in it.
"""

from __future__ import annotations

import logging

import pytest
from starlette.testclient import TestClient

import hermes_yaml as yaml
from hermes_cli import web_server
from hermes_constants import get_hermes_home

# Built at runtime so no credential-shaped literal sits in the tree.
_KEY = "AIza" + "SyLEAK0123456789abcdefghijklmnopq"
_BEARER_BODY = "abcdefghijklmnopqrstuvwxyz0123"
_LEAK = f"vendor rejected key {_KEY} (Authorization: Bearer {_BEARER_BODY})"
_TOKEN_URL = "/api/audio/voice-live/gemini/token"
_MINTED = {"token": "auth_tokens/abc", "ws_url": "wss://example.test/ws", "model": "models/gemini-4-live"}


@pytest.fixture
def client(_isolate_hermes_home):
    c = TestClient(web_server.app)
    c.headers[web_server._SESSION_HEADER_NAME] = web_server._SESSION_TOKEN
    return c


def _raise(exc):
    def _fn(*_a, **_k):
        raise exc

    return _fn


def test_token_success_forwards_body_and_is_not_cacheable(client, monkeypatch):
    seen = []
    monkeypatch.setattr(
        "speech.voice.gemini_live.create_ephemeral_token",
        lambda history, resume_handle: seen.append((history, resume_handle)) or dict(_MINTED),
    )
    history = [{"type": "message", "role": "user", "content": [{"type": "text", "text": "hi"}]}]
    resp = client.post(_TOKEN_URL, json={"history": history, "resume_handle": "h-1"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["ok"] is True
    assert body["token"] == _MINTED["token"] and body["ws_url"] == _MINTED["ws_url"]
    assert resp.headers["cache-control"] == "no-store"
    assert seen == [(history, "h-1")]


def test_token_empty_body_mints_with_no_history(client, monkeypatch):
    seen = []
    monkeypatch.setattr(
        "speech.voice.gemini_live.create_ephemeral_token",
        lambda history, resume_handle: seen.append((history, resume_handle)) or dict(_MINTED),
    )
    assert client.post(_TOKEN_URL, json={}).status_code == 200
    assert seen == [(None, None)]


def test_token_unconfigured_is_503(client, monkeypatch):
    monkeypatch.setattr(
        "speech.voice.gemini_live.create_ephemeral_token",
        _raise(ValueError("No Gemini API key configured")),
    )
    resp = client.post(_TOKEN_URL, json={})
    assert resp.status_code == 503
    assert "No Gemini API key configured" in resp.json()["detail"]


def test_token_vendor_failure_is_502_and_leaks_nothing(client, monkeypatch, caplog):
    monkeypatch.setattr("speech.voice.gemini_live.create_ephemeral_token", _raise(RuntimeError(_LEAK)))
    with caplog.at_level(logging.DEBUG):
        resp = client.post(_TOKEN_URL, json={})
    assert resp.status_code == 502
    for text in (resp.text, caplog.text):
        assert _KEY not in text
        assert _BEARER_BODY not in text
    assert "vendor rejected key" in resp.json()["detail"]


@pytest.mark.parametrize("body", [
    {"setup": {"systemInstruction": "x"}},
    {"history": [], "api_key": "x"},
    {"resume_handle": "r" * 4097},
    {"history": "not-a-list"},
])
def test_token_rejects_malformed_body(client, monkeypatch, body):
    monkeypatch.setattr(
        "speech.voice.gemini_live.create_ephemeral_token",
        _raise(AssertionError("must not mint for an invalid body")),
    )
    assert client.post(_TOKEN_URL, json=body).status_code == 422


def test_token_accepts_resume_handle_at_the_limit(client, monkeypatch):
    monkeypatch.setattr("speech.voice.gemini_live.create_ephemeral_token", lambda *_a: dict(_MINTED))
    assert client.post(_TOKEN_URL, json={"resume_handle": "r" * 4096}).status_code == 200


def test_token_mint_runs_in_the_requested_profile_scope(client, monkeypatch):
    captured = []

    async def _recorder(profile, fn):
        captured.append(profile)
        return fn()

    monkeypatch.setattr("hermes_cli.web_routers.audio._run_config_scoped", _recorder)
    monkeypatch.setattr("speech.voice.gemini_live.create_ephemeral_token", lambda *_a: dict(_MINTED))
    assert client.post(_TOKEN_URL + "?profile=work", json={}).status_code == 200
    assert client.post(_TOKEN_URL, json={}).status_code == 200
    assert captured == ["work", None]


def test_status_route_passes_engines_through(client, monkeypatch):
    status = {
        "mode": "gemini-live",
        "available": False,
        "reason": "No OpenAI key",
        "model": "gpt-realtime",
        "voice": "marin",
        "engines": {
            "gpt-live": {"available": False, "reason": "No OpenAI key", "model": "gpt-realtime", "voice": "marin"},
            "gemini-live": {"available": True, "reason": None, "model": "gemini-4-live",
                            "voice": "Kore", "thinking_level": "auto"},
        },
    }
    monkeypatch.setattr("speech.voice.live.resolve_voice_live_status", lambda: dict(status))
    resp = client.get("/api/audio/voice-live/status")
    assert resp.status_code == 200
    assert resp.json() == {"ok": True, **status}


# --- PUT /api/config: the incoming voice block is validated before the merge ---------------------

_BASE_CONFIG = "display:\n  skin: mono\n"


@pytest.fixture
def config_path(client):
    path = get_hermes_home() / "config.yaml"
    path.write_text(_BASE_CONFIG, encoding="utf-8")
    return path


def _put_voice(client, voice):
    return client.put("/api/config", json={"config": {"voice": voice}})


def test_put_config_rejects_gemini_key_in_yaml(client, config_path):
    resp = _put_voice(client, {"gemini_live": {"api_key": "AIzaX"}})
    assert resp.status_code == 400
    assert "GEMINI_LIVE_API_KEY" in resp.json()["detail"]
    assert config_path.read_text(encoding="utf-8") == _BASE_CONFIG


def test_put_config_rejects_unknown_voice_chat_mode(client, config_path):
    resp = _put_voice(client, {"voice_chat_mode": "realtime"})
    assert resp.status_code == 400
    assert "voice_chat_mode" in resp.json()["detail"]
    assert config_path.read_text(encoding="utf-8") == _BASE_CONFIG


def test_put_config_saves_valid_gemini_live_mode(client, config_path):
    voice = {
        "voice_chat_mode": "gemini-live",
        "gemini_live": {"model": "gemini-4-live", "voice": "Kore", "thinking_level": "auto", "instructions": ""},
    }
    resp = _put_voice(client, voice)
    assert resp.status_code == 200
    saved = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    assert saved["voice"]["voice_chat_mode"] == "gemini-live"


def test_put_config_lets_an_unchanged_bad_value_already_on_disk_through(client, config_path):
    """The Settings page re-sends the whole record; a bad value saved earlier must not block other edits."""
    config_path.write_text(
        _BASE_CONFIG + "voice:\n  gemini_live:\n    thinking_level: ultra\n", encoding="utf-8")
    resp = client.put("/api/config", json={"config": {
        "display": {"skin": "ares"},
        "voice": {"gemini_live": {"thinking_level": "ultra", "voice": "Puck"}},
    }})
    assert resp.status_code == 200, resp.text
    saved = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    assert saved["display"]["skin"] == "ares"
    assert saved["voice"]["gemini_live"]["thinking_level"] == "ultra"
    assert saved["voice"]["gemini_live"]["voice"] == "Puck"


def test_put_config_still_rejects_changing_to_a_bad_value(client, config_path):
    config_path.write_text(
        _BASE_CONFIG + "voice:\n  gemini_live:\n    thinking_level: low\n", encoding="utf-8")
    before = config_path.read_text(encoding="utf-8")
    resp = client.put("/api/config", json={"config": {"voice": {"gemini_live": {"thinking_level": "ultra"}}}})
    assert resp.status_code == 400
    assert "thinking_level" in resp.json()["detail"]
    assert config_path.read_text(encoding="utf-8") == before


# --- PUT /api/config/raw: the raw editor is no way around the same voice rules -------------------

def _put_raw(client, yaml_text):
    return client.put("/api/config/raw", json={"yaml_text": yaml_text})


def test_put_config_raw_rejects_gemini_key_in_yaml(client, config_path):
    resp = _put_raw(client, "voice:\n  gemini_live:\n    api_key: AIzaX\n")
    assert resp.status_code == 400
    assert "GEMINI_LIVE_API_KEY" in resp.json()["detail"]
    assert config_path.read_text(encoding="utf-8") == _BASE_CONFIG


def test_put_config_raw_saves_valid_voice_block(client, config_path):
    # Non-default values: save_config strips defaults (Kore, auto), which would hide a lost edit.
    resp = _put_raw(
        client, "voice:\n  voice_chat_mode: gemini-live\n  gemini_live:\n    voice: Puck\n    thinking_level: low\n")
    assert resp.status_code == 200, resp.text
    saved = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    assert saved["voice"]["voice_chat_mode"] == "gemini-live"
    assert saved["voice"]["gemini_live"]["voice"] == "Puck"
    assert saved["voice"]["gemini_live"]["thinking_level"] == "low"


# --- A key already on disk is never served back and never re-saved --------------------------------

_DISK_KEY = "fake-gemini-disk-key-for-tests"
_DISK_KEY_CONFIG = _BASE_CONFIG + f"voice:\n  gemini_live:\n    api_key: {_DISK_KEY}\n"


def test_get_config_does_not_serve_an_api_key_written_into_config_yaml(client, config_path):
    config_path.write_text(_DISK_KEY_CONFIG, encoding="utf-8")
    resp = client.get("/api/config")
    assert resp.status_code == 200
    assert "api_key" not in resp.json()["voice"]["gemini_live"]
    assert _DISK_KEY not in resp.text


def test_put_config_refuses_to_resend_an_unchanged_on_disk_api_key(client, config_path):
    config_path.write_text(_DISK_KEY_CONFIG, encoding="utf-8")
    resp = _put_voice(client, {"gemini_live": {"api_key": _DISK_KEY}})
    assert resp.status_code == 400
    assert "GEMINI_LIVE_API_KEY" in resp.json()["detail"]
    assert _DISK_KEY not in resp.text
    assert config_path.read_text(encoding="utf-8") == _DISK_KEY_CONFIG


def test_put_config_raw_refuses_yaml_carrying_the_on_disk_api_key(client, config_path):
    config_path.write_text(_DISK_KEY_CONFIG, encoding="utf-8")
    resp = _put_raw(client, _DISK_KEY_CONFIG)
    assert resp.status_code == 400
    assert "GEMINI_LIVE_API_KEY" in resp.json()["detail"]
    assert _DISK_KEY not in resp.text
    assert config_path.read_text(encoding="utf-8") == _DISK_KEY_CONFIG


@pytest.mark.parametrize("base_url", ["https://[::1", "https://user:pass@h.example"])
def test_put_config_rejects_an_untrusted_or_malformed_base_url(client, config_path, base_url):
    resp = _put_voice(client, {"gemini_live": {"base_url": base_url}})
    assert resp.status_code == 400
    assert "base_url" in resp.json()["detail"]
    assert "user:pass" not in resp.text
    assert config_path.read_text(encoding="utf-8") == _BASE_CONFIG
