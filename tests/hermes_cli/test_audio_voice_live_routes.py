"""``/api/audio/voice-live/{status,session}`` answer under the TALKED-TO profile's keys.

The default profile has only an OpenAI key, profile ``b`` only an xAI key (and the greeting off).
``?profile=b`` must see b's engines (auto → Grok Voice) and mint b's token with b's key; the
unscoped call must see the default profile's. A leak either way would bill (or fail) the wrong
account and, under ``auto``, mount the wrong engine.
"""

from __future__ import annotations

import io
import json

import pytest

pytest.importorskip("fastapi")
from starlette.testclient import TestClient

DEFAULT_OPENAI = "sk-default-only-0001"
B_XAI = "xai-b-only-0002"
_VENDOR_KEYS = ("OPENAI_API_KEY", "VOICE_TOOLS_OPENAI_KEY", "XAI_API_KEY", "GEMINI_LIVE_API_KEY",
                "GEMINI_API_KEY", "GOOGLE_API_KEY", "FISH_REALTIME_API_KEY", "FISH_API_KEY")


@pytest.fixture
def two_profiles(tmp_path, monkeypatch):
    root = tmp_path / "hermes_home"
    b = root / "profiles" / "b"
    b.mkdir(parents=True)
    (root / ".env").write_text(f"OPENAI_API_KEY={DEFAULT_OPENAI}\n", encoding="utf-8")
    (b / ".env").write_text(f"XAI_API_KEY={B_XAI}\n", encoding="utf-8")
    (root / "config.yaml").write_text("voice:\n  voice_chat_mode: auto\n", encoding="utf-8")
    (b / "config.yaml").write_text("voice:\n  voice_chat_mode: auto\n  greeting: false\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(root))
    for name in _VENDOR_KEYS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", DEFAULT_OPENAI)  # the server process loaded its own .env
    from agent import secret_scope
    from tui_gateway import launch_profile_policy as lpp
    monkeypatch.setattr(secret_scope, "_MULTIPLEX_ACTIVE", False)
    monkeypatch.setattr(lpp, "_snapshot", None)
    return root, b


@pytest.fixture
def client(two_profiles):
    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app
    c = TestClient(app)
    c.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN
    return c


def test_status_reports_each_profiles_own_engines(client):
    mine = client.get("/api/audio/voice-live/status").json()
    theirs = client.get("/api/audio/voice-live/status?profile=b").json()

    assert (mine["selected"], mine["mode"], mine["greeting"]) == ("auto", "gpt-live", True)
    assert mine["engines"]["gpt-live"]["available"] is True
    assert mine["engines"]["grok-live"]["available"] is False

    assert (theirs["selected"], theirs["mode"], theirs["greeting"]) == ("auto", "grok-live", False)
    assert theirs["engines"]["gpt-live"]["available"] is False
    assert theirs["engines"]["grok-live"]["available"] is True
    assert DEFAULT_OPENAI not in json.dumps(theirs) and B_XAI not in json.dumps(theirs)


def test_session_mints_with_the_talked_to_profiles_key(client, monkeypatch):
    from speech.voice import grok_live

    bearers = []

    class _Resp:
        def read(self, *_a):
            return json.dumps({"value": "ephemeral-b", "expires_at": 1}).encode()

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

    def mint(req, timeout=0):
        bearers.append(req.get_header("Authorization"))
        return _Resp()

    monkeypatch.setattr(grok_live, "open_credentialed_url", mint)

    resp = client.post("/api/audio/voice-live/session?profile=b", json={"engine": "grok-live"})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert bearers == [f"Bearer {B_XAI}"]
    assert (body["engine"], body["token"], body["greeting"]) == ("grok-live", "ephemeral-b", "")
    assert B_XAI not in resp.text

    # The default profile has no xAI credential: refused as "not configured", before any mint.
    refused = client.post("/api/audio/voice-live/session", json={"engine": "grok-live"})
    assert refused.status_code == 503
    assert bearers == [f"Bearer {B_XAI}"]


def test_fish_mints_with_each_profiles_own_key_and_voice(client, two_profiles, monkeypatch):
    """Realtime always uses its own key and voice, even when the profile has a valid TTS voice."""
    from speech.voice import fish_live

    root, b = two_profiles
    (root / ".env").write_text("FISH_REALTIME_API_KEY=default-live\n", encoding="utf-8")
    (b / ".env").write_text("FISH_API_KEY=b-speech\nFISH_REALTIME_API_KEY=b-live\n", encoding="utf-8")
    plugin_voice, explicit = "a" * 32, "b" * 32
    (b / "config.yaml").write_text(
        f"tts:\n  fish-audio:\n    voice: {plugin_voice}\n"
        "voice:\n  voice_chat_mode: fish-live\n  fish_live:\n    language: en-GB\n    instructions: Speak slowly.\n",
        encoding="utf-8",
    )
    (root / "config.yaml").write_text(
        f"voice:\n  fish_live:\n    voice: {explicit}\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("FISH_REALTIME_API_KEY", "default-live")
    bearers = []

    def mint(req, timeout):
        bearers.append(req.get_header("Authorization"))
        return io.BytesIO(b'{"token":"ek-fish-test"}')

    monkeypatch.setattr(fish_live, "open_tls_or_loopback_url", mint)
    status = client.get("/api/audio/voice-live/status?profile=b")
    assert (status.json()["mode"], status.json()["voice"]) == ("fish-live", fish_live.DEFAULT_VOICE)
    assert not bearers and "b-live" not in status.text

    theirs = client.post("/api/audio/voice-live/session?profile=b", json={"engine": "fish-live"})
    ours = client.post("/api/audio/voice-live/session", json={"engine": "fish-live"})
    assert (theirs.status_code, ours.status_code) == (200, 200)
    assert bearers == ["Bearer b-live", "Bearer default-live"]
    assert "b-live" not in theirs.text and "default-live" not in ours.text
    session = theirs.json()["session_update"]["session"]
    assert session["audio"]["output"]["voice"] == fish_live.DEFAULT_VOICE
    assert session["fish"]["language"] == "en-GB"
    assert "Speak slowly." in session["instructions"]
    assert ours.json()["session_update"]["session"]["audio"]["output"]["voice"] == explicit


def test_session_route_rejects_an_unknown_engine(client):
    assert client.post("/api/audio/voice-live/session", json={"engine": "carrier-pigeon"}).status_code == 400


def test_check_fish_access_uses_only_the_requested_profiles_key_and_never_saves(client, two_profiles, monkeypatch):
    from speech.voice import fish_live

    root, b = two_profiles
    (root / ".env").write_text("FISH_REALTIME_API_KEY=launch-key\n", encoding="utf-8")
    saved = "FISH_REALTIME_API_KEY=b-calls\n"
    (b / ".env").write_text(saved, encoding="utf-8")
    monkeypatch.setenv("FISH_REALTIME_API_KEY", "launch-key")
    requests = []

    def check(self, request, *, timeout):
        requests.append(request)
        return io.BytesIO(json.dumps({
            "key_type": "scoped", "effective_scopes": ["tokens:mint", "realtime:write"],
            "name": "sensitive", "spend_remaining_usd": "12345",
        }).encode())

    monkeypatch.setattr(fish_live.urllib.request.OpenerDirector, "open", check)
    status = client.get("/api/audio/voice-live/status?profile=b").json()["engines"]["fish-live"]
    assert status["credentials"] == {"api_key": True, "subscription": False}
    assert not requests

    path = "/api/audio/voice-live/fish/check"
    for query, body in [
        ("?profile=b", {}),
        ("?profile=b", {"key": "new-candidate"}),
        ("", {}),
    ]:
        response = client.post(path + query, json=body)
        assert response.status_code == 200
        assert response.json() == {"ok": True, "status": "ready", "missing": []}
    assert (b / ".env").read_text(encoding="utf-8-sig") == saved
    assert [req.get_header("Authorization") for req in requests] == [
        "Bearer b-calls", "Bearer new-candidate", "Bearer launch-key",
    ]
    assert all(req.full_url == "https://api.fish.audio/apikey/self" and req.get_method() == "GET"
               and not req.data for req in requests)


def test_fish_access_tracks_desktop_key_writes_and_removal_in_one_profile(client, two_profiles, monkeypatch):
    from speech.voice import fish_live

    root, b = two_profiles
    (b / ".env").write_text("FISH_API_KEY=saved-speech\n", encoding="utf-8")
    original = (root / ".env").read_text(encoding="utf-8-sig")
    seen = []

    def inspect(key):
        seen.append(key)
        return "ready", []

    monkeypatch.setattr(fish_live, "_check_key", inspect)
    env = "/api/env?profile=b"
    check = "/api/audio/voice-live/fish/check?profile=b"
    assert client.post(check, json={}).json()["status"] == "missing"
    assert client.put(env, json={"key": "FISH_REALTIME_API_KEY", "value": "saved-calls"}).json()["ok"]
    assert client.post(check, json={}).json()["status"] == "ready"
    assert client.request("DELETE", env, json={"key": "FISH_REALTIME_API_KEY"}).json()["ok"]
    assert client.post(check, json={}).json()["status"] == "missing"
    assert seen == ["saved-calls"]
    assert "FISH_API_KEY=saved-speech" in (b / ".env").read_text(encoding="utf-8-sig")
    assert (root / ".env").read_text(encoding="utf-8-sig") == original
    assert client.post("/api/audio/voice-live/fish/check", json={}).json()["status"] == "missing"


def test_fish_key_check_rejects_malformed_input_without_echoing_or_using_saved_key(client, monkeypatch):
    from speech.voice import fish_live

    def unexpected(*args, **kwargs):
        pytest.fail("A missing or malformed key must never make a request")

    monkeypatch.setattr(fish_live.urllib.request.OpenerDirector, "open", unexpected)
    path = "/api/audio/voice-live/fish/check"
    assert client.post(path, json={}).json() == {"ok": True, "status": "missing", "missing": []}
    monkeypatch.setenv("FISH_REALTIME_API_KEY", "existing-key")
    for body in (["sensitive"], {"key": ["sensitive"]}, {"key": "sensitive", "shared": True},
                 {"key": None}, {"shared": True}, {"shared": False}, {"value": "sensitive"}):
        response = client.post(path, json=body)
        assert response.status_code == 400
        assert "sensitive" not in response.text
    broken = client.post(path, content=b'{"key": "sensitive')
    assert broken.status_code == 400 and "sensitive" not in broken.text
    for key in ("", "sensitive\r\nAuth: 1", "sensitive secret", "sensitive\x00",
                "sensitive\n", " sensitive", "ek-fish-sensitive", "sensitive" * 300):
        response = client.post(path, json={"key": key})
        assert response.json() == {"ok": True, "status": "invalid", "missing": []}


def test_release_route_runs_under_the_talked_to_profile(client, two_profiles, monkeypatch):
    """Hang-up releases a Nous-managed GPT-Live session with the talked-to profile's Nous login."""
    from hermes_constants import get_hermes_home
    from speech.voice import live_engines

    calls = []

    def release(engine, release_id):
        calls.append((engine, release_id, get_hermes_home()))
        return {"outcome": "confirmed", "usage": {"seconds": 12}}

    monkeypatch.setattr(live_engines, "release_live_session", release)

    resp = client.post("/api/audio/voice-live/release?profile=b", json={"engine": "gpt-live", "release_id": "olg_1"})

    assert resp.status_code == 200, resp.text
    assert resp.json() == {"ok": True, "outcome": "confirmed", "usage": {"seconds": 12}}
    assert calls == [("gpt-live", "olg_1", two_profiles[1])]


def test_release_route_rejects_an_unknown_engine_and_ignores_an_unknown_session(client):
    assert client.post("/api/audio/voice-live/release",
                       json={"engine": "carrier-pigeon", "release_id": "x"}).status_code == 400
    resp = client.post("/api/audio/voice-live/release", json={"engine": "gpt-live", "release_id": "never-opened"})
    assert resp.json() == {"ok": True, "outcome": "unknown", "usage": None}
