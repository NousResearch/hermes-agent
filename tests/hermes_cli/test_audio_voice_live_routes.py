"""``/api/audio/voice-live/{status,session}`` answer under the TALKED-TO profile's keys.

The default profile has only an OpenAI key, profile ``b`` only an xAI key (and the greeting off).
``?profile=b`` must see b's engines (auto → Grok Voice) and mint b's token with b's key; the
unscoped call must see the default profile's. A leak either way would bill (or fail) the wrong
account and, under ``auto``, mount the wrong engine.
"""

from __future__ import annotations

import json

import pytest

pytest.importorskip("fastapi")
from starlette.testclient import TestClient

DEFAULT_OPENAI = "sk-default-only-0001"
B_XAI = "xai-b-only-0002"
_VENDOR_KEYS = ("OPENAI_API_KEY", "VOICE_TOOLS_OPENAI_KEY", "XAI_API_KEY", "GEMINI_LIVE_API_KEY",
                "GEMINI_API_KEY", "GOOGLE_API_KEY")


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


def test_isolated_gemini_session_uses_only_this_calls_brief(client, two_profiles, monkeypatch):
    from speech.voice import gemini_live

    _, profile = two_profiles
    (profile / "config.yaml").write_text(
        "voice:\n  greeting: true\n  instructions: PROFILE_MARKER\n  gemini_live:\n"
        "    instructions: ENGINE_MARKER\n    google_search: true\n    voice: Puck\n"
        "    api_key: test-only\n", encoding="utf-8")
    setups = []

    def mint(url, key, *, body, key_source):
        assert body["uses"] == 1
        setups.append(body["bidiGenerateContentSetup"])
        return {"name": "auth_tokens/test"}

    monkeypatch.setattr(gemini_live, "_google_request", mint)
    url = "/api/audio/voice-live/session?profile=b"
    resp = client.post(url, json={"engine": "gemini-live", "history": [],
                                  "isolated_instructions": "Guide a museum tour."})
    assert resp.status_code == 200, resp.text
    guest = setups[0]
    text = guest["systemInstruction"]["parts"][0]["text"]
    assert "Guide a museum tour." in text
    assert not any(s in text for s in ("PROFILE_MARKER", "ENGINE_MARKER", "ask_hermes", "Delegation policy"))
    assert guest["tools"] == [] and "sessionResumption" not in guest
    assert resp.json()["greeting"] == "" and resp.json()["resumed"] is False
    assert resp.json()["voice"] == "Puck"
    status = client.get("/api/audio/voice-live/status?profile=b").json()
    assert status["engines"]["gemini-live"]["supports_isolated_sessions"] is True

    # A personal call on the same profile still gets its instructions and tools.
    ordinary = client.post(url, json={"engine": "gemini-live"})
    assert ordinary.status_code == 200 and ordinary.json()["greeting"]
    normal = setups[1]
    text = normal["systemInstruction"]["parts"][0]["text"]
    assert "PROFILE_MARKER" in text and "ENGINE_MARKER" in text and "museum" not in text
    assert any(t.get("functionDeclarations") for t in normal["tools"])
    assert {"googleSearch": {}} in normal["tools"] and normal["sessionResumption"] == {}
    assert guest["generationConfig"] == normal["generationConfig"]


@pytest.mark.parametrize("override", [
    {"isolated_instructions": None},
    {"isolated_instructions": "  "}, {"isolated_instructions": "x" * 4001},
    {"history": [{"role": "user", "content": "previous conversation"}]},
    {"resume_handle": "previous-session"}, {"resume_handle": "invalid handle!"},
    {"engine": "grok-live"},
])
def test_invalid_isolated_request_refused_before_mint(client, monkeypatch, override):
    from speech.voice import gemini_live

    monkeypatch.setattr(gemini_live, "resolve_gemini_live_api_key", lambda _: ("test-only", "GEMINI_API_KEY"))
    monkeypatch.setattr(gemini_live, "_google_request", lambda *a, **kw: pytest.fail("unexpected mint"))
    payload = {"engine": "gemini-live", "isolated_instructions": "Guide a museum tour.", **override}
    resp = client.post("/api/audio/voice-live/session", json=payload)
    assert resp.status_code == 400, resp.text


def test_session_route_rejects_an_unknown_engine(client):
    assert client.post("/api/audio/voice-live/session", json={"engine": "carrier-pigeon"}).status_code == 400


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
