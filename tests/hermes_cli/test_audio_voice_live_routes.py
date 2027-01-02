"""``/api/audio/voice-live/{status,session}`` answer under the TALKED-TO profile's keys.

The default profile has only an OpenAI key, profile ``b`` only an xAI key (and the greeting off).
``?profile=b`` must see b's engines (auto → Grok Voice) and mint b's token with b's key; the
unscoped call must see the default profile's. A leak either way would bill (or fail) the wrong
account and, under ``auto``, mount the wrong engine.
"""

from __future__ import annotations

import http.client
import json
import urllib.error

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


@pytest.mark.parametrize("auth, expected, status", [
    ("subscription", "subscription", 200), ("api_key", "api_key", 200),
    ("subscription", "api_key", 400), ("api_key", "subscription", 400),
    ("auto", "api_key", 400), ("nous", "subscription", 400), ("unknown", "api_key", 400),
])
def test_expected_auth_at_session_open(client, two_profiles, monkeypatch, auth, expected, status):
    from speech.voice import live

    _, profile = two_profiles
    (profile / "config.yaml").write_text(f"voice:\n  gpt_live:\n    auth: {auth}\n", encoding="utf-8")
    opened = []

    def credential(kind):
        return live.LiveCredential("test", "https://example.invalid", kind, "fixture")

    monkeypatch.setattr(live, "_chatgpt_sign_in", lambda _: credential("subscription"))
    monkeypatch.setattr(live, "_api_key", lambda _: credential("api_key"))
    monkeypatch.setattr(live, "_nous_login", lambda _: live._NousLogin())
    monkeypatch.setattr(live, "_open", lambda cred, *_: opened.append(cred.kind) or {})
    response = client.post("/api/audio/voice-live/session?profile=b",
                           json={"sdp": "offer", "expected_auth": expected})
    assert response.status_code == status
    assert opened == ([expected] if status == 200 else [])


def test_expected_auth_schema_allows_omission_but_not_null(client):
    schema = client.app.openapi()["components"]["schemas"]["VoiceLiveSessionRequest"]
    assert "expected_auth" not in schema.get("required", [])
    field = schema["properties"]["expected_auth"]
    assert field.get("type") == "string"
    assert set(field["enum"]) == {"subscription", "api_key"}
    assert "default" not in field


@pytest.mark.parametrize("fields", [{}, {"expected_auth": "subscription"}, {"expected_auth": "api_key"}])
def test_session_request_round_trip_preserves_auth_choice(fields):
    from hermes_cli.web_models import VoiceLiveSessionRequest

    request = VoiceLiveSessionRequest(sdp="offer", **fields)
    for body in (request.model_dump(), json.loads(request.model_dump_json())):
        assert ("expected_auth" in body) == ("expected_auth" in fields)
        assert VoiceLiveSessionRequest.model_validate(body) == request


def test_expected_auth_capability(client):
    engines = client.get("/api/audio/voice-live/status").json()["engines"]
    assert engines["gpt-live"]["expected_auth"] == ["subscription", "api_key"]
    assert "expected_auth" not in engines["grok-live"]


@pytest.mark.parametrize("expected", [None, "", "auto", "nous", "other", False, []])
def test_expected_auth_invalid(client, monkeypatch, expected):
    from speech.voice import live_engines

    monkeypatch.setattr(live_engines, "create_live_session", lambda _: pytest.fail("dispatched"))
    response = client.post("/api/audio/voice-live/session", json={"sdp": "offer", "expected_auth": expected})
    assert response.status_code == 422


def test_expected_auth_wrong_engine(client, monkeypatch):
    from speech.voice import live_engines

    monkeypatch.setattr(live_engines, "voice_section", lambda: pytest.fail("reached engine setup"))
    response = client.post("/api/audio/voice-live/session", json={"engine": "grok-live", "expected_auth": "api_key"})
    assert response.status_code == 400


def test_session_route_rejects_an_unknown_engine(client):
    assert client.post("/api/audio/voice-live/session", json={"engine": "carrier-pigeon"}).status_code == 400


def test_an_unreadable_vendor_answer_is_a_bad_gateway_not_a_bad_request(client, two_profiles, monkeypatch):
    """Regression for #180657: a 200 whose body is not JSON raised JSONDecodeError, a ``ValueError``
    the route answered 400 — blaming the renderer's request for the vendor's garbage. It is the
    vendor's failure: 502, with the engine's own sentence."""
    from speech.voice import grok_live

    class _Unreadable:
        def read(self, *_a):
            return b"{bad"

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

    monkeypatch.setattr(grok_live, "open_credentialed_url", lambda *a, **k: _Unreadable())

    resp = client.post("/api/audio/voice-live/session?profile=b", json={"engine": "grok-live"})

    assert resp.status_code == 502
    assert resp.json()["detail"].startswith("xAI sent a response that is not readable JSON")


class _DroppedConnection:
    """A vendor connection that dies before the body is complete, or never answers at all."""

    def __init__(self, exc):
        self._exc = exc

    def read(self, *_a):
        raise self._exc

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


@pytest.fixture
def minting_credentials(monkeypatch):
    """Give the default profile a credential for the engines whose mint the route drives."""
    from speech.voice import elevenlabs_live, gemini_live

    monkeypatch.setattr(elevenlabs_live, "_api_key", lambda _s: "sk_eleven_test")
    monkeypatch.setattr(gemini_live, "resolve_gemini_live_api_key", lambda _s=None: ("AIza-live-test", "GEMINI_API_KEY"))


@pytest.mark.parametrize("engine, fault, says", [
    # Closing before Content-Length makes the body read raise http.client.IncompleteRead (an
    # HTTPException); a timeout or a reset socket is an OSError. Both used to escape as a 500.
    ("elevenlabs-live", http.client.IncompleteRead(b"", 40), "Could not reach ElevenLabs"),
    ("elevenlabs-live", TimeoutError("timed out"), "Could not reach ElevenLabs"),
    ("elevenlabs-live", urllib.error.URLError(ConnectionResetError(104, "Connection reset")),
     "Could not reach ElevenLabs"),
    ("gemini-live", http.client.IncompleteRead(b"", 40), "Gemini Live API request failed"),
    ("gemini-live", TimeoutError("timed out"), "Gemini Live API request failed"),
])
def test_a_dropped_vendor_connection_is_a_bad_gateway(client, two_profiles, minting_credentials, monkeypatch,
                                                      engine, fault, says):
    """Regression for #180657: a dropped or truncated vendor answer is the vendor's failure, so the
    route answers 502 with the engine's sentence instead of letting the exception become a 500."""
    from speech.voice import elevenlabs_live, gemini_live

    for module in (elevenlabs_live, gemini_live):
        monkeypatch.setattr(module, "open_credentialed_url", lambda *a, **k: _DroppedConnection(fault))

    resp = client.post("/api/audio/voice-live/session", json={"engine": engine})

    assert resp.status_code == 502
    assert resp.json()["detail"].startswith(says)


def test_a_dropped_gemini_models_answer_is_a_bad_gateway(client, two_profiles, minting_credentials, monkeypatch):
    from speech.voice import gemini_live

    monkeypatch.setattr(gemini_live, "open_credentialed_url",
                        lambda *a, **k: _DroppedConnection(http.client.IncompleteRead(b"", 40)))

    resp = client.get("/api/audio/voice-live/gemini/models")

    assert resp.status_code == 502
    assert resp.json()["detail"].startswith("Gemini Live API request failed")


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
