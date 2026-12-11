"""Tests for native Gemini Live voice chat mode backend, status, config schema, and routes."""

from __future__ import annotations

import io
import json
import urllib.error

import pytest
from starlette.testclient import TestClient

from agent import secret_scope
from gateway import session_tui_config
from hermes_cli import web_server
from hermes_cli.config_defaults_voice import VOICE_DEFAULTS
from hermes_cli.web_server_config import CONFIG_SCHEMA
from speech.voice import gemini_live
from speech.voice import live as voice_live

# Built at runtime so no key-shaped literal sits in the tree.
_FAKE_GOOGLE_KEY = "AIzaSy" + "TestKeyValue0123456789abcdefghijk"
_FAKE_GOOGLE_KEY_2 = "AIzaSy" + "OtherKeyValue9876543210zyxwvutsrq"


class _FakeHTTPResponse:
    def __init__(self, payload: dict):
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _FakeRawResponse:
    def __init__(self, raw: bytes):
        self._raw = raw

    def read(self) -> bytes:
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _http_error(code: int, body: dict | str) -> urllib.error.HTTPError:
    raw = json.dumps(body).encode("utf-8") if isinstance(body, dict) else body.encode("utf-8")
    return urllib.error.HTTPError(
        gemini_live.TOKEN_URL,
        code,
        "Bad Request",
        {},
        io.BytesIO(raw),
    )


class TestConstantsAndConfigSchema:
    def test_defaults_and_voices(self):
        assert gemini_live.GEMINI_LIVE_MODE == "gemini-live"
        assert voice_live.GEMINI_LIVE_MODE == "gemini-live"
        assert gemini_live.DEFAULT_GEMINI_LIVE_MODEL == "gemini-3.8-live"
        assert gemini_live.DEFAULT_GEMINI_LIVE_VOICE == "Laomedeia"
        assert len(gemini_live.GEMINI_LIVE_VOICES) == 30
        assert "Laomedeia" in gemini_live.GEMINI_LIVE_VOICES
        assert gemini_live.TURN_DETECTION == ("patient", "balanced", "snappy")

        defaults = VOICE_DEFAULTS["gemini_live"]
        assert defaults == {
            "model": "gemini-3.8-live",
            "voice": "Laomedeia",
            "instructions": "",
            "google_search": True,
            "turn_detection": "balanced",
        }

    def test_web_server_config_schema_registers_gemini_live(self):
        mode_field = CONFIG_SCHEMA["voice.voice_chat_mode"]
        assert mode_field["type"] == "select"
        assert set(mode_field["options"]) == {"chained", "gemini-live"}

        assert CONFIG_SCHEMA["voice.gemini_live.model"]["type"] == "string"
        assert CONFIG_SCHEMA["voice.gemini_live.voice"]["type"] == "string"
        assert CONFIG_SCHEMA["voice.gemini_live.instructions"]["type"] == "string"
        assert CONFIG_SCHEMA["voice.gemini_live.google_search"]["type"] == "boolean"
        td_field = CONFIG_SCHEMA["voice.gemini_live.turn_detection"]
        assert td_field["type"] == "select"
        assert td_field["options"] == ["patient", "balanced", "snappy"]

    @pytest.mark.parametrize(
        "raw, expected",
        [
            ("gemini-live", "gemini-live"),
            ("gemini_live", "gemini-live"),
            ("geminilive", "gemini-live"),
            ("  Gemini_Live ", "gemini-live"),
            ("chained", "chained"),
            ("unknown", "chained"),
            (None, "chained"),
        ],
    )
    def test_voice_chat_mode_normalization(self, raw, expected):
        assert voice_live.voice_chat_mode({"voice_chat_mode": raw}) == expected

    def test_legacy_mode_value_migrates_to_gemini_live(self):
        assert voice_live.voice_chat_mode({"voice_chat_mode": "gpt-live"}) == "gemini-live"

    def test_gateway_session_tui_config_accepts_gemini_live(self):
        cfg = {}
        result, written = session_tui_config._set_profile_leaf(cfg, "voice.voice_chat_mode", "Gemini-Live")
        assert result == {"value": "gemini-live"}
        assert written == ("voice.voice_chat_mode",)
        assert cfg["voice"]["voice_chat_mode"] == "gemini-live"


class TestKeyResolutionAndScrubbing:
    def test_inline_api_key_wins_over_env(self, monkeypatch):
        monkeypatch.setattr(secret_scope, "get_secret", lambda name: _FAKE_GOOGLE_KEY_2)
        key, source = gemini_live.resolve_gemini_live_api_key({"api_key": f" {_FAKE_GOOGLE_KEY} "})
        assert key == _FAKE_GOOGLE_KEY
        assert source == "voice.gemini_live.api_key"

    def test_env_precedence_uses_secret_scope(self, monkeypatch):
        secrets = {
            "GOOGLE_API_KEY": "google-key",
            "GEMINI_API_KEY": "gemini-key",
            "GEMINI_LIVE_API_KEY": "live-key",
        }
        monkeypatch.setattr(secret_scope, "get_secret", lambda name: secrets.get(name))

        assert gemini_live.resolve_gemini_live_api_key({}) == ("live-key", "GEMINI_LIVE_API_KEY")
        secrets.pop("GEMINI_LIVE_API_KEY")
        assert gemini_live.resolve_gemini_live_api_key({}) == ("gemini-key", "GEMINI_API_KEY")
        secrets.pop("GEMINI_API_KEY")
        assert gemini_live.resolve_gemini_live_api_key({}) == ("google-key", "GOOGLE_API_KEY")

    def test_unscoped_secret_error_falls_back_to_os_environ_only(self, monkeypatch):
        def raise_unscoped(name):
            raise secret_scope.UnscopedSecretError(name, "unscoped")

        monkeypatch.setattr(secret_scope, "get_secret", raise_unscoped)
        monkeypatch.delenv("GEMINI_LIVE_API_KEY", raising=False)
        monkeypatch.setenv("GEMINI_API_KEY", _FAKE_GOOGLE_KEY)
        monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

        assert gemini_live.resolve_gemini_live_api_key({}) == (_FAKE_GOOGLE_KEY, "GEMINI_API_KEY")

    def test_non_unscoped_secret_error_does_not_fall_back_to_os_environ(self, monkeypatch):
        def raise_other(_name):
            raise RuntimeError("vault locked")

        monkeypatch.setattr(secret_scope, "get_secret", raise_other)
        monkeypatch.setenv("GEMINI_API_KEY", _FAKE_GOOGLE_KEY)

        assert gemini_live.resolve_gemini_live_api_key({}) == ("", "")

    def test_scrub_redacts_google_keys_from_http_and_url_errors(self, monkeypatch):
        def fail_http(*_a, **_k):
            raise _http_error(403, {"error": {"message": f"API key not valid: {_FAKE_GOOGLE_KEY}"}})

        monkeypatch.setattr("hermes_cli.urllib_security.open_credentialed_url", fail_http)
        with pytest.raises(RuntimeError) as exc_info:
            gemini_live._google_request(gemini_live.TOKEN_URL, _FAKE_GOOGLE_KEY, {"uses": 1})
        assert _FAKE_GOOGLE_KEY not in str(exc_info.value)
        assert "[redacted]" in str(exc_info.value)

        def fail_url(*_a, **_k):
            raise urllib.error.URLError(f"tunnel failed for key={_FAKE_GOOGLE_KEY}")

        monkeypatch.setattr("hermes_cli.urllib_security.open_credentialed_url", fail_url)
        with pytest.raises(RuntimeError) as exc_info2:
            gemini_live._google_request(gemini_live.MODELS_URL, _FAKE_GOOGLE_KEY)
        assert _FAKE_GOOGLE_KEY not in str(exc_info2.value)
        assert "[redacted]" in str(exc_info2.value)

    def test_google_request_unreadable_success_body_raises_runtime_error(self, monkeypatch):
        monkeypatch.setattr(
            "hermes_cli.urllib_security.open_credentialed_url",
            lambda req, timeout=0: _FakeRawResponse(b"not json"),
        )
        with pytest.raises(RuntimeError) as exc_info:
            gemini_live._google_request(gemini_live.TOKEN_URL, _FAKE_GOOGLE_KEY, {"uses": 1})
        assert str(exc_info.value) == "Gemini API returned an unreadable response."
        assert _FAKE_GOOGLE_KEY not in str(exc_info.value)


class TestSetupLockingAndSessionMint:
    def test_build_gemini_setup_locks_tools_transcription_compression_vad_and_history(self):
        history = [
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Check my deploy"}]},
            {"role": "assistant", "text": "Deploy #42 is green."},
        ]
        setup = gemini_live.build_gemini_setup(
            {
                "model": "gemini-3.8-live",
                "voice": "Puck",
                "instructions": "Prefer metric units.",
                "google_search": True,
                "turn_detection": "patient",
            },
            history=history,
            resume_handle="resumption-handle-12345678",
        )

        assert setup["model"] == "models/gemini-3.8-live"
        assert setup["generationConfig"]["responseModalities"] == ["AUDIO"]
        assert (
            setup["generationConfig"]["speechConfig"]["voiceConfig"]["prebuiltVoiceConfig"]["voiceName"]
            == "Puck"
        )

        sys_text = setup["systemInstruction"]["parts"][0]["text"]
        assert voice_live.LIVE_PERSONA in sys_text
        assert "ask_hermes" in sys_text
        assert "steer_hermes" in sys_text
        assert "cancel_hermes" in sys_text
        assert "Prefer metric units." in sys_text
        assert "User: Check my deploy" in sys_text
        assert "Hermes: Deploy #42 is green." in sys_text

        fn_decls = setup["tools"][0]["functionDeclarations"]
        assert [d["name"] for d in fn_decls] == ["ask_hermes", "steer_hermes", "cancel_hermes"]
        assert fn_decls[0]["parameters"]["required"] == ["request"]
        assert fn_decls[1]["parameters"]["required"] == ["message"]
        assert "parameters" not in fn_decls[2]
        assert {"googleSearch": {}} in setup["tools"]

        assert setup["inputAudioTranscription"] == {}
        assert setup["outputAudioTranscription"] == {}
        assert setup["contextWindowCompression"] == {"slidingWindow": {}}
        assert setup["sessionResumption"] == {"handle": "resumption-handle-12345678"}
        assert setup["realtimeInputConfig"] == {
            "automaticActivityDetection": {
                "endOfSpeechSensitivity": "END_SENSITIVITY_LOW",
                "silenceDurationMs": 900,
            }
        }

    def test_build_gemini_setup_no_search_and_turn_detection_variants(self):
        snappy = gemini_live.build_gemini_setup(
            {"google_search": True, "turn_detection": "snappy"},
            no_search=True,
        )
        assert {"googleSearch": {}} not in snappy["tools"]
        assert snappy["realtimeInputConfig"]["automaticActivityDetection"]["silenceDurationMs"] == 350
        assert snappy["sessionResumption"] == {}

        balanced = gemini_live.build_gemini_setup({"google_search": False, "turn_detection": "balanced"})
        assert {"googleSearch": {}} not in balanced["tools"]
        assert "realtimeInputConfig" not in balanced

    def test_create_gemini_session_mints_single_use_ephemeral_token(self, monkeypatch):
        captured = {}

        def fake_urlopen(req, timeout=0):
            captured["url"] = req.full_url
            captured["key"] = req.get_header("X-goog-api-key")
            captured["body"] = json.loads(req.data.decode("utf-8"))
            return _FakeHTTPResponse({"name": "auth_tokens/ephemeral-xyz"})

        monkeypatch.setattr("hermes_cli.urllib_security.open_credentialed_url", fake_urlopen)
        monkeypatch.setattr(
            gemini_live,
            "_gemini_section",
            lambda voice=None: {"model": "gemini-3.8-live", "voice": "Kore", "google_search": True},
        )
        monkeypatch.setattr(
            gemini_live,
            "resolve_gemini_live_api_key",
            lambda section=None: (_FAKE_GOOGLE_KEY, "GEMINI_API_KEY"),
        )

        result = gemini_live.create_gemini_session(
            [{"role": "user", "text": "hello"}],
            resume_handle="resume-token-abcdef12",
        )

        assert captured["url"] == gemini_live.TOKEN_URL
        assert captured["key"] == _FAKE_GOOGLE_KEY
        assert captured["body"]["uses"] == 1
        assert "expireTime" in captured["body"]
        assert "newSessionExpireTime" in captured["body"]
        assert captured["body"]["bidiGenerateContentSetup"]["model"] == "models/gemini-3.8-live"

        assert result["token"] == "auth_tokens/ephemeral-xyz"
        assert result["ws_url"] == gemini_live.WS_URL
        assert result["model"] == "gemini-3.8-live"
        assert result["voice"] == "Kore"
        assert result["resumed"] is True
        assert result["expires_at"].endswith("Z")
        assert _FAKE_GOOGLE_KEY not in json.dumps(result)

    def test_create_gemini_session_missing_key_and_invalid_model_refuse_before_network(self, monkeypatch):
        monkeypatch.setattr(
            "hermes_cli.urllib_security.open_credentialed_url", lambda *a, **k: pytest.fail("must not call Google")
        )
        monkeypatch.setattr(gemini_live, "_gemini_section", lambda voice=None: {})
        monkeypatch.setattr(gemini_live, "resolve_gemini_live_api_key", lambda section=None: ("", ""))

        with pytest.raises(gemini_live.MissingGeminiApiKeyError):
            gemini_live.create_gemini_session()

        monkeypatch.setattr(
            gemini_live,
            "resolve_gemini_live_api_key",
            lambda section=None: (_FAKE_GOOGLE_KEY, "GEMINI_API_KEY"),
        )
        with pytest.raises(ValueError):
            gemini_live.create_gemini_session(model="../../bad model!")

    def test_create_gemini_session_non_dict_token_payload_refuses(self, monkeypatch):
        monkeypatch.setattr(
            "hermes_cli.urllib_security.open_credentialed_url",
            lambda req, timeout=0: _FakeHTTPResponse([1, 2]),
        )
        monkeypatch.setattr(gemini_live, "_gemini_section", lambda voice=None: {})
        monkeypatch.setattr(
            gemini_live,
            "resolve_gemini_live_api_key",
            lambda section=None: (_FAKE_GOOGLE_KEY, "GEMINI_API_KEY"),
        )

        with pytest.raises(RuntimeError, match="Gemini did not return an ephemeral session token"):
            gemini_live.create_gemini_session()


class TestModelListingAndCache:
    def test_filters_conversational_bidi_models_and_caches_by_key_fingerprint(self, monkeypatch):
        gemini_live._MODELS_CACHE.clear()
        calls = []

        def fake_urlopen(req, timeout=0):
            calls.append((req.full_url, req.get_header("X-goog-api-key")))
            if "pageToken=p2" in req.full_url:
                return _FakeHTTPResponse({
                    "models": [
                        {
                            "name": "models/gemini-3.8-live",
                            "displayName": "Gemini 3.8 Live",
                            "supportedGenerationMethods": ["bidiGenerateContent"],
                        },
                        {
                            "name": "models/gemini-live-transcribe-1",
                            "displayName": "Transcribe",
                            "supportedGenerationMethods": ["bidiGenerateContent"],
                        },
                    ]
                })
            return _FakeHTTPResponse({
                "models": [
                    {
                        "name": "models/gemini-2.5-flash",
                        "displayName": "Text Only",
                        "supportedGenerationMethods": ["generateContent"],
                    },
                    {
                        "name": "models/gemini-2.5-flash-live",
                        "displayName": "Gemini 2.5 Flash Live",
                        "supportedGenerationMethods": ["bidiGenerateContent", "generateContent"],
                    },
                ],
                "nextPageToken": "p2",
            })

        monkeypatch.setattr("hermes_cli.urllib_security.open_credentialed_url", fake_urlopen)

        conversational = gemini_live.list_gemini_live_models(_FAKE_GOOGLE_KEY)
        assert [m["id"] for m in conversational] == ["gemini-3.8-live", "gemini-2.5-flash-live"]
        assert len(calls) == 2

        # Second call with same key hits cache (including include_all=True).
        all_models = gemini_live.list_gemini_live_models(_FAKE_GOOGLE_KEY, include_all=True)
        assert [m["id"] for m in all_models] == [
            "gemini-3.8-live",
            "gemini-2.5-flash-live",
            "gemini-live-transcribe-1",
        ]
        assert len(calls) == 2

        # Different key fingerprint triggers a fresh fetch.
        gemini_live.list_gemini_live_models(_FAKE_GOOGLE_KEY_2)
        assert len(calls) == 4

    def test_list_models_non_dict_payload_returns_empty(self, monkeypatch):
        gemini_live._MODELS_CACHE.clear()
        monkeypatch.setattr(
            "hermes_cli.urllib_security.open_credentialed_url",
            lambda req, timeout=0: _FakeHTTPResponse([1, 2]),
        )

        assert gemini_live.list_gemini_live_models(_FAKE_GOOGLE_KEY) == []


class TestVoiceLiveStatus:
    def test_status_mirrors_gemini_live_at_top_level_when_chained(self, monkeypatch):
        monkeypatch.setattr(
            voice_live,
            "_voice_section",
            lambda: {
                "voice_chat_mode": "chained",
                "gemini_live": {"model": "gemini-3.8-live", "voice": "Aoede"},
            },
        )
        monkeypatch.setattr(
            gemini_live,
            "resolve_gemini_live_api_key",
            lambda section=None: (_FAKE_GOOGLE_KEY, "GEMINI_API_KEY"),
        )

        status = voice_live.resolve_voice_live_status()
        assert set(status) == {"mode", "available", "reason", "model", "voice", "gemini_live"}
        assert status["mode"] == "chained"
        assert status["available"] is True
        assert status["model"] == "gemini-3.8-live"
        assert status["voice"] == "Aoede"
        assert status["gemini_live"] == {
            "available": True,
            "reason": None,
            "model": "gemini-3.8-live",
            "voice": "Aoede",
        }
        assert _FAKE_GOOGLE_KEY not in json.dumps(status)

    def test_status_reflects_gemini_live_top_level_when_gemini_mode_selected(self, monkeypatch):
        monkeypatch.setattr(
            voice_live,
            "_voice_section",
            lambda: {
                "voice_chat_mode": "gemini-live",
                "gemini_live": {"model": "gemini-3.8-live", "voice": "Puck"},
            },
        )
        monkeypatch.setattr(
            gemini_live,
            "resolve_gemini_live_api_key",
            lambda section=None: (_FAKE_GOOGLE_KEY, "GEMINI_API_KEY"),
        )

        status = voice_live.resolve_voice_live_status()
        assert status["mode"] == "gemini-live"
        assert status["available"] is True
        assert status["reason"] is None
        assert status["model"] == "gemini-3.8-live"
        assert status["voice"] == "Puck"
        assert status["gemini_live"]["available"] is True


class TestFastAPIRoutes:
    @pytest.fixture
    def client(self, _isolate_hermes_home):
        c = TestClient(web_server.app)
        c.headers[web_server._SESSION_HEADER_NAME] = web_server._SESSION_TOKEN
        return c

    def test_status_route_returns_gemini_live(self, client, monkeypatch):
        monkeypatch.setattr(
            voice_live,
            "resolve_voice_live_status",
            lambda: {
                "mode": "gemini-live",
                "available": True,
                "reason": None,
                "model": "gemini-3.8-live",
                "voice": "Laomedeia",
                "gemini_live": {"available": True, "reason": None, "model": "gemini-3.8-live", "voice": "Laomedeia"},
            },
        )
        resp = client.get("/api/audio/voice-live/status")
        assert resp.status_code == 200
        body = resp.json()
        assert body["ok"] is True
        assert body["mode"] == "gemini-live"
        assert body["available"] is True
        assert body["model"] == "gemini-3.8-live"
        assert body["voice"] == "Laomedeia"
        assert body["gemini_live"]["available"] is True

    def test_gemini_session_route_success_and_error_mapping(self, client, monkeypatch):
        monkeypatch.setattr(
            gemini_live,
            "create_gemini_session",
            lambda history=None, **kw: {
                "token": "auth_tokens/t1",
                "ws_url": gemini_live.WS_URL,
                "model": kw.get("model") or "gemini-3.8-live",
                "voice": kw.get("voice") or "Laomedeia",
                "expires_at": "2026-12-08T00:30:00Z",
                "resumed": bool(kw.get("resume_handle")),
            },
        )
        ok_resp = client.post(
            "/api/audio/voice-live/gemini/session",
            json={"model": "gemini-3.8-live", "voice": "Puck", "no_search": True},
        )
        assert ok_resp.status_code == 200
        assert ok_resp.json()["ok"] is True
        assert ok_resp.json()["token"] == "auth_tokens/t1"
        assert ok_resp.json()["voice"] == "Puck"

        def raise_missing(*_a, **_k):
            raise gemini_live.MissingGeminiApiKeyError("Gemini Live needs a Gemini API key")

        monkeypatch.setattr(gemini_live, "create_gemini_session", raise_missing)
        assert client.post("/api/audio/voice-live/gemini/session", json={}).status_code == 503

        def raise_bad_model(*_a, **_k):
            raise ValueError("Invalid Gemini Live model id")

        monkeypatch.setattr(gemini_live, "create_gemini_session", raise_bad_model)
        assert client.post("/api/audio/voice-live/gemini/session", json={"model": "bad!"}).status_code == 400

        def raise_upstream(*_a, **_k):
            raise RuntimeError(f"upstream rejected {_FAKE_GOOGLE_KEY}")

        monkeypatch.setattr(gemini_live, "create_gemini_session", raise_upstream)
        err_resp = client.post("/api/audio/voice-live/gemini/session", json={})
        assert err_resp.status_code == 502
        assert _FAKE_GOOGLE_KEY not in err_resp.json()["detail"]

    def test_gemini_models_route(self, client, monkeypatch):
        monkeypatch.setattr(gemini_live, "resolve_gemini_live_api_key", lambda section=None: ("", ""))
        unavail = client.get("/api/audio/voice-live/gemini/models")
        assert unavail.status_code == 200
        assert unavail.json() == {
            "ok": True,
            "available": False,
            "models": [],
            "default": "gemini-3.8-live",
        }

        monkeypatch.setattr(
            gemini_live,
            "resolve_gemini_live_api_key",
            lambda section=None: (_FAKE_GOOGLE_KEY, "GEMINI_API_KEY"),
        )
        monkeypatch.setattr(
            gemini_live,
            "list_gemini_live_models",
            lambda key, include_all=False: [
                {"id": "gemini-3.8-live", "label": "Gemini 3.8 Live", "description": "", "conversational": True}
            ],
        )
        avail = client.get("/api/audio/voice-live/gemini/models")
        assert avail.status_code == 200
        body = avail.json()
        assert body["ok"] is True
        assert body["available"] is True
        assert body["default"] == "gemini-3.8-live"
        assert body["models"][0]["id"] == "gemini-3.8-live"
        assert _FAKE_GOOGLE_KEY not in json.dumps(body)
