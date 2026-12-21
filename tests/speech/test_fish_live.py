"""Fish Audio Realtime's token exchange and session update. No requests leave the test process."""

import io
import json
import urllib.error
import urllib.request

import pytest

from hermes_cli.config import OPTIONAL_ENV_VARS
from speech.voice import fish_live
from speech.voice.live_auth import KeyRejected
from speech.voice.live_policy import MissingLiveCredential

_KEY = "synthetic-fish-key"


@pytest.fixture
def mint(monkeypatch):
    requests = []

    def capture(request, *, timeout):
        requests.append(request)
        return io.BytesIO(b'{"token":"ek-fish-test"}')

    monkeypatch.setenv("FISH_REALTIME_API_KEY", _KEY)
    monkeypatch.setattr(fish_live, "open_tls_or_loopback_url", capture)
    return requests


def test_only_the_ephemeral_token_reaches_the_renderer_and_only_the_socket_gets_history(mint):
    answer = fish_live.create_fish_session({}, [{"role": "user", "text": "private history"}])
    request, = mint
    assert request.full_url == "https://api.fish.audio/v1/auth/tokens"
    assert request.get_method() == "POST"
    assert request.get_header("Authorization") == f"Bearer {_KEY}"
    assert json.loads(request.data) == {
        "scopes": ["realtime:write"], "single_use": True, "ttl_seconds": 120, "max_session_duration_seconds": 1800,
    }
    assert _KEY not in json.dumps(answer)
    assert answer["token"] == "ek-fish-test"
    assert answer["url"] == "wss://api.fish.audio/v1/realtime?model=realtime-1-mini"
    assert answer["session_update"]["type"] == "session.update"
    session = answer["session_update"]["session"]
    assert "private history" in session["instructions"]
    assert "model" not in session
    assert session["fish"] == {"language": "auto", "thinking": True, "include_reasoning": False}
    audio = session["audio"]
    assert audio["input"]["format"] == audio["output"]["format"] == {"type": "audio/pcm", "rate": 24_000}
    assert audio["input"]["transcription"] == {}
    assert audio["input"]["turn_detection"] == {"type": "semantic_vad", "eagerness": "low"}
    assert audio["output"]["voice"] == fish_live.DEFAULT_VOICE


def test_plugin_key_alone_cannot_enable_or_start_realtime(mint, monkeypatch):
    monkeypatch.delenv("FISH_REALTIME_API_KEY")
    monkeypatch.setenv("FISH_API_KEY", "plugin-key")
    assert OPTIONAL_ENV_VARS["FISH_REALTIME_API_KEY"]["password"] is True
    assert not fish_live.fish_live_status({})["available"]
    with pytest.raises(MissingLiveCredential, match="Settings → Voice"):
        fish_live.create_fish_session({})
    assert not mint


@pytest.mark.parametrize("field, value", [("voice", "alloy"), ("voice", "A" * 32), ("language", "en_US"),
                                           ("language", "en" + "-abc" * 9)])
def test_invalid_explicit_settings_fail_before_minting(mint, field, value):
    with pytest.raises(ValueError, match=rf"voice\.fish_live\.{field}"):
        fish_live.create_fish_session({"fish_live": {field: value}})
    assert not mint


@pytest.mark.parametrize("header, reason", [
    ("classic_key_cannot_mint", ""),
    ("", "classic_key_cannot_mint"),
    ("", "ephemeral_token_cannot_mint"),
    ("", "insufficient_scope"),
])
def test_rejected_key_points_to_realtime_setup(monkeypatch, header, reason):
    def refuse(request, *, timeout):
        body = json.dumps({"reason": reason, "message": f"Refused {_KEY}"}).encode()
        raise urllib.error.HTTPError(request.full_url, 403, "Forbidden",
                                     {"x-fish-error-code": header}, io.BytesIO(body))

    monkeypatch.setenv("FISH_REALTIME_API_KEY", _KEY)
    monkeypatch.setattr(fish_live, "open_tls_or_loopback_url", refuse)
    with pytest.raises(KeyRejected) as err:
        fish_live.create_fish_session({})
    assert err.value.key == "FISH_REALTIME_API_KEY"
    assert _KEY not in str(err.value)
    assert "Settings → Voice" in str(err.value)
    if "classic" in (header or reason):
        assert "cannot create temporary tokens for calls" in str(err.value)


@pytest.mark.parametrize("raw", [b"not JSON", b"{}", json.dumps({"token": _KEY}).encode()])
def test_bad_mint_never_hands_an_api_key_to_the_renderer(mint, monkeypatch, raw):
    monkeypatch.setattr(fish_live, "open_tls_or_loopback_url", lambda *a, **kw: io.BytesIO(raw))
    with pytest.raises(RuntimeError) as err:
        fish_live.create_fish_session({})
    assert _KEY not in str(err.value)


@pytest.mark.parametrize("kind, scopes, expected, missing", [
    ("classic", ["realtime:write"], "classic", []),
    ("scoped", ["agents:session"], "permissions", ["tokens:mint", "realtime:write"]),
    ("scoped", ["tokens:mint"], "permissions", ["realtime:write"]),
    ("scoped", ["realtime:write"], "permissions", ["tokens:mint"]),
    ("scoped", ["tokens:mint", "realtime:write"], "ready", []),
    ("scoped", "tokens:mint realtime:write", "unavailable", []),
    ("scoped", None, "unavailable", []),
    ("other", ["tokens:mint", "realtime:write"], "unavailable", []),
])
def test_check_uses_only_effective_grants(monkeypatch, kind, scopes, expected, missing):
    def inspect(self, request, *, timeout):
        return io.BytesIO(json.dumps({
            "key_type": kind, "effective_scopes": scopes, "scopes": ["tokens:mint", "realtime:write"],
            "name": _KEY,
        }).encode())

    monkeypatch.setattr(urllib.request.OpenerDirector, "open", inspect)
    result = fish_live.check_fish_access(key=_KEY)
    assert result == {"status": expected, "missing": missing}


@pytest.mark.parametrize("error, expected", [
    (401, "invalid"), (302, "unavailable"), (429, "unavailable"), (503, "unavailable"),
    ("timeout", "unavailable"), ("malformed", "unavailable"),
])
def test_access_check_fails_closed_without_returning_provider_errors(monkeypatch, error, expected):
    def inspect(self, request, *, timeout):
        if error == "timeout":
            raise TimeoutError(_KEY)
        if error == "malformed":
            return io.BytesIO(_KEY.encode())
        raise urllib.error.HTTPError(request.full_url, error, _KEY, {}, io.BytesIO(_KEY.encode()))

    monkeypatch.setattr(urllib.request.OpenerDirector, "open", inspect)
    assert fish_live.check_fish_access(key=_KEY) == {"status": expected, "missing": []}


@pytest.mark.parametrize("details", [
    {"required_scope": "realtime:write"},
    {"required_scopes": ["tokens:mint", "realtime:write"], "missing_scopes": ["realtime:write", _KEY]},
])
def test_mint_refusal_names_only_known_missing_permissions(mint, monkeypatch, details):
    def refuse(request, *, timeout):
        body = json.dumps({"code": "api_key_scope_forbidden", **details}).encode()
        raise urllib.error.HTTPError(request.full_url, 403, "Forbidden", {}, io.BytesIO(body))

    monkeypatch.setattr(fish_live, "open_tls_or_loopback_url", refuse)
    with pytest.raises(KeyRejected) as err:
        fish_live.create_fish_session({})
    assert "realtime:write" in str(err.value)
    assert "tokens:mint" not in str(err.value)
    assert _KEY not in str(err.value)
