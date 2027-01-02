"""GPT-Live on Nous credits: the Nous tool gateway's ``openai-live`` route as a third credential.

The gateway takes the same ``POST /v1/live/sessions`` body as OpenAI, authenticated with the Nous
access token, and ends a session (with exact billing) on ``POST /v1/live/sessions/{id}/close``.
These tests drive the real credential resolution (account entitlement, gateway URL, token reader)
and capture the HTTP requests, so the assertions are on what would reach the gateway.
"""

from __future__ import annotations

import io
import json
import urllib.error

import pytest

from hermes_cli import nous_account
from hermes_cli.nous_account import NousPortalAccountInfo
from speech.voice import live, live_auth, live_engines, live_policy
from speech.voice.live_engines import (LiveSessionRequest, create_live_session, release_live_session,
                                       resolve_voice_live_status)
from tools import managed_tool_gateway

_LOCAL_ACCOUNT = nous_account.local_nous_portal_account_info
_GET_ACCOUNT = nous_account.get_nous_portal_account_info

NOUS_TOKEN = "nous-access-token-0001"
GATEWAY = "https://tool-gateway.gw.test/api/passthrough/openai-live"
_CODEX_BASE = "https://chatgpt.com/backend-api/codex"


class _Resp:
    def __init__(self, payload, status=200):
        self._raw = json.dumps(payload).encode()
        self.status = status

    def read(self, *_a):
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


class _SdpAnswer(_Resp):
    """The ChatGPT call's answer: the SDP as the body, the call id in ``Location``."""

    def __init__(self):
        super().__init__({})
        self._raw = b"v=0 chatgpt answer"
        self.headers = {"Location": "/v1/live/rtc_chatgpt"}


@pytest.fixture
def creds(monkeypatch):
    """Which GPT-Live credentials the profile holds: the ChatGPT sign-in, an OpenAI key, and a Nous
    account (``paid``: entitled to the tool gateway; ``free``: signed in without paid access)."""
    from hermes_cli import auth_codex
    from hermes_cli.auth_constants import AuthError
    from tools import tool_backend_helpers

    state = type("Creds", (), {"api_key": "", "signed_in": False, "nous": None})()

    def codex(**_kw):
        if not state.signed_in:
            raise AuthError("No Codex credentials stored", provider="openai-codex", code="codex_auth_missing")
        return {"api_key": "chatgpt-token", "base_url": _CODEX_BASE, "provider": "openai-codex"}

    def account(**_kw):
        if state.nous is None:
            return NousPortalAccountInfo(logged_in=False, source="none", fresh=False)
        return NousPortalAccountInfo(logged_in=True, source="jwt", fresh=True,
                                     paid_service_access={"paid": True, "free": False}.get(state.nous))

    def token():
        return NOUS_TOKEN if state.nous else None

    monkeypatch.setattr(tool_backend_helpers, "resolve_openai_audio_api_key_source",
                        lambda: (state.api_key, "OPENAI_API_KEY" if state.api_key else ""))
    monkeypatch.setattr(auth_codex, "resolve_codex_runtime_credentials", codex)
    monkeypatch.setattr(nous_account, "get_nous_portal_account_info", account)
    monkeypatch.setattr(nous_account, "local_nous_portal_account_info", account)
    monkeypatch.setattr(managed_tool_gateway, "read_nous_access_token", token)
    monkeypatch.setattr(managed_tool_gateway, "peek_nous_access_token", token)
    monkeypatch.setenv("TOOL_GATEWAY_DOMAIN", "gw.test")
    monkeypatch.delenv("OPENAI_LIVE_GATEWAY_URL", raising=False)
    monkeypatch.delenv("TOOL_GATEWAY_SCHEME", raising=False)
    monkeypatch.delenv("TOOL_GATEWAY_USER_TOKEN", raising=False)
    return state


def _use_config(monkeypatch, voice):
    for module in (live_engines, live, live_policy):
        monkeypatch.setattr(module, "voice_section", lambda: voice)


@pytest.fixture
def gateway(monkeypatch):
    """Answer the gateway like the real one; record every request (url, headers, body)."""
    seen: list[dict] = []
    refuse: dict[str, tuple[int, str]] = {}
    # Statuses the next close requests answer, in order (then 200); 0 = the network fails.
    close_answers: list[int] = []
    on_close: list = []

    def call(req, timeout=0):
        url = req.full_url
        seen.append({"url": url, "headers": {k.lower(): v for k, v in req.header_items()},
                     "body": json.loads(req.data) if req.data else None})
        for fragment, (status, body) in refuse.items():
            if fragment in url and status == 0:
                raise urllib.error.URLError(ConnectionRefusedError(111, "Connection refused"))
            if fragment in url:
                raise urllib.error.HTTPError(url, status, "Refused", {}, io.BytesIO(body.encode()))
        if "/realtime/calls" in url:
            return _SdpAnswer()
        if url.endswith("/close"):
            for hook in on_close:
                hook()
            status = close_answers.pop(0) if close_answers else 200
            if status == 0:
                raise urllib.error.URLError("gateway unreachable")
            if status == 202:
                return _Resp({"session": {"id": "olg_123"}, "usage": None}, status=202)
            if status != 200:
                raise urllib.error.HTTPError(url, status, "Close failed", {}, io.BytesIO(b'{"error": {"message": "x"}}'))
            return _Resp({"usage": {"seconds": 35, "active_seconds": 35, "paused_seconds": 0}})
        return _Resp({"session": {"id": "olg_123"}, "transport": {"type": "webrtc", "sdp": "v=0 answer"}})

    monkeypatch.setattr(live, "open_credentialed_url", call)
    monkeypatch.setattr("time.sleep", lambda _s: None)
    return type("Gateway", (), {"seen": seen, "refuse": refuse, "close_answers": close_answers,
                                "on_close": on_close})()


# What the call button starts, per profile: (voice_chat_mode, gpt_live.auth, ChatGPT sign-in,
# OpenAI key, Nous account) -> (mode, GPT-Live source). Under auto the user's own credentials go
# first and Nous last, so a Nous sign-in alone still makes the call live; an explicit pick wins.
_RESOLUTION = [
    # Fresh profile, nothing signed in: Voice Chat.
    (None, None, False, "", None, "chained", None),
    # Nous only (paid): the call button goes live on Nous.
    (None, None, False, "", "paid", "gpt-live", "Nous subscription"),
    ("auto", "auto", False, "", "paid", "gpt-live", "Nous subscription"),
    # Nous next to the user's own ChatGPT sign-in or key: their own credential first under auto.
    (None, None, True, "", "paid", "gpt-live", "ChatGPT subscription"),
    (None, None, False, "sk-env", "paid", "gpt-live", "OpenAI API key"),
    (None, None, True, "sk-env", "paid", "gpt-live", "ChatGPT subscription"),
    # The same profiles signed out of Nous keep today's order.
    (None, None, True, "sk-env", None, "gpt-live", "ChatGPT subscription"),
    (None, None, False, "sk-env", None, "gpt-live", "OpenAI API key"),
    # A free Nous account is not served live voice: Voice Chat (Nous STT/TTS).
    (None, None, False, "", "free", "chained", None),
    # Explicit picks are kept: the credential, the engine, or chained.
    (None, "api_key", True, "sk-env", "paid", "gpt-live", "OpenAI API key"),
    (None, "subscription", True, "sk-env", "paid", "gpt-live", "ChatGPT subscription"),
    (None, "subscription", False, "", "paid", "chained", None),
    ("chained", None, False, "", "paid", "chained", "Nous subscription"),
    ("gemini-live", None, False, "", "paid", "gemini-live", "Nous subscription"),
]


@pytest.mark.parametrize("mode, auth, signed_in, api_key, nous, expected_mode, source", _RESOLUTION)
def test_auto_runs_gpt_live_on_the_users_own_credential_first_and_on_nous_alone_too(
        creds, monkeypatch, mode, auth, signed_in, api_key, nous, expected_mode, source):
    creds.signed_in, creds.api_key, creds.nous = signed_in, api_key, nous
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "XAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    voice = {**({"voice_chat_mode": mode} if mode else {}), "gpt_live": {"auth": auth} if auth else {}}

    status = resolve_voice_live_status(voice)

    assert status["mode"] == expected_mode
    assert status["engines"]["gpt-live"]["source"] == source
    # Status reports the model the next call sends on that credential.
    assert status["engines"]["gpt-live"]["model"] == {
        "ChatGPT subscription": "gpt-live-1.1-codex", "Nous subscription": "gpt-live-1.2"}.get(source, "gpt-live-1.1")
    assert NOUS_TOKEN not in json.dumps(status)


@pytest.mark.parametrize("auth, nous, source", [("nous", "paid", "Nous subscription"), ("nous", None, None)])
def test_a_nous_pick_uses_nothing_else(creds, auth, nous, source):
    creds.signed_in, creds.api_key, creds.nous = True, "sk-env", nous
    status = live.gpt_live_status({"gpt_live": {"auth": auth}})

    assert (status["available"], status["source"]) == (source is not None, source)
    assert status["credentials"] == {"subscription": True, "api_key": True, "nous": nous == "paid"}
    assert NOUS_TOKEN not in json.dumps(status)


def test_a_nous_only_call_goes_to_the_gateway_with_the_nous_token(creds, gateway, monkeypatch):
    creds.nous = "paid"
    _use_config(monkeypatch, {"voice_chat_mode": "gpt-live", "gpt_live": {"voice": "marin"}})
    history = [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]}]

    result = create_live_session(LiveSessionRequest(engine="gpt-live", sdp="v=0 offer\r\n", history=history))

    [sent] = gateway.seen
    assert sent["url"] == f"{GATEWAY}/v1/live/sessions"
    assert sent["headers"]["authorization"] == f"Bearer {NOUS_TOKEN}"
    # The API's model and voice catalog (never the ChatGPT call's), client delegation, WebRTC.
    # Nous credits default to gpt-live-1.2 (an OpenAI key keeps gpt-live-1.1).
    assert sent["body"]["session"]["model"] == "gpt-live-1.2"
    assert sent["body"]["session"]["audio"] == {"output": {"voice": "marin"}}
    assert sent["body"]["session"]["delegation"] == {"type": "client"}
    assert sent["body"]["session"]["input"] == history
    assert sent["body"]["transport"] == {"type": "webrtc", "sdp": "v=0 offer\r\n"}
    assert result["transport"] == {"type": "webrtc", "sdp": "v=0 answer"}
    # The renderer gets the gateway's opaque id to release the session with on hang-up.
    assert result["release_id"] == "olg_123"
    assert NOUS_TOKEN not in json.dumps(result)


def test_a_gateway_answer_that_is_not_json_is_the_gateways_failure(creds, monkeypatch):
    """Regression for #180657: a 200 whose body is not JSON escaped as the decode error's
    ``ValueError``, which the route reads as the renderer's bad request (400). It is the vendor's
    failure, said as ``RuntimeError`` (502)."""
    creds.nous = "paid"
    _use_config(monkeypatch, {"voice_chat_mode": "gpt-live"})

    class _Unreadable(_Resp):
        def __init__(self):
            super().__init__({})
            self._raw = b"{bad"

    monkeypatch.setattr(live, "open_credentialed_url", lambda *a, **k: _Unreadable())

    with pytest.raises(RuntimeError, match=r"^GPT-Live sent a response that is not readable JSON"):
        create_live_session(LiveSessionRequest(engine="gpt-live", sdp="v=0 offer"))


def test_a_gateway_answer_without_a_session_object_comes_back_unreleased(creds, monkeypatch):
    """Regression for #180657: hang-up tracking read ``session["id"]`` off whatever came back, so
    ``{"session": "bad"}`` raised ``AttributeError`` (a 500) after the call was already opened and
    billed. The gateway's own reply is handed back, with nothing to release."""
    creds.nous = "paid"
    _use_config(monkeypatch, {"voice_chat_mode": "gpt-live"})
    monkeypatch.setattr(live, "open_credentialed_url", lambda *a, **k: _Resp({"session": "bad"}))
    tracked = dict(live._opened)

    result = create_live_session(LiveSessionRequest(engine="gpt-live", sdp="v=0 offer"))

    assert result["session"] == "bad"
    assert "release_id" not in result
    assert live._opened == tracked


def test_hanging_up_closes_the_session_on_the_gateway_once(creds, gateway, monkeypatch):
    creds.nous = "paid"
    _use_config(monkeypatch, {"voice_chat_mode": "gpt-live"})
    release_id = create_live_session(LiveSessionRequest(engine="gpt-live", sdp="v=0 offer"))["release_id"]

    released = release_live_session("gpt-live", release_id)
    again = release_live_session("gpt-live", release_id)

    closes = [r for r in gateway.seen if r["url"].endswith("/close")]
    assert [r["url"] for r in closes] == [f"{GATEWAY}/v1/live/sessions/olg_123/close"]
    assert closes[0]["headers"]["authorization"] == f"Bearer {NOUS_TOKEN}"
    assert released == {"outcome": "confirmed", "usage": {"seconds": 35, "active_seconds": 35, "paused_seconds": 0}}
    assert again == {"outcome": "unknown", "usage": None}


def test_release_never_reaches_the_gateway_for_a_session_it_did_not_open(creds, gateway):
    creds.nous = "paid"

    assert release_live_session("gpt-live", "olg_someone_else") == {"outcome": "unknown", "usage": None}
    assert release_live_session("gpt-live", "../../admin") == {"outcome": "unknown", "usage": None}
    assert gateway.seen == []


def test_another_profile_cannot_release_the_session(creds, gateway, monkeypatch, tmp_path):
    creds.nous = "paid"
    _use_config(monkeypatch, {"voice_chat_mode": "gpt-live"})
    monkeypatch.setattr(live, "get_hermes_home", lambda: tmp_path / "a")
    release_id = create_live_session(LiveSessionRequest(engine="gpt-live", sdp="v=0 offer"))["release_id"]

    monkeypatch.setattr(live, "get_hermes_home", lambda: tmp_path / "b")
    assert release_live_session("gpt-live", release_id) == {"outcome": "unknown", "usage": None}
    monkeypatch.setattr(live, "get_hermes_home", lambda: tmp_path / "a")
    assert release_live_session("gpt-live", release_id)["outcome"] == "confirmed"
    assert [r["url"] for r in gateway.seen if r["url"].endswith("/close")] == [
        f"{GATEWAY}/v1/live/sessions/olg_123/close"]


def test_a_call_on_the_users_own_key_has_nothing_to_release(creds, gateway, monkeypatch):
    creds.api_key, creds.nous = "sk-env", "paid"
    _use_config(monkeypatch, {"voice_chat_mode": "gpt-live", "gpt_live": {"auth": "api_key"}})

    result = create_live_session(LiveSessionRequest(engine="gpt-live", sdp="v=0 offer"))

    assert gateway.seen[0]["url"] == "https://api.openai.com/v1/live/sessions"
    assert gateway.seen[0]["headers"]["authorization"] == "Bearer sk-env"
    assert "release_id" not in result


@pytest.mark.parametrize("status, body, says", [
    (402, '{"error": {"message": "Insufficient credits"}}', "out of Nous credits"),
    (403, '{"error": {"message": "Live voice requires a paid plan"}}', "paid Nous subscription"),
    (429, '{"error": {"message": "Too many concurrent sessions"}}', "too many live calls"),
])
def test_gateway_refusals_say_why_in_the_users_words(creds, gateway, monkeypatch, status, body, says):
    creds.nous = "paid"
    _use_config(monkeypatch, {"voice_chat_mode": "gpt-live", "gpt_live": {"auth": "nous"}})
    gateway.refuse["/live/sessions"] = (status, body)

    with pytest.raises(RuntimeError) as err:
        create_live_session(LiveSessionRequest(engine="gpt-live", sdp="v=0 offer"))

    message = str(err.value)
    assert not isinstance(err.value, live_auth.KeyRejected)  # not "replace your OpenAI key"
    assert says in message
    assert str(status) in message and json.loads(body)["error"]["message"] in message
    assert NOUS_TOKEN not in message


# How the user's own credential fails: a rejected key, a spent allowance, a server error, or no
# answer at all (0: the connection is refused).
_OWN_FAILURES = [(401, "refused"), (429, "quota"), (500, "refused"), (503, "refused"), (0, "refused")]


def _fail(gateway, fragment, status):
    gateway.refuse[fragment] = (status, '{"error": {"message": "cannot take this call"}}')


@pytest.mark.parametrize("saved, chatgpt, api", [
    ("spruce", {"voice": "spruce"}, "cedar"),
    (" Spruce ", {"voice": "spruce"}, "cedar"),
    ("marin", None, "marin"),
    ("voice_abc123", None, {"id": "voice_abc123"}),
])
@pytest.mark.parametrize("auth, refused, routes", [
    ("subscription", [], ["chatgpt"]),
    ("api_key", [], ["key"]),
    ("nous", [], ["nous"]),
    ("auto", ["/realtime/calls"], ["chatgpt", "key"]),
    ("auto", ["/realtime/calls", "api.openai.com"], ["chatgpt", "key", "nous"]),
])
def test_each_route_is_sent_a_voice_it_has(creds, gateway, monkeypatch, saved, chatgpt, api, auth, refused, routes):
    creds.signed_in, creds.api_key, creds.nous = True, "sk-env", "paid"
    config = {"voice_chat_mode": "gpt-live", "gpt_live": {"auth": auth, "voice": saved}}
    _use_config(monkeypatch, config)
    for fragment in refused:
        _fail(gateway, fragment, 429)

    create_live_session(LiveSessionRequest(engine="gpt-live", sdp="v=0 offer"))

    # No audio block at all: ChatGPT's own default voice.
    sent = [request["body"]["session"].get("audio", {}).get("output") for request in gateway.seen]
    assert sent == [chatgpt if route == "chatgpt" else {"voice": api} for route in routes]
    status = resolve_voice_live_status()["engines"]["gpt-live"]["voice"]
    first = (chatgpt or {"voice": ""})["voice"] if routes[0] == "chatgpt" else api
    assert status == (first["id"] if isinstance(first, dict) else first)
    assert config["gpt_live"]["voice"] == saved


@pytest.mark.parametrize("status, reason", _OWN_FAILURES)
def test_auto_moves_a_call_the_users_key_cannot_take_to_nous(creds, gateway, monkeypatch, status, reason):
    creds.api_key, creds.nous = "sk-env", "paid"
    _use_config(monkeypatch, {"voice_chat_mode": "auto"})
    _fail(gateway, "api.openai.com", status)

    result = create_live_session(LiveSessionRequest(engine="gpt-live", sdp="v=0 offer"))

    assert [r["url"] for r in gateway.seen] == ["https://api.openai.com/v1/live/sessions", f"{GATEWAY}/v1/live/sessions"]
    # Each attempt sends its own credential's default model: the key's, then Nous's.
    assert [r["body"]["session"]["model"] for r in gateway.seen] == ["gpt-live-1.1", "gpt-live-1.2"]
    fallback = result["auth_fallback"]
    assert (fallback["from"], fallback["to"], fallback["reason"], fallback["status"]) == (
        "api_key", "nous", reason, status or None)
    assert fallback["detail"] and NOUS_TOKEN not in json.dumps(result)
    assert result["release_id"] == "olg_123"


@pytest.mark.parametrize("status, reason", [(403, "refused"), (429, "quota"), (502, "refused"), (0, "refused")])
def test_auto_moves_a_chatgpt_plan_that_cannot_take_the_call_to_the_key_then_nous(creds, gateway, monkeypatch,
                                                                                  status, reason):
    creds.signed_in, creds.nous = True, "paid"
    _use_config(monkeypatch, {"voice_chat_mode": "auto"})
    _fail(gateway, "/realtime/calls", status)

    to_nous = create_live_session(LiveSessionRequest(engine="gpt-live", sdp="v=0 offer"))

    assert [r["url"].split("?")[0] for r in gateway.seen] == [f"{_CODEX_BASE}/realtime/calls",
                                                               f"{GATEWAY}/v1/live/sessions"]
    assert {k: to_nous["auth_fallback"][k] for k in ("from", "to", "reason")} == {
        "from": "subscription", "to": "nous", "reason": reason}

    # With a key as well, the key takes the call before Nous.
    creds.api_key = "sk-env"
    gateway.seen.clear()
    to_key = create_live_session(LiveSessionRequest(engine="gpt-live", sdp="v=0 offer"))

    assert [r["url"].split("?")[0] for r in gateway.seen] == [f"{_CODEX_BASE}/realtime/calls",
                                                               "https://api.openai.com/v1/live/sessions"]
    assert {k: to_key["auth_fallback"][k] for k in ("from", "to")} == {"from": "subscription", "to": "api_key"}


def test_expected_auth_api_key_refusal_never_retries_on_subscription_or_nous(creds, gateway, monkeypatch):
    creds.signed_in, creds.api_key, creds.nous = True, "sk-env", "paid"
    _use_config(monkeypatch, {"gpt_live": {"auth": "api_key"}})
    _fail(gateway, "api.openai.com", 503)

    with pytest.raises(RuntimeError, match="503"):
        create_live_session(LiveSessionRequest(engine="gpt-live", sdp="v=0 offer", expected_auth="api_key"))

    assert [r["url"] for r in gateway.seen] == ["https://api.openai.com/v1/live/sessions"]


def test_auto_reaches_nous_when_both_the_plan_and_the_key_fail(creds, gateway, monkeypatch):
    creds.signed_in, creds.api_key, creds.nous = True, "sk-env", "paid"
    _use_config(monkeypatch, {"voice_chat_mode": "auto"})
    _fail(gateway, "/realtime/calls", 429)
    _fail(gateway, "api.openai.com", 401)

    result = create_live_session(LiveSessionRequest(engine="gpt-live", sdp="v=0 offer"))

    assert [r["url"].split("?")[0] for r in gateway.seen] == [
        f"{_CODEX_BASE}/realtime/calls", "https://api.openai.com/v1/live/sessions", f"{GATEWAY}/v1/live/sessions"]
    assert {k: result["auth_fallback"][k] for k in ("from", "to")} == {"from": "api_key", "to": "nous"}


@pytest.mark.parametrize("auth, fragment, status", [
    ("api_key", "api.openai.com", 401), ("api_key", "api.openai.com", 503), ("api_key", "api.openai.com", 0),
    ("subscription", "/realtime/calls", 429), ("subscription", "/realtime/calls", 500)])
def test_an_explicit_pick_never_moves_to_nous(creds, gateway, monkeypatch, auth, fragment, status):
    creds.signed_in, creds.api_key, creds.nous = True, "sk-env", "paid"
    _use_config(monkeypatch, {"voice_chat_mode": "gpt-live", "gpt_live": {"auth": auth}})
    _fail(gateway, fragment, status)

    with pytest.raises(RuntimeError):
        create_live_session(LiveSessionRequest(engine="gpt-live", sdp="v=0 offer"))

    assert len(gateway.seen) == 1 and fragment in gateway.seen[0]["url"]


# A Nous route that cannot take the call: a refused (expired) login, no credits, no paid access, a
# missing route, a server error, or no answer at all (0: the connection is refused).
_BROKEN_NOUS = [401, 402, 403, 404, 500, 503, 0]


@pytest.mark.parametrize("status", _BROKEN_NOUS)
def test_nous_is_the_last_credential_under_auto_so_its_failure_is_the_error(creds, gateway, monkeypatch, status):
    creds.api_key, creds.nous = "sk-env", "paid"
    _use_config(monkeypatch, {"voice_chat_mode": "auto"})
    _fail(gateway, "api.openai.com", 500)
    _fail(gateway, "/api/passthrough/openai-live/", status)

    with pytest.raises(RuntimeError) as err:
        create_live_session(LiveSessionRequest(engine="gpt-live", sdp="v=0 offer"))

    assert [r["url"] for r in gateway.seen] == ["https://api.openai.com/v1/live/sessions", f"{GATEWAY}/v1/live/sessions"]
    assert str(err.value).startswith("GPT-Live: ") and NOUS_TOKEN not in str(err.value)


@pytest.mark.parametrize("status", _BROKEN_NOUS)
def test_an_explicit_nous_pick_stays_on_nous_and_fails_with_a_readable_error(creds, gateway, monkeypatch, status):
    """``auth: nous`` never moves billing to the user's key; a dead route or no connection is a
    readable live-session error, never a raw ``URLError``."""
    creds.signed_in, creds.api_key, creds.nous = True, "sk-env", "paid"
    _use_config(monkeypatch, {"voice_chat_mode": "gpt-live", "gpt_live": {"auth": "nous"}})
    _fail(gateway, "/api/passthrough/openai-live/", status)

    with pytest.raises(RuntimeError) as err:
        create_live_session(LiveSessionRequest(engine="gpt-live", sdp="v=0 offer"))

    assert [r["url"] for r in gateway.seen] == [f"{GATEWAY}/v1/live/sessions"]
    assert str(err.value).startswith("GPT-Live: ") and NOUS_TOKEN not in str(err.value)


def test_a_nous_only_user_whose_gateway_is_unreachable_reads_a_live_session_error(creds, gateway, monkeypatch):
    creds.nous = "paid"
    _use_config(monkeypatch, {"voice_chat_mode": "auto"})
    gateway.refuse["/api/passthrough/openai-live/"] = (0, "")

    with pytest.raises(RuntimeError) as err:
        create_live_session(LiveSessionRequest(engine="gpt-live", sdp="v=0 offer"))

    assert not isinstance(err.value, OSError)
    assert "could not reach the Nous tool gateway" in str(err.value)


@pytest.mark.parametrize("nous", ["unknown", "free"])
def test_a_call_on_the_users_key_says_nothing_about_a_nous_login_it_never_needed(creds, gateway, monkeypatch, nous):
    """Nous comes after the key, so a Nous login that is unchecked or unpaid moved no billing."""
    creds.api_key, creds.nous = "sk-env", nous
    _use_config(monkeypatch, {"voice_chat_mode": "auto"})

    result = create_live_session(LiveSessionRequest(engine="gpt-live", sdp="v=0 offer"))

    assert [r["url"].split("?")[0] for r in gateway.seen] == ["https://api.openai.com/v1/live/sessions"]
    assert "auth_fallback" not in result


def test_status_never_refreshes_the_nous_login(creds, monkeypatch):
    """Opening voice settings must not refresh (and rewrite) the Nous login: status reads the
    cached account and peeks at the token."""
    creds.nous = "paid"

    def refreshing(**_kw):
        raise AssertionError("status must not take the refreshing account path")

    monkeypatch.setattr(nous_account, "get_nous_portal_account_info", refreshing)
    monkeypatch.setattr(nous_account, "stored_token_account_info", refreshing)
    monkeypatch.setattr(managed_tool_gateway, "read_nous_access_token", refreshing)

    status = live.gpt_live_status({"gpt_live": {}})

    assert (status["available"], status["source"], status["credentials"]["nous"]) == (True, "Nous subscription", True)



def _closes(gateway):
    return [r for r in gateway.seen if r["url"].endswith("/close")]


def _open_nous_call(creds, monkeypatch):
    creds.nous = "paid"
    _use_config(monkeypatch, {"voice_chat_mode": "gpt-live"})
    return create_live_session(LiveSessionRequest(engine="gpt-live", sdp="v=0 offer"))["release_id"]


def test_a_gateway_202_is_a_hand_off_not_a_confirmed_close(creds, gateway, monkeypatch):
    """202: the gateway has not heard OpenAI confirm the stop yet and settles the session itself.
    The client stops tracking it and reports no usage, and never calls it confirmed."""
    release_id = _open_nous_call(creds, monkeypatch)
    gateway.close_answers.append(202)

    assert release_live_session("gpt-live", release_id) == {"outcome": "handed_off", "usage": None}
    assert release_live_session("gpt-live", release_id) == {"outcome": "unknown", "usage": None}
    assert len(_closes(gateway)) == 1


@pytest.mark.parametrize("answer", [404, 503, 0])
def test_one_best_effort_close_a_miss_is_unconfirmed_and_never_retried(creds, gateway, monkeypatch, answer):
    """One close at hang-up: a 404 (unknown id, or another account's) is unconfirmed, not settled,
    and neither it nor a 5xx or a network failure is retried (the gateway's sweep settles it)."""
    release_id = _open_nous_call(creds, monkeypatch)
    gateway.close_answers.append(answer)

    assert release_live_session("gpt-live", release_id) == {"outcome": "unconfirmed", "usage": None}
    assert release_live_session("gpt-live", release_id) == {"outcome": "unknown", "usage": None}
    assert len(_closes(gateway)) == 1


def test_the_close_uses_the_nous_account_that_opened_the_call(creds, gateway, monkeypatch):
    """Switching Nous accounts mid-call must not close with the new account's token (the gateway
    answers 404 for another account's session): the close holds the opening account's token."""
    release_id = _open_nous_call(creds, monkeypatch)
    monkeypatch.setattr(managed_tool_gateway, "read_nous_access_token", lambda: "other-account-token")
    monkeypatch.setattr(managed_tool_gateway, "peek_nous_access_token", lambda: "other-account-token")

    assert release_live_session("gpt-live", release_id)["outcome"] == "confirmed"
    assert _closes(gateway)[0]["headers"]["authorization"] == f"Bearer {NOUS_TOKEN}"


def _expired_refreshable_login(monkeypatch, *, paid=True, refresh_token="rt-1"):
    import base64
    import time as _time

    def part(payload):
        return base64.urlsafe_b64encode(json.dumps(payload).encode()).decode().rstrip("=")

    token = f"{part({'alg': 'none'})}.{part({'sub': 'u1', 'paid_access': paid, 'exp': int(_time.time()) - 600})}.sig"
    state = {"access_token": token, "expires_at": "2020-01-01T00:00:00+00:00", "portal_base_url": "https://portal.test",
             **({"refresh_token": refresh_token} if refresh_token else {})}
    monkeypatch.setattr("hermes_cli.auth.get_provider_auth_state", lambda _provider: state)
    monkeypatch.setattr(nous_account, "local_nous_portal_account_info", _LOCAL_ACCOUNT)
    nous_account.reset_nous_portal_account_info_cache()


def test_status_reports_an_expired_but_refreshable_nous_login_without_refreshing_it(creds, monkeypatch):
    """Cold cache, an expired access token and a refresh token: GPT-Live is startable (the call
    refreshes the login), and status says the login will refresh; status itself never refreshes."""
    creds.nous = "paid"
    _expired_refreshable_login(monkeypatch)

    def forbidden(**_kw):
        raise AssertionError("status must not refresh or fetch")

    monkeypatch.setattr(nous_account, "get_nous_portal_account_info", forbidden)
    monkeypatch.setattr(managed_tool_gateway, "read_nous_access_token", forbidden)

    status = live.gpt_live_status({"gpt_live": {}})

    assert (status["available"], status["source"]) == (True, "Nous subscription")
    assert status["credentials"]["nous"] is True
    assert status["nous_login"] == "refresh"


@pytest.mark.parametrize("paid, refresh_token", [(False, "rt-1"), (True, "")])
def test_an_expired_login_that_cannot_run_live_voice_is_not_offered(creds, monkeypatch, paid, refresh_token):
    creds.nous = "paid"
    _expired_refreshable_login(monkeypatch, paid=paid, refresh_token=refresh_token)

    status = live.gpt_live_status({"gpt_live": {}})

    assert status["credentials"]["nous"] is False and status["available"] is False


def test_a_chosen_call_on_a_refreshed_login_without_paid_access_says_so(creds, gateway, monkeypatch):
    """The start resolves the login for real; when the refreshed account has no paid access the
    user reads that reason, not a generic "needs a credential"."""
    creds.nous = "free"  # what the refreshed account says
    _use_config(monkeypatch, {"voice_chat_mode": "gpt-live", "gpt_live": {"auth": "nous"}})

    with pytest.raises(RuntimeError) as err:
        create_live_session(LiveSessionRequest(engine="gpt-live", sdp="v=0 offer"))

    assert not isinstance(err.value, live_policy.MissingLiveCredential)
    assert "paid Nous subscription" in str(err.value)
    assert gateway.seen == []


@pytest.mark.parametrize("expires_in, paid, refresh_token, ready", [
    (3600, True, "rt-1", True),     # a valid paid login
    (-600, True, "rt-1", True),     # expired, the next request refreshes it
    (-600, True, "", False),        # expired with nothing to refresh it
    (3600, False, "rt-1", False),   # signed in without paid access
    (None, None, None, False),      # signed out
])
def test_one_login_reads_the_same_for_managed_stt_and_gpt_live(creds, monkeypatch, expires_in, paid,
                                                               refresh_token, ready):
    """Managed speech-to-text and GPT-Live on Nous read one passive check, so a login can never be
    ready for one and not the other (and neither read refreshes it or calls the portal)."""
    import base64
    import time as _time

    from speech.transcription import transcriber

    def part(payload):
        return base64.urlsafe_b64encode(json.dumps(payload).encode()).decode().rstrip("=")

    state = {}
    if expires_in is not None:
        exp = int(_time.time()) + expires_in
        state = {"access_token": f"{part({'alg': 'none'})}.{part({'sub': 'u1', 'paid_access': paid, 'exp': exp})}.sig",
                 "expires_at": _time.strftime("%Y-%m-%dT%H:%M:%S+00:00", _time.gmtime(exp)),
                 "portal_base_url": "https://portal.test", **({"refresh_token": refresh_token} if refresh_token else {})}

    def offline(*_a, **_kw):
        raise RuntimeError("the portal is unreachable")

    monkeypatch.setattr("hermes_cli.auth.get_provider_auth_state", lambda _provider: state)
    monkeypatch.setattr("hermes_cli.auth.resolve_nous_access_token", offline)
    monkeypatch.setattr(nous_account, "_fetch_nous_account_info", offline)
    monkeypatch.setattr(nous_account, "get_nous_portal_account_info", _GET_ACCOUNT)
    monkeypatch.setattr(nous_account, "local_nous_portal_account_info", _LOCAL_ACCOUNT)
    monkeypatch.setattr(managed_tool_gateway, "peek_nous_access_token", lambda: state.get("access_token"))
    nous_account.reset_nous_portal_account_info_cache()

    stt = transcriber._nous_stt_ready()
    gpt_live = live.gpt_live_status({"gpt_live": {"auth": "nous"}})["credentials"]["nous"]

    assert (stt, gpt_live) == (ready, ready)

def test_an_expired_free_pool_login_keeps_managed_stt_but_not_gpt_live(creds, monkeypatch):
    """An expired login is judged against the requested route's coverage: a free-pool account whose
    pool covers ``openai-audio`` stays ready for managed speech-to-text (the next request refreshes
    it), while GPT-Live, which the pool does not cover, stays unavailable. Neither read refreshes."""
    import base64
    import time as _time

    from speech.transcription import transcriber

    def part(payload):
        return base64.urlsafe_b64encode(json.dumps(payload).encode()).decode().rstrip("=")

    claims = {"sub": "u1", "paid_access": False, "exp": int(_time.time()) - 600,
              "tool_access": {"enabled": True, "coverage": {"openai-audio": True}}}
    state = {"access_token": f"{part({'alg': 'none'})}.{part(claims)}.sig", "refresh_token": "rt-1",
             "expires_at": "2020-01-01T00:00:00+00:00", "portal_base_url": "https://portal.test"}

    def offline(*_a, **_kw):
        raise AssertionError("a readiness read must not refresh or fetch")

    monkeypatch.setattr("hermes_cli.auth.get_provider_auth_state", lambda _provider: state)
    monkeypatch.setattr("hermes_cli.auth.resolve_nous_access_token", offline)
    monkeypatch.setattr(nous_account, "_fetch_nous_account_info", offline)
    monkeypatch.setattr(nous_account, "get_nous_portal_account_info", _GET_ACCOUNT)
    monkeypatch.setattr(nous_account, "local_nous_portal_account_info", _LOCAL_ACCOUNT)
    monkeypatch.setattr(managed_tool_gateway, "peek_nous_access_token", lambda: state["access_token"])
    nous_account.reset_nous_portal_account_info_cache()

    assert transcriber._nous_stt_ready() is True
    assert live.gpt_live_status({"gpt_live": {"auth": "nous"}})["credentials"]["nous"] is False


def test_a_session_start_fits_every_fallback_inside_one_budget_below_desktops_wait(creds, monkeypatch):
    """Auto moves on after a timed-out credential, but the whole start shares one budget below
    Desktop's 45 s wait: each attempt gets what is left (capped per attempt), and once too little is
    left the call stops with the structured error instead of trying Nous after Desktop gave up."""
    from types import SimpleNamespace

    creds.signed_in, creds.api_key, creds.nous = True, "sk-env", "paid"
    _use_config(monkeypatch, {"voice_chat_mode": "gpt-live", "gpt_live": {"auth": "auto"}})
    now = [1000.0]
    tried: list[tuple[str, float]] = []

    def times_out(req, timeout=0):
        where = "chatgpt" if "chatgpt.com" in req.full_url else "nous" if "gw.test" in req.full_url else "key"
        tried.append((where, timeout))
        now[0] += timeout
        raise urllib.error.URLError(TimeoutError("timed out"))

    monkeypatch.setattr(live_auth, "time", SimpleNamespace(monotonic=lambda: now[0]))
    monkeypatch.setattr(live, "open_credentialed_url", times_out)

    with pytest.raises(RuntimeError) as err:
        create_live_session(LiveSessionRequest(engine="gpt-live", sdp="v=0 offer"))

    assert tried == [("chatgpt", live.SESSION_REQUEST_TIMEOUT_S),
                     ("key", live_auth.STARTUP_BUDGET_S - live.SESSION_REQUEST_TIMEOUT_S)]
    assert sum(timeout for _where, timeout in tried) <= live_auth.STARTUP_BUDGET_S < 45
    assert str(err.value).startswith("GPT-Live: could not reach OpenAI")


@pytest.mark.parametrize("now_signed_in_as, closes_with", [
    ("same account, refreshed", "refreshed"),  # the opening token expired during the call
    ("another account", "opening"),            # pinned to the opening account
    ("an opaque token", "opening"),            # nothing names its account
])
def test_a_long_call_closes_with_a_fresh_token_for_the_account_that_opened_it(creds, gateway, monkeypatch,
                                                                              now_signed_in_as, closes_with):
    """A call can outlive its opening token: the close uses the current login's token when it is
    the same Nous account (user + org, which a refresh keeps), else the opening token."""
    import base64

    def jwt(sub, jti):
        def part(payload):
            return base64.urlsafe_b64encode(json.dumps(payload).encode()).decode().rstrip("=")

        return f"{part({'alg': 'none'})}.{part({'sub': sub, 'org_id': 'org_a', 'jti': jti})}.sig"

    opening = jwt("user_a", "t1")
    current = {"same account, refreshed": jwt("user_a", "t2"), "another account": jwt("user_b", "t3"),
               "an opaque token": "opaque-token"}[now_signed_in_as]
    monkeypatch.setattr(managed_tool_gateway, "read_nous_access_token", lambda: opening)
    release_id = _open_nous_call(creds, monkeypatch)
    monkeypatch.setattr(managed_tool_gateway, "read_nous_access_token", lambda: current)

    assert release_live_session("gpt-live", release_id)["outcome"] == "confirmed"
    expected = current if closes_with == "refreshed" else opening
    assert _closes(gateway)[0]["headers"]["authorization"] == f"Bearer {expected}"
