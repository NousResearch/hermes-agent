"""Live voice engine family: ``auto`` resolution, the shared delegation policy reaching every
vendor payload, and the ``voice.greeting`` gate.

Each engine is exercised through ``create_live_session`` with the vendor HTTP call captured, so
the assertions are on what would actually be sent to OpenAI / xAI / Google.
"""

from __future__ import annotations

import json

import pytest

from speech.voice import gemini_live, grok_live, live, live_engines
from speech.voice.live_engines import LiveSessionRequest, create_live_session, resolve_voice_live_status
from speech.voice.live_policy import DEFAULT_GREETING, LIVE_PERSONA, MissingLiveCredential

_KEYS = {"gpt-live": "sk-openai-test", "grok-live": "xai-test-key", "gemini-live": "AIza" + "x" * 30}
_HANDOFF_TOOLS = ["ask_hermes", "steer_hermes", "cancel_hermes"]


class _Resp:
    def __init__(self, payload):
        self._raw = json.dumps(payload).encode()

    def read(self, *_a):
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


@pytest.fixture
def keys(monkeypatch):
    """Which engines have a credential; each test sets ``keys.available``."""
    state = type("Keys", (), {"available": set()})()

    def key_for(mode):
        return _KEYS[mode] if mode in state.available else ""

    monkeypatch.setattr(live, "_resolve_credentials", lambda _s, **_kw: live.LiveCredential(
        key_for("gpt-live"), "https://openai.test/v1", live.SOURCE_API_KEY if key_for("gpt-live") else None))
    monkeypatch.setattr(grok_live, "_credentials",
                        lambda _s: [(key_for("grok-live"), "https://xai.test/v1", "api_key")] if key_for("grok-live") else [])
    monkeypatch.setattr(gemini_live, "resolve_gemini_live_api_key",
                        lambda _s=None: (key_for("gemini-live"), "GEMINI_API_KEY"))
    return state


@pytest.fixture
def vendor(monkeypatch):
    """Capture every vendor request body; answer each with that vendor's success shape."""
    sent: dict[str, dict] = {}

    def openai(req, timeout=0):
        sent["gpt-live"] = json.loads(req.data)
        return _Resp({"session": {"id": "live_1"}, "transport": {"type": "webrtc", "sdp": "answer"}})

    def xai(req, timeout=0):
        sent["grok-live"] = json.loads(req.data)
        return _Resp({"value": "ephemeral-xai", "expires_at": 1})

    def google(req, timeout=0):
        sent["gemini-live"] = json.loads(req.data)
        return _Resp({"name": "auth_tokens/ephemeral-google"})

    monkeypatch.setattr(live, "open_credentialed_url", openai)
    monkeypatch.setattr(grok_live, "open_credentialed_url", xai)
    monkeypatch.setattr(gemini_live, "open_credentialed_url", google)
    return sent


def _use_config(monkeypatch, voice):
    monkeypatch.setattr(live_engines, "voice_section", lambda: voice)
    monkeypatch.setattr(live, "voice_section", lambda: voice)
    monkeypatch.setattr(gemini_live, "voice_section", lambda: voice)
    monkeypatch.setattr(grok_live, "voice_section", lambda: voice)


@pytest.mark.parametrize("available, expected", [
    ({"gpt-live", "grok-live", "gemini-live"}, "gpt-live"),
    ({"grok-live", "gemini-live"}, "grok-live"),
    ({"gemini-live"}, "gemini-live"),
    (set(), "chained"),
])
def test_auto_mounts_the_first_engine_with_a_key(keys, available, expected):
    keys.available = available
    status = resolve_voice_live_status({"voice_chat_mode": "auto"})
    assert status["selected"] == "auto"
    assert status["mode"] == expected
    assert status["available"] is bool(available)
    assert {mode: row["available"] for mode, row in status["engines"].items()} == {
        mode: mode in available for mode in ("gpt-live", "grok-live", "gemini-live")}
    assert not any(key in json.dumps(status) for key in _KEYS.values())


def test_an_explicit_engine_is_kept_even_without_its_key(keys):
    """The renderer falls back to chained with a notice; the backend never silently re-picks."""
    keys.available = {"gemini-live"}
    status = resolve_voice_live_status({"voice_chat_mode": "gpt-live"})
    assert (status["mode"], status["available"]) == ("gpt-live", False)
    assert "OpenAI" in status["reason"]


@pytest.mark.parametrize("raw, expected", [
    (None, "auto"), ("", "auto"), ("Grok", "grok-live"), ("gemini_live", "gemini-live"),
    ("GPT-Live", "gpt-live"), ("chained", "chained"), ("loud", "chained"),
])
def test_mode_spellings(raw, expected):
    assert live_engines.voice_chat_mode({"voice_chat_mode": raw}) == expected


@pytest.mark.parametrize("engine", ["gpt-live", "grok-live", "gemini-live"])
def test_every_engine_sends_the_shared_delegation_policy(keys, vendor, monkeypatch, engine):
    """The "answer simple things yourself, delegate real work" policy is in the instructions each
    vendor receives, and the function-calling engines declare the same hand-off tools."""
    keys.available = {engine}
    _use_config(monkeypatch, {"voice_chat_mode": engine})
    history = [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "earlier words"}]}]

    result = create_live_session(LiveSessionRequest(engine=engine, sdp="v=0 offer\r\n", history=history))

    body = vendor[engine]
    instructions, tools = {
        "gpt-live": lambda: (body["session"]["instructions"], None),
        "grok-live": lambda: (result["session_update"]["session"]["instructions"],
                              [t["name"] for t in result["session_update"]["session"]["tools"]]),
        "gemini-live": lambda: (body["bidiGenerateContentSetup"]["systemInstruction"]["parts"][0]["text"],
                                [d["name"] for d in body["bidiGenerateContentSetup"]["tools"][0]["functionDeclarations"]]),
    }[engine]()
    assert LIVE_PERSONA in instructions
    assert tools in (None, _HANDOFF_TOOLS)
    assert result["engine"] == engine
    assert _KEYS[engine] not in json.dumps(result)


@pytest.mark.parametrize("engine", ["gpt-live", "grok-live", "gemini-live"])
def test_every_engine_stays_conversational_while_hermes_works(keys, vendor, monkeypatch, engine):
    """Grok Bot / ChatGPT voice parity: a hand-off is acknowledged by restating the task, the voice
    keeps answering side questions and status asks (from Hermes' progress notes, never invented),
    and steer/cancel are confirmed out loud. A "stay silent until the result" rule must not ship."""
    keys.available = {engine}
    _use_config(monkeypatch, {"voice_chat_mode": engine})

    result = create_live_session(LiveSessionRequest(engine=engine, sdp="v=0 offer\r\n"))

    body = vendor[engine]
    sent = {
        "gpt-live": lambda: body["session"]["instructions"],
        "grok-live": lambda: result["session_update"]["session"]["instructions"],
        "gemini-live": lambda: body["bidiGenerateContentSetup"]["systemInstruction"]["parts"][0]["text"],
    }[engine]().lower()
    assert "restates it" in sent and "never go silent" in sent
    assert "side questions" in sent and "do not stop, replace or re-send the running task" in sent
    assert "how it is going" in sent and "status note" in sent and "never guess a result" in sent
    assert "going with emmer and rye" in sent and "cancelled." in sent
    assert "stay silent until the result" not in sent


@pytest.mark.parametrize("engine", ["gpt-live", "grok-live", "gemini-live"])
def test_every_engine_speaks_as_one_assistant_and_never_reports_unfinished_work_as_done(
        keys, vendor, monkeypatch, engine):
    """Live runs: Grok said "Steered it to draft the invite" and "Hermes corrected it", and
    "Done, throttle is now part of the table" from a progress note. Every engine is told to speak
    of the work in the first person without naming the mechanics, that a status note is never a
    result, and that a finished task is reported as done."""
    keys.available = {engine}
    _use_config(monkeypatch, {"voice_chat_mode": engine})

    result = create_live_session(LiveSessionRequest(engine=engine, sdp="v=0 offer\r\n"))

    body = vendor[engine]
    sent = {
        "gpt-live": lambda: body["session"]["instructions"],
        "grok-live": lambda: result["session_update"]["session"]["instructions"],
        "gemini-live": lambda: body["bidiGenerateContentSetup"]["systemInstruction"]["parts"][0]["text"],
    }[engine]().lower()
    assert "one assistant" in sent and "first person" in sent
    assert "steered it" in sent and "never describe the mechanics" in sent
    assert "a status note is never a result" in sent and "that's done" in sent


@pytest.mark.parametrize("engine, voice", [("gpt-live", "cedar"), ("grok-live", "ara"), ("gemini-live", "Kore")])
def test_stock_config_dials_each_engine_with_its_default_voice(keys, vendor, monkeypatch, engine, voice):
    from hermes_cli.config_defaults_voice import VOICE_DEFAULTS

    keys.available = {engine}
    _use_config(monkeypatch, {**VOICE_DEFAULTS, "voice_chat_mode": engine})

    result = create_live_session(LiveSessionRequest(engine=engine, sdp="v=0 offer\r\n"))

    body = vendor[engine]
    sent = {
        "gpt-live": lambda: body["session"]["audio"]["output"]["voice"],
        "grok-live": lambda: result["session_update"]["session"]["voice"],
        "gemini-live": lambda: body["bidiGenerateContentSetup"]["generationConfig"]["speechConfig"]
        ["voiceConfig"]["prebuiltVoiceConfig"]["voiceName"],
    }[engine]()
    assert sent == voice


@pytest.mark.parametrize("engine", ["gpt-live", "grok-live", "gemini-live"])
def test_voice_instructions_reach_every_engine(keys, vendor, monkeypatch, engine):
    """``voice.instructions`` is the user's words for every voice conversation, so each live engine's
    persona carries them, ahead of that engine's own ``instructions``."""
    keys.available = {engine}
    section = engine.replace("-", "_")
    _use_config(monkeypatch, {"voice_chat_mode": engine, "instructions": "Always reply in Indonesian.",
                              section: {"instructions": "Speak slowly."}})

    result = create_live_session(LiveSessionRequest(engine=engine, sdp="v=0 offer\r\n", history=[]))

    body = vendor[engine]
    instructions = {
        "gpt-live": lambda: body["session"]["instructions"],
        "grok-live": lambda: result["session_update"]["session"]["instructions"],
        "gemini-live": lambda: body["bidiGenerateContentSetup"]["systemInstruction"]["parts"][0]["text"],
    }[engine]()
    assert instructions.index("Always reply in Indonesian.") < instructions.index("Speak slowly.")


def test_grok_mint_is_short_lived_and_the_socket_url_carries_the_model(keys, vendor, monkeypatch):
    keys.available = {"grok-live"}
    _use_config(monkeypatch, {"grok_live": {"model": "grok-voice-x", "voice": "rex"}})
    result = create_live_session(LiveSessionRequest(engine="grok-live"))
    assert vendor["grok-live"] == {"expires_after": {"seconds": grok_live.CLIENT_SECRET_SECONDS}}
    assert result["token"] == "ephemeral-xai"
    assert result["url"] == "wss://xai.test/v1/realtime?model=grok-voice-x"
    assert result["session_update"]["session"]["voice"] == "rex"


def test_grok_waits_out_a_comma_pause_before_answering(keys, vendor, monkeypatch):
    # Rig: "Go to the Hermes Agent repo on GitHub, find ..." has a 0.53-0.68 s comma pause, and
    # xAI's 200 ms server-VAD default answered into it ("I'll head to the."). A turn may not end in
    # under 650 ms of silence, nor wait past 1 s (every reply's latency pays it).
    keys.available = {"grok-live"}
    _use_config(monkeypatch, {})
    vad = create_live_session(LiveSessionRequest(engine="grok-live"))["session_update"]["session"]["turn_detection"]
    assert vad["type"] == "server_vad"
    assert 650 <= vad["silence_duration_ms"] <= 1_000


@pytest.mark.parametrize("configured, expected", [(None, DEFAULT_GREETING), (True, DEFAULT_GREETING),
                                                   (False, ""), ("false", "")])
@pytest.mark.parametrize("engine", ["gpt-live", "grok-live", "gemini-live"])
def test_greeting_gate_rides_back_to_the_renderer_only(keys, vendor, monkeypatch, engine, configured, expected):
    keys.available = {engine}
    voice = {} if configured is None else {"greeting": configured}
    _use_config(monkeypatch, voice)

    result = create_live_session(LiveSessionRequest(engine=engine, sdp="v=0 offer\r\n"))

    assert result["greeting"] == expected
    assert DEFAULT_GREETING not in json.dumps(vendor[engine])
    assert resolve_voice_live_status(voice)["greeting"] is bool(expected)


def test_missing_credential_refuses_before_any_network(keys, monkeypatch):
    keys.available = set()
    _use_config(monkeypatch, {})
    monkeypatch.setattr(grok_live, "open_credentialed_url", lambda *a, **k: pytest.fail("must not call xAI"))
    with pytest.raises(MissingLiveCredential):
        create_live_session(LiveSessionRequest(engine="grok-live"))


def test_unknown_engine_is_a_bad_request():
    with pytest.raises(ValueError):
        create_live_session(LiveSessionRequest(engine="carrier-pigeon"))


def _jwt(claims):
    import base64
    body = base64.urlsafe_b64encode(json.dumps(claims).encode()).decode().rstrip("=")
    return f"e30.{body}.sig"


_SIGN_IN = _jwt({"https://api.openai.com/auth": {"chatgpt_account_id": "acct-live-test"}})
_CODEX_BASE = "https://chatgpt.com/backend-api/codex"


@pytest.fixture
def openai_creds(monkeypatch):
    """Which GPT-Live credentials the profile holds: an OpenAI API key and/or the ChatGPT sign-in."""
    from hermes_cli import auth_codex
    from hermes_cli.auth_constants import AuthError
    from tools import tool_backend_helpers

    state = type("Creds", (), {"api_key": "", "signed_in": False})()

    def codex(**_kw):
        if not state.signed_in:
            raise AuthError("No Codex credentials stored", provider="openai-codex", code="codex_auth_missing")
        return {"api_key": _SIGN_IN, "base_url": _CODEX_BASE, "provider": "openai-codex"}

    monkeypatch.setattr(tool_backend_helpers, "resolve_openai_audio_api_key", lambda: state.api_key)
    monkeypatch.setattr(auth_codex, "resolve_codex_runtime_credentials", codex)
    return state


@pytest.mark.parametrize("inline, api_key, signed_in, source", [
    ("sk-inline", "sk-env", True, "voice.gpt_live.api_key"),
    ("", "sk-env", True, "OpenAI API key"),
    ("", "", True, "ChatGPT subscription"),
    ("", "", False, None),
])
def test_gpt_live_credential_order_and_reported_source(openai_creds, inline, api_key, signed_in, source):
    """An explicit key, then the OpenAI API key, then the ChatGPT sign-in; status names which one
    the next conversation uses and never carries the secret."""
    openai_creds.api_key, openai_creds.signed_in = api_key, signed_in
    status = live.gpt_live_status({"gpt_live": {"api_key": inline} if inline else {}})
    assert (status["available"], status["source"]) == (source is not None, source)
    assert not any(secret in json.dumps(status) for secret in ("sk-inline", "sk-env", _SIGN_IN))
    if source is None:
        assert "Sign in with ChatGPT" in status["reason"]


def test_chatgpt_sign_in_dials_the_subscription_live_call(openai_creds, monkeypatch):
    """With only the ChatGPT sign-in, the renderer's offer goes to the subscription call endpoint
    on the sign-in (never the metered API) and its SDP answer comes back in the API's shape."""
    openai_creds.signed_in = True
    _use_config(monkeypatch, {"voice_chat_mode": "gpt-live", "gpt_live": {"voice": "cedar"}})
    seen = {}

    class _Answer(_Resp):
        headers = {"Location": "/v1/live/rtc_sub123"}

        def __init__(self):
            self._raw = b"v=0\r\nanswer"

    def chatgpt(req, timeout=0):
        seen.update(url=req.full_url, headers={k.lower(): v for k, v in req.header_items()},
                    body=json.loads(req.data))
        return _Answer()

    monkeypatch.setattr(live, "open_credentialed_url", chatgpt)
    history = [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]}]
    result = create_live_session(LiveSessionRequest(engine="gpt-live", sdp="v=0 offer", history=history))

    assert result["transport"] == {"type": "webrtc", "sdp": "v=0\r\nanswer"}
    assert result["session"] == {"id": "rtc_sub123"}
    assert seen["url"].startswith(f"{_CODEX_BASE}/realtime/calls?")
    assert seen["headers"]["authorization"] == f"Bearer {_SIGN_IN}"
    assert seen["headers"]["chatgpt-account-id"] == "acct-live-test"
    body = seen["body"]
    assert body["sdp"] == "v=0 offer"
    assert body["session"]["model"] == live.CHATGPT_LIVE_MODEL
    assert body["session"]["delegation"] == {"type": "client"}
    assert body["session"]["initial_items"] == history
    # An API-only voice is not sent to the subscription endpoint; its own default speaks.
    assert "audio" not in body["session"]
