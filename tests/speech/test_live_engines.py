"""Live voice engine family: ``auto`` resolution, the shared delegation policy reaching every
vendor payload, and the ``voice.greeting`` gate.

Each engine is exercised through ``create_live_session`` with the vendor HTTP call captured, so
the assertions are on what would actually be sent to OpenAI / xAI / Google.
"""

from __future__ import annotations

import http.client
import io
import json
import urllib.error

import pytest

from speech.voice import (
    elevenlabs_live,
    gemini_live,
    grok_live,
    live,
    live_engines,
    live_policy,
    openrouter_live,
)
from speech.voice.live_engines import LiveSessionRequest, create_live_session, resolve_voice_live_status
from speech.voice import live_auth
from speech.voice.live_policy import DEFAULT_GREETING, LIVE_PERSONA, MissingLiveCredential

_KEYS = {"gpt-live": "sk-openai-test", "grok-live": "xai-test-key", "gemini-live": "AIza" + "x" * 30,
         "elevenlabs-live": "sk_eleven_test", "openrouter-live": "or-test-key"}
_ENGINES = ["gpt-live", "grok-live", "gemini-live", "elevenlabs-live", "openrouter-live"]
# Engines whose session start is an HTTP mint (OpenRouter's alpha dials the socket with the key).
_MINT_ENGINES = ["gpt-live", "grok-live", "gemini-live", "elevenlabs-live"]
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

    def cred(mode, base, source, key_name):
        key = key_for(mode)
        return live_auth.LiveCredential(key, base, live_auth.KIND_API_KEY, source, key_name) if key else None

    monkeypatch.setattr(live, "_chatgpt_sign_in", lambda _read_only: None)
    monkeypatch.setattr(live, "_api_key", lambda _s: cred("gpt-live", "https://openai.test/v1", live.SOURCE_API_KEY,
                                                          "OPENAI_API_KEY"))
    monkeypatch.setattr(grok_live, "_credentials", lambda _s, **_kw: (
        "auto", [c] if (c := cred("grok-live", "https://xai.test/v1", grok_live.SOURCE_API_KEY, "XAI_API_KEY"))
        else [], None, c))
    monkeypatch.setattr(gemini_live, "resolve_gemini_live_api_key",
                        lambda _s=None: (key_for("gemini-live"), "GEMINI_API_KEY"))
    monkeypatch.setattr(elevenlabs_live, "_api_key", lambda _s: key_for("elevenlabs-live"))
    monkeypatch.setattr(openrouter_live, "_api_key", lambda _s: key_for("openrouter-live"))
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

    def eleven(req, timeout=0):
        sent["elevenlabs-live"] = json.loads(req.data)
        sent["elevenlabs-headers"] = dict(req.header_items())
        return _Resp({"value": "ephemeral-eleven", "expires_at": 1})

    monkeypatch.setattr(live, "open_credentialed_url", openai)
    monkeypatch.setattr(grok_live, "open_credentialed_url", xai)
    monkeypatch.setattr(gemini_live, "open_credentialed_url", google)
    monkeypatch.setattr(elevenlabs_live, "open_credentialed_url", eleven)
    return sent


def _use_config(monkeypatch, voice):
    monkeypatch.setattr(live_engines, "voice_section", lambda: voice)
    monkeypatch.setattr(live, "voice_section", lambda: voice)
    monkeypatch.setattr(gemini_live, "voice_section", lambda: voice)
    monkeypatch.setattr(live_policy, "voice_section", lambda: voice)


@pytest.mark.parametrize("available, expected", [
    ({"gpt-live", "grok-live", "gemini-live"}, "gpt-live"),
    ({"grok-live", "gemini-live"}, "grok-live"),
    ({"gemini-live"}, "gemini-live"),
    # ElevenLabs is opt-in: a TTS key alone must never start billed live calls under auto.
    ({"elevenlabs-live"}, "chained"),
    ({"openrouter-live"}, "chained"),
    (set(), "chained"),
])
def test_auto_mounts_the_first_engine_with_a_key(keys, available, expected):
    keys.available = available
    status = resolve_voice_live_status({"voice_chat_mode": "auto"})
    assert status["selected"] == "auto"
    assert status["mode"] == expected
    assert status["available"] is (expected != "chained")
    assert {mode: row["available"] for mode, row in status["engines"].items()} == {
        mode: mode in available for mode in _ENGINES}
    assert not any(key in json.dumps(status) for key in _KEYS.values())


def test_auto_retries_follow_the_same_order_as_the_initial_choice(keys):
    keys.available = {"grok-live", "gemini-live", "elevenlabs-live"}
    status = resolve_voice_live_status({"voice_chat_mode": "auto"})
    assert status["auto_candidates"] == ["grok-live", "gemini-live"]
    assert status["mode"] == status["auto_candidates"][0]

    keys.available = {"elevenlabs-live"}
    assert resolve_voice_live_status({"voice_chat_mode": "auto"})["auto_candidates"] == []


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


@pytest.mark.parametrize("engine", _ENGINES)
def test_every_engine_sends_the_shared_delegation_policy(keys, vendor, monkeypatch, engine):
    """The "Hermes answers every question, the voice keeps the conversation" policy is in the instructions each
    vendor receives, and the function-calling engines declare the same hand-off tools."""
    keys.available = {engine}
    _use_config(monkeypatch, {"voice_chat_mode": engine})
    history = [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "earlier words"}]}]

    result = create_live_session(LiveSessionRequest(engine=engine, sdp="v=0 offer\r\n", history=history))

    body = vendor[engine] if engine in vendor else None
    instructions, tools = {
        "gpt-live": lambda: (body["session"]["instructions"], None),
        "grok-live": lambda: (result["session_update"]["session"]["instructions"],
                              [t["name"] for t in result["session_update"]["session"]["tools"]]),
        "gemini-live": lambda: (body["bidiGenerateContentSetup"]["systemInstruction"]["parts"][0]["text"],
                                [d["name"] for d in body["bidiGenerateContentSetup"]["tools"][0]["functionDeclarations"]]),
        "elevenlabs-live": lambda: (body["session"]["instructions"], [t["name"] for t in body["session"]["tools"]]),
        "openrouter-live": lambda: (result["session_update"]["session"]["instructions"],
                                    [t["name"] for t in result["session_update"]["session"]["tools"]]),
    }[engine]()
    assert LIVE_PERSONA in instructions
    assert tools in (None, _HANDOFF_TOOLS)
    assert result["engine"] == engine
    if engine != "openrouter-live":
        assert _KEYS[engine] not in json.dumps(result)


@pytest.mark.parametrize("engine", _MINT_ENGINES)
def test_stock_config_dials_each_engine_with_its_default_voice(keys, vendor, monkeypatch, engine):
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
        "elevenlabs-live": lambda: body["session"]["audio"]["output"]["voice"],
    }[engine]()
    assert sent and sent == VOICE_DEFAULTS[engine.replace("-", "_")]["voice"]


@pytest.mark.parametrize("engine", _ENGINES)
def test_voice_instructions_reach_every_engine(keys, vendor, monkeypatch, engine):
    """``voice.instructions`` is the user's words for every voice conversation, so each live engine's
    persona carries them, ahead of that engine's own ``instructions``."""
    keys.available = {engine}
    section = engine.replace("-", "_")
    _use_config(monkeypatch, {"voice_chat_mode": engine, "instructions": "Always reply in Indonesian.",
                              section: {"instructions": "Speak slowly."}})

    result = create_live_session(LiveSessionRequest(engine=engine, sdp="v=0 offer\r\n", history=[]))

    body = vendor[engine] if engine in vendor else None
    instructions = {
        "gpt-live": lambda: body["session"]["instructions"],
        "grok-live": lambda: result["session_update"]["session"]["instructions"],
        "gemini-live": lambda: body["bidiGenerateContentSetup"]["systemInstruction"]["parts"][0]["text"],
        "elevenlabs-live": lambda: body["session"]["instructions"],
        "openrouter-live": lambda: result["session_update"]["session"]["instructions"],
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


def test_elevenlabs_mint_keeps_the_key_on_this_host_and_the_renderer_gets_a_socket_session(
        keys, vendor, monkeypatch):
    """The key goes only in the mint's ``xi-api-key`` header; the renderer gets the short-lived
    secret, the OpenAI-Realtime socket URL and a ``session.update`` matching the minted session."""
    keys.available = {"elevenlabs-live"}
    _use_config(monkeypatch, {"elevenlabs_live": {"model": "eleven_realtime_v1_max", "voice": "rachel"}})
    result = create_live_session(LiveSessionRequest(engine="elevenlabs-live"))
    body = vendor["elevenlabs-live"]
    assert vendor["elevenlabs-headers"]["Xi-api-key"] == _KEYS["elevenlabs-live"]
    assert body["expires_after"] == {"anchor": "created_at", "seconds": elevenlabs_live.CLIENT_SECRET_SECONDS}
    assert (body["session"]["type"], body["session"]["model"]) == ("realtime", "eleven_realtime_v1_max")
    assert body["session"]["audio"]["input"]["format"] == {"type": "audio/pcm", "rate": 24_000}
    # The server closes with 1000 at this cap; the renderer reads a close there as a normal end.
    assert body["session"]["max_duration_seconds"] == elevenlabs_live.SESSION_MAX_SECONDS
    assert (result["token"], result["url"]) == ("ephemeral-eleven", "wss://api.elevenlabs.io/v1/convai/realtime")
    update = result["session_update"]
    assert update["type"] == "session.update" and "model" not in update["session"]
    assert {k: v for k, v in body["session"].items() if k != "model"} == update["session"]
    assert _KEYS["elevenlabs-live"] not in json.dumps(result)


# Each vendor's real answer to a bad key (ElevenLabs' body as captured from a live 401).
_KEY_REFUSALS = {
    "gpt-live": (401, {"error": {"message": "Incorrect API key provided.", "code": "invalid_api_key"}},
                 "OpenAI", "Incorrect API key provided", "OPENAI_API_KEY"),
    "grok-live": (400, {"code": "Client specified an invalid argument", "error": "Incorrect API key provided."},
                  "xAI", "Incorrect API key provided", "XAI_API_KEY"),
    "gemini-live": (400, {"error": {"code": 400, "message": "API key not valid. Please pass a valid API key.",
                                    "status": "INVALID_ARGUMENT"}},
                    "Gemini", "API key not valid", "GEMINI_API_KEY"),
    "elevenlabs-live": (401, {"detail": {"type": "authentication_error", "code": "unauthorized",
                                         "message": "Invalid API key", "status": "invalid_api_key"}},
                        "ElevenLabs", "Invalid API key", "ELEVENLABS_API_KEY"),
}


@pytest.mark.parametrize("engine", _MINT_ENGINES)
def test_a_rejected_api_key_says_so_with_the_vendors_reason_and_where_to_replace_it(keys, monkeypatch, engine):
    """The call-could-not-start notice for a bad key is a sentence, never the vendor's raw JSON."""
    status, body, vendor_name, reason, env = _KEY_REFUSALS[engine]

    def refuse(req, timeout=0):
        raise urllib.error.HTTPError(req.full_url, status, "refused", {}, io.BytesIO(json.dumps(body).encode()))

    for module in (live, grok_live, gemini_live, elevenlabs_live):
        monkeypatch.setattr(module, "open_credentialed_url", refuse)
    keys.available = {engine}
    _use_config(monkeypatch, {"gpt_live": {"auth": "api_key"}})

    with pytest.raises(RuntimeError) as err:
        create_live_session(LiveSessionRequest(engine=engine, sdp="v=0 offer\r\n"))

    message = str(err.value)
    assert f"{vendor_name} rejected the API key ({status}: {reason})" in message
    assert f"Replace your {vendor_name} API key ({env}) in Settings → Providers → API keys." in message
    assert "{" not in message and '"' not in message


def _refuse_with(status, body):
    def refuse(req, timeout=0):
        raise urllib.error.HTTPError(req.full_url, status, "refused", {}, io.BytesIO(json.dumps(body).encode()))
    return refuse


def test_a_rejected_key_names_the_env_var_it_was_read_from(monkeypatch):
    """GPT-Live reads ``VOICE_TOOLS_OPENAI_KEY`` before ``OPENAI_API_KEY``: replacing the latter would
    leave every retry on the same bad key."""
    monkeypatch.setenv("VOICE_TOOLS_OPENAI_KEY", "sk-voice-tools-test")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(live, "_chatgpt_sign_in", lambda _read_only: None)
    monkeypatch.setattr(live, "open_credentialed_url", _refuse_with(
        401, {"error": {"message": "Incorrect API key provided.", "code": "invalid_api_key"}}))
    _use_config(monkeypatch, {"gpt_live": {"auth": "api_key"}})

    with pytest.raises(live_auth.KeyRejected) as err:
        create_live_session(LiveSessionRequest(engine="gpt-live", sdp="v=0 offer\r\n"))

    assert err.value.key == "VOICE_TOOLS_OPENAI_KEY"
    assert "Replace your OpenAI API key (VOICE_TOOLS_OPENAI_KEY) in Settings" in str(err.value)


@pytest.mark.parametrize("body, key_advice", [
    # The key reached the vendor and was accepted: the account or the caller's location is refused.
    ({"error": {"message": "Country, region, or territory not supported",
                "code": "unsupported_country_region_territory"}}, False),
    ({"code": "personal-team-blocked:spending-limit", "error": "Your team has either used all available "
      "credits or reached its monthly spending limit. To continue making API requests, please purchase more "
      "credits or raise your spending limit."}, False),
    ({"error": "Forbidden"}, False),
    # The key itself lacks the permission.
    ({"error": {"message": "You have insufficient permissions for this operation. Missing scopes: "
                "api.model.realtime."}}, True),
])
def test_only_a_403_about_the_key_asks_to_replace_it(keys, monkeypatch, body, key_advice):
    """Region and spending-limit 403s keep the neutral refusal; replacing the key fixes neither."""
    monkeypatch.setattr(live, "open_credentialed_url", _refuse_with(403, body))
    keys.available = {"gpt-live"}
    _use_config(monkeypatch, {"gpt_live": {"auth": "api_key"}})

    with pytest.raises(RuntimeError) as err:
        create_live_session(LiveSessionRequest(engine="gpt-live", sdp="v=0 offer\r\n"))

    assert isinstance(err.value, live_auth.KeyRejected) is key_advice
    assert ("Replace your OpenAI API key" in str(err.value)) is key_advice
    assert str(err.value).startswith("GPT-Live")


def test_a_rejected_config_key_points_at_config_yaml(keys, monkeypatch):
    """A key set in ``voice.elevenlabs_live.api_key`` is fixed there, not on the Keys page."""
    def refuse(req, timeout=0):
        raise urllib.error.HTTPError(req.full_url, 401, "refused", {},
                                     io.BytesIO(b'{"detail": {"message": "Invalid API key"}}'))

    monkeypatch.setattr(elevenlabs_live, "open_credentialed_url", refuse)
    keys.available = {"elevenlabs-live"}
    _use_config(monkeypatch, {"elevenlabs_live": {"api_key": "sk_inline"}})

    with pytest.raises(RuntimeError, match=r"Replace voice\.elevenlabs_live\.api_key in config\.yaml\.$"):
        create_live_session(LiveSessionRequest(engine="elevenlabs-live"))


@pytest.mark.parametrize("configured, expected", [(None, DEFAULT_GREETING), (True, DEFAULT_GREETING),
                                                   (False, ""), ("false", "")])
@pytest.mark.parametrize("engine", _ENGINES)
def test_greeting_gate_rides_back_to_the_renderer_only(keys, vendor, monkeypatch, engine, configured, expected):
    keys.available = {engine}
    voice = {} if configured is None else {"greeting": configured}
    _use_config(monkeypatch, voice)

    result = create_live_session(LiveSessionRequest(engine=engine, sdp="v=0 offer\r\n"))

    assert result["greeting"] == expected
    if engine != "openrouter-live":
        assert DEFAULT_GREETING not in json.dumps(vendor[engine])
    assert resolve_voice_live_status(voice)["greeting"] is bool(expected)


def test_openrouter_dials_the_alpha_socket_with_the_key_and_a_fish_session(keys, monkeypatch):
    """OpenRouter's realtime alpha has no client secret: the renderer receives the key (it
    dials ``wss://openrouter.ai/api/alpha/realtime?model=<id>`` with the OpenAI subprotocol) and
    the server-built ``session.update``. The default Fish model takes no caller transcript, gets
    semantic VAD and declares the shared hand-off tools."""
    keys.available = {"openrouter-live"}
    _use_config(monkeypatch, {"voice_chat_mode": "openrouter-live"})
    result = create_live_session(LiveSessionRequest(engine="openrouter-live"))

    assert result["engine"] == "openrouter-live"
    assert result["token"] == _KEYS["openrouter-live"]
    assert result["url"] == "wss://openrouter.ai/api/alpha/realtime?model=fish-audio%2Frealtime-1-mini"
    assert result["model"] == openrouter_live.DEFAULT_OPENROUTER_LIVE_MODEL == "fish-audio/realtime-1-mini"
    assert result["voice"] == ""
    update = result["session_update"]
    assert update["type"] == "session.update"
    session = update["session"]
    assert session["type"] == "realtime" and "model" not in session
    assert session["output_modalities"] == ["audio"]
    assert session["audio"]["input"]["format"] == {"type": "audio/pcm", "rate": 24_000}
    assert session["audio"]["output"] == {"format": {"type": "audio/pcm", "rate": 24_000}}
    assert "transcription" not in session["audio"]["input"]  # Fish refuses a non-null value
    assert session["audio"]["input"]["turn_detection"]["type"] == "semantic_vad"
    assert [tool["name"] for tool in session["tools"]] == _HANDOFF_TOOLS
    assert LIVE_PERSONA in session["instructions"]


@pytest.mark.parametrize("model, transcription, vad", [
    ("x-ai/grok-voice", True, "server_vad"),
    ("elevenlabs/realtime-v1-mini", True, "semantic_vad"),
    ("qwen/qwen3.8-omni-flash-realtime", False, "server_vad"),
])
def test_openrouter_adapts_the_session_to_each_models_wire_quirks(keys, monkeypatch, model, transcription, vad):
    keys.available = {"openrouter-live"}
    _use_config(monkeypatch, {"openrouter_live": {"model": model}})
    result = create_live_session(LiveSessionRequest(engine="openrouter-live"))

    assert result["model"] == model
    assert result["url"].endswith("?model=" + model.replace("/", "%2F"))
    audio_in = result["session_update"]["session"]["audio"]["input"]
    assert ("transcription" in audio_in) is transcription
    assert audio_in["turn_detection"]["type"] == vad


def test_openrouter_voice_is_forwarded_only_when_configured(keys, monkeypatch):
    keys.available = {"openrouter-live"}
    _use_config(monkeypatch, {"openrouter_live": {"model": "x-ai/grok-voice", "voice": "rex"}})
    session = create_live_session(LiveSessionRequest(engine="openrouter-live"))["session_update"]["session"]
    assert session["audio"]["output"]["voice"] == "rex"


def test_openrouter_fish_language_rides_the_fish_extension_only_when_set(keys, monkeypatch):
    """Fish Audio defaults to an American English voice: `language: pl` makes it speak Polish.
    Only a Fish model gets the extension, and `auto` (the default) leaves detection on."""
    keys.available = {"openrouter-live"}
    _use_config(monkeypatch, {"openrouter_live": {"language": "auto"}})
    session = create_live_session(LiveSessionRequest(engine="openrouter-live"))["session_update"]["session"]
    assert "fish" not in session

    _use_config(monkeypatch, {"openrouter_live": {"voice": "8075530f39304733bf7ef4aa3a343ca0", "language": "pl"}})
    session = create_live_session(LiveSessionRequest(engine="openrouter-live"))["session_update"]["session"]
    assert session["fish"] == {"language": "pl"}
    assert session["audio"]["output"]["voice"] == "8075530f39304733bf7ef4aa3a343ca0"

    _use_config(monkeypatch, {"openrouter_live": {"model": "x-ai/grok-voice", "language": "pl"}})
    session = create_live_session(LiveSessionRequest(engine="openrouter-live"))["session_update"]["session"]
    assert "fish" not in session


@pytest.mark.parametrize("spelling", ["openrouter", "OpenRouter", "or-live", "openrouter_live"])
def test_openrouter_mode_spellings(spelling):
    assert live_engines.voice_chat_mode({"voice_chat_mode": spelling}) == "openrouter-live"


def test_openrouter_status_reports_the_key_without_being_auto_picked(keys):
    keys.available = set()
    status = resolve_voice_live_status({"voice_chat_mode": "openrouter-live"})
    assert status["mode"] == "openrouter-live" and status["available"] is False
    assert "OpenRouter API key" in status["reason"]
    assert status["engines"]["openrouter-live"]["credentials"] == {"subscription": False, "api_key": False}

    keys.available = {"openrouter-live"}
    status = resolve_voice_live_status({"voice_chat_mode": "openrouter-live"})
    row = status["engines"]["openrouter-live"]
    assert (row["available"], row["source"], row["auth"]) == (True, "OpenRouter API key", "api_key")
    assert row["model"] == "fish-audio/realtime-1-mini"
    assert _KEYS["openrouter-live"] not in json.dumps(status)


def test_openrouter_without_a_key_refuses_before_any_socket(keys, monkeypatch):
    keys.available = set()
    _use_config(monkeypatch, {"voice_chat_mode": "openrouter-live"})
    with pytest.raises(MissingLiveCredential):
        create_live_session(LiveSessionRequest(engine="openrouter-live"))


class _RawAnswer:
    """A 2xx vendor answer whose body is exactly ``raw``."""

    def __init__(self, raw):
        self._raw = raw

    def read(self, *_a):
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


# Bodies a vendor can answer 2xx with that are not a JSON object: truncated JSON, an empty body,
# a list, a bare null/string, and bytes that are not UTF-8 at all.
_NOT_A_JSON_OBJECT = [b"{bad", b"", b"[]", b"null", b'"x"', b"\xff\xfe"]


@pytest.mark.parametrize("raw", _NOT_A_JSON_OBJECT)
@pytest.mark.parametrize("engine, says", [("gpt-live", "GPT-Live"), ("grok-live", "xAI"),
                                          ("gemini-live", "Gemini Live"),
                                          ("elevenlabs-live", "ElevenLabs")])
def test_an_answer_that_is_not_a_json_object_is_a_vendor_failure(keys, monkeypatch, engine, says, raw):
    """Regression for #180657: an unreadable or wrongly shaped 200 escaped as the decode error's
    ``ValueError`` (which the route answers 400, blaming the renderer's request) or crashed later on
    the wrong shape. It is the vendor's failure, said as the engine's ``RuntimeError`` (502)."""
    keys.available = {engine}
    _use_config(monkeypatch, {"voice_chat_mode": engine})
    for module in (live, grok_live, gemini_live, elevenlabs_live):
        monkeypatch.setattr(module, "open_credentialed_url", lambda *a, **k: _RawAnswer(raw))

    with pytest.raises(RuntimeError) as excinfo:
        create_live_session(LiveSessionRequest(engine=engine, sdp="v=0 offer\r\n"))

    assert str(excinfo.value).startswith(f"{says} sent a ")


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


@pytest.mark.parametrize("engine, fault, says", [
    # A vendor that closes before Content-Length makes ``Response.read`` refuse to return a short
    # body: http.client.IncompleteRead, an HTTPException neither engine used to catch.
    ("elevenlabs-live", http.client.IncompleteRead(b"", 40), "Could not reach ElevenLabs"),
    ("elevenlabs-live", TimeoutError("timed out"), "Could not reach ElevenLabs"),
    ("elevenlabs-live", urllib.error.URLError(ConnectionResetError(104, "Connection reset")),
     "Could not reach ElevenLabs"),
    ("gemini-live", http.client.IncompleteRead(b"", 40), "Gemini Live API request failed"),
    ("gemini-live", TimeoutError("timed out"), "Gemini Live API request failed"),
    ("gemini-live", urllib.error.URLError(ConnectionResetError(104, "Connection reset")),
     "Could not reach the Gemini API"),
])
def test_a_connection_that_dies_before_the_answer_is_a_vendor_failure(keys, monkeypatch, engine, fault, says):
    """Regression for #180657: a dropped connection or a body cut short before Content-Length
    escaped as an unhandled ``http.client.HTTPException``/``OSError`` (a 500). It is the vendor's
    failure, said as the engine's ``RuntimeError`` (502)."""
    keys.available = {engine}
    _use_config(monkeypatch, {"voice_chat_mode": engine})
    for module in (live, grok_live, gemini_live, elevenlabs_live):
        monkeypatch.setattr(module, "open_credentialed_url", lambda *a, **k: _DroppedConnection(fault))

    with pytest.raises(RuntimeError) as excinfo:
        create_live_session(LiveSessionRequest(engine=engine, sdp="v=0 offer\r\n"))

    assert str(excinfo.value).startswith(says)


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

    monkeypatch.setattr(tool_backend_helpers, "resolve_openai_audio_api_key_source",
                        lambda: (state.api_key, "OPENAI_API_KEY" if state.api_key else ""))
    monkeypatch.setattr(auth_codex, "resolve_codex_runtime_credentials", codex)
    return state


@pytest.mark.parametrize("auth, inline, api_key, signed_in, source", [
    # auto: the subscription the user already pays for first, whatever keys exist.
    (None, "sk-inline", "sk-env", True, "ChatGPT subscription"),
    ("auto", "", "sk-env", True, "ChatGPT subscription"),
    (None, "", "", True, "ChatGPT subscription"),
    (None, "", "sk-env", False, "OpenAI API key"),
    (None, "sk-inline", "sk-env", False, "voice.gpt_live.api_key"),
    ("api_key", "", "sk-env", True, "OpenAI API key"),
    ("subscription", "", "sk-env", False, None),
    ("api_key", "", "", True, None),
    (None, "", "", False, None),
])
def test_gpt_live_auth_preference_orders_the_credentials(openai_creds, auth, inline, api_key, signed_in, source):
    """``voice.gpt_live.auth`` decides which credential the next call uses; status reports which
    ones exist and never carries a secret."""
    openai_creds.api_key, openai_creds.signed_in = api_key, signed_in
    section = {**({"api_key": inline} if inline else {}), **({"auth": auth} if auth else {})}
    status = live.gpt_live_status({"gpt_live": section})
    assert (status["available"], status["source"], status["auth"]) == (source is not None, source, auth or "auto")
    assert status["credentials"] == {"subscription": signed_in, "api_key": bool(inline or api_key), "nous": False}
    assert not any(secret in json.dumps(status) for secret in ("sk-inline", "sk-env", _SIGN_IN))
    if source is None:
        assert status["reason"]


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
    # The subscription call speaks Codex's frameless dialect, not the Live API's session.* events:
    # the renderer must be told, or every append it sends is rejected and no caption arrives.
    assert result["protocol"] == "frameless_bidi"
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


def _gpt_live_vendor(monkeypatch, chatgpt_status):
    """ChatGPT's call endpoint answers ``chatgpt_status`` with its voice-limit notice; the API
    answers with an SDP answer. Returns the URLs dialled, in order."""
    dialled = []
    notice = json.dumps({"voice_limit_message": {"description_markdown": "Voice is unavailable until usage resets."}})

    def vendor(req, timeout=0):
        dialled.append(req.full_url.split("?")[0])
        if "/realtime/calls" in req.full_url:
            raise urllib.error.HTTPError(req.full_url, chatgpt_status, "Refused", {}, io.BytesIO(notice.encode()))
        return _Resp({"session": {"id": "live_key"}, "transport": {"type": "webrtc", "sdp": "answer"}})

    monkeypatch.setattr(live, "open_credentialed_url", vendor)
    return dialled


@pytest.mark.parametrize("chatgpt_status, reason", [(429, "quota"), (403, "refused")])
def test_auto_moves_a_spent_or_refused_chatgpt_plan_to_the_api_key(openai_creds, monkeypatch, chatgpt_status, reason):
    openai_creds.api_key, openai_creds.signed_in = "sk-env", True
    _use_config(monkeypatch, {"voice_chat_mode": "gpt-live"})
    dialled = _gpt_live_vendor(monkeypatch, chatgpt_status)

    result = create_live_session(LiveSessionRequest(engine="gpt-live", sdp="v=0 offer"))

    assert dialled == [f"{_CODEX_BASE}/realtime/calls", "https://api.openai.com/v1/live/sessions"]
    assert result["transport"]["sdp"] == "answer"
    assert "protocol" not in result  # the API key's call speaks the Live API's own events
    assert result["auth_fallback"] == {"reason": reason, "status": chatgpt_status,
                                       "detail": "Voice is unavailable until usage resets.", "from": "subscription",
                                       "to": "api_key"}


def test_a_spent_chatgpt_plan_pinned_to_the_subscription_points_at_the_api_key(openai_creds, monkeypatch):
    openai_creds.api_key, openai_creds.signed_in = "sk-env", True
    _use_config(monkeypatch, {"voice_chat_mode": "gpt-live", "gpt_live": {"auth": "subscription"}})
    dialled = _gpt_live_vendor(monkeypatch, 429)

    with pytest.raises(RuntimeError) as err:
        create_live_session(LiveSessionRequest(engine="gpt-live", sdp="v=0 offer"))

    assert dialled == [f"{_CODEX_BASE}/realtime/calls"]  # the key is never billed unasked
    assert "ChatGPT plan's voice allowance is used up" in str(err.value)
    assert "Voice is unavailable until usage resets." in str(err.value)
    assert "Set GPT-Live to use your OpenAI API key in Settings → Voice (voice.gpt_live.auth: api_key)" in str(err.value)


def test_a_chatgpt_refresh_the_login_server_cannot_answer_leaves_the_api_key_working(openai_creds, monkeypatch):
    import httpx
    from hermes_cli import auth_codex

    openai_creds.api_key = "sk-env"

    def unreachable(**_kw):
        raise httpx.ConnectError("auth.openai.com unreachable")

    monkeypatch.setattr(auth_codex, "resolve_codex_runtime_credentials", unreachable)
    _use_config(monkeypatch, {"voice_chat_mode": "gpt-live"})
    dialled = _gpt_live_vendor(monkeypatch, 429)

    assert live.gpt_live_status({})["source"] == "OpenAI API key"
    result = create_live_session(LiveSessionRequest(engine="gpt-live", sdp="v=0 offer"))
    assert dialled == ["https://api.openai.com/v1/live/sessions"] and result["transport"]["sdp"] == "answer"


def test_a_status_probe_does_not_warn_per_poll_about_a_missing_sign_in(openai_creds, monkeypatch, caplog):
    """Regression for #169592: the Desktop polls the live-status endpoint every few seconds and a
    profile with no ChatGPT sign-in is an expected state there, so the read-only probe stays quiet
    (DEBUG); a real session attempt still warns."""
    import logging

    openai_creds.api_key, openai_creds.signed_in = "", False
    _use_config(monkeypatch, {"voice_chat_mode": "chained"})

    with caplog.at_level(logging.DEBUG, logger="speech.voice.live"):
        live.gpt_live_status({})
    assert [r for r in caplog.records if r.levelno == logging.DEBUG
            and "sign-in is unavailable" in r.getMessage()]
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING
                and "sign-in is unavailable" in r.getMessage()]
    caplog.clear()

    with caplog.at_level(logging.DEBUG, logger="speech.voice.live"):
        with pytest.raises(MissingLiveCredential):
            live.create_webrtc_session("v=0 offer")
    assert [r for r in caplog.records if r.levelno >= logging.WARNING
            and "sign-in is unavailable" in r.getMessage()]
    caplog.clear()

    # An unreadable auth store is a fault, not an absent sign-in: the status probe still warns.
    from hermes_cli import auth_codex

    def unreadable(**_kw):
        raise OSError("auth.json unreadable")

    monkeypatch.setattr(auth_codex, "resolve_codex_runtime_credentials", unreadable)
    with caplog.at_level(logging.DEBUG, logger="speech.voice.live"):
        live.gpt_live_status({})
    assert [r for r in caplog.records if r.levelno >= logging.WARNING
            and "sign-in is unavailable (OSError)" in r.getMessage()]
