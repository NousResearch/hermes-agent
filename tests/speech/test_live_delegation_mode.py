"""Conversation-only live voice (hermes-agent#173638): ``voice.live_delegation: conversation``
keeps spoken discussion away from the agent.

Capability boundary per engine:

* Gemini / Grok / ElevenLabs — the hand-off tools ``ask_hermes`` / ``steer_hermes`` are stripped
  from the server-built declarations / ``session.update``; only ``cancel_hermes`` remains so a
  task already running can still be stopped. The model has nothing to delegate with.
* GPT-Live — the vendor API has no no-delegation mode (``delegation`` is immutable and ``null``
  selects client mode), so the boundary here is the conversation persona; the renderer-side
  funnel gate is the hard guarantee and ships separately (Phase 2).

Each engine is exercised through ``create_live_session`` with the vendor HTTP call captured, so
assertions are on what would actually be sent to OpenAI / xAI / Google / ElevenLabs.
"""

from __future__ import annotations

import json

import pytest

from speech.voice import elevenlabs_live, gemini_live, grok_live, live, live_auth, live_engines, live_policy
from speech.voice.live_engines import LiveSessionRequest, create_live_session, resolve_voice_live_status
from speech.voice.live_policy import (
    CONVERSATION_PERSONA,
    DELEGATION_AGENT,
    DELEGATION_CONVERSATION,
    LIVE_PERSONA,
    delegation_mode,
    gemini_function_declarations,
    live_tools,
    normalize_delegation_mode,
    openai_function_tools,
    realtime_instructions,
)

_KEYS = {"gpt-live": "sk-test-openai", "grok-live": "xai-test-key", "gemini-live": "AIza" + "x" * 30,
         "elevenlabs-live": "sk-test-eleven"}
_ALL_TOOLS = ["ask_hermes", "steer_hermes", "cancel_hermes"]
_CANCEL_ONLY = ["cancel_hermes"]


# ---------------------------------------------------------------------------- policy unit tests


def test_normalize_delegation_mode_accepts_spellings():
    for raw in ("conversation", "Conversation", " conversation ", "conversation-only", "conversation_only"):
        assert normalize_delegation_mode(raw) == DELEGATION_CONVERSATION
    for raw in ("agent", "AGENT", " agent "):
        assert normalize_delegation_mode(raw) == DELEGATION_AGENT
    for raw in ("", None, "junk", 7):
        assert normalize_delegation_mode(raw) is None


def test_delegation_mode_defaults_to_agent():
    assert delegation_mode({}) == DELEGATION_AGENT
    assert delegation_mode({"live_delegation": "conversation"}) == DELEGATION_CONVERSATION
    assert delegation_mode({"live_delegation": "agent"}) == DELEGATION_AGENT
    # An unknown word must fail safe to today's behavior, not silently isolate the agent.
    assert delegation_mode({"live_delegation": "banana"}) == DELEGATION_AGENT


def test_voice_defaults_carry_the_new_key():
    from hermes_cli.config_defaults_voice import VOICE_DEFAULTS

    assert VOICE_DEFAULTS["live_delegation"] == DELEGATION_AGENT


def test_live_tools_filter():
    assert [name for name, _d, _a in live_tools(DELEGATION_AGENT)] == _ALL_TOOLS
    assert [name for name, _d, _a in live_tools(DELEGATION_CONVERSATION)] == _CANCEL_ONLY


def test_function_tool_renderers_follow_the_mode():
    assert [d["name"] for d in gemini_function_declarations()] == _ALL_TOOLS
    assert [d["name"] for d in gemini_function_declarations(DELEGATION_CONVERSATION)] == _CANCEL_ONLY
    assert [t["name"] for t in openai_function_tools()] == _ALL_TOOLS
    assert [t["name"] for t in openai_function_tools(DELEGATION_CONVERSATION)] == _CANCEL_ONLY


def test_conversation_persona_inverts_the_delegation_policy():
    # The agent persona delegates; the conversation persona must not even suggest it can.
    assert "Delegation policy:" in LIVE_PERSONA
    assert "Hand every question and request to Hermes" in LIVE_PERSONA
    assert "Hand every question and request to Hermes" not in CONVERSATION_PERSONA
    assert "Delegation policy:" not in CONVERSATION_PERSONA
    assert "Conversation-only policy:" in CONVERSATION_PERSONA
    # Both speak with the same voice: the shared style block opens each persona.
    opening = LIVE_PERSONA.split("\n\n", 1)[0]
    assert CONVERSATION_PERSONA.startswith(opening)


def test_realtime_instructions_pick_the_persona(monkeypatch):
    monkeypatch.setattr(live_policy, "voice_section", lambda: {})
    agent = realtime_instructions({}, "RESULT.")
    conversation = realtime_instructions({}, "RESULT.", mode=DELEGATION_CONVERSATION)
    assert agent.startswith(LIVE_PERSONA)
    assert "ask_hermes" in agent
    assert conversation.startswith(CONVERSATION_PERSONA)
    assert "ask_hermes" not in conversation
    assert "steer_hermes" not in conversation
    assert "cancel_hermes" in conversation  # stopping an already-running task stays allowed


def test_web_model_accepts_delegation_field():
    from hermes_cli.web_models import VoiceLiveSessionRequest

    assert VoiceLiveSessionRequest(engine="gpt-live").delegation == ""
    assert VoiceLiveSessionRequest(engine="gpt-live", delegation="conversation").delegation == "conversation"


# ------------------------------------------------------------------- end-to-end vendor payloads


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
    """Every engine has an API-key credential."""

    def cred(mode, base, source, key_name):
        return live_auth.LiveCredential(_KEYS[mode], base, live_auth.KIND_API_KEY, source, key_name)

    monkeypatch.setattr(live, "_chatgpt_sign_in", lambda _read_only: None)
    monkeypatch.setattr(live, "_api_key",
                        lambda _s: cred("gpt-live", "https://openai.test/v1", live.SOURCE_API_KEY, "OPENAI_API_KEY"))
    monkeypatch.setattr(grok_live, "_credentials", lambda _s, **_kw: (
        "auto", [cred("grok-live", "https://xai.test/v1", grok_live.SOURCE_API_KEY, "XAI_API_KEY")], None, None))
    monkeypatch.setattr(gemini_live, "resolve_gemini_live_api_key",
                        lambda _s=None: (_KEYS["gemini-live"], "GEMINI_API_KEY"))
    monkeypatch.setattr(elevenlabs_live, "_api_key", lambda _s: _KEYS["elevenlabs-live"])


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


def _request(engine, **kwargs):
    sdp = "v=0\r\no=- 0 0 IN IP4 0.0.0.0\r\n" if engine == "gpt-live" else ""
    return LiveSessionRequest(engine=engine, sdp=sdp, **kwargs)


def _grok_tools(result):
    return [t["name"] for t in result["session_update"]["session"]["tools"]]


def _eleven_tools(sent):
    return [t["name"] for t in sent["elevenlabs-live"]["session"]["tools"]]


def _gemini_tools(sent):
    declarations = sent["gemini-live"]["bidiGenerateContentSetup"]["tools"][0]["functionDeclarations"]
    return [d["name"] for d in declarations]


def test_agent_mode_is_the_unchanged_default(keys, vendor, monkeypatch):
    _use_config(monkeypatch, {})
    grok = create_live_session(_request("grok-live"))
    for engine in ("gemini-live", "elevenlabs-live", "gpt-live"):
        result = create_live_session(_request(engine))
        assert result["delegation"] == DELEGATION_AGENT
    assert grok["delegation"] == DELEGATION_AGENT
    assert _grok_tools(grok) == _ALL_TOOLS
    assert _gemini_tools(vendor) == _ALL_TOOLS
    assert _eleven_tools(vendor) == _ALL_TOOLS
    session = vendor["gpt-live"]["session"]
    assert session["delegation"] == {"type": "client"}
    assert "Hand every question and request to Hermes" in session["instructions"]


def test_conversation_config_strips_handoff_tools_everywhere(keys, vendor, monkeypatch):
    _use_config(monkeypatch, {"live_delegation": "conversation"})
    grok = create_live_session(_request("grok-live"))
    gemini = create_live_session(_request("gemini-live"))
    eleven = create_live_session(_request("elevenlabs-live"))
    gpt = create_live_session(_request("gpt-live"))

    for result in (grok, gemini, eleven, gpt):
        assert result["delegation"] == DELEGATION_CONVERSATION
    assert _grok_tools(grok) == _CANCEL_ONLY
    assert _gemini_tools(vendor) == _CANCEL_ONLY
    assert _eleven_tools(vendor) == _CANCEL_ONLY
    assert [t["name"] for t in eleven["session_update"]["session"]["tools"]] == _CANCEL_ONLY

    # Instructions carry the conversation persona and never teach the hand-off tools.
    for payload_instructions in (
        grok["session_update"]["session"]["instructions"],
        vendor["gemini-live"]["bidiGenerateContentSetup"]["systemInstruction"]["parts"][0]["text"],
        vendor["elevenlabs-live"]["session"]["instructions"],
        vendor["gpt-live"]["session"]["instructions"],
    ):
        assert "Conversation-only policy:" in payload_instructions
        assert "ask_hermes" not in payload_instructions
        assert "steer_hermes" not in payload_instructions

    # GPT-Live has no no-delegation mode: client delegation stays, the persona is the boundary.
    assert vendor["gpt-live"]["session"]["delegation"] == {"type": "client"}


def test_request_delegation_overrides_the_config(keys, vendor, monkeypatch):
    _use_config(monkeypatch, {"live_delegation": "agent"})
    result = create_live_session(_request("grok-live", delegation="conversation"))
    assert result["delegation"] == DELEGATION_CONVERSATION
    assert _grok_tools(result) == _CANCEL_ONLY

    _use_config(monkeypatch, {"live_delegation": "conversation"})
    result = create_live_session(_request("grok-live", delegation="agent"))
    assert result["delegation"] == DELEGATION_AGENT
    assert _grok_tools(result) == _ALL_TOOLS

    # An unknown request value falls back to the config, never to a silent mode change.
    result = create_live_session(_request("grok-live", delegation="banana"))
    assert result["delegation"] == DELEGATION_CONVERSATION


def test_status_reports_the_configured_delegation(keys):
    assert resolve_voice_live_status({})["delegation"] == DELEGATION_AGENT
    assert resolve_voice_live_status({"live_delegation": "conversation"})["delegation"] == DELEGATION_CONVERSATION


# ------------------------------------------------------------- round-1 review findings pinned


# sha256 of LIVE_PERSONA as it ships on main (verified byte-identical before the persona was
# recomposed from _PERSONA_STYLE/_BACKCHANNEL_POLICY): the agent-mode persona must stay
# byte-stable — substring checks alone would miss a drifted word.
_LIVE_PERSONA_SHA256 = "0df03e44c3096019c17be19c2cffed30ac3a22cff3152b7d6118bb50c7aaf271"


def test_live_persona_is_byte_stable():
    import hashlib

    assert hashlib.sha256(LIVE_PERSONA.encode("utf-8")).hexdigest() == _LIVE_PERSONA_SHA256


def test_no_tools_conversation_persona_drops_the_stop_permission():
    from speech.voice.live_policy import CONVERSATION_PERSONA_NO_TOOLS, live_persona

    # Tool engines keep the stop permission (they declare cancel_hermes)…
    assert "you may stop it" in CONVERSATION_PERSONA
    # …GPT-Live has no cancel tool: stopping would mean a delegation, so its variant forbids it
    # and mandates the boundary instead of promising an enforced one.
    assert "you may stop it" not in CONVERSATION_PERSONA_NO_TOOLS
    assert "you cannot stop" in CONVERSATION_PERSONA_NO_TOOLS
    assert "Hand every question and request to Hermes" not in CONVERSATION_PERSONA_NO_TOOLS
    assert live_persona(DELEGATION_CONVERSATION, with_tools=False) == CONVERSATION_PERSONA_NO_TOOLS
    assert live_persona(DELEGATION_CONVERSATION, with_tools=True) == CONVERSATION_PERSONA
    assert live_persona(DELEGATION_AGENT, with_tools=False) == LIVE_PERSONA


def test_gpt_live_subscription_path_uses_the_no_tools_persona(monkeypatch):
    """The ChatGPT sign-in path (_chatgpt_call) builds its own session body; conversation mode
    must reach it too, not only the API-key path."""
    from speech.voice.live_policy import CONVERSATION_PERSONA_NO_TOOLS

    cred = live_auth.LiveCredential("chatgpt-token", "https://chatgpt.test/backend",
                                    live_auth.KIND_SUBSCRIPTION, "sign-in", "sign-in")
    monkeypatch.setattr(live, "_chatgpt_sign_in", lambda _read_only: cred)
    monkeypatch.setattr(live, "_api_key", lambda _s: None)
    monkeypatch.setattr(live, "codex_cloudflare_headers", lambda *_a, **_kw: {})
    _use_config(monkeypatch, {"live_delegation": "conversation"})

    sent: dict[str, dict] = {}

    class _SdpResp:
        headers = {"Location": "/v1/live/rtc_abc"}

        def read(self, *_a):
            return b"v=0\r\no=- 0 0 IN IP4 0.0.0.0\r\n"

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

    def fake_open(req, timeout=0):
        sent["body"] = json.loads(req.data)
        return _SdpResp()

    monkeypatch.setattr(live, "open_credentialed_url", fake_open)
    result = create_live_session(_request("gpt-live"))

    session = sent["body"]["session"]
    assert session["instructions"].startswith(CONVERSATION_PERSONA_NO_TOOLS)
    assert "you may stop it" not in session["instructions"]
    assert "ask_hermes" not in session["instructions"]
    assert session["delegation"] == {"type": "client"}  # immutable at the vendor; persona is the boundary
    assert result["delegation"] == DELEGATION_CONVERSATION


def test_grok_cli_path_reads_the_config_mode(keys, vendor, monkeypatch):
    """The CLI (/voice on) and Discord mint through create_grok_session(voice, history) directly,
    bypassing create_live_session: a mode of None must read voice.live_delegation itself."""
    _use_config(monkeypatch, {"live_delegation": "conversation"})
    result = grok_live.create_grok_session({"live_delegation": "conversation"})
    session = result["session_update"]["session"]
    assert [t["name"] for t in session["tools"]] == _CANCEL_ONLY
    assert "Conversation-only policy:" in session["instructions"]
    assert "ask_hermes" not in session["instructions"]

    # Without the key the CLI path is unchanged agent behavior.
    _use_config(monkeypatch, {})
    result = grok_live.create_grok_session({})
    session = result["session_update"]["session"]
    assert [t["name"] for t in session["tools"]] == _ALL_TOOLS
    assert session["instructions"].startswith(LIVE_PERSONA)


def test_gemini_conversation_mode_omits_google_search(keys, vendor, monkeypatch):
    _use_config(monkeypatch, {"live_delegation": "conversation", "gemini_live": {"google_search": True}})
    create_live_session(_request("gemini-live"))
    tools = vendor["gemini-live"]["bidiGenerateContentSetup"]["tools"]
    assert not any("googleSearch" in entry for entry in tools)

    _use_config(monkeypatch, {"gemini_live": {"google_search": True}})
    create_live_session(_request("gemini-live"))
    tools = vendor["gemini-live"]["bidiGenerateContentSetup"]["tools"]
    assert any("googleSearch" in entry for entry in tools)
