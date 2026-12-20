"""The live (speech-to-speech) voice engines, as one table.

``voice.voice_chat_mode`` picks how the Desktop voice conversation is wired:

* ``chained`` — STT → Hermes turn → TTS;
* ``gpt-live`` / ``grok-live`` / ``gemini-live`` / ``elevenlabs-live`` — one full-duplex vendor
  voice model (the "mouth") holds the conversation and delegates real work to Hermes (the "brain");
* ``plugin:<plugin-id>`` — the profile's explicitly selected gateway voice plugin;
* ``auto`` (the default for new configs) — the first engine in ``AUTO_ORDER`` whose credential
  resolves for the talked-to profile, else ``chained``.

Each row knows only how to report readiness and how to open a vendor session; the persona and
delegation policy they share live in ``speech.voice.live_policy``, and the renderer drives every
engine through one session interface (``apps/desktop/src/lib/voice-live-engines.ts``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional

from agent.realtime_voice.registry import PLUGIN_MODE, engines as plugin_engines, provider_for
from speech.voice import elevenlabs_live, gemini_live, grok_live, live
from speech.voice.live_policy import greeting_text, voice_section

CHAINED_MODE = "chained"
AUTO_MODE = "auto"


@dataclass(frozen=True)
class LiveSessionRequest:
    """``POST /api/audio/voice-live/session``, parsed where it enters."""

    engine: str
    sdp: str = ""
    history: Optional[list[Any]] = None
    model: Optional[str] = None
    voice: Optional[str] = None
    resume_handle: str = ""
    no_search: bool = False


@dataclass(frozen=True)
class LiveEngine:
    mode: str
    aliases: frozenset[str]
    status: Callable[[dict[str, Any]], dict[str, Any]]
    create_session: Callable[[LiveSessionRequest, dict[str, Any]], dict[str, Any]]
    # Ends a session the backend opened on the user's behalf (``release_id`` in the session
    # answer) at hang-up; None for an engine whose sessions need no server-side release.
    release: Optional[Callable[[str], dict[str, Any]]] = None


def _gpt_live_session(req: LiveSessionRequest, _voice: dict[str, Any]) -> dict[str, Any]:
    if not req.sdp.strip():
        raise ValueError("GPT-Live needs the renderer's SDP offer")
    return live.create_webrtc_session(req.sdp, req.history)


def _gemini_live_session(req: LiveSessionRequest, _voice: dict[str, Any]) -> dict[str, Any]:
    return gemini_live.create_gemini_session(
        req.history, model=req.model, voice=req.voice, resume_handle=req.resume_handle, no_search=req.no_search)


def _grok_live_session(req: LiveSessionRequest, voice: dict[str, Any]) -> dict[str, Any]:
    return grok_live.create_grok_session(voice, req.history)


def _elevenlabs_live_session(req: LiveSessionRequest, voice: dict[str, Any]) -> dict[str, Any]:
    return elevenlabs_live.create_elevenlabs_session(voice, req.history)


LIVE_ENGINES: dict[str, LiveEngine] = {
    engine.mode: engine
    for engine in (
        LiveEngine("gpt-live", frozenset({"gptlive", "live", "openai"}), live.gpt_live_status, _gpt_live_session,
                   live.release_session),
        LiveEngine("grok-live", frozenset({"grok", "groklive", "grok-voice", "xai"}),
                   grok_live.grok_live_status, _grok_live_session),
        LiveEngine("gemini-live", frozenset({"geminilive", "gemini"}),
                   gemini_live.resolve_gemini_live_status, _gemini_live_session),
        LiveEngine("elevenlabs-live", frozenset({"elevenlabs", "elevenlabslive", "eleven-live", "11labs"}),
                   elevenlabs_live.elevenlabs_live_status, _elevenlabs_live_session),
    )
}
# Auto picks the first engine the profile can start. ElevenLabs is opt-in only: its key is the
# one many profiles already hold for TTS/STT, and auto must not start billing call minutes on it.
# GPT-Live goes first and is ready on a Nous account with paid access alone (``live_auth``: Nous
# credits last under ``voice.gpt_live.auth: auto``), so signing in to Nous makes calls live.
AUTO_ORDER = ("gpt-live", "grok-live", "gemini-live")
VOICE_CHAT_MODES = (AUTO_MODE, CHAINED_MODE, *LIVE_ENGINES)
_ALIASES = {alias: engine.mode for engine in LIVE_ENGINES.values() for alias in engine.aliases}


def voice_chat_modes() -> tuple[str, ...]:
    """Picker and writer choices under the caller's profile. Plugin registrations can change."""
    return (*VOICE_CHAT_MODES, *sorted(plugin_engines()))


def normalize_voice_chat_mode(raw: Any) -> Optional[str]:
    """A canonical mode for ``raw`` (any spelling), or None when it names nothing."""
    word = str(raw or "").strip().lower()
    if PLUGIN_MODE.fullmatch(word):
        return word if provider_for(word) is not None else None
    word = word.replace("_", "-")
    if word in VOICE_CHAT_MODES:
        return word
    return _ALIASES.get(word)


def voice_chat_mode(voice: dict[str, Any]) -> str:
    """The configured mode; unset means ``auto``, an unknown word ``chained``."""
    raw = voice.get("voice_chat_mode")
    if raw is None or not str(raw).strip():
        return AUTO_MODE
    # An uninstalled plugin must never silently route the microphone to a different provider.
    word = str(raw).strip().lower()
    if PLUGIN_MODE.fullmatch(word):
        return word
    return normalize_voice_chat_mode(raw) or CHAINED_MODE


def _resolved_mode(selected: str, engines: dict[str, dict[str, Any]]) -> str:
    if selected != AUTO_MODE:
        return selected
    return next((mode for mode in AUTO_ORDER if engines[mode]["available"]), CHAINED_MODE)


def resolve_voice_live_status(voice: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """Non-secret readiness for the client: the configured mode (``selected``), the mode the next
    conversation mounts (``mode``, with ``auto`` resolved), and each engine's availability. The
    top-level ``available``/``reason``/``model``/``voice`` describe ``mode``'s engine."""
    voice = voice_section() if voice is None else voice
    selected = voice_chat_mode(voice)
    engines = {mode: engine.status(voice) for mode, engine in LIVE_ENGINES.items()}
    engines.update({mode: _plugin_status(mode) for mode in plugin_engines()})
    if PLUGIN_MODE.fullmatch(selected) and selected not in engines:
        engines[selected] = _plugin_status(selected)
    mode = _resolved_mode(selected, engines)
    active = engines.get(mode) or {
        "available": False,
        "reason": None if selected == CHAINED_MODE else "no realtime voice credential (OpenAI, xAI or Gemini)",
        "model": "",
        "voice": "",
    }
    return {
        "selected": selected,
        "mode": mode,
        **active,
        "greeting": bool(greeting_text(voice)),
        "engines": engines,
    }


def _plugin_status(mode: str) -> dict[str, Any]:
    provider = provider_for(mode)
    try:
        ready = provider is not None and provider.is_available() is True
    except Exception:  # health: allow BLE001 -- a broken plugin cannot break every voice picker
        ready = False
    return {
        "transport": "realtime-v1",
        "available": ready,
        "reason": None if ready else f"Voice plugin {mode.removeprefix('plugin:')} unavailable. Check its setup or enable it.",
        "model": "", "voice": "", "source": None,
    }


def create_live_session(req: LiveSessionRequest) -> dict[str, Any]:
    """Open a vendor session for ``req.engine`` under the current profile scope.

    Every engine's answer carries ``greeting``: the line the renderer has the voice say once the
    call connects (``""`` when ``voice.greeting`` is off). Raises ``ValueError`` for an unknown
    engine or a missing credential, ``RuntimeError`` when the vendor refuses.
    """
    mode = normalize_voice_chat_mode(req.engine)
    if mode and PLUGIN_MODE.fullmatch(mode):
        voice = voice_section()
        if voice_chat_mode(voice) != mode or not _plugin_status(mode)["available"]:
            raise ValueError("Voice plugin is unavailable or no longer selected")
        # No bearer, URL or standing reservation. The authenticated voice socket owns the call.
        return {"engine": mode, "transport": "realtime-v1", "greeting": greeting_text(voice)}
    engine = LIVE_ENGINES.get(mode or "")
    if engine is None:
        raise ValueError(f"unknown live voice engine: {req.engine!r}")
    voice = voice_section()
    return {**engine.create_session(req, voice), "engine": engine.mode, "greeting": greeting_text(voice)}


def release_live_session(engine: str, release_id: str) -> dict[str, Any]:
    """End the session ``release_id`` names on ``engine`` (hang-up) under the current profile scope:
    ``{"outcome", "usage"}`` (``live.RELEASE_*``). An engine with nothing to release answers
    ``unknown``. Raises ``ValueError`` for an unknown engine."""
    mode = normalize_voice_chat_mode(engine)
    if mode and PLUGIN_MODE.fullmatch(mode):
        return {"outcome": live.RELEASE_UNKNOWN, "usage": None}
    row = LIVE_ENGINES.get(mode or "")
    if row is None:
        raise ValueError(f"unknown live voice engine: {engine!r}")
    return row.release(release_id) if row.release and release_id else {"outcome": live.RELEASE_UNKNOWN, "usage": None}
