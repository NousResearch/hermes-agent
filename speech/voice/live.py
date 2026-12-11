"""Live voice chat mode: shared persona, turn note, and mode/status resolution.

``voice.voice_chat_mode: gemini-live`` replaces the chained STT → turn → TTS loop with ONE
full-duplex voice model (Google Gemini Live, see ``speech.voice.gemini_live``) that owns the
microphone and the speaker and delegates every real request to Hermes as its
*client-delegation* backend. Hermes stays the agent: whatever model/provider the session has
selected answers, with the full toolset.

This module holds only what both the Gemini session setup and the turn pipeline share: the
voice persona imported by ``gemini_live``, the per-turn note prepended to model input for
turns arriving from the live voice surface, the ``voice_chat_mode`` resolver, and the
non-secret status verdict the desktop mounts its conversation engine from.
"""

from __future__ import annotations

from typing import Any, Optional

GEMINI_LIVE_MODE = "gemini-live"
CHAINED_MODE = "chained"

# Persona for the voice layer. Short on purpose: the live model has a small context window and
# the vendor guide asks for role + style + a labelled delegation policy, nothing more. The
# backend (Hermes) carries the real instructions, tools and memory.
LIVE_PERSONA = (
    "You are Hermes, a calm and friendly voice assistant. Speak naturally at an unhurried pace. "
    "Be clear and direct, not overly cheerful. If the user is frustrated, acknowledge it briefly "
    "and focus on the next helpful step.\n\n"
    "Backchannel policy: Use moderate backchannels. Acknowledge naturally without competing with "
    "the main response.\n\n"
    "Interruption policy: Stop speaking when the user interrupts. Listen to what they say.\n\n"
    "Delegation policy:\n"
    "Backend tools:\n"
    "- Hermes agent: a full AI agent with tools — it can run commands, read and edit files, "
    "browse the web, search, remember things across sessions, schedule tasks, and reason "
    "carefully about anything. It is the one who actually does work and knows facts.\n\n"
    "Delegate to the backend when:\n"
    "- The user asks a question that needs facts, current information, or careful reasoning.\n"
    "- The user asks you to do, check, find, make, fix, run or remember anything.\n"
    "- A correction changes work already requested.\n\n"
    "Do not delegate to the backend when:\n"
    "- The user greets you, makes small talk, or asks you to repeat a result already provided.\n"
    "- You need a brief clarification to understand the request.\n\n"
    "Delegate before giving an answer that depends on backend work. Do not guess the result "
    "while waiting; say briefly that you are checking, then wait for the result."
)

# Per-turn note prepended to the MODEL INPUT (never the byte-stable system prompt) when a turn
# arrives from the live voice layer. Same seam as the HUD note.
VOICE_LIVE_TURN_NOTE = (
    "[Note: this message is a delegation from a live spoken conversation. The text is a voice "
    "transcript (it may contain mis-hearings, hesitations and later corrections; use the latest "
    "intent). Your reply will be spoken aloud by a voice model that paraphrases it: answer in plain "
    "conversational sentences, keep it short (a few sentences unless the user asked for detail), no "
    "markdown, no lists, no code blocks, no URLs read out character by character. Do the work with "
    "your tools as usual; only the final facts need to be spoken. Do not claim an action succeeded "
    "before it actually did.]"
)


def voice_live_turn_note(context: str = "") -> str:
    """The per-turn note plus, when the client sent one, the recent spoken exchange the delegation
    refers to (the user's last words alone are often "yes" or "Thursday, not Friday")."""
    context = context.strip()
    if not context:
        return VOICE_LIVE_TURN_NOTE
    return f"{VOICE_LIVE_TURN_NOTE}\n[Recent spoken conversation, newest last:\n{context}]"


def _voice_section() -> dict[str, Any]:
    try:
        from hermes_cli.config import load_config
        voice = load_config().get("voice")
    except Exception:
        return {}
    return voice if isinstance(voice, dict) else {}


def voice_chat_mode(voice: Optional[dict[str, Any]] = None) -> str:
    """``chained`` (default) or ``gemini-live``. Accepts underscore/compact spellings too."""
    raw = (voice if voice is not None else _voice_section()).get("voice_chat_mode")
    mode = str(raw or CHAINED_MODE).strip().lower().replace("_", "-")
    # Legacy 'gpt-live' configs normalize silently: that engine is gone and gemini-live takes its slot.
    if mode in {"gpt-live", "gptlive", "live"}:
        return GEMINI_LIVE_MODE
    if mode in {GEMINI_LIVE_MODE, "geminilive"}:
        return GEMINI_LIVE_MODE
    return CHAINED_MODE


def resolve_voice_live_status() -> dict[str, Any]:
    """Non-secret readiness verdict for the client: which voice chat mode is selected and
    whether Gemini Live can start. Never returns a key. Top-level fields mirror the Gemini
    Live verdict (the shape older clients read) alongside the nested ``gemini_live`` block."""
    from speech.voice.gemini_live import resolve_gemini_live_status  # health: allow PLC0415 -- sibling module gemini_live imports LIVE_PERSONA from here; a top-level import would cycle

    voice = _voice_section()
    gemini_live = resolve_gemini_live_status(voice)
    return {
        "mode": voice_chat_mode(voice),
        **gemini_live,
        "gemini_live": gemini_live,
    }
