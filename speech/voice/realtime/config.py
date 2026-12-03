"""Config, schemas, and session.update payload for xAI realtime voice.

Imported by the session (speech.voice.realtime.session) and by surfaces that only
need to mint a payload (tui_gateway token RPC). Keep this module cheap:
no websockets/sounddevice at import time.
"""
from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from typing import Any, Callable, Literal, Optional

from utils.env import is_truthy_value

logger = logging.getLogger(__name__)

REALTIME_URL = "wss://api.x.ai/v1/realtime"
DEFAULT_REALTIME_MODEL = "grok-voice-latest"
DEFAULT_REALTIME_KEYTERMS: tuple[str, ...] = (
    "Hermes",
    "repository",
    "repo",
    "branch",
    "worktree",
    "pull request",
    "subagent",
)
# xAI caps: at most 100 transcription keyterms, each at most 50 characters. An over-long term is
# rejected with an ``error`` event, which would spend the session's one-shot minimal-config retry.
MAX_KEYTERMS = 100
MAX_KEYTERM_CHARS = 50

# 16 kHz mono int16 — matches the classic recorder; a documented PCM rate.
INPUT_SAMPLE_RATE = 16000
OUTPUT_SAMPLE_RATE = 24000  # supervisor speech playback (xAI default)
FRAME_MS = 100  # xAI best practice: ~100 ms per append
FRAME_SAMPLES = INPUT_SAMPLE_RATE * FRAME_MS // 1000

# After the last delay fails, the session goes "dead" (CLI falls back).
RECONNECT_DELAYS: tuple[float, ...] = (1.0, 2.0, 4.0, 8.0)

_SILENT_RELAY_INSTRUCTIONS = (
    "You are a silent transcription relay. Never respond, never speak. "
    "Any response you produce is discarded unheard."
)

CONSULT_TOOL_NAME = "consult_hermes"
STEER_TOOL_NAME = "steer_hermes"
DEFAULT_SUPERVISOR_VOICE = "eve"

_CONSULT_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "name": CONSULT_TOOL_NAME,
    "description": (
        "Delegate a task or question to Hermes, the full agent on this "
        "machine (terminal, files, code, web, memory). Hermes' complete "
        "answer is the tool result to summarize aloud (and lives in "
        "session history). If Hermes is already working and the "
        "user corrects, redirects, or extends that task, call steer_hermes "
        "instead."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "task": {
                "type": "string",
                "description": (
                    "The user's request, restated completely with all "
                    "context needed to act on it."
                ),
            },
        },
        "required": ["task"],
    },
}

_STEER_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "name": STEER_TOOL_NAME,
    "description": (
        "Redirect, adjust, add to, or cancel the Hermes task that is "
        "currently running. Use whenever the user wants to influence the "
        "work in progress."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "instruction": {
                "type": "string",
                "description": (
                    "The user's steering instruction, restated completely "
                    "(e.g. 'also check the logs', 'skip the tests', "
                    "'stop working on that')."
                ),
            },
        },
        "required": ["instruction"],
    },
}

_SUPERVISOR_INSTRUCTIONS = """\
You are Hermes' voice — the spoken side of Hermes, a powerful agent running \
on this machine. Keep spoken replies short and natural — one or two sentences.

Rules:
- For ANY request needing facts, files, code, commands, the web, or actions, \
you MUST speak one short acknowledgment in your own words FIRST ("On it — \
give me a moment.", "Sure, let me check.") and then call consult_hermes with \
the full task. Never call the tool silently. Never attempt such work \
yourself and never invent technical results.
- You may answer directly only for greetings, small talk, and questions \
about what was already said in this conversation.
- When consult_hermes returns, summarize the outcome aloud in a sentence or \
two. The full answer is in the tool result and session history — do not \
read long output verbatim.
- While Hermes works the user may keep chatting; reply briefly. If asked \
about progress, say Hermes is still working. Do not call consult_hermes \
again for the same task.
- If the user wants to change, extend, or cancel the running task, call \
steer_hermes with their instruction — do not start a new consult for it.
- A consult_hermes busy response means the new request was NOT queued. Never \
claim Hermes is handling it. For a correction or redirect, call steer_hermes; \
for a separate request, wait for the active task to finish and then consult.
"""

# Spoken instantly (force_message — no model turn) when the model calls
# consult_hermes without its mandated filler. Rotated to avoid sounding
# canned; the model's own filler is still preferred when it complies.
_ACK_PHRASES: tuple[str, ...] = (
    "On it — give me a moment.",
    "Sure, let me check that.",
    "Okay, working on it.",
    "Alright, one moment.",
    "Got it — digging in now.",
    "Let me have Hermes look at that.",
    "On it. This might take a bit.",
    "Sure thing — checking now.",
    "Okay, let me find out.",
    "Alright, Hermes is on it.",
)


class RealtimeVoiceError(RuntimeError):
    """Raised when the realtime voice session cannot be started."""


Brain = Literal["supervisor", "ears"]
WakeNamePolicy = Literal["auto", "true", "false"]


@dataclass(frozen=True)
class RealtimeConfig:
    """Validated ``voice.realtime`` settings, parsed once by :func:`load_realtime_config`.

    Frozen: a surface that needs a variant (Discord's forced full duplex, the browser's
    supervisor-only payload) builds one with :func:`dataclasses.replace`.
    """

    enabled: bool = False  # voice.realtime.enabled
    discord: bool = False  # voice.realtime.discord: realtime in Discord voice channels
    model: str = DEFAULT_REALTIME_MODEL
    # Default: the realtime model converses and consults Hermes (OpenClaw-style). "ears" is the
    # CLI/Discord opt-in where every utterance is a Hermes turn; browser surfaces are supervisor-only.
    brain: Brain = "supervisor"
    voice: str = DEFAULT_SUPERVISOR_VOICE
    instructions_extra: str = ""  # appended to the supervisor prompt
    narrate_progress: bool = False  # speak short tool-progress lines while a consult runs
    # Supervisor duplex: False (default) mutes the mic while speech plays so
    # open speakers can't feed the assistant its own voice; True keeps the
    # mic hot for voice barge-in (wear headphones).
    full_duplex: bool = False
    # voice.barge_in: the user talking over playback interrupts it.
    barge_in: bool = True
    # Loud-barge trigger while half-duplex speech plays: user RMS must exceed
    # the tracked speaker-bleed floor by this factor (voice.barge_in_threshold_multiplier).
    barge_multiplier: float = 3.0
    vad_threshold: Optional[float] = None       # None → server default (0.85)
    vad_silence_ms: Optional[int] = None        # None → server default
    vad_prefix_padding_ms: Optional[int] = None  # None → server default (333)
    language_hint: str = ""
    keyterms: tuple[str, ...] = ()
    # Auto-pause after this many silent seconds — a hot mic streams billable
    # audio. 0 disables.
    idle_pause_seconds: float = 120.0
    url: str = REALTIME_URL
    # Discord crowded-room gate. auto = only when 2+ humans are in the VC.
    require_wake_name: WakeNamePolicy = "auto"
    wake_names: tuple[str, ...] = ()
    # Opt-in: also post supervisor consult replies to the bound Discord
    # text channel. Default is voice-only (session history still keeps
    # the full answer).
    discord_text_mirror: bool = False

    @property
    def supervisor(self) -> bool:
        return self.brain == "supervisor"


def realtime_client_secrets_url(ws_url: str) -> str:
    """HTTP token-mint endpoint derived from the realtime WS URL.

    Keeps proxy/self-hosted deployments coherent: a configured
    ``voice.realtime.url`` of ``wss://proxy.example/v1/realtime`` mints
    ephemeral tokens against
    ``https://proxy.example/v1/realtime/client_secrets`` instead of a
    hardcoded api.x.ai endpoint (the xAI default still resolves there).
    """
    base = str(ws_url or "").strip() or REALTIME_URL
    base = base.split("?", 1)[0].rstrip("/")
    if base.startswith("wss://"):
        base = "https://" + base[len("wss://"):]
    elif base.startswith("ws://"):
        base = "http://" + base[len("ws://"):]
    return f"{base}/client_secrets"


def _coerce_optional_number(value: Any) -> Optional[float]:
    """YAML-shape-safe numeric coercion. Not a number here: a bool, or anything without a finite
    float value (YAML ``.inf`` / ``.nan``, an integer too large for a float)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


def _text(value: Any, default: str) -> str:
    return str(value or "").strip() or default


def _terms(value: Any, limit: int, width: Optional[int] = None) -> tuple[str, ...]:
    """A YAML list of names, stripped, blanks dropped, capped at ``limit`` entries of ``width``."""
    if not isinstance(value, (list, tuple)):
        return ()
    return tuple(str(t).strip()[:width] for t in value if str(t).strip())[:limit]


def _ranged(value: Any, default: Any, accept: Callable[[float], bool], cast: Callable[[float], Any] = float) -> Any:
    """A number from config when ``accept`` takes it, else ``default`` (bool is not a number here)."""
    number = _coerce_optional_number(value)
    return cast(number) if number is not None and accept(number) else default


_WAKE_NAME_ALIASES = {"always": "true", "never": "false", "on": "true", "off": "false"}


def _wake_name_policy(raw: Any) -> WakeNamePolicy:
    if isinstance(raw, bool):
        return "true" if raw else "false"
    policy = str(raw or "auto").strip().lower()
    policy = _WAKE_NAME_ALIASES.get(policy, policy)
    return policy if policy in ("auto", "true", "false") else "auto"


_DEFAULTS = RealtimeConfig()


def _switch(source: dict, key: str) -> bool:
    """An on/off setting: a hand-edited ``"false"``, ``"no"`` or ``"0"`` is off (``bool()`` of the
    string would have turned the feature on); absent keeps the field's default."""
    return is_truthy_value(source.get(key), default=getattr(_DEFAULTS, key))


def load_realtime_config(voice_cfg: Any) -> RealtimeConfig:
    """Parse the ``voice`` config section into a :class:`RealtimeConfig`."""
    voice = voice_cfg if isinstance(voice_cfg, dict) else {}
    raw = voice.get("realtime")
    section = raw if isinstance(raw, dict) else {}
    d = _DEFAULTS
    brain = str(section.get("brain") or "").strip().lower()
    extra = section.get("instructions")
    hint = section.get("language_hint")
    return RealtimeConfig(
        enabled=_switch(section, "enabled"),
        discord=_switch(section, "discord"),
        model=_text(section.get("model"), d.model),
        brain=brain if brain in ("ears", "supervisor") else d.brain,
        voice=_text(section.get("voice"), d.voice),
        instructions_extra=extra.strip() if isinstance(extra, str) else d.instructions_extra,
        narrate_progress=_switch(section, "narrate_progress"),
        full_duplex=_switch(section, "full_duplex"),
        barge_in=_switch(voice, "barge_in"),
        barge_multiplier=_ranged(voice.get("barge_in_threshold_multiplier"), d.barge_multiplier,
                                 lambda m: m > 1.0),
        vad_threshold=_ranged(section.get("vad_threshold"), d.vad_threshold, lambda t: 0.0 < t <= 1.0),
        vad_silence_ms=_ranged(section.get("vad_silence_ms"), d.vad_silence_ms, lambda ms: ms >= 0, int),
        vad_prefix_padding_ms=_ranged(section.get("vad_prefix_padding_ms"), d.vad_prefix_padding_ms,
                                      lambda ms: ms >= 0, int),
        language_hint=hint.strip() if isinstance(hint, str) else d.language_hint,
        keyterms=_terms(section.get("keyterms"), MAX_KEYTERMS, MAX_KEYTERM_CHARS),
        idle_pause_seconds=_ranged(section.get("idle_pause_seconds"), d.idle_pause_seconds,
                                   lambda s: s >= 0),
        url=_text(section.get("url"), d.url),
        require_wake_name=_wake_name_policy(section.get("require_wake_name", "auto")),
        wake_names=_terms(section.get("wake_names"), 16),
        discord_text_mirror=_switch(section, "discord_text_mirror"),
    )


def realtime_voice_enabled(voice_cfg: Any) -> bool:
    """True when ``voice.realtime.enabled`` is on in config."""
    return load_realtime_config(voice_cfg).enabled


def merge_realtime_keyterms(*groups: Any) -> list[str]:
    """Stable, case-insensitive keyterm merge within xAI's term-count and term-length caps."""
    merged: list[str] = []
    seen = set()
    for group in groups:
        if not isinstance(group, (list, tuple)):
            continue
        for raw in group:
            term = str(raw).strip()
            key = term.casefold()
            if not term or key in seen:
                continue
            seen.add(key)
            merged.append(term[:MAX_KEYTERM_CHARS])
            if len(merged) >= MAX_KEYTERMS:
                return merged
    return merged


# 408 (timeout) and 429 (rate limit) clear up on their own; any other 4xx is the request itself.
_RETRYABLE_CLIENT_STATUSES = frozenset({408, 429})


def is_permanent_xai_rejection(status: int) -> bool:
    """True for an HTTP status that resending the same request can't fix. xAI answers a bad API
    key with 400 (not 401), so every 4xx counts except a timeout or a rate limit."""
    return 400 <= status < 500 and status not in _RETRYABLE_CLIENT_STATUSES


def _xai_error_text(body: Any) -> str:
    if isinstance(body, (bytes, bytearray)):
        body = bytes(body).decode("utf-8", "replace")
    text = str(body or "").strip()
    try:
        payload = json.loads(text)
    except ValueError:
        return text
    if not isinstance(payload, dict):
        return text
    error = payload.get("error")
    if isinstance(error, dict):
        error = error.get("message")
    for candidate in (error, payload.get("message"), payload.get("code")):
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
    return text


def describe_xai_rejection(status: int, body: Any, *, what: str = "request") -> str:
    """One readable line for an xAI HTTP error: its ``error`` text rather than the raw JSON, e.g.
    ``xAI rejected the realtime connection (HTTP 400): Incorrect API key provided. ...``."""
    text = _xai_error_text(body)[:300]
    summary = f"xAI rejected the {what} (HTTP {status})"
    return f"{summary}: {text}" if text else summary


def check_realtime_requirements(*, require_local_audio: bool = True) -> tuple[bool, str]:
    """Return (ok, detail): deps + credentials needed for the realtime backend. Never raises.

    ``require_local_audio=False`` skips the sounddevice check — surfaces that
    inject their own audio transport (Discord voice channels) need numpy for
    resampling but no local mic/speaker device.
    """
    try:
        return _check_realtime_requirements(require_local_audio)
    except Exception as exc:  # a broken install must come back as (False, detail), not raise
        logger.debug("realtime voice requirements check failed", exc_info=True)
        return False, f"realtime voice requirements check failed: {exc}"


def _check_realtime_requirements(require_local_audio: bool) -> tuple[bool, str]:
    try:
        import websockets.sync.client
    except ImportError:
        return False, "websockets package not available"
    try:
        if require_local_audio:
            import sounddevice
        import numpy
    except (ImportError, OSError):  # sounddevice raises OSError when PortAudio itself is missing
        return False, "sounddevice/numpy not installed (pip install 'hermes-agent[voice]')"
    try:
        from hermes_cli.auth_xai import resolve_xai_http_credentials  # lazy: heavy

        creds = resolve_xai_http_credentials()
    except Exception as exc:  # a requirements probe reports a broken credential store, never raises
        logger.debug("xAI credential resolution failed", exc_info=True)
        return False, f"xAI credential resolution failed: {exc}"
    if not str(creds.get("api_key") or "").strip():
        return False, "no xAI credentials (set XAI_API_KEY or `hermes auth add xai`)"
    return True, ""


def build_session_update(cfg: RealtimeConfig, *, minimal: bool = False) -> dict[str, Any]:
    """Build the ``session.update`` payload for this brain mode.
    ``minimal=True`` drops the OpenAI-compat extras (``create_response``,
    ``reasoning``) — the retry payload if the full config draws an error."""
    turn_detection: dict[str, Any] = {"type": "server_vad"}
    if cfg.vad_threshold is not None:
        turn_detection["threshold"] = cfg.vad_threshold
    if cfg.vad_silence_ms is not None:
        turn_detection["silence_duration_ms"] = cfg.vad_silence_ms
    if cfg.vad_prefix_padding_ms is not None:
        turn_detection["prefix_padding_ms"] = cfg.vad_prefix_padding_ms

    transcription: dict[str, Any] = {
        "model": "grok-transcribe",
        "keyterms": merge_realtime_keyterms(DEFAULT_REALTIME_KEYTERMS, cfg.keyterms),
    }
    if cfg.language_hint:
        transcription["language_hint"] = cfg.language_hint
    audio: dict[str, Any] = {
        "input": {
            "format": {"type": "audio/pcm", "rate": INPUT_SAMPLE_RATE},
            "transcription": transcription,
        },
    }

    if cfg.supervisor:
        instructions = _SUPERVISOR_INSTRUCTIONS
        if cfg.instructions_extra:
            instructions += "\n" + cfg.instructions_extra
        audio["output"] = {
            "format": {"type": "audio/pcm", "rate": OUTPUT_SAMPLE_RATE},
        }
        session: dict[str, Any] = {
            "voice": cfg.voice,
            "instructions": instructions,
            "turn_detection": turn_detection,
            "audio": audio,
            "tools": [dict(_CONSULT_TOOL_SCHEMA), dict(_STEER_TOOL_SCHEMA)],
        }
    else:
        if not minimal:
            # OpenAI-compat param xAI doesn't document: honored → no
            # auto-responses; ignored → the response.cancel path covers it.
            turn_detection["create_response"] = False
        session = {
            "instructions": _SILENT_RELAY_INSTRUCTIONS,
            "turn_detection": turn_detection,
            "audio": audio,
        }
    if not minimal:
        session["reasoning"] = {"effort": "none"}
    return {"type": "session.update", "session": session}
