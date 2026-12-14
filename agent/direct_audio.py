"""Turn-local microphone audio for the official Codex Responses route.

Keep the recording out of conversation messages, auxiliary requests, request hooks and
cache warmers. It becomes audio only at the authorized physical request's send boundary.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
import logging
from typing import Any, Callable

from agent.audio_eviction_policy import outbound_audio_budget_seconds
from agent.media_input import audio_parts_seconds, build_native_media_parts, decide_media_input_mode
from hermes_cli.auth_constants import DEFAULT_CODEX_BASE_URL
from hermes_cli.config import load_config

logger = logging.getLogger(__name__)
DIRECT_AUDIO_MODEL = "gpt-6.3-astra"
DIRECT_AUDIO_PROMPT = "[Telegram voice note: listen to the audio if attached. If absent, the recording is unavailable.]"
DIRECT_AUDIO_UNAVAILABLE = (
    "Direct voice audio was not attached to this request. No automatic transcript was sent. "
    "Use /voiceinput off and resend if you want your configured speech-to-text instead."
)


@dataclass
class DirectAudioTurn:
    agent: Any
    paths: tuple[str, ...]
    allowed: Callable[[], bool]
    notify: Callable[[str], None]
    active: bool = field(default=True, init=False)
    warned: bool = field(default=False, init=False)
    attached: bool = field(default=False, init=False)
    parts: list[dict] | None = field(default=None, init=False, repr=False)

    def unavailable(self) -> None:
        if self.active and not self.warned:
            self.warned = True
            self.notify(DIRECT_AUDIO_UNAVAILABLE)


_turn: ContextVar[DirectAudioTurn | None] = ContextVar("direct_audio_turn", default=None)
_request: ContextVar[tuple[DirectAudioTurn, dict] | None] = ContextVar("direct_audio_request", default=None)


def uses_direct_audio(agent: Any) -> bool:
    turn = _turn.get()
    return turn is not None and turn.agent is agent and turn.active


@contextmanager
def direct_audio_turn(turn: DirectAudioTurn | None):
    token = _turn.set(turn)
    try:
        yield
    finally:
        try:
            if turn is not None and not turn.attached:
                turn.unavailable()
        finally:
            if turn is not None:
                turn.active = False
            _turn.reset(token)


def _official_route(agent, kwargs: dict) -> bool:
    return (agent.provider == "openai-codex" and agent.api_mode == "codex_responses"
            and str(agent.base_url or "").rstrip("/") == DEFAULT_CODEX_BASE_URL
            and kwargs.get("model") == DIRECT_AUDIO_MODEL
            and not {"model", "input"}.intersection(kwargs.get("extra_body") or {}))


@contextmanager
def direct_audio_request(agent, kwargs: dict, call_count: int):
    """Only the main turn call, never a side request on the same agent."""
    turn = _turn.get()
    if turn is None or turn.agent is not agent or not turn.active:
        yield
        return
    allowed = _official_route(agent, kwargs) and turn.allowed()
    if not allowed:
        turn.unavailable()
    token = _request.set((turn, kwargs) if allowed and call_count == 1 else None)
    try:
        yield
    finally:
        _request.reset(token)


def _audio_duration(items: list[dict]) -> float:
    return sum(seconds for item in items for field_name in ("content", "output")
               if isinstance(parts := item.get(field_name), list) for _, seconds, _ in audio_parts_seconds(parts))


def attach_direct_audio(agent, client, request: dict, original_request: dict) -> dict:
    """Convert and preflight the added clip, then append it to the latest user message.

    Called downstream of middleware, with the actual SDK client. The original
    request remains text-only even on failure, retry, or failover.
    """
    permit = _request.get()
    if permit is None or permit[0].agent is not agent or permit[1] is not original_request:
        return request
    turn = permit[0]
    if not turn.active:
        return request
    if (not _official_route(agent, request) or not turn.allowed()
            or str(getattr(client, "base_url", "")).rstrip("/") != DEFAULT_CODEX_BASE_URL):
        turn.unavailable()
        return request
    try:
        prepared = _with_direct_audio(turn, request)
    except Exception as exc:  # health: allow BLE001 -- fail closed at the physical audio-send boundary
        logger.warning("Direct voice audio preparation failed (%s)", type(exc).__name__)
        turn.unavailable()
        return request
    if prepared is not request:
        turn.attached = True
    return prepared


def _with_direct_audio(turn: DirectAudioTurn, request: dict) -> dict:
    from agent.codex_responses_adapter import _input_audio_part, _preflight_codex_input_items

    cfg = load_config()
    if decide_media_input_mode("audio", "openai-codex", DIRECT_AUDIO_MODEL, cfg, api_mode="codex_responses") != "native":
        turn.unavailable()
        return request
    items = request["input"]
    # Refuse if a request rewrite removed the current turn rather than attaching the
    # recording to someone else's message or in place of a tool result.
    if not items or items[-1].get("role") != "user":
        turn.unavailable()
        return request
    content = items[-1]["content"]
    if not isinstance(content, list) or not any(DIRECT_AUDIO_PROMPT in p.get("text", "") for p in content):
        turn.unavailable()
        return request
    if turn.parts is None:
        parts, skipped = build_native_media_parts("", audio_paths=turn.paths)
        turn.parts = [] if skipped else [part for part in parts if part.get("type") == "input_audio"]
    duration = sum(seconds for _, seconds, _ in audio_parts_seconds(turn.parts))
    if (not turn.parts or duration + _audio_duration(items) > outbound_audio_budget_seconds(turn.agent)
            or not turn.active or not turn.allowed()):
        turn.unavailable()
        return request
    last = {**items[-1], "content": [*content, *(_input_audio_part(p) for p in turn.parts)]}
    checked = _preflight_codex_input_items([last], sanitize_harmony_tokens=True)
    return {**request, "input": [*items[:-1], *checked]}
