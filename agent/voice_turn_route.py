"""Per-turn model route for voice chat: ``auxiliary.voice_chat``.

A voice turn (CLI voice input, a Desktop/TUI voice conversation, a messaging voice note) can run
on a faster model than the session's main one. The route binds at the end of turn setup, after the
system prompt and session row were built for the main model and after preflight compression
judged the history against the main model's window, and is undone before post-turn work (memory
sync, background review) so nothing outside the turn sees it. A turn whose request would not fit
under the voice model's compression threshold at turn start runs on the main model instead, so
switching to voice never compacts the conversation to suit a smaller model.

Surfaces mark the next turn with ``agent._voice_turn_pending = True``; it is consumed here. GPT-Live
delegations are not voice turns in this sense: the live model already owns the voice layer and
delegates real work to the session's model, which keeps its model and gets no spoken-style note (the
voice-live note already rides the delegation). They still wait on the reply out loud, so a surface
marks them ``agent._voice_reasoning_only_pending = True``: the turn takes the voice effort (shipped
``none``, the lowest valid level where off is refused) and the session's effort comes back after it.
Reasoning off costs native Anthropic a cache split between voice and typed turns; ``""`` inherits.
"""

from __future__ import annotations

import copy
import logging
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from agent.quoted_memory_block import relabel_imitated_memory_block
from agent.route_verdicts import ROUTE_VERDICT_FIELDS
from agent.turn_surface_tools import request_tools
from session_rules.turns import VOICE_ASIDE_DISPLAY_METADATA_KEY

logger = logging.getLogger(__name__)

TASK = "voice_chat"

# Agent fields the route swap touches outside the ``_primary_runtime``-shaped snapshot. The
# rejection verdicts are facts about one route: binding the voice route clears them (route_verdicts)
# and the main model gets its own back afterwards (a learned floor is remembered per route instead).
_EXTRA_FIELDS = (
    "_fallback_activated", "_fallback_index", "_provider_fallback_active", "_provider_fallback_route",
    "_rate_limit_backoff_count", "_credential_pool", "_credential_pool_entry_id", "_config_context_length",
    "_fallback_reasoning",
    *ROUTE_VERDICT_FIELDS,
)


_REVIEW_REASONING: ContextVar[Optional[tuple[Any, Any]]] = ContextVar("voice_review_reasoning", default=None)


@contextmanager
def review_reasoning_scope(agent: Any):
    """Capture the voice effort alongside the review's queued/threaded context."""
    token = _REVIEW_REASONING.set((agent, copy.deepcopy(getattr(agent, "_voice_review_reasoning", None))))
    try:
        yield
    finally:
        _REVIEW_REASONING.reset(token)


def review_reasoning(agent: Any) -> Optional[dict[str, Any]]:
    """The last voice turn's reasoning while ``agent`` still runs that turn's runtime, else None. A
    review scheduled inside ``review_reasoning_scope`` sees only the capture from its scheduling time."""
    captured = _REVIEW_REASONING.get()
    voice = captured[1] if captured is not None and captured[0] is agent else getattr(agent, "_voice_review_reasoning", None)
    return voice if voice and voice["route"] == _runtime_key(agent) else None


def _runtime_key(agent: Any) -> tuple[Any, ...]:
    return (agent.provider, agent.model, agent.base_url, agent.api_mode)


# The route's own verdicts decide what goes out for an effort (sent, floored or omitted): a fork
# resending the voice turn's effort on that route needs them, or it repeats a rejected disable.
_REASONING_VERDICTS = ("_reasoning_disable_rejected", "_reasoning_floor_required", "_reasoning_effort_rejected",
                       "_reasoning_effort_levels")


VOICE_TURN_NOTE = (
    "[Voice: the user is talking with you by voice and your reply is read aloud. Talk the way you "
    "would in conversation: one to three short sentences unless they ask for detail; no markdown, "
    "lists, tables or code blocks. Say each number once with one unit system, naturally (\"about 8 "
    "degrees, feels like 7\"), and never read out URLs or file paths. When the full answer is long, "
    "give the gist and say the details are in the chat. Do not announce what you are about to do or "
    "narrate your tool calls: start with the answer, and keep it a brief spoken answer, not a "
    "written report.]"
)


def voice_instructions(voice: Any) -> str:
    """``voice.instructions``: the user's own words for every voice conversation (language, tone,
    pace), on chained spoken turns and every live engine's persona alike; ``""`` when unset."""
    return str(voice.get("instructions") or "").strip() if isinstance(voice, dict) else ""


# Spoken input is marked by the surface that heard it, never inferred from the turn it lands in: a
# typed /steer during a spoken turn is typed. The Desktop sends ``voice_aside: {"spoken": true,
# "mode": ...}`` on ``session.steer`` / ``session.redirect`` / ``prompt.submit``; ``mode`` names who
# answers the user aloud. The note rides the model's copy of the row only (``api_content`` / the
# user-message sidecar): ``content``, the bubble every surface shows, stays their words, and the row
# carries ``display_metadata.voice_aside``.
VOICE_ASIDE_NOTE = (
    "[The user just said this out loud while you work on the task. It will be heard, not read: answer "
    "it in one short spoken sentence at the start of your next reply text (a status question gets your "
    "progress so far), then continue the task. Do not restart it. If you had already given your final "
    "answer, they have not heard it yet: after that sentence, give the answer again in full, as changed "
    "by what they just said.]"
)
VOICE_LIVE_ASIDE_NOTE = (
    "[The user just said this out loud while you work on the task. The voice already replied to them "
    "aloud, so do not answer it or mention it. If it swaps, corrects or adds to part of the task, do "
    "the task as changed: what they replaced is dropped from the work and from the answer. Otherwise "
    "carry on as you were.]"
)


@dataclass(frozen=True)
class VoiceAsideMode:
    """How words said aloud reach the turn. ``note`` frames them for the model; ``spoken_reply``: the
    turn they become is a spoken (chained) voice turn, whose reply Hermes says itself."""
    note: str
    spoken_reply: bool


# ``chained``: standard Voice Chat (STT -> Hermes -> TTS). Nobody has answered the user yet, and Hermes
# may still owe them an answer they never heard. ``live``: GPT-Live / Grok / Gemini Live. The live voice
# already replied aloud; Hermes only applies the change to the task.
VOICE_ASIDE_MODES: dict[str, VoiceAsideMode] = {
    "chained": VoiceAsideMode(note=VOICE_ASIDE_NOTE, spoken_reply=True),
    "live": VoiceAsideMode(note=VOICE_LIVE_ASIDE_NOTE, spoken_reply=False),
}


def parse_voice_aside(raw: Any) -> Optional[str]:
    """The wire ``voice_aside`` value (``{"spoken": true, "mode": "live" | "chained"}``) as its mode;
    None when absent or not spoken. Raises ``ValueError`` for a malformed value."""
    if raw is None:
        return None
    if not isinstance(raw, dict) or set(raw) - {"spoken", "mode"} or type(raw.get("spoken")) is not bool:
        raise ValueError("voice_aside must be {spoken: bool, mode: 'live' | 'chained'}")
    if not raw["spoken"]:
        return None
    if raw.get("mode") not in VOICE_ASIDE_MODES:
        raise ValueError("voice_aside.mode must be 'live' or 'chained'")
    return raw["mode"]


def voice_aside_mode(raw: Any) -> Optional[str]:
    """``parse_voice_aside`` for a wire whose schema already refuses a malformed value (tui_gateway
    validates params against ``tui_gateway/contracts``): anything it cannot read is typed input."""
    try:
        return parse_voice_aside(raw)
    except ValueError:
        return None


def spoken_mode(modes: Any) -> Optional[str]:
    """The one mode every part of a joined steer was said in; None when any part was typed (or the parts
    disagree): a joined text is spoken only if all of it was."""
    found = set(modes)
    return next(iter(found)) if len(found) == 1 and None not in found else None


def framed_steer_text(parts: Any) -> str:
    """The model's copy of a joined steer: each spoken part behind its mode's note, typed parts bare."""
    return "\n".join(f"{VOICE_ASIDE_MODES[mode].note}\n{text}" if mode else text for text, mode in parts)


def spoken_steer_row(agent: Any, steer_text: str) -> dict[str, Any]:
    """The mid-turn steer row for the text the steer buffer just handed over (``_drain_pending_steer``):
    spoken parts are framed, and an imitated memory block marked as quoted, in ``api_content``; the row is flagged a voice aside when all of it was spoken."""
    from agent.interrupt_control import last_drained_steer_parts, stage_steer_row
    from agent.message_metadata import tag_turn_row
    from agent.prompt_builder import format_steer_marker, steer_user_row
    row = tag_turn_row(steer_user_row(steer_text))
    parts = last_drained_steer_parts(agent, steer_text)
    framed = framed_steer_text(parts) if any(mode for _, mode in parts) else steer_text
    if (sent := relabel_imitated_memory_block(framed)) != steer_text:
        row["api_content"] = format_steer_marker(sent).lstrip()
    if spoken_mode(mode for _, mode in parts):
        row["display_metadata"] = {VOICE_ASIDE_DISPLAY_METADATA_KEY: True}
    stage_steer_row(agent, steer_text, row)  # a ticketed one is sent only once a request carries it
    return row


def flag_spoken_redirect(agent: Any, row: dict[str, Any]) -> dict[str, Any]:
    """The correction row of an applied redirect (``_drain_pending_redirect``), flagged a voice aside when
    every joined correction was said aloud. A live voice restates the change itself: no note is added."""
    if spoken_mode(vars(agent).get("_redirect_last_drain_voices") or [None]):
        row["display_metadata"] = {VOICE_ASIDE_DISPLAY_METADATA_KEY: True}
    return row


def note_leftover_aside(agent: Any, leftover: str, modes: Any) -> None:
    """The turn ended before taking these steers; they come back joined as the next turn
    (``turn_finalizer._settle_leftover_steer``). That turn is a voice aside only when every part was said."""
    mode = spoken_mode(modes)
    agent._voice_aside_followup = (leftover.strip(), mode) if mode else None


def take_voice_aside(agent: Any, text: Any) -> Optional[str]:
    """This turn's spoken mode: the one its surface submitted it with (``_voice_aside_pending``), else the
    leftover hand-back when *text* is it. Both are consumed: they are for the very next turn only."""
    explicit = vars(agent).pop("_voice_aside_pending", None)
    followup = vars(agent).pop("_voice_aside_followup", None)
    if explicit in VOICE_ASIDE_MODES:
        return explicit
    words, mode = followup or (None, None)
    return mode if words and isinstance(text, str) and text.strip() == words else None


def voice_turn_note(agent: Any) -> str:
    """Pop the spoken-reply marker (``agent._spoken_reply_pending``, set by the surface that will speak
    the reply) and return the note for it: the brief-reply guidance unless ``voice.concise_responses``
    is off, then the user's ``voice.instructions``; ``""`` when unmarked or both are off. A turn that is
    a voice aside (``agent._voice_aside_turn``, set when its row was staged) leads with its mode's note.
    Rides the user message, so the system prompt stays byte-stable."""
    aside = VOICE_ASIDE_MODES.get(vars(agent).pop("_voice_aside_turn", None) or "")
    spoken = getattr(agent, "_spoken_reply_pending", False) is True
    agent._spoken_reply_pending = False
    notes = (aside.note if aside else "", _spoken_reply_note() if spoken else "")
    return "\n".join(note for note in notes if note)


def _spoken_reply_note() -> str:
    try:
        from hermes_cli.config import load_config_readonly
        voice = load_config_readonly().get("voice")
    except ImportError:
        return VOICE_TURN_NOTE
    from utils import is_truthy_value
    enabled = voice.get("concise_responses", True) if isinstance(voice, dict) else True
    extra = voice_instructions(voice)
    parts = (VOICE_TURN_NOTE if is_truthy_value(enabled, default=True) else "",
             f"[Voice instructions from the user: {extra}]" if extra else "")
    return "\n".join(part for part in parts if part)


def _route_target(agent: Any, cfg: dict[str, Any]) -> Optional[dict[str, Any]]:
    """The entry to bind, or None when the slot follows the main model (``auto`` + no model)."""
    provider = str(cfg.get("provider") or "").strip().lower()
    model = str(cfg.get("model") or "").strip()
    base_url = str(cfg.get("base_url") or "").strip()
    if provider in ("", "auto", "main"):
        if base_url:
            provider = "custom"
        elif model:
            provider = str(getattr(agent, "provider", "") or "").strip().lower()
        else:
            return None
    if not model:
        # Provider pinned without a model: that provider's fast auxiliary model.
        from agent.auxiliary_client import _get_aux_model_for_provider
        model = _get_aux_model_for_provider(provider, prefer_fast=True) or ""
    if not (provider and model):
        return None
    if not base_url and provider == str(agent.provider or "").lower() and model == agent.model:
        return None
    # ``provider: openai`` means the user's OpenAI endpoint, as on every other auxiliary task.
    from hermes_cli.runtime_provider_custom import expand_direct_api_alias
    provider, base_url = expand_direct_api_alias(provider, base_url or None)
    return {**cfg, "provider": provider, "model": model, "base_url": base_url or ""}


def _fits(agent: Any, messages: list[dict[str, Any]], system_prompt: str) -> bool:
    from agent.model_metadata import estimate_request_tokens_rough
    limit = getattr(getattr(agent, "context_compressor", None), "threshold_tokens", 0) or 0
    if not limit:
        return True
    tokens = estimate_request_tokens_rough(
        messages, system_prompt=system_prompt or "", tools=request_tools(agent, getattr(agent, "tools", None)) or None)
    return tokens < limit


def _lowest_effort(agent: Any) -> Optional[str]:
    """The weakest enabled level the active route accepts when it cannot switch reasoning OFF, else
    None (OFF goes on the wire as configured). Static knowledge only; a route that 400s on the disable
    anyway is learned by turn_recovery and remembered by ``end_voice_turn_route``."""
    from agent.auxiliary_reasoning_floor import REASONING_FLOOR_EFFORT, known_reasoning_floor
    off = {"enabled": False}
    if known_reasoning_floor(off, agent.provider, agent.base_url, agent.model, TASK) is not off:
        return REASONING_FLOOR_EFFORT
    if agent.api_mode == "codex_responses":
        from agent.codex_responses_adapter import classify_responses_route
        from agent.transports.codex import _resolve_reasoning
        route = classify_responses_route(agent)
        # An enabled "none" clamps to "none" where the route has it, else to its weakest level
        # (None: the route takes no reasoning field at all).
        effort, _ = _resolve_reasoning(agent.model, {
            "provider": agent.provider, "base_url": agent.base_url, "is_codex_backend": route.is_codex_backend,
            "is_xai_responses": route.is_xai_responses, "reasoning_config": {"enabled": True, "effort": "none"}})
        return None if effort in (None, "none") else effort
    if agent.api_mode == "anthropic_messages":
        from agent.anthropic_adapter import _MANDATORY_THINKING_CLAUDE_SUBSTRINGS, _model_matches
        # Mandatory-thinking Claude omits the disable and thinks at its default effort.
        return REASONING_FLOOR_EFFORT if _model_matches(agent.model, _MANDATORY_THINKING_CLAUDE_SUBSTRINGS) else None
    return None


def _voice_reasoning(agent: Any, effort: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """``effort`` for the active route: reasoning OFF becomes the lowest valid level where OFF is
    not an option."""
    if not (isinstance(effort, dict) and effort.get("enabled") is False):
        return effort
    lowest = _lowest_effort(agent)
    return {"enabled": True, "effort": lowest} if lowest else effort


def _capture(agent: Any) -> dict[str, Any]:
    from agent.primary_runtime_snapshot import _build_primary_runtime_snapshot
    return {
        "snapshot": _build_primary_runtime_snapshot(agent, agent.api_mode),
        "cached_system_prompt": getattr(agent, "_cached_system_prompt", None),
        **{name: getattr(agent, name, None) for name in _EXTRA_FIELDS},
    }


def _reinstall(agent: Any, state: dict[str, Any]) -> None:
    from agent.route_binding import reinstall_runtime_snapshot
    reinstall_runtime_snapshot(agent, state["snapshot"])
    for name in _EXTRA_FIELDS:
        setattr(agent, name, state[name])


def _warn_once(agent: Any, target: dict[str, Any], reason: str, task: str = TASK) -> None:
    logger.warning("%s route %s/%s not used: %s; the turn runs on %s/%s",
                   task, target["provider"], target["model"], reason, agent.provider, agent.model)
    warned = getattr(agent, "_warned_turn_routes", frozenset())
    if task in warned:
        return
    agent._warned_turn_routes = warned | {task}
    emit = getattr(agent, "_emit_warning", None)
    if callable(emit):
        label = "Voice chat model" if task == TASK else "Plugin-selected model"
        emit(f"⚠ {label} {target['model']} via {target['provider']} unavailable ({reason}); "
             f"using {agent.model}.")


PLUGIN_TASK = "plugin_route"


def _message_text(content: Any) -> tuple[str, bool]:
    """(text, has_attachments) of a user message: the text parts of a multimodal message are kept,
    so a router still sees the words (and any routing tag) of a message that carries an image."""
    if isinstance(content, str):
        return content, False
    if not isinstance(content, list):
        return "", content is not None
    parts = [p for p in content if isinstance(p, dict)]
    text = "\n".join(str(p.get("text") or "") for p in parts if p.get("type") in ("text", "input_text"))
    return text, any(p.get("type") not in ("text", "input_text") for p in parts)


def _is_user_turn(agent: Any) -> bool:
    """False for a delegated child (its model is the delegation's choice) and for internal forks
    (background review, ``/btw``, curator), which replay a cached prefix or run a configured model."""
    return (int(getattr(agent, "_delegate_depth", 0) or 0) == 0
            and getattr(agent, "_memory_write_origin", "assistant_tool") == "assistant_tool")


def _plugin_route(agent: Any, messages: list[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """The route entry a ``select_turn_route`` plugin picked for this turn, or None (use the main model).

    Same entry shape as an ``auxiliary.*`` slot (``provider``, ``model``, optional ``base_url``,
    ``api_key``, ``reasoning_effort``). Hook failures and malformed answers mean "no route".
    """
    if not _is_user_turn(agent):
        return None
    from hermes_cli.plugins import has_hook, invoke_hook
    if not has_hook("select_turn_route"):
        return None
    last = next((m for m in reversed(messages) if m.get("role") == "user"), None) or {}
    text, has_attachments = _message_text(last.get("content"))
    try:
        answers = invoke_hook(
            "select_turn_route",
            session_id=str(getattr(agent, "session_id", "") or ""),
            platform=str(getattr(agent, "platform", "") or ""),
            user_message=text,
            has_attachments=has_attachments,
            message_count=len(messages),
            session_provider=str(agent.provider or ""),
            session_model=str(agent.model or ""),
        )
    except Exception:  # health: allow BLE001 -- a broken plugin must not fail the turn
        logger.warning("select_turn_route hook failed; the turn runs on the main model", exc_info=True)
        return None
    route = next((a for a in answers if isinstance(a, dict) and a.get("model")), None)
    return dict(route) if route else None


def begin_voice_turn_route(agent: Any, messages: list[dict[str, Any]], system_prompt: Any) -> Any:
    """Bind this turn's route (a marked voice turn, else a ``select_turn_route`` plugin's pick);
    returns the system prompt the turn should send. A reasoning-only turn (live-voice delegation)
    applies the voice effort on the session's own route, so no plugin is asked."""
    voice_turn = getattr(agent, "_voice_turn_pending", False)
    reasoning_only = not voice_turn and getattr(agent, "_voice_reasoning_only_pending", False)
    agent._voice_turn_pending = agent._voice_reasoning_only_pending = False
    from agent.auxiliary_task_config import _get_auxiliary_task_config
    from hermes_constants import parse_reasoning_effort
    if voice_turn or reasoning_only:
        task, cfg = TASK, _get_auxiliary_task_config(TASK)
    else:
        task, cfg = PLUGIN_TASK, _plugin_route(agent, messages)
        if cfg is None:
            return system_prompt
    effort = parse_reasoning_effort(cfg.get("reasoning_effort"))
    target = None if reasoning_only else _route_target(agent, cfg)
    if target is None and effort is None:
        # Nothing to bind or undo; the finalizer still records what a voice turn's route accepted.
        agent._voice_turn_unrouted = task == TASK
        return system_prompt
    state: dict[str, Any] = {"reasoning_config": getattr(agent, "reasoning_config", None)}  # same object back
    agent._voice_route_state = state
    if target is not None:
        state.update(_capture(agent))
        reason = ""
        try:
            from agent.route_binding import bind_route_entry
            if bind_route_entry(agent, target, target["provider"], target["model"], commit_pool_choice=False) is None:
                reason = "provider not configured"
        except Exception as exc:  # health: allow BLE001 -- any bind failure falls back to the main model with a notice
            reason = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
        if not reason and not _fits(agent, messages, system_prompt):
            reason = "the conversation is larger than its context window"
        if reason:
            _reinstall(agent, state)
            _warn_once(agent, target, reason, task)
            agent._voice_route_state = {"reasoning_config": state["reasoning_config"]}
            return agent._cached_system_prompt or system_prompt
        if (choice := getattr(agent, "_route_pool_choice", None)) is not None:
            choice.commit()  # the voice model takes the turn: its pool key is now in use
        from agent.chat_completion_helpers import rewrite_prompt_model_identity
        rewrite_prompt_model_identity(agent, agent.model, agent.provider)
        agent._turn_route_task = task
        logger.info("Turn routed to %s (%s)", agent.model, agent.provider)
    # Binding another model resolves its profile effort; an unset route effort must
    # still follow the session's live choice, not a newly resolved config default.
    agent.reasoning_config = _voice_reasoning(agent, effort) if effort is not None else state["reasoning_config"]
    return agent._cached_system_prompt or system_prompt


class _SessionRuntimeView:
    """``agent`` with the session's own route and effort in place of a live voice turn's."""

    def __init__(self, agent: Any, state: dict[str, Any]) -> None:
        snapshot = state.get("snapshot") or {}
        own = {name: snapshot[name] for name in
               ("model", "provider", "requested_provider", "base_url", "api_mode") if name in snapshot}
        if "anthropic_base_url" in snapshot:
            own["_anthropic_base_url"] = snapshot["anthropic_base_url"]
        if state.get("cached_system_prompt") is not None:
            own["_cached_system_prompt"] = state["cached_system_prompt"]
        own["reasoning_config"] = state.get("reasoning_config")
        self.__dict__.update(_agent=agent, _own=own)

    def __getattr__(self, name: str) -> Any:
        own = self.__dict__["_own"]
        return own[name] if name in own else getattr(self.__dict__["_agent"], name)


def session_runtime_view(agent: Any) -> Any:
    """What a surface reports or persists as the SESSION's model and effort. Mid voice turn the agent
    runs on the voice route (often reasoning off); reported as the chat's own setting, Desktop adopted
    it into the composer, and every new chat it opened inherited reasoning off."""
    state = getattr(agent, "_voice_route_state", None)
    return _SessionRuntimeView(agent, state) if state else agent


def session_route_view(agent: Any) -> Any:
    """The agent as the SESSION's own route: a voice turn's route and a turn-scoped provider fallback both
    leave the live fields on another model until the next turn restores the primary, so what is saved in
    between must be the primary snapshot, never the route standing in for it."""
    view = session_runtime_view(agent)
    primary = getattr(agent, "_primary_runtime", None)
    if getattr(agent, "_provider_fallback_active", False) is True and isinstance(primary, dict) and primary.get("model"):
        from agent.route_binding import reasoning_after_restore
        view = _SessionRuntimeView(view, {"snapshot": primary, "reasoning_config": reasoning_after_restore(view, primary)})
    return view


def next_turn_view(agent: Any) -> Any:
    """What a surface shows as the chat's model: the route its next turn starts on. A fallback serves one
    turn, so that is the primary again, except while a cooldown keeps the fallback answering. Showing the
    fallback after its turn made Desktop mark it as selected, so picking it did nothing (#174389)."""
    from agent.fallback_cooldown import primary_still_benched
    return session_runtime_view(agent) if primary_still_benched(agent) else session_route_view(agent)


def end_voice_turn_route(agent: Any) -> None:
    """Undo ``begin_voice_turn_route`` (idempotent; every turn exit calls it)."""
    state = getattr(agent, "_voice_route_state", None)
    unrouted = getattr(agent, "_voice_turn_unrouted", False)
    if not (state or unrouted):
        return
    if getattr(agent, "_turn_received_provider_response", False) and not getattr(agent, "_fallback_activated", False):
        # The last accepted request's reasoning; an omitted one (None) is the configured effort,
        # which the copied verdicts omit again.
        accepted = getattr(agent, "_accepted_wire_reasoning", None)
        agent._voice_review_reasoning = {
            "route": _runtime_key(agent),
            "reasoning_config": copy.deepcopy(agent.reasoning_config if accepted is None else accepted),
            "verdicts": {name: copy.deepcopy(getattr(agent, name)) for name in _REASONING_VERDICTS if hasattr(agent, name)},
        }
    if not state:
        # A voice turn on the session's own route and effort: an effort the user set while it ran stays.
        agent._voice_turn_unrouted = False
        return
    agent._voice_route_state = None
    agent._turn_route_task = ""
    try:
        if "snapshot" in state:
            if getattr(agent, "_reasoning_floor_required", False):
                # The voice model 400'd on the disable this turn: start the next voice turn at the floor.
                from agent.auxiliary_reasoning_floor import remember_reasoning_floor
                remember_reasoning_floor(agent.provider, agent.base_url, {"model": agent.model}, None)
            _reinstall(agent, state)
    except Exception:
        logger.warning("Voice turn route restore failed; the next turn re-resolves the main runtime",
                       exc_info=True)
        agent._fallback_activated = True  # restore_primary_runtime takes it from here
    agent.reasoning_config = state["reasoning_config"]
