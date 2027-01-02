"""Next-prompt suggestions: the message the user is most likely to type after a finished turn.

After a person's turn ends with a text reply, the turn's request inputs are captured on the turn
thread (:func:`capture_after_turn`). Once the session is idle, its owner spends that capture on ONE
text-only request on the session's own model (:func:`predict`, through
:func:`agent.side_question_request.ask_text_only`): the system prompt, ``tools[]``, reasoning
settings and transcript are the turn's, byte for byte, plus one user message asking for the
prediction, so the request reads the turn's warm prompt cache. Nothing is written to the
transcript, the system prompt or the tool list, and tools in the reply are dropped, never run.
The owner publishes the answer as a ``prompt.suggestion`` event that composers show as ghost text
(``apps/shared/src/prompt-suggestion.ts``); accepting it only fills the draft.

``display.prompt_suggestions`` (default on) turns the feature off. A model on a local server gets
no prediction: the request would hold the conversation's slot there.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from typing import Any, Literal, Optional

from agent.prompt_caching import declared_cache_spec

logger = logging.getLogger(__name__)

TASK = "prompt_suggestion"
_ATTR = "_prompt_suggestion_capture"
# The surfaces whose viewers have a composer to put the suggestion in (the agent's ``platform`` on
# a local session is the surface that started it).
_COMPOSER_PLATFORMS = frozenset({"cli", "tui", "desktop"})
_TIMEOUT_SECONDS = 15.0
_MAX_CHARS = 120
_MAX_WORDS = 14
# A reply longer than this is re-read uncached by the prediction request: not worth it.
_MAX_UNCACHED_TAIL_TOKENS = 8000
# A one-line guess needs little thought; asked for only where it keeps the cache (see ask_text_only).
_EFFORT = "low"
# After this many suggestions in a row the user did not take, predict only every
# _BACKOFF_EVERY-th eligible turn until one is taken again: an unused guess still costs a request.
_BACKOFF_AFTER = 20
_BACKOFF_EVERY = 10
_BACKOFF_ATTR = "_prompt_suggestion_backoff"
_CAPTURE_SCOPES: dict[str, Optional[str]] = {}  # turn_id -> workspace scope hash (survives agent GC)


@dataclass
class _Backoff:
    offered: Optional[str] = None  # the suggestion last published for this agent's session
    accepted_offer: Optional[str] = None  # set when a composer reports Tab/Right accept on ``offered``
    misses: int = 0  # published suggestions in a row the next user message did not start with
    skipped: int = 0  # eligible turns since the back-off began

PROMPT = (
    "Predict the next message the user will type in this chat, in their own voice. "
    "Reply with only that message: one line of 2 to 12 words, no quotes, no tools. "
    "Reply NONE only if there is no plausible follow-up."
)

_LABEL = re.compile(r"^(?:suggestion|prediction|next|user|me)\s*:\s*", re.IGNORECASE)
# The assistant talking, not the user: "I'll run it", "Let me check", "Here's the diff", "You can...".
_ASSISTANT_VOICE = re.compile(r"^(?:i'll|i will|let me|here's|here is|you can|you could|you should)\b", re.IGNORECASE)
_NO_ANSWER = frozenset({"none", "no suggestion", "nothing", "n/a"})


def enabled() -> bool:
    from hermes_cli.config import cfg_get, load_config_readonly
    from utils import is_truthy_value

    try:
        return is_truthy_value(cfg_get(load_config_readonly(), "display", "prompt_suggestions", default=True))
    except Exception:
        logger.debug("prompt suggestions: config unreadable, off for this turn", exc_info=True)
        return False


def _message_text(message: dict[str, Any]) -> str:
    from session_rules.turns import flatten_message_text

    content = message.get("content")
    return (content if isinstance(content, str) else flatten_message_text(content) or "").strip()


def _on_local_server(agent: Any) -> bool:
    """The session's model is served by a local server (llama.cpp, Ollama or vLLM on this machine or a
    private network). A conversation has one slot or queue there: the prediction would hold it for
    up to its timeout, and a message sent meanwhile is read again from the start. A provider that
    declares its cache spec is a hosted API behind a local address (an external process)."""
    from agent.model_metadata import is_local_endpoint

    base_url = str(getattr(agent, "base_url", "") or "")
    return is_local_endpoint(base_url) and declared_cache_spec(str(getattr(agent, "provider", "") or ""), base_url) is None


def _worth_predicting(agent: Any, messages: list[dict[str, Any]]) -> bool:
    """The turn ended on a text reply, the conversation has some history, and the provider
    caches prompts (the request replays the whole transcript) without tying the conversation to
    one slot of a local server."""
    if not messages or _on_local_server(agent):
        return False
    last = messages[-1]
    if not isinstance(last, dict) or last.get("role") != "assistant" or last.get("tool_calls"):
        return False
    if not _message_text(last):
        return False
    if sum(1 for m in messages if isinstance(m, dict) and m.get("role") == "assistant") < 2:
        return False
    usage = getattr(agent, "_last_turn_usage", None) or {}
    cached = int(usage.get("cache_read_tokens") or 0) + int(usage.get("cache_write_tokens") or 0)
    return cached > 0 and int(usage.get("output_tokens") or 0) <= _MAX_UNCACHED_TAIL_TOKENS


def _last_user_text(messages: list[dict[str, Any]]) -> str:
    last_user = next((m for m in reversed(messages) if isinstance(m, dict) and m.get("role") == "user"), None)
    return _message_text(last_user) if last_user is not None else ""


def _backoff(agent: Any) -> _Backoff:
    state = getattr(agent, _BACKOFF_ATTR, None)
    if state is None:
        state = _Backoff()
        setattr(agent, _BACKOFF_ATTR, state)
    return state


def _taken(user_text: str, offered: str) -> bool:
    """True when ``user_text`` starts with ``offered`` on a word boundary (accepted, maybe extended)."""
    text, guess = user_text.casefold(), offered.casefold()
    return text == guess or (text.startswith(guess) and not text[len(guess)].isalnum())


def _agent_scope(agent: Any) -> Optional[str]:
    """Privacy-safe workspace scope hash derived from ``agent.session_cwd`` (never raises)."""
    from agent.prompt_suggestion.habits import workspace_scope

    raw = None
    if agent is not None:
        raw = getattr(agent, "session_cwd", None) or getattr(agent, "cwd", None)
    if not raw:
        try:
            raw = os.getcwd()
        except OSError:
            return None
    return workspace_scope(raw)


def _score_offer(state: _Backoff, messages: list[dict[str, Any]]) -> tuple[Optional[str], bool]:
    """Settle the previous turn's published suggestion against the message the user sent next."""
    offered, state.offered = state.offered, None
    accepted_offer, state.accepted_offer = state.accepted_offer, None
    if offered is None:
        return None, False
    was_accepted = bool(accepted_offer and accepted_offer.casefold() == offered.casefold())
    if _taken(_last_user_text(messages), offered):
        state.misses = state.skipped = 0
    else:
        state.misses += 1
    return offered, was_accepted


def note_feedback(
    agent: Any,
    *,
    action: Literal["accept", "dismiss"],
    text: str,
    turn_id: Optional[str] = None,
) -> bool:
    """Record an explicit composer accept or Esc dismiss on the owning session's agent."""
    del turn_id  # matched against the active offer; kept in signature for wire contract parity
    cleaned = (text or "").strip()
    if agent is None or not cleaned or action not in ("accept", "dismiss"):
        return False
    state = _backoff(agent)
    if state.offered is None or state.offered.casefold() != cleaned.casefold():
        return False
    if action == "accept":
        state.accepted_offer = state.offered
        return True
    # Explicit Esc dismiss: void the pending offer so a later hand-typed match is never
    # mis-scored as an accept, and immediately suppress in the owning profile's habit store.
    dismissed = state.offered
    state.offered = None
    state.accepted_offer = None
    if enabled():
        from agent.prompt_suggestion.habits import record_suggestion_dismissed

        record_suggestion_dismissed(dismissed, scope=_agent_scope(agent))
    return True


def _ineligible_turn(agent: Any) -> bool:
    """True when this turn has no interactive composer waiting on it."""
    from agent.side_question_lease import is_unattended_turn
    from gateway.session_finite import is_finite_turn

    return (is_unattended_turn(agent) or is_finite_turn()
            or getattr(agent, "platform", None) not in _COMPOSER_PLATFORMS)


def score_previous_offer(agent: Any, messages: list[dict[str, Any]]) -> None:
    """Settle any published suggestion from the prior turn against this turn's user message, even
    when this turn ends interrupted or empty (so the offer is never scored against a later turn)."""
    if _ineligible_turn(agent):
        return
    state = getattr(agent, _BACKOFF_ATTR, None)
    offered, was_accepted = (
        _score_offer(state, messages) if state is not None and state.offered is not None else (None, False)
    )
    if enabled():
        from agent.prompt_suggestion.habits import record_turn_outcome

        record_turn_outcome(
            user_text=_last_user_text(messages),
            offered=offered,
            accepted=was_accepted,
            scope=_agent_scope(agent),
        )


def _due(state: _Backoff) -> bool:
    if state.misses < _BACKOFF_AFTER:
        return True
    state.skipped += 1
    return state.skipped % _BACKOFF_EVERY == 0


def note_published(capture: Any, text: str) -> None:
    """Record the suggestion composers now show, to score it against the user's next message.
    Called under the session's event lock, so it lands before the next turn starts."""
    agent = capture.parent_ref()
    if agent is not None:
        state = _backoff(agent)
        state.offered = text
        state.accepted_offer = None


def capture_after_turn(agent: Any, messages: list[dict[str, Any]], turn_id: str, *,
                       capture: Any = None) -> None:
    """On the turn thread, after a text reply: keep this turn's request inputs for the owner's
    idle prediction, or clear the previous turn's when this one does not qualify. Pass an existing
    ``SideQuestionCapture`` when the turn already built one, to avoid copying the transcript twice."""
    from agent.prompt_suggestion.habits import record_turn_outcome
    from agent.side_question_request import capture_turn

    setattr(agent, _ATTR, None)
    if _ineligible_turn(agent):
        return
    state = _backoff(agent)
    offered, was_accepted = _score_offer(state, messages)
    if not enabled():
        return
    scope = _agent_scope(agent)
    record_turn_outcome(
        user_text=_last_user_text(messages),
        offered=offered,
        accepted=was_accepted,
        scope=scope,
    )
    if not _worth_predicting(agent, messages) or not _due(state):
        return
    cap = capture if capture is not None else capture_turn(agent, messages, turn_id)
    if cap is not None and turn_id:
        if len(_CAPTURE_SCOPES) >= 64:
            _CAPTURE_SCOPES.pop(next(iter(_CAPTURE_SCOPES)))
        _CAPTURE_SCOPES[turn_id] = scope
    setattr(agent, _ATTR, cap)


def take_capture(agent: Any) -> Any:
    """The capture of ``agent``'s latest turn, once; None when that turn did not qualify or a later
    turn has started since."""
    capture = getattr(agent, _ATTR, None)
    if capture is None:
        return None
    setattr(agent, _ATTR, None)
    return capture if capture.turn_id == getattr(agent, "_current_turn_id", None) else None


def _rejection(text: Optional[str], messages: list[dict[str, Any]]) -> tuple[Optional[str], str]:
    """``(suggestion, "")`` for a usable reply, else ``(None, why)``."""
    if not text:
        return None, "empty"
    candidate = _LABEL.sub("", text.strip()).strip().strip("\"'“”‘’`").strip()
    if not candidate or candidate.lower().rstrip(".!") in _NO_ANSWER:
        return None, "no answer"
    if "\n" in candidate or len(candidate) > _MAX_CHARS or len(candidate.split()) > _MAX_WORDS:
        return None, "not one short line"
    if candidate[0] in "[(<#*>-|" or "**" in candidate:
        return None, "markup"
    if _ASSISTANT_VOICE.match(candidate):
        return None, "assistant voice"
    if _last_user_text(messages).lower() == candidate.lower():
        return None, "repeats the last prompt"
    return candidate, ""


def clean_suggestion(text: Optional[str], messages: list[dict[str, Any]]) -> Optional[str]:
    """The model's reply as a composer suggestion, or None when it is not one: empty or NONE,
    several lines, too long, markup, a label, the assistant's own voice, or the user's last
    message again (accepting it would drop whatever that message carried, such as images)."""
    return _rejection(text, messages)[0]


def build_prediction_prompt(*, scope: Optional[str] = None) -> str:
    """The trailing uncached prediction prompt, enriched with promoted cross-session user habits."""
    from agent.prompt_suggestion.habits import format_habit_context, top_habits

    return PROMPT + format_habit_context(top_habits(scope=scope))


def predict(capture: Any) -> Optional[str]:
    """Run the prediction request for ``capture``; the suggestion, or None. Call inside a copy of
    ``capture.context`` so the request runs under the turn's profile."""
    from agent.side_question_request import ask_text_only

    turn_id = getattr(capture, "turn_id", None)
    scope = _CAPTURE_SCOPES.pop(turn_id, None) if isinstance(turn_id, str) else None
    if scope is None:
        parent_ref = getattr(capture, "parent_ref", None)
        agent = parent_ref() if callable(parent_ref) else None
        scope = _agent_scope(agent) if agent is not None else None
    answer = ask_text_only(capture, build_prediction_prompt(scope=scope), timeout=_TIMEOUT_SECONDS, task=TASK,
                           reasoning_effort=_EFFORT, skip_cache_write=True)
    suggestion, why = _rejection(answer, capture.messages)
    if why:
        logger.info("prompt suggestion dropped (%s, %d chars)", why, len(answer or ""))
    return suggestion
