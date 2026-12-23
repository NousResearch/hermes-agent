"""Todo reminders: keep the model's task list in play during long work.

The todo tool only helps if the model keeps using it, and nothing in the loop
brought the list back up once it was written. This module decides, from the
per-turn counters in ``agent/todo_activity.py``, when to say something:

- **Stop-time reminder.** The model tries to end its turn while items are
  still pending or in progress. The loop holds the reply (it is still shown
  and persisted as an interim message) and sends one synthetic follow-up
  listing the open items, exactly like the verify-on-stop gate.
- **Mid-run nudge.** After many state-changing tool calls (terminal,
  execute_code, patch, write_file) without a list update, one line is
  appended to the newest tool result — the same channel /steer uses, so no
  message is inserted and the prompt cache is untouched.

Guards keep both quiet when they would be noise:

- Only lists that were part of this turn's work: the list was written this
  turn, or the agent changed something (terminal, code, file writes). A list
  left open in an earlier turn does not fire on "thanks" or "hi".
- A reply that asks the user something (English or French question/cue,
  options plus a recommendation, any non-ASCII line ending in "?") is a
  legitimate stop.
- Background processes that will wake the agent (notify_on_complete or a
  watch pattern) mean the turn is waiting, not finished.
- ``[SILENT]`` replies (cron "nothing to report") never trigger.
- At most ``todo.reminders_max`` reminders per user turn (default 3), and
  after a reminder the next stop only reminds again if the agent ran a tool
  in between: a model that only acknowledges gets one reminder, not three.

Config (``config.yaml``)::

    todo:
      reminders: true          # stop-time reminder; false also disables nudges
      reminders_max: 3
      mid_run_nudges: capped   # off | capped (2 per list update) | backoff
      eager: off               # off | suggest: plan-first note on a session's first task

Ported from oh-my-pi's TodoTracker (packages/coding-agent/src/session/
todo-tracker.ts), adapted to Hermes' turn loop.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any, Optional

from agent.todo_activity import get_activity, open_items

logger = logging.getLogger(__name__)

SILENT_REPLY = "[SILENT]"
_MAX_LISTED_ITEMS = 12


MID_RUN_NUDGE_MODES = ("off", "capped", "backoff")
EAGER_MODES = ("off", "suggest")
# State-changing calls without a list update before the first nudge.
MID_RUN_NUDGE_THRESHOLD = 12
# capped: nudges allowed until the list is written again.
MID_RUN_NUDGE_CAP = 2
# backoff: the runway doubles after each ignored nudge, up to 2**4 x 12.
MID_RUN_NUDGE_MAX_DOUBLINGS = 4


@dataclass(frozen=True)
class TodoReminderSettings:
    reminders: bool = True
    reminders_max: int = 3
    mid_run_nudges: str = "capped"
    eager: str = "off"

    @classmethod
    def from_config(cls, section: Any) -> TodoReminderSettings:
        section = section if isinstance(section, dict) else {}
        reminders = _as_bool(section.get("reminders"), cls.reminders)
        try:
            reminders_max = int(section.get("reminders_max", cls.reminders_max))
        except (TypeError, ValueError):
            reminders_max = cls.reminders_max
        mode = section.get("mid_run_nudges", cls.mid_run_nudges)
        if isinstance(mode, bool):
            mode = "capped" if mode else "off"
        mode = str(mode).strip().lower()
        if mode not in MID_RUN_NUDGE_MODES:
            mode = cls.mid_run_nudges
        eager = section.get("eager", cls.eager)
        if isinstance(eager, bool):
            eager = "suggest" if eager else "off"
        eager = str(eager).strip().lower()
        if eager not in EAGER_MODES:
            eager = cls.eager
        return cls(
            reminders=reminders,
            reminders_max=max(0, reminders_max),
            mid_run_nudges=mode,
            eager=eager,
        )


def _as_bool(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        token = value.strip().lower()
        if token in {"1", "true", "yes", "on"}:
            return True
        if token in {"0", "false", "no", "off"}:
            return False
    return default


def todo_available(agent: Any) -> bool:
    """Whether the model can call todo_list this session (directly or via the tool_call bridge)."""
    from tools.todo_tool import is_todo_tool_name

    names = getattr(agent, "valid_tool_names", None) or ()
    if any(is_todo_tool_name(name) for name in names):
        return True
    from session_rules.recovery import TOOL_CALL_NAME

    if TOOL_CALL_NAME not in names:
        return False
    # Deferred behind the tool_call bridge: same scope as tool_executor._tool_search_scoped_names
    # (not imported here: the system prompt calls this before the first API call, and
    # tool_executor is deliberately loaded later).
    from tools import deferral, schemas

    try:
        scoped = deferral.scoped_deferrable_names(schemas.get_tool_definitions(
            enabled_toolsets=getattr(agent, "enabled_toolsets", None),
            disabled_toolsets=getattr(agent, "disabled_toolsets", None),
            quiet_mode=True, skip_tool_search_assembly=True,
        ) or [])
    except Exception:  # unknown scope: treat todo_list as unavailable
        logger.debug("todo_available: tool scope lookup failed", exc_info=True)
        return False
    return any(is_todo_tool_name(name) for name in scoped)


def get_settings(agent: Any) -> TodoReminderSettings:
    """The agent's ``todo`` settings, read from config.yaml once per agent."""
    settings = getattr(agent, "_todo_reminder_settings", None)
    if isinstance(settings, TodoReminderSettings):
        return settings
    try:
        from hermes_cli.config import load_config_readonly

        settings = TodoReminderSettings.from_config(load_config_readonly().get("todo"))
    except Exception:  # an unreadable config keeps the defaults
        logger.debug("todo settings: config unreadable, using defaults", exc_info=True)
        settings = TodoReminderSettings()
    agent._todo_reminder_settings = settings
    return settings


# ---------------------------------------------------------------------------
# "Is the reply waiting for the user?"
# ---------------------------------------------------------------------------

_LIST_PREFIX_RE = re.compile(r"^(?:>\s*)?(?:(?:[-*+]|\d+[.)])\s+)*")
_EMPHASIS_RE = re.compile(r"(\*\*|__|\*|_)(.+?)\1")
_PROMPT_LABEL_RE = re.compile(r"^(?:q(?:uestion)?|ask)\s*\d*\s*[:.)-]\s*", re.IGNORECASE)
_OPTION_LINE_RE = re.compile(r"^(?:[-*+]|\d+[.)])\s+\S")
_QUESTION_END_RE = re.compile(r"[?？]\s*[)\]\"'»”]*\s*$")
_QUESTION_WORD_RE = re.compile(
    r"^(?:what|which|when|where|why|how|who|whom|whose|do|does|did|can|could|would|will|"
    r"should|is|are|am|may|shall|want|"
    # French
    r"est-ce|quel|quelle|quels|quelles|quand|où|pourquoi|comment|qui|que|qu'|"
    r"veux-tu|voulez-vous|peux-tu|pouvez-vous|dois-je|faut-il|souhaites-tu|souhaitez-vous)\b",
    re.IGNORECASE,
)
_ADDRESS_RE = re.compile(r"\b(?:you|your|we|our|tu|vous|ton|ta|tes|votre|vos|nous)\b", re.IGNORECASE)
_RESPONSE_CUE_RE = re.compile(
    r"^(?:please\s+|merci\s+de\s+)?(?:confirm|reply|choose|pick|decide|advise|answer|approve|"
    r"let\s+me\s+know|tell\s+me|ping\s+me|"
    r"confirme[zs]?|réponds|répondez|choisis|choisissez|dis-moi|dites-moi|"
    r"fais-moi\s+signe|faites-moi\s+signe|laisse-moi\s+savoir|tiens-moi\s+au\s+courant)\b"
    r"|^(?:if|once|when)\s+you\s+(?:confirm|approve|agree|allow|ok|okay|give)\b"
    r"|^(?:si|dès\s+que|quand)\s+(?:tu|vous)\s+(?:confirmes?|confirmez|approuves?|approuvez|valides?|validez)\b",
    re.IGNORECASE,
)
_RECOMMENDATION_RE = re.compile(
    r"^(?:➡️?|(?:i(?:'d| would)?\s+recommend|(?:my\s+)?recommendation|recommended\s*:|"
    r"je\s+recommande|ma\s+recommandation|recommandé\s*:))",
    re.IGNORECASE,
)
_NON_ASCII_RE = re.compile(r"[^\x00-\x7F]")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?…])\s+|(?<=[。！？])")


def _clean_line(line: str) -> str:
    text = _LIST_PREFIX_RE.sub("", line.strip()).strip()
    text = _PROMPT_LABEL_RE.sub("", text).strip()
    text = _EMPHASIS_RE.sub(r"\2", text).strip()
    return text


def _is_question(sentence: str) -> bool:
    text = _clean_line(sentence)
    if not _QUESTION_END_RE.search(text):
        return False
    return bool(
        _QUESTION_WORD_RE.search(text)
        or _ADDRESS_RE.search(text)
        or _NON_ASCII_RE.search(text)
    )


def _is_cue(sentence: str) -> bool:
    return bool(_RESPONSE_CUE_RE.search(_clean_line(sentence).rstrip(".!")))


def reply_awaits_user(text: Optional[str]) -> bool:
    """Whether a final reply hands control back to the user.

    Looks at the closing paragraph: a question addressed to the user, an
    explicit cue ("let me know", "dis-moi", "if you confirm, I'll..."), or a
    list of options under a question. A self-answered rhetorical question
    followed by more prose does not count.
    """
    if not text or not text.strip():
        return False
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
    last = paragraphs[-1]
    lines = [ln.strip() for ln in last.splitlines() if ln.strip()]

    # Options closing the reply: look at the line introducing them.
    option_count = 0
    while lines and _OPTION_LINE_RE.match(lines[-1]):
        option_count += 1
        lines.pop()
    if option_count:
        intro = lines[-1] if lines else (paragraphs[-2] if len(paragraphs) > 1 else "")
        return option_count >= 2 and (_is_question(intro) or _is_cue(intro))

    if not lines:
        return False
    sentences = [s for s in _SENTENCE_SPLIT_RE.split(lines[-1]) if s.strip()]
    tail = sentences[-2:] if sentences else [lines[-1]]
    if any(_is_cue(s) or _is_question(s) for s in tail):
        return True

    # A recommendation answering a question in the paragraph above still
    # leaves the choice with the user.
    if len(paragraphs) > 1 and _RECOMMENDATION_RE.search(_clean_line(lines[0])):
        prev_lines = [ln for ln in paragraphs[-2].splitlines() if ln.strip()]
        if prev_lines and (_is_question(prev_lines[-1]) or _is_cue(prev_lines[-1])):
            return True
    return False


# ---------------------------------------------------------------------------
# Wake sources
# ---------------------------------------------------------------------------

def has_pending_wake(task_id: Optional[str]) -> bool:
    """Whether a running background process will wake this agent on its own.

    A process started with ``notify_on_complete`` or watch patterns delivers a
    notification when it finishes or matches; the turn ending now is the
    agent waiting for it, not abandoning its list.
    """
    if not task_id:
        return False
    try:
        from terminal_backends.process_registry import process_registry

        sessions = process_registry.list_sessions(task_id=task_id)
    except Exception:  # registry unavailable: assume nothing will wake the agent
        logger.debug("todo reminder: process registry lookup failed", exc_info=True)
        return False
    for entry in sessions:
        if entry.get("status") != "running":
            continue
        if entry.get("notify_on_complete") or entry.get("watch_patterns"):
            return True
    return False


# ---------------------------------------------------------------------------
# Stop-time reminder
# ---------------------------------------------------------------------------

def reset_turn(agent: Any) -> None:
    agent._todo_stop_reminders = 0


def _format_items(items: list[dict[str, str]]) -> str:
    shown = items[:_MAX_LISTED_ITEMS]
    lines = [f"- [{item['status']}] {item['id']}. {item['content']}" for item in shown]
    if len(items) > len(shown):
        lines.append(f"- ... and {len(items) - len(shown)} more")
    return "\n".join(lines)


def build_stop_reminder(
    agent: Any,
    final_response: Optional[str],
    *,
    task_id: Optional[str] = None,
) -> Optional[str]:
    """Return the follow-up to send when the model stops with open todos.

    Returns None when no reminder is due. A returned reminder has already
    been counted against this turn's budget.
    """
    settings = get_settings(agent)
    if not settings.reminders or settings.reminders_max <= 0:
        return None
    if not todo_available(agent):
        return None
    sent = int(getattr(agent, "_todo_stop_reminders", 0) or 0)
    if sent >= settings.reminders_max:
        return None

    activity = get_activity(agent)
    if sent > 0 and not activity.tool_progress_since_reminder:
        logger.debug("todo reminder: previous reminder got no tool progress; staying quiet")
        return None
    if activity.todo_writes == 0 and activity.state_changes == 0:
        return None

    items = open_items(getattr(agent, "_todo_store", None))
    if not items:
        return None
    if (final_response or "").strip() == SILENT_REPLY:
        return None
    if reply_awaits_user(final_response):
        logger.debug("todo reminder: reply waits for the user; skipping (%d open)", len(items))
        return None
    if has_pending_wake(task_id):
        logger.debug("todo reminder: background work will wake the agent; skipping")
        return None

    sent += 1
    agent._todo_stop_reminders = sent
    activity.tool_progress_since_reminder = False
    logger.info("todo reminder %d/%d: %d open item(s)", sent, settings.reminders_max, len(items))
    return (
        f"[System: You ended your turn with {len(items)} open item(s) on your todo list:\n"
        f"{_format_items(items)}\n\n"
        "Keep working on them, or update the list: mark finished items done and "
        "drop the ones that no longer apply. If you need the user to decide "
        "something first, ask them directly. "
        f"(Reminder {sent}/{settings.reminders_max})]"
    )


# ---------------------------------------------------------------------------
# Mid-run nudge
# ---------------------------------------------------------------------------

def take_mid_run_nudge(agent: Any) -> Optional[str]:
    """Return the one-line nudge if one is due now, counting it as sent."""
    settings = get_settings(agent)
    if not settings.reminders or settings.mid_run_nudges == "off":
        return None
    if not todo_available(agent):
        return None
    activity = get_activity(agent)
    sent = activity.mid_run_nudges
    if settings.mid_run_nudges == "capped":
        if sent >= MID_RUN_NUDGE_CAP:
            return None
        threshold = MID_RUN_NUDGE_THRESHOLD
    else:
        threshold = MID_RUN_NUDGE_THRESHOLD * 2 ** min(sent, MID_RUN_NUDGE_MAX_DOUBLINGS)
    if activity.state_changes_since_todo < threshold:
        return None
    items = open_items(getattr(agent, "_todo_store", None))
    if not items:
        return None
    activity.mid_run_nudges = sent + 1
    activity.state_changes_since_todo = 0
    logger.info("todo mid-run nudge %d: %d open item(s)", sent + 1, len(items))
    noun = "item is" if len(items) == 1 else "items are"
    return (
        f"\n\n[Todo: {len(items)} {noun} still open on your todo list. If you "
        "finished one since your last update, mark it done now; otherwise keep "
        "working.]"
    )


def apply_mid_run_nudge_to_tool_results(agent: Any, messages: list, num_tool_msgs: int) -> None:
    """Append a due nudge to the newest tool result of the batch just run.

    Nothing is inserted: role alternation and the cached prefix are kept, and
    the note rides the result the model reads next (like a /steer). Never
    raises: a failed nudge must not break the tool batch.
    """
    try:
        _apply_mid_run_nudge(agent, messages, num_tool_msgs)
    except Exception:  # optional guidance; the batch goes on without it
        logger.debug("todo mid-run nudge failed", exc_info=True)


def _apply_mid_run_nudge(agent: Any, messages: list, num_tool_msgs: int) -> None:
    if num_tool_msgs <= 0 or not messages:
        return
    target = None
    for j in range(len(messages) - 1, max(len(messages) - num_tool_msgs - 1, -1), -1):
        msg = messages[j]
        if isinstance(msg, dict) and msg.get("role") == "tool":
            target = msg
            break
    if target is None:
        return
    nudge = take_mid_run_nudge(agent)
    if not nudge:
        return
    content = target.get("content", "")
    if isinstance(content, str):
        target["content"] = content + nudge
    elif isinstance(content, list):
        target["content"] = [*content, {"type": "text", "text": nudge.lstrip()}]
    else:
        target["content"] = f"{content or ''}{nudge}"


# ---------------------------------------------------------------------------
# Eager planning note (opt-in)
# ---------------------------------------------------------------------------

EAGER_PLAN_NOTE = (
    "[Planning: if this request takes 3 or more steps, first lay out a todo "
    "list that covers it end to end, from investigation through verification, "
    "in the same response as your first real tool call; then keep working.]"
)


def eager_plan_note(agent: Any, user_message: Any, *, is_first_turn: bool) -> Optional[str]:
    """Plan-first note for a session's first task, when ``todo.eager: suggest``.

    Rides the API copy of the user message (like plugin context), so the
    stored message and the system prompt are unchanged. Skipped for questions
    and exclamations (likely not a task), when a list already exists, and
    after the first user turn.
    """
    if get_settings(agent).eager != "suggest" or not is_first_turn:
        return None
    if not todo_available(agent):
        return None
    store = getattr(agent, "_todo_store", None)
    if store is not None and store.has_items():
        return None
    if not isinstance(user_message, str):
        return None
    text = user_message.strip()
    if not text or text.endswith(("?", "!", "？", "！")):
        return None
    return EAGER_PLAN_NOTE
