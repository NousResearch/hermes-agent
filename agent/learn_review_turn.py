"""Read-only runtime for ``/learn --propose`` and ``/learn --revise`` turns.

The /learn builder (``agent/learn_prompt.py``) opens a proposal turn's prompt with a marker:
``[/learn:propose]`` or ``[/learn:revise]`` (optionally followed by a space and a revision id).
That turn must not change anything, whatever the model does: the prompt only asks for it, so this
module enforces it in the runtime, for that one turn only.

* :func:`begin_turn` / :func:`end_turn` bracket one ``run_conversation`` call; the mode is read from
  THAT turn's user message only (never from history), and cleared on every exit so the next turn
  runs with the full toolset.
* :func:`refusal` is the deny-by-default check every tool execution path calls: only
  :data:`READ_ONLY_TOOLS` run; anything else (writes, terminal, code, memory, skill_manage,
  delegation, the Tool Search bridge, MCP, plugins, a name the model invented) is refused.
* :func:`filter_tool_schemas` drops every other tool from the request the model sees.
* :func:`suppresses_learning_side_effects` turns off the turn-end memory sync and the background
  memory/skill review, which would otherwise write from the proposal turn.
* :func:`render_review` is the single hook for the final answer of a review turn.
"""

from __future__ import annotations

import contextvars
import re
from typing import Any, Optional

PROPOSE = "propose"
REVISE = "revise"

# Narrow discovery only: local reads, skill reads, a page fetch. Nothing that runs code, writes,
# delegates, reaches a bridge, or acts for the user.
READ_ONLY_TOOLS = frozenset({"read_file", "search_files", "skill_view", "skills_list", "web_extract"})

# The marker opens a line, after at most a shared-session sender label (``[Alice] `` from
# gateway.session.label_shared_sender); gateways may put reply / media / channel notes on lines above
# it. A marker quoted mid-line (a user asking about it) is not a proposal turn.
_MARKER_RE = re.compile(r"(?m)^[ \t]*(?:\[[^\]\n]*\][ \t]+)?\[/learn:(propose|revise)\](?=\s|$)")

_active: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar("learn_review_mode", default=None)

_REFUSAL = (
    "{tool} is not available in a /learn proposal turn: this turn is read-only and nothing may be "
    "written, run or saved until the user approves a proposal. Available here: {allowed}. "
    "Show the proposal instead."
)


def _message_text(user_message: Any) -> str:
    if isinstance(user_message, str):
        return user_message
    if isinstance(user_message, list):
        return "\n".join(
            str(part.get("text") or "") for part in user_message
            if isinstance(part, dict) and part.get("type") in (None, "text", "input_text")
        )
    return ""


def detect_mode(user_message: Any) -> Optional[str]:
    """``"propose"`` / ``"revise"`` when this turn's message carries the marker, else ``None``."""
    match = _MARKER_RE.search(_message_text(user_message))
    return match.group(1) if match else None


def begin_turn(agent: Any, user_message: Any) -> contextvars.Token:
    """Set this turn's mode on the agent and the context (worker threads inherit the context)."""
    mode = detect_mode(user_message)
    agent._learn_review_mode = mode
    return _active.set(mode)


def end_turn(agent: Any, token: contextvars.Token) -> None:
    agent._learn_review_mode = None
    _active.reset(token)


def active_mode(agent: Any = None) -> Optional[str]:
    return _active.get() or (getattr(agent, "_learn_review_mode", None) if agent is not None else None)


def refusal(tool_name: str, agent: Any = None) -> Optional[str]:
    """Why *tool_name* may not run in this read-only turn, or ``None`` (always ``None`` outside one)."""
    if active_mode(agent) is None or tool_name in READ_ONLY_TOOLS:
        return None
    return _REFUSAL.format(tool=tool_name or "This tool", allowed=", ".join(sorted(READ_ONLY_TOOLS)))


def filter_tool_schemas(agent: Any, tools: Optional[list]) -> Optional[list]:
    """The request's tool list for this turn: unchanged outside a review turn, else only the
    read-only tools (``None`` when none of them is loaded)."""
    if active_mode(agent) is None or not tools:
        return tools
    kept = [t for t in tools if isinstance(t, dict) and (t.get("function") or {}).get("name") in READ_ONLY_TOOLS]
    return kept or None


def suppresses_learning_side_effects(agent: Any) -> bool:
    return active_mode(agent) is not None


def unsupported_runtime_message(agent: Any) -> Optional[str]:
    """A review turn on a runtime whose tool loop Hermes does not own is refused, not run."""
    if active_mode(agent) is not None and getattr(agent, "api_mode", "") == "codex_app_server":
        return (
            "/learn --propose cannot run on the codex app-server runtime: its own shell and file "
            "tools run outside Hermes, so the proposal turn could not be kept read-only. Switch to "
            "a Hermes-run model for this command."
        )
    return None


def render_review(agent: Any, user_message: Any, answer: Any) -> Any:
    """The final answer of a review turn, through ``agent.learn_prompt.render_review_answer`` when
    that hook exists. Rendering never blocks the answer: a failing hook returns it unchanged."""
    mode = active_mode(agent)
    if mode is None or not isinstance(answer, str) or not answer:
        return answer
    try:
        from agent import learn_prompt

        hook = getattr(learn_prompt, "render_review_answer", None)
        if callable(hook):
            rendered = hook(agent=agent, user_message=user_message, answer=answer, mode=mode)
            if isinstance(rendered, str) and rendered:
                return rendered
    except Exception:
        pass
    return answer
