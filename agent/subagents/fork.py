"""Forked delegate_task children (``tasks[i].fork: true``).

A forked child starts from the parent's conversation as it stood when the parent called delegate_task
(snapshot at launch): later parent messages never reach it. On the parent's own route it also sends the
parent's exact system prompt and ``tools[]``, so its first request reads the prompt cache the parent
already wrote. Tools a child may not use stay advertised (they are part of that cached prefix) and are
refused when called (``_fork_tool_refusals``, checked by ``agent.tool_executor._dispatch_authorized_once``).
"""

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass, field
from typing import Any, NamedTuple, Optional

logger = logging.getLogger("agent.subagents.spawn")  # log-record parity with the origin module

_HANDED_OFF = (
    "Forked: this delegation was handed to the subagent now reading this conversation (you). "
    "Your task is in the next message."
)
_NOT_AVAILABLE = "Not available: this call was still running in the parent when it forked you."

_FORK_NOTICE = (
    "[Forked subagent] The messages above are your parent agent's conversation, copied when it delegated to you. "
    "Every request in them was addressed to the parent and the parent is handling it, including any steps planned "
    "after this delegation: do NOT carry them out. You are the subagent that was just invoked; {delegation}"
    "Use the facts already established above and do not repeat work already done there. Do ONLY the task below, "
    "then give its result as your final answer (only the parent sees it). Your task:"
)
_LEAF_DELEGATION = "do not delegate further. "
_ORCHESTRATOR_DELEGATION = "delegate only parts of your own task. "
_REFUSED_TOOLS_NOTE = "These tools are listed above but refused here: {names}."

# Refusal reasons for the tools a delegated child never runs (agent.subagents.toolsets.DELEGATE_BLOCKED_TOOLS);
# any other advertised tool outside the child's own set gets the generic one.
_REFUSAL_REASONS = {
    "clarify": "a subagent cannot ask the user questions; state your assumption and continue",
    "memory": "a subagent cannot write shared memory; put the fact in your final answer instead",
    "delegate_task": "this subagent may not delegate (delegation.max_spawn_depth reached, or orchestrators are off)",
    "cronjob_manage": "a subagent cannot schedule work in the parent's name",
    "send_message": "a subagent cannot message other platforms",
}
_REFUSAL = ("Tool '{name}' is not available to this forked subagent: {reason}. It is listed only because the fork "
            "reuses the parent's tool list. Do not call it again.")

# The parent's durable-record bookkeeping: row ids, uids and repair counts name the PARENT's session rows, so a
# copy carrying them would make the child's store skip or retarget those rows. None of them reach the wire.
_DISPLAY_FIELDS = frozenset({"timestamp", "display_kind", "display_metadata"})

_PARITY_ATTRS = ("model", "provider", "base_url", "api_mode", "reasoning_config")


class ParentSnapshot(NamedTuple):
    """The parent's request inputs at the fork point (read-only copies): the rendered system prompt and its
    static tier, the ephemeral prompt appended to it, ``tools[]``, the transcript through the assistant turn that
    called delegate_task (in-flight round closed), and that turn's tool-call ids."""

    system_prompt: Optional[str]
    system_prompt_static: Optional[str]
    ephemeral_system_prompt: Optional[str]
    tools: Optional[list]
    messages: list
    tool_call_ids: tuple


@dataclass
class ForkState:
    """A child's fork: what its first run replays and what its result reports. ``fallback`` set = the child
    could not fork and runs blank; ``prefix`` is ``"shared"`` or why the parent's prefix was not adopted."""

    fallback: Optional[str] = None
    history: Optional[list] = None
    instructions: Optional[str] = None
    prefix: Optional[str] = None
    leaf: bool = True
    refused: dict = field(default_factory=dict)
    first_call: Optional[dict] = None

    def note_usage(self, usage: dict) -> None:
        """The first provider response's token buckets: how much of the forked prefix the cache served."""
        if self.first_call is None and self.fallback is None:
            self.first_call = {k: int(usage.get(f"{k}_tokens") or 0) for k in ("input", "cache_read", "cache_write")}

    def report(self) -> dict[str, Any]:
        if self.fallback is not None:
            return {"forked": False, "fork_fallback": self.fallback}
        out: dict[str, Any] = {"forked": True, "fork_prefix": self.prefix}
        if self.first_call is not None:
            out["fork_first_call_tokens"] = dict(self.first_call)
        return out


def _detach(message: Any) -> Any:
    from agent.message_metadata import PERSISTENCE_ONLY_MESSAGE_FIELDS
    from session_rules.turns import _DB_PERSISTED_MARKER

    if not isinstance(message, dict):
        return message
    dropped = (PERSISTENCE_ONLY_MESSAGE_FIELDS - _DISPLAY_FIELDS) | {_DB_PERSISTED_MARKER, "_absorbed_row_ids"}
    return {k: v for k, v in message.items() if k not in dropped}


def _close_in_flight_round(messages: list) -> tuple:
    """Answer the parent's in-flight tool calls inside the copy; the round's call ids, or ``()`` when the copy
    holds no in-flight delegate_task call (no live tool round: a direct caller, or a stale transcript).

    The parent is mid tool round: its last assistant message carries the delegate_task call being executed,
    which can never be answered inside the child. Left unanswered, sequence repair prunes it, the parent's
    pending user request merges into the child's goal turn, and the child redoes the parent's whole job.
    Recording the hand-off keeps the request visibly handled by the parent. Calls the parent already answered
    (an earlier call of a sequential round) keep their real results.
    """
    from session_rules.turns import coalesce_tool_call_id, tool_call_id_variants, tool_result_id_variants

    for idx in range(len(messages) - 1, -1, -1):
        msg = messages[idx]
        if msg.get("role") != "assistant" or not msg.get("tool_calls"):
            continue
        end = idx + 1
        while end < len(messages) and messages[end].get("role") == "tool":
            end += 1
        answered = set().union(*(tool_result_id_variants(m.get("tool_call_id")) for m in messages[idx + 1:end]))
        calls = [tc for tc in msg["tool_calls"] if isinstance(tc, dict) and coalesce_tool_call_id(tc)]
        open_calls = [tc for tc in calls if not tool_call_id_variants(tc) & answered]
        if not any((tc.get("function") or {}).get("name") == "delegate_task" for tc in open_calls):
            return ()
        messages[end:end] = [
            {
                "role": "tool",
                "tool_call_id": coalesce_tool_call_id(tc),
                "content": _HANDED_OFF if (tc.get("function") or {}).get("name") == "delegate_task" else _NOT_AVAILABLE,
            }
            for tc in open_calls
        ]
        return tuple(coalesce_tool_call_id(tc) for tc in calls)
    return ()


def parent_snapshot(parent_agent: Any) -> Optional[ParentSnapshot]:
    """Read-only copy of the parent's request inputs at the fork point, or None when the parent is not inside a
    delegate_task tool round. The live transcript is never mutated: the copy is structural and drops the
    parent's durable-row bookkeeping."""
    from agent.turn_finalizer import _clone_background_review_messages

    messages = [_detach(m) for m in _clone_background_review_messages(list(getattr(parent_agent, "_session_messages", None) or []))]
    call_ids = _close_in_flight_round(messages)
    if not call_ids:
        return None
    tools = getattr(parent_agent, "tools", None)
    return ParentSnapshot(
        getattr(parent_agent, "_cached_system_prompt", None), getattr(parent_agent, "_cached_system_prompt_static", None),
        getattr(parent_agent, "ephemeral_system_prompt", None), copy.deepcopy(tools) if isinstance(tools, list) else None,
        messages, call_ids,
    )


def _prefix_refusal(child: Any, parent_agent: Any, snap: ParentSnapshot) -> Optional[str]:
    if not (isinstance(snap.system_prompt, str) and snap.system_prompt and isinstance(snap.tools, list)):
        return "no_parent_prompt"
    if getattr(child, "_delegate_profile_home", None) is not None:
        return "profile_route"
    if any(getattr(child, a, None) != getattr(parent_agent, a, None) for a in _PARITY_ATTRS):
        return "route_mismatch"
    return None


def _pin_prefix(child: Any, parent_agent: Any, snap: ParentSnapshot) -> dict[str, str]:
    """Send the parent's exact system prompt (both tiers) and ``tools[]`` (``_prefix_refusal`` checked them);
    the tools outside the child's own set are refused at dispatch with a reason. Returns that refusal map."""
    from types import SimpleNamespace

    from agent.background_review import _inherit_parent_tool_surface
    from agent.prompt_cache_scope import resolve_prompt_cache_scope_safe

    own_names = set(getattr(child, "valid_tool_names", None) or ())
    # The parent's exact tools[] with a frozen snapshot generation (the review fork's helper): advertised names
    # stay valid, so a call reaches the refusal below instead of an unknown-tool error.
    _inherit_parent_tool_surface(child, SimpleNamespace(tools=snap.tools))
    refused = {name: _REFUSAL.format(name=name, reason=_REFUSAL_REASONS.get(name, "subagents do not get this tool"))
               for name in sorted(child.valid_tool_names - own_names)}
    child._fork_tool_refusals = refused
    # Neither a between-turns MCP refresh nor a compaction-boundary rebuild may republish the child's own
    # prompt or tools[] over the pinned ones.
    child._skip_mcp_refresh = True
    child._retain_seeded_system_prompt = True
    child._cached_system_prompt, child._cached_system_prompt_static = snap.system_prompt, snap.system_prompt_static
    child.ephemeral_system_prompt = snap.ephemeral_system_prompt
    # Scope-keyed caches (OpenAI prompt_cache_key, Portal affinity) route by the parent's scope, not the sibling
    # one; a slot-keyed route moves to its own scope once the child's own compaction rewrites the stream.
    if scope := resolve_prompt_cache_scope_safe(parent_agent):
        child._inherited_cache_scope = scope
    child._prompt_cache_fork_tag = "delegate_fork"
    return refused


def _unpin_task_turn(child: Any) -> None:
    """The child's first user turn is the parent's, not its brief: compaction keeps the latest user turn (the fork
    directive) as the in-flight task instead of pinning the parent's opening message."""
    cc = getattr(child, "context_compressor", None)
    if cc is not None and hasattr(cc, "pin_task_turn"):
        cc.pin_task_turn = False


# A forked child re-reads the whole inherited prefix on every call (cached, but billed), and a prefix near its
# compaction trigger is summarised (cache lost) within a turn or two: past this size a blank child is cheaper.
_MAX_PREFIX_TOKENS = 128_000


def _prefix_too_large(child: Any, parent_agent: Any) -> bool:
    """The parent's last prompt is over 128K tokens or over half the child's compaction trigger."""
    size = getattr(getattr(parent_agent, "context_compressor", None), "last_prompt_tokens", 0)
    try:
        trigger = int(child.context_compressor.threshold_tokens)
    except (AttributeError, TypeError, ValueError):  # an unresolvable window: the absolute cap alone
        trigger = 0
    limit = min(_MAX_PREFIX_TOKENS, trigger // 2) if trigger > 0 else _MAX_PREFIX_TOKENS
    return isinstance(size, int) and size > limit


def plan_fork(child: Any, parent_agent: Any, child_prompt: str, *, leaf: bool) -> ForkState:
    """Fork ``child`` from ``parent_agent`` (snapshot NOW, on the dispatching thread) and attach the state. A
    disabled switch or a parent outside a delegate_task round leaves a blank child with the reason."""
    from agent.subagents.config import _get_allow_fork

    allowed = _get_allow_fork()
    too_large = allowed and _prefix_too_large(child, parent_agent)
    snap = parent_snapshot(parent_agent) if allowed and not too_large else None
    fallback = "disabled" if not allowed else "prefix_too_large" if too_large else "no_parent_turn" if snap is None else None
    state = ForkState(fallback=fallback, leaf=leaf)
    if snap is not None:
        state.history = snap.messages
        state.prefix = _prefix_refusal(child, parent_agent, snap) or "shared"
        if state.prefix == "shared":
            state.refused = _pin_prefix(child, parent_agent, snap)
            state.instructions = child_prompt
        _unpin_task_turn(child)
        # The copied rows are this child's own transcript too (action='continue' replays it): the first flush
        # writes them instead of stamping them as already durable.
        child._session_row_replay_pending = getattr(child, "session_id", None)
        # Every fork records its origin for action='continue' (the task-turn unpin); a shared prefix adds the pin.
        resume = getattr(child, "_delegate_resume", None)
        if isinstance(resume, dict):
            resume["fork"] = {} if state.prefix != "shared" else {
                "system_prompt": snap.system_prompt, "system_prompt_static": snap.system_prompt_static,
                "ephemeral_system_prompt": snap.ephemeral_system_prompt, "tools": snap.tools}
    child._delegate_fork = state
    return state


def repin_continued_child(child: Any, parent_agent: Any, pin: Any) -> None:
    """action='continue' on a forked child: its saved transcript starts with the parent's conversation, so the
    rebuilt child sends the pinned prefix again when it is still on the parent's route (else its own prompt).
    The pin (``{}`` when the fork never shared the prefix) carries over to the next continue either way."""
    if not isinstance(pin, dict):
        return
    _unpin_task_turn(child)
    resume = getattr(child, "_delegate_resume", None)
    if isinstance(resume, dict):
        resume["fork"] = pin
    snap = ParentSnapshot(pin.get("system_prompt"), pin.get("system_prompt_static"), pin.get("ephemeral_system_prompt"),
                          pin.get("tools"), [], ())
    if _prefix_refusal(child, parent_agent, snap) is None:
        _pin_prefix(child, parent_agent, snap)


def fork_turn(child: Any, task_text: Any) -> Optional[tuple[list, Any]]:
    """``(conversation_history, framed task)`` for a forked child's first run, else None."""
    state = getattr(child, "_delegate_fork", None)
    if not isinstance(state, ForkState) or not isinstance(state.history, list):
        return None
    head = _FORK_NOTICE.format(delegation=_LEAF_DELEGATION if state.leaf else _ORCHESTRATOR_DELEGATION)
    if state.refused:
        head = f"{_REFUSED_TOOLS_NOTE.format(names=', '.join(state.refused))}\n\n{head}"
    if state.instructions:
        head = f"{state.instructions}\n\n{head}"
    if isinstance(task_text, list):
        return state.history, [{"type": "text", "text": head}, *task_text]
    return state.history, f"{head}\n\n{task_text}"


def fork_report(child: Any) -> Optional[dict[str, Any]]:
    """The result/dispatch fields of a child whose task asked to fork (None otherwise), logged once."""
    state = getattr(child, "_delegate_fork", None)
    return state.report() if isinstance(state, ForkState) else None


def log_fork_outcome(child: Any) -> None:
    report = fork_report(child)
    if report is None:
        return
    tokens = report.get("fork_first_call_tokens") or {}
    logger.info(
        "delegate fork subagent=%s forked=%s prefix=%s fallback=%s first_call in=%s cache_read=%s cache_write=%s",
        getattr(child, "_subagent_id", None), report["forked"], report.get("fork_prefix"), report.get("fork_fallback"),
        tokens.get("input"), tokens.get("cache_read"), tokens.get("cache_write"),
    )
