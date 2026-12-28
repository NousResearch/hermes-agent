"""The self-learning cadence a turn ended on, for ``post_llm_call`` (``review_signals``).

Hermes runs its background memory/skill review on two counters: user turns since the last
memory review (``memory.nudge_interval``) and tool-calling iterations since the last skill review
(``skills.creation_nudge_interval``). A plugin that does its own after-turn work (a review-style
:meth:`PluginContext.fork_session`, say) can follow the same cadence instead of counting tool calls
itself. ``post_llm_call`` fires before the review decision, so the due flags here are the exact
values that decision uses: :func:`skill_review_due` is evaluated once per turn by the finalizer
and passed both to the hook and to the spawn; :func:`memory_review_due` was decided when the turn
started (and that counter was already reset to 0 when the hook runs). An interrupted turn resets
neither counter, so a review it owed runs after the next completed turn.

Leaving a chat drops its agent, so the skill count is also kept in the chat's store (``state_meta``,
one integer per conversation). The memory count needs no copy: it is rebuilt from the history.
"""

from __future__ import annotations

import logging
from typing import Any, NoReturn

logger = logging.getLogger(__name__)

# Retired with its session (``persistence/sqlite/conversation/_store/retirement.py``).
SKILL_COUNT_PREFIX = "skill_review.count.v1."
_SAVE_PATIENCE_S = 0.5


def _read_only(*_args: Any, **_kwargs: Any) -> NoReturn:
    raise TypeError("review_signals is read-only")


class ReviewSignals(dict):
    """A read-only ``dict``: one instance reaches every ``post_llm_call`` callback, so no plugin may
    change what the next one reads. Plain ``dict`` on the wire (plugin host) and through copy/pickle."""

    __setitem__ = __delitem__ = __ior__ = _read_only  # type: ignore[assignment]
    clear = pop = popitem = setdefault = update = _read_only  # type: ignore[assignment]

    def __reduce__(self):
        return (ReviewSignals, (dict(self),))


def memory_review_due(agent: Any) -> bool:
    """The memory-review trigger: enough user turns since the last memory review (or ``memory``
    call) and the built-in memory store is available."""
    return bool(
        agent._memory_nudge_interval > 0
        and agent._turns_since_memory >= agent._memory_nudge_interval
        and "memory" in agent.valid_tool_names
        and agent._memory_store
    )


def skill_review_due(agent: Any) -> bool:
    """The skill-review trigger: enough tool-calling iterations since the last skill review (or
    ``skill_manage`` call) and the agent can manage skills at all."""
    return (
        agent._skill_nudge_interval > 0
        and agent._iters_since_skill >= agent._skill_nudge_interval
        and "skill_manage" in agent.valid_tool_names
    )


def background_review_enabled(agent: Any) -> bool:
    """Whether a due automatic review would actually be forked for this agent: not suppressed for
    it (cron), not a delegated child, and ``auxiliary.background_review.enabled`` (fail-open)."""
    if getattr(agent, "skip_background_review", False) or getattr(agent, "_delegate_depth", 0) > 0:
        return False
    from agent.background_review import load_background_review_settings

    return load_background_review_settings()[0]


# A conversation whose messages always outrun the review gives up after this many tries in a row.
_MAX_SUPERSEDED_IN_A_ROW = 3


def owe_superseded_review(agent: Any, run: Any) -> None:
    """A live turn stopped ``run``: make its review due again, so this turn's end repeats it on the longer
    conversation. Its counters were restarted when it was spawned, so without this it would be lost. Only the
    live-turn path calls this; Stop and session end cancel for good."""
    if run is None or run.owed_scope is None or run.examined:
        return
    (session_id, memory, skills), run.owed_scope = run.owed_scope, None  # one stopped run is owed once
    if session_id != getattr(agent, "session_id", None):
        return  # /new, /resume: the review was about the chat the user left
    agent._superseded_reviews = getattr(agent, "_superseded_reviews", 0) + 1
    if agent._superseded_reviews > _MAX_SUPERSEDED_IN_A_ROW:
        agent._superseded_reviews = 0
        return
    if memory:
        agent._turns_since_memory = max(agent._turns_since_memory, agent._memory_nudge_interval)
    if skills:
        agent._iters_since_skill = max(agent._iters_since_skill, agent._skill_nudge_interval)


def build_review_signals(agent: Any, *, memory_review_due: bool, skill_review_due: bool) -> ReviewSignals:
    """``post_llm_call``'s ``review_signals`` for the turn ``agent`` is finalizing; counters are the
    values at hook time (a due skill review resets its counter only after the hook)."""
    return ReviewSignals(
        tool_iterations_since_skill_review=int(agent._iters_since_skill),
        user_turns_since_memory_review=int(agent._turns_since_memory),
        skill_review_due=bool(skill_review_due),
        memory_review_due=bool(memory_review_due),
        background_review_enabled=background_review_enabled(agent),
        skill_nudge_interval=int(agent._skill_nudge_interval),
        memory_nudge_interval=int(agent._memory_nudge_interval),
    )


def _keeps_skill_count(agent: Any) -> bool:
    """Whether this agent's skill count can lead to a review: off, forks, children, cron and one-shot turns store nothing."""
    return (getattr(agent, "_skill_nudge_interval", 0) > 0 and not getattr(agent, "_persist_disabled", False)
            and bool(getattr(agent, "session_id", None)) and "skill_manage" in agent.valid_tool_names
            and background_review_enabled(agent))


def load_skill_review_count(agent: Any) -> None:
    """At turn start, continue the conversation's stored count when this agent has not served it yet. Keyed by the
    compression root: a compacted chat keeps its count, a new or branched one starts at zero."""
    from agent.agent_init_session import agent_interface

    sid, row = str(getattr(agent, "session_id", None) or ""), getattr(agent, "_skill_count_row", None)
    if not _keeps_skill_count(agent) or (store := agent_interface(agent)) is None:
        agent._skill_count_row = None  # counts in this process only
        return
    if row is not None and row[0] == sid:
        return
    agent._skill_count_row = None
    try:
        key = SKILL_COUNT_PREFIX + (store.lineage.lineage(sid) or (sid,))[0]
        if row is None or row[1] != key:
            raw = store.state_meta.get_many((key,))[0]  # unlike get, never waits for a write in progress
            if raw is not None or row is not None:
                agent._iters_since_skill = int(raw or 0)
        agent._skill_count_row = (sid, key)
    except Exception:
        logger.debug("skill review count read failed", exc_info=True)


def save_skill_review_count(agent: Any) -> None:
    """Store the count this turn ended on. Best-effort: the reply waits behind this, so a busy store
    is given up on quickly and the count stays in this process until the next save."""
    from agent.agent_init_session import agent_interface

    row = getattr(agent, "_skill_count_row", None)
    if row is None or row[2:] == (agent._iters_since_skill,) or not _keeps_skill_count(agent):
        return
    try:
        agent_interface(agent).state_meta.set(row[1], str(agent._iters_since_skill), patience_s=_SAVE_PATIENCE_S)
        agent._skill_count_row = (*row[:2], agent._iters_since_skill)
    except Exception:
        logger.debug("skill review count write failed", exc_info=True)


def restart_skill_review_count(agent: Any) -> None:
    """Called BEFORE the due review starts, so a chat reopened while it runs does not start it again."""
    agent._iters_since_skill = 0
    save_skill_review_count(agent)
