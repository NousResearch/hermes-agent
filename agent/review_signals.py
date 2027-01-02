"""The self-learning cadence a turn ended on, for ``post_llm_call`` (``review_signals``).

Hermes runs its background memory/skill review on two counters: user turns since the last
memory review (``memory.nudge_interval``) and tool-calling iterations since the last skill review
(``skills.creation_nudge_interval``), the second read together with what the turn did
(:func:`skill_review_due`). A plugin that does its own after-turn work (a review-style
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

from agent.review_evidence import learnable_evidence, user_wrote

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


# In a long conversation without a sign of something to learn, a review waits for this many intervals.
_QUIET_INTERVAL_FACTOR = 4
# A review rereads the conversation, so its cost grows with it. Up to this many messages one is cheap: there it
# runs at the first sign, and sooner than the interval once the user has answered the work.
_SHORT_CONVERSATION_MESSAGES = 80
_ANSWERED_SHARE = 0.5  # of the interval


def before_memory_trigger(agent: Any) -> bool:
    """The conversation has fewer user turns than memory's own review waits for, so that one cannot have run."""
    return agent._user_turn_count < agent._memory_nudge_interval


def memory_joins_skill_review(agent: Any, messages: list[dict[str, Any]]) -> bool:
    """A short conversation often ends before the memory trigger, which counts user turns. What it taught can be a
    plain fact, which has no place in a skill, so the skill review of a short conversation looks at both.
    Not for a session started without memory (``--ignore-rules`` still builds the store) or without reviews, nor
    after a compaction: a resumed chat then counts only the user turns that are left."""
    from agent.compaction.row_kinds import is_summary_carrier  # health: allow PLC0415 -- import cycle

    return bool(
        len(messages) <= _SHORT_CONVERSATION_MESSAGES
        and not agent._skip_memory
        and not agent.skip_background_review
        and before_memory_trigger(agent)
        and "memory" in agent.valid_tool_names
        and agent._memory_store
        and agent._memory_enabled  # with MEMORY.md off, a fact would land in the user profile
        and not any(is_summary_carrier(message) for message in messages)
    )


def reviews_due(agent: Any, messages: list[dict[str, Any]], memory_due: bool) -> tuple[bool, bool]:
    """(memory, skills) to review at the end of this turn; ``memory_due`` is the memory trigger's own verdict."""
    from agent.background_review import with_owed_background_review

    skills, ask_first = skill_review_due(agent, messages)
    if skills:  # an owed review that needed no question still needs none
        owed = with_owed_background_review(agent, False, False)[1]
        agent._ask_before_skill_review = ask_first and (agent._ask_before_skill_review or not owed)
    return memory_due or (skills and memory_joins_skill_review(agent, messages)), skills


def _user_followed_up(messages: list[dict[str, Any]]) -> bool:
    return sum(1 for message in messages if user_wrote(message)) > 1


def skill_review_due(agent: Any, messages: list[dict[str, Any]]) -> tuple[bool, bool]:
    """(due, ask first). A short conversation is reviewed as soon as a turn shows something worth
    learning (``learnable_evidence``), after half an interval once the user has followed up (a correction to an
    answer or a commit leaves no sign), or after the interval. A long one is reviewed once per interval, and
    only at a sign; without one it waits for several intervals. A reply without any sign may be no more
    than thanks: the review then asks a model about the user's messages first. Never at a ``redo``: a correction to
    one document reads like a wish for that document only, and its lesson would be lost."""
    interval, iterations = agent._skill_nudge_interval, agent._iters_since_skill
    if interval <= 0 or iterations <= 0 or "skill_manage" not in agent.valid_tool_names:
        return False, False
    short = len(messages) <= _SHORT_CONVERSATION_MESSAGES
    if iterations >= interval * (1 if short else _QUIET_INTERVAL_FACTOR):
        return True, False
    if not short and iterations < interval:
        return False, False
    signs = learnable_evidence(messages, code_writes=short)
    if signs or not short:
        return bool(signs), False
    due = iterations >= interval * _ANSWERED_SHARE and _user_followed_up(messages)
    return due, due


def background_review_enabled(agent: Any) -> bool:
    """Whether a due automatic review would actually be forked for this agent: not suppressed for
    it (cron), not a delegated child, and ``auxiliary.background_review.enabled`` (fail-open)."""
    if getattr(agent, "skip_background_review", False) or getattr(agent, "_delegate_depth", 0) > 0:
        return False
    from agent.background_review import load_background_review_settings

    return load_background_review_settings()[0]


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
