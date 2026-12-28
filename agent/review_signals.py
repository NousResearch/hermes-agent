"""The self-learning cadence a turn ended on, for ``post_llm_call`` (``review_signals``).

Hermes runs its background memory/skill review on two counters: user turns since the last
memory review (``memory.nudge_interval``) and tool-calling iterations since the last skill review
(``skills.creation_nudge_interval``). A plugin that does its own after-turn work (a review-style
:meth:`PluginContext.fork_session`, say) can follow the same cadence instead of counting tool calls
itself. ``post_llm_call`` sees the exact skill-review claim made once per turn by the finalizer
(:func:`claim_skill_review`), including its pre-claim count, and the same due flag
goes to the spawn; :func:`memory_review_due` was decided when the turn
started (and that counter was already reset to 0 when the hook runs). An interrupted turn resets
neither counter, so a review it owed runs after the next completed turn.

Leaving a chat drops its agent, so the skill count is also kept in the chat's store (``state_meta``,
one integer per conversation). Short-lived Kanban cards share a profile clock;
atomic claims can be refunded if review admission fails. The memory count needs
no copy: it is rebuilt from the history.
"""

from __future__ import annotations

import logging
import threading
import weakref
from contextlib import contextmanager
from typing import Any, Callable, NoReturn

logger = logging.getLogger(__name__)

# Retired with its session (``persistence/sqlite/conversation/_store/retirement.py``).
SKILL_COUNT_PREFIX = "skill_review.count.v1."
KANBAN_COUNT_KEY = "skill_review.kanban.profile_count.v1"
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


def build_review_signals(agent: Any, *, memory_review_due: bool, skill_review_due: bool) -> ReviewSignals:
    """``post_llm_call``'s ``review_signals`` for the turn ``agent`` is finalizing; counters are the
    values at hook time (a due skill review resets its counter only after the hook)."""
    return ReviewSignals(
        tool_iterations_since_skill_review=int(getattr(agent, "_skill_review_signal_count", agent._iters_since_skill)),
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
            and bool(getattr(agent, "session_id", None)) and "skill_manage" in getattr(agent, "valid_tool_names", ())
            and background_review_enabled(agent))


# The refund is handed off only during synchronous queue admission; unlike a ContextVar,
# it cannot accidentally survive in the long-lived captured runtime context.
_ADMISSION = threading.local()


def current_skill_review_refund():
    return getattr(_ADMISSION, "refund", None)


@contextmanager
def _admission_refund(refund):
    previous = current_skill_review_refund()
    _ADMISSION.refund = refund
    try:
        yield
    finally:
        _ADMISSION.refund = previous


def _count(value: Any) -> int:
    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError):
        return 0


def _advance(store, key: str, delta: int, *, reset: bool = False, threshold: int = 0):
    """Atomic count+claim, using the store's scoped CAS (including absence)."""
    meta = store.state_meta
    for _ in range(128):
        raw = meta.get_many((key,))[0]
        total = max(0, (0 if reset else _count(raw)) + delta)
        claimed = bool(threshold > 0 and total >= threshold)
        remaining = 0 if claimed else total
        if meta.replace(key, raw, str(remaining), patience_s=_SAVE_PATIENCE_S):
            return total, remaining, claimed
    raise RuntimeError("skill-review cadence changed repeatedly")


def load_skill_review_count(agent: Any) -> None:
    """Continue the owned conversation's count, or collect only local Kanban effort."""
    from agent.agent_init_session import agent_interface

    sid, row = str(getattr(agent, "session_id", None) or ""), getattr(agent, "_skill_count_row", None)
    if not _keeps_skill_count(agent) or (store := agent_interface(agent)) is None:
        agent._skill_count_row = None
        return
    try:
        owner = store.scope
        same_owner = row is not None and getattr(agent, "_skill_count_owner", None) == owner
        if same_owner and row[0] == sid:
            key = row[1]
        else:
            record = store.sessions.get(sid)
            key = (KANBAN_COUNT_KEY if record is not None and record.source == "kanban" else
                   SKILL_COUNT_PREFIX + (store.lineage.lineage(sid) or (sid,))[0])
        same_clock = same_owner and row[1] == key
        prior = row[2] if same_clock and len(row) > 2 else 0
        local = _count(getattr(agent, "_iters_since_skill", 0))
        if row is not None and not same_clock:
            local, prior = 0, 0
            agent._skill_count_reset = False
        if key == KANBAN_COUNT_KEY:
            # Distinct cards never load each other's effort into their local counter.
            if row is not None and row[0] != sid:
                local = 0
            agent._iters_since_skill = local
            baseline = 0
        elif getattr(agent, "_skill_count_reset", False) and same_clock:
            baseline = prior  # unsaved reset stays authoritative
        else:
            baseline = _count(store.state_meta.get_many((key,))[0])
            agent._iters_since_skill = max(0, baseline + local - prior)
        agent._skill_count_owner = owner
        agent._skill_count_row = (sid, key, baseline)
    except Exception:
        logger.debug("skill review count read failed", exc_info=True)


def _make_refund(owner, key, total, agent):
    """A claim is refunded once on non-admission. No retained store handle or weak parent leak."""
    lock = threading.Lock()
    done = False
    if owner is None:
        try:
            parent = weakref.ref(agent)
        except TypeError:
            parent = lambda: agent
    else:
        parent = None

    def refund():
        nonlocal done
        with lock:
            if done:
                return
            done = True
        try:
            if owner is None:
                if (live := parent()) is not None:
                    live._iters_since_skill = _count(live._iters_since_skill) + total
            else:
                from persistence_assembly import open_persistence
                if not owner.profile_dir.is_dir():
                    return  # do not recreate a removed profile on a late refund
                # A retired conversation's count must not come back after deletion.
                with open_persistence(owner) as store:
                    if key.startswith(SKILL_COUNT_PREFIX) and store.sessions.get(key[len(SKILL_COUNT_PREFIX):]) is None:
                        return
                    _advance(store, key, total)
        except Exception:
            logger.warning("Could not refund rejected review claim", exc_info=True)
    return refund


def _commit(agent: Any, *, claim: bool):
    from agent.agent_init_session import agent_interface
    row = getattr(agent, "_skill_count_row", None)
    if row is None or not _keeps_skill_count(agent):
        return None
    local = _count(agent._iters_since_skill)
    _sid, key, previous = row
    if not claim and local == previous and not getattr(agent, "_skill_count_reset", False):
        return None
    reset = bool(getattr(agent, "_skill_count_reset", False) and key != KANBAN_COUNT_KEY)
    delta = local if reset else local - previous
    interval = _count(getattr(agent, "_skill_nudge_interval", 0))
    store = agent_interface(agent)
    if store is None or store.scope != getattr(agent, "_skill_count_owner", None):
        return None
    try:
        total, remaining, claimed = _advance(store, key, delta, reset=reset, threshold=interval if claim else 0)
        agent._iters_since_skill = 0 if key == KANBAN_COUNT_KEY else remaining
        agent._skill_count_row = (_sid, key, agent._iters_since_skill)
        agent._skill_count_reset = False
        return total, claimed, _make_refund(store.scope, key, total, agent) if claimed else None
    except Exception:
        logger.debug("skill review count write failed", exc_info=True)
        return None


def claim_skill_review(agent: Any, *, eligible: bool):
    """Decide once before post_llm_call; expose pre-claim count to plugin review_signals."""
    committed = _commit(agent, claim=eligible)
    if committed is not None:
        total, due, refund = committed
        agent._skill_review_signal_count = total
        return due, refund
    due = bool(eligible and skill_review_due(agent))
    total = _count(getattr(agent, "_iters_since_skill", 0))
    agent._skill_review_signal_count = total
    refund = None
    if due:
        # Without a durable clock, preserve the old cadence; restore rejected
        # automatic admission when enabled. Plugin-only cadence still resets.
        if getattr(agent, "_skill_count_row", None) is None:
            if background_review_enabled(agent):
                refund = _make_refund(None, None, total, agent)
            agent._iters_since_skill = 0
        else:
            # The durable write failed: do not claim a review that might be
            # claimed by another worker. Retain the local effort for retry.
            due = False
    return due, refund


def admit_claimed_review(agent, kwargs: dict, refund: Callable[[], None] | None) -> bool:
    """Only explicit False (or an exception) means spawn admission failed."""
    accepted = False
    try:
        with _admission_refund(refund):
            accepted = agent._spawn_background_review(**kwargs) is not False
    except Exception:
        logger.debug("background review admission failed", exc_info=True)
    if not accepted and refund is not None:
        refund()
    return accepted


def save_skill_review_count(agent: Any) -> None:
    """Commit any unclaimed effort on early exits (never clobber asynchronous refunds)."""
    _commit(agent, claim=False)


def reset_skill_review_count(agent: Any) -> None:
    agent._iters_since_skill = 0
    agent._skill_count_reset = True


def restart_skill_review_count(agent: Any) -> None:
    reset_skill_review_count(agent)
    save_skill_review_count(agent)
