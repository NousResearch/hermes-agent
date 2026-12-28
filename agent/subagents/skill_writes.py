"""Skill writes from delegated children, set by the trusted profile setting ``delegation.skill_writes``.

``review`` (the default; an unset or unrecognized value means review): a child keeps ``skills_list`` and
``skill_view`` and loses ``skill_manage``; it recommends skill changes to its parent. ``approval``: the child keeps
``skill_manage``, but every edit is staged in the pending skill-write queue for human review, even when
``skills.write_approval`` is off; nothing reaches disk, and a write that cannot be staged is refused.
``inherit``: normal ``skill_manage`` (locks, ``skills.write_approval``, the content scan and the other guards apply).

Only the config file sets the mode: the model-facing ``delegate_task`` has no field for it. A child gets a mode other
than review only while both it and its parent hold ``skill_manage`` (route caps, disabled toolsets, deferred
``tool_call`` scope), re-checked at every call. A nested child never gets more than its parent child's mode; a task
routed to another profile, and a continued or rebuilt child, run in review.

The deny is enforced twice: the child's tool list drops ``skill_manage`` through the single-tool ``skill_writes``
deny toolset, and ``skill_manage`` itself refuses a review-mode child's call however it reaches the handler.
write_file and patch refuse every delegated child's writes into a skills directory, including the skill roots of the
parents that built it, in every mode (tools/skill_lock.py). ``terminal`` and ``execute_code`` can still write files:
this is a tool-policy boundary, not a sandbox.
"""

from __future__ import annotations

import logging
import weakref
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Optional

from agent.delegation_context import current_delegation_id, is_delegated_child_context

logger = logging.getLogger(__name__)

SKILL_WRITE_TOOL = "skill_manage"
SKILL_WRITE_DENY_TOOLSET = "skill_writes"  # tools/toolsets.py: exactly [skill_manage]


REVIEW, APPROVAL, INHERIT = "review", "approval", "inherit"
_MODES = (REVIEW, APPROVAL, INHERIT)  # ordered narrowest first


def normalize_skill_writes_mode(value: Any) -> str:
    """``delegation.skill_writes`` as a mode; anything unrecognized is ``review``."""
    mode = value.strip().lower() if isinstance(value, str) else ""
    return mode if mode in _MODES else REVIEW


def narrower_mode(a: str, b: str) -> str:
    return _MODES[min(_MODES.index(normalize_skill_writes_mode(a)), _MODES.index(normalize_skill_writes_mode(b)))]


_MAX_CHAIN = 64  # deeper than any spawn depth; a longer grantor chain is treated as a cycle


def chain_skill_writes_mode(agent: Any) -> str:
    """The widest mode ``agent`` may use or pass on, re-derived from its whole grantor chain up to the root: every
    link must still hold ``skill_manage`` (direct or deferred), every child link must carry a live grant, and each
    link caps the ones below it. A dead or missing grantor, a cycle, or an unstamped delegated agent is review."""
    mode, seen = INHERIT, set()
    while True:
        if agent is None or id(agent) in seen or len(seen) >= _MAX_CHAIN or not agent_holds_skill_manage(agent):
            return REVIEW
        seen.add(id(agent))
        stamped = getattr(agent, "_delegate_skill_writes_mode", None)
        if stamped is None:  # the root: the top-level agent, never a delegated one
            return REVIEW if getattr(agent, "_delegate_depth", 0) else mode
        if getattr(agent, "_delegate_skill_writes", False) is not True:
            return REVIEW
        mode = narrower_mode(mode, stamped)
        if mode == REVIEW:
            return REVIEW
        grantor = getattr(agent, "_delegate_skill_grantor", None)
        agent = grantor() if callable(grantor) else None


def configured_skill_writes_mode(delegation_cfg: Any, parent_agent: Any) -> str:
    """The mode a new child of ``parent_agent`` may get: the trusted setting, capped by the parent's whole grantor
    chain (review when any ancestor lost ``skill_manage``)."""
    mode = normalize_skill_writes_mode((delegation_cfg or {}).get("skill_writes") if isinstance(
        delegation_cfg, dict) else None)
    if is_delegated_child_context() and getattr(parent_agent, "_delegate_skill_writes_mode", None) is None:
        return REVIEW  # spawned from inside a child by an agent that carries no grant
    return narrower_mode(mode, chain_skill_writes_mode(parent_agent))


@dataclass(frozen=True)
class _Grant:
    delegation_id: str  # the child whose turn holds it; any other child running in this context has none
    child: Callable[[], Any]  # weak reference: re-checked at every call
    mode: str


_GRANT: ContextVar[Optional[_Grant]] = ContextVar("hermes_child_skill_write_grant", default=None)

_REFUSAL = (
    "skill_manage is not available to this subagent (delegation.skill_writes: review): skill writes change the "
    "parent's skills, so they stay with the parent. Use skills_list/skill_view to read skills, and return any "
    "proposed skill change in your final summary for the parent to apply."
)


def child_skill_write_disabled_toolsets(granted: bool) -> list[str]:
    """The extra deny toolset for a child's ``disabled_toolsets``: none when this child may write (approval or
    inherit)."""
    return [] if granted is True else [SKILL_WRITE_DENY_TOOLSET]


def agent_holds_skill_manage(agent: Any) -> bool:
    """Whether ``agent`` can call ``skill_manage`` right now: in its tool list, or deferred behind its
    ``tool_call`` bridge within the session's scope (the set ``tool_call`` itself validates against)."""
    names = getattr(agent, "valid_tool_names", None) or ()
    if SKILL_WRITE_TOOL in names:
        return True
    if "tool_call" not in names:
        return False
    try:
        from agent.tool_executor import _tool_search_scoped_names
        return SKILL_WRITE_TOOL in _tool_search_scoped_names(agent)
    except Exception:  # an unknown scope is not a grant: fail closed, keep the traceback
        logger.exception("skill_manage scope check failed; treating skill_manage as not held")
        return False


def skills_index_maintenance(available_tools: Optional[set[str]]) -> str:
    """The skills index's maintenance lines. A session without ``skill_manage`` (a review-mode subagent keeps only
    skills_list/skill_view) reports skill fixes instead of being told to write them. The tool set keys the prompt
    cache, so neither variant is ever served to the other."""
    if available_tools is not None and SKILL_WRITE_TOOL not in available_tools:
        return ("If a skill has issues (missing steps, wrong commands, pitfalls you discovered), do not edit "
                "it: report the fix, and any workflow worth saving as a skill, in your final response.\n")
    return ("If a skill has issues, fix it with skill_manage(action='patch').\n"
            "After difficult/iterative tasks, offer to save as a skill. If a skill you loaded was missing "
            "steps, had wrong commands, or needed pitfalls you discovered, update it before finishing.\n")


def grant_skill_writes(child: Any, parent_agent: Any, mode: str) -> str:
    """Stamp a freshly built child with its effective mode: ``mode`` only when the child it produced actually
    holds ``skill_manage`` (route caps and disabled toolsets applied), else review. Returns the mode."""
    mode = normalize_skill_writes_mode(mode)
    if mode != REVIEW and not agent_holds_skill_manage(child):
        mode = REVIEW
    from tools.skill_lock import _child_skill_roots
    # The builder's skill roots, read now in its own scope: a profile route later moves the child's active home.
    child._delegate_parent_skill_roots = tuple(_child_skill_roots())
    child._delegate_skill_writes_mode = mode
    child._delegate_skill_writes = mode != REVIEW
    child._delegate_skill_grantor = weakref.ref(parent_agent) if mode != REVIEW else None
    return mode


@contextmanager
def child_skill_writes(child: Any) -> Iterator[None]:
    """Scope a child's turn: its grant (``child._delegate_skill_writes is True``) covers only this child.
    The file guard also keeps refusing the skill roots of the parents that built it (inside a profile route too).
    Enter it inside the child's ``delegated_child_context``."""
    from tools.skill_lock import _INHERITED_CHILD_ROOTS

    grant = None
    if getattr(child, "_delegate_skill_writes", False) is True:
        try:
            grant = _Grant(current_delegation_id(), weakref.ref(child),
                           normalize_skill_writes_mode(getattr(child, "_delegate_skill_writes_mode", REVIEW)))
        except TypeError:  # an object that cannot be weakly referenced holds no grant
            grant = None
    token = _GRANT.set(grant)
    roots_token = _INHERITED_CHILD_ROOTS.set(
        tuple(dict.fromkeys((*_INHERITED_CHILD_ROOTS.get(), *getattr(child, "_delegate_parent_skill_roots", ())))))
    try:
        yield
    finally:
        _INHERITED_CHILD_ROOTS.reset(roots_token)
        _GRANT.reset(token)


def _grant_mode(grant: Optional[_Grant]) -> str:
    """The mode this call runs under: the grant's, while every condition still holds, else review."""
    if grant is None or grant.mode == REVIEW or not grant.delegation_id \
            or grant.delegation_id != current_delegation_id():
        return REVIEW
    child = grant.child()
    if child is None or getattr(child, "_delegate_skill_writes_mode", REVIEW) != grant.mode:
        return REVIEW
    grantor = getattr(child, "_delegate_skill_grantor", None)
    if not callable(grantor) or grantor() is None:
        return REVIEW
    return narrower_mode(grant.mode, chain_skill_writes_mode(child))


def child_skill_writes_mode() -> Optional[str]:
    """The skill-write mode of the delegated child making this call, or None outside a delegated child."""
    if not is_delegated_child_context():
        return None
    return _grant_mode(_GRANT.get())


def skill_writes_refusal() -> Optional[str]:
    """Why a ``skill_manage`` call made now is refused, or None. Outside a delegated child nothing changes."""
    return _REFUSAL if child_skill_writes_mode() == REVIEW else None
