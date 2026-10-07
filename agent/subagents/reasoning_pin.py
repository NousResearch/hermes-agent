"""Whether a delegate child's reasoning level is pinned, and to what.

A module of its own, not part of ``agent.subagents.config``: a gateway loads ``config`` at start and
``agent.subagents.spawn`` later. When ``hermes update`` replaces the files in between, a name added to
``config`` is missing from the copy in memory and ``spawn`` fails to import; a module that release
never had is read fresh from disk.
"""

from __future__ import annotations

from typing import Any, Optional

from hermes_constants import parse_reasoning_effort


def _explicit_child_effort(delegation_cfg: dict, route_effort: Any) -> Any:
    """The child's raw explicit effort: the task route's, else ``delegation.reasoning_effort``; None when neither
    is set. Keep the raw value — a YAML ``false`` must disable thinking, not coerce to "" and inherit."""
    raw = route_effort if route_effort or route_effort is False else (delegation_cfg or {}).get("reasoning_effort")
    return raw if raw or raw is False else None


def _delegation_reasoning_pin(delegation_cfg: dict, route_effort: Any = None) -> Optional[dict[str, Any]]:
    """The explicit child effort parsed (YAML false pins thinking off, not inheritance); None when the child
    inherits the parent's level (nothing set, or an unparseable value)."""
    raw = _explicit_child_effort(delegation_cfg, route_effort)
    if raw is None:
        return None
    return parse_reasoning_effort(raw)


def _child_reasoning_pinned(delegation_cfg: dict, route_effort: Any) -> bool:
    """Whether the child's level is a pin rather than the parent's inherited (possibly adapted) one: a
    :class:`ResolvedReasoning` route value, or a parseable route / ``delegation.reasoning_effort``. A pinned
    child does not adapt its own reasoning (``agent.adaptive_reasoning``)."""
    from agent.subagents.config import ResolvedReasoning  # that module imports this one

    return isinstance(route_effort, ResolvedReasoning) or _delegation_reasoning_pin(delegation_cfg, route_effort) is not None
