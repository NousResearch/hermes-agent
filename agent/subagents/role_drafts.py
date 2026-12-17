"""Temporary worker roles: a brief written once in a chat and bound to one of its delegation routes (``/role``).

``/role <name> [<param>=<value> ...] [toolsets=a,b] <instructions>`` stores a draft under the owning chat's session
id in the session store's ``state_meta`` (``role_draft:<session id>``), bound to the route its ``<param>=<value>``
words select: the active delegation backend's own per-task parameters, none for its default route. Defining a name
again with other content is a new revision; a draft is never edited in place. Only a FRESH subagent that this chat
launches on that route reads it, so

- another chat (another session id) never sees it, nor do this chat's own subagents when they delegate further;
- a continued subagent keeps the brief its transcript started with (``agent/subagents/continuation.py``);
- it expires with its owner: the store drops it in the same write that ends or deletes the chat's session
  (``sessions_end_drops_role_drafts``), so resuming that chat later does not bring it back; a compression
  rotation is not an end, and the publication moves it to the continuing session id in the same write;
- the chat's own prompt and tool list never change (the draft reaches only the subagent's system prompt).

A draft narrows like a role file (``agent/subagents/roles.py``): its text follows the route's instructions and role,
its toolsets are intersected with the route's cap, and it can never pick a model, provider, key or profile. A route
that runs as an agent (``profile``) refuses a draft, as it refuses a role.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Mapping, Optional

from agent.delegation_provider import DelegationRouteError
from agent.i18n import t

_KEY_PREFIX = "role_draft:"
_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_PARAM_RE = re.compile(r"^([a-z][a-z0-9_]{0,63})=(\S*)$")


@dataclass(frozen=True)
class RoleDraft:
    """One immutable revision of a chat's temporary role and the route (task parameters) it is bound to."""

    name: str
    revision: int
    route: Mapping[str, Any]
    instructions: str
    toolsets: Optional[tuple[str, ...]]

    @property
    def ref(self) -> str:
        return f"draft:{self.name}@r{self.revision}"

    def as_json(self) -> dict[str, Any]:
        return {"revision": self.revision, "route": dict(self.route), "instructions": self.instructions,
                "toolsets": list(self.toolsets) if self.toolsets else None}


def _store() -> Any:
    from hermes_cli.goals.manager import _get_session_db
    return _get_session_db()


def _load(db: Any, session_id: str) -> dict[str, RoleDraft]:
    try:
        raw = json.loads(db.state_meta.get(_KEY_PREFIX + session_id) or "{}")
    except ValueError:
        return {}
    return {name: RoleDraft(name, int(d["revision"]), dict(d.get("route") or {}), str(d["instructions"]),
                            tuple(d["toolsets"]) if d.get("toolsets") else None)
            for name, d in (raw if isinstance(raw, dict) else {}).items() if isinstance(d, dict)}


def _save(db: Any, session_id: str, drafts: Mapping[str, RoleDraft]) -> None:
    db.state_meta.set(_KEY_PREFIX + session_id, json.dumps({n: d.as_json() for n, d in drafts.items()},
                                                           sort_keys=True))


def _owner_ended(db: Any, session_id: str) -> bool:
    record = db.sessions.get(session_id)
    return bool(record is not None and record.ended_at)


def _route_label(route: Mapping[str, Any]) -> str:
    return " ".join(f"{k}={v}" for k, v in sorted(route.items())) or t("role_draft.default_route")


def _chat_backend(db: Any, session_id: str, agent: Any) -> str:
    """The backend the chat's ``delegate_task`` was built from: the live agent's, else the one its owner pinned on
    the session row with its tools (a surface may hold only a proxy of the agent); ``""`` for neither."""
    from agent.delegation_backends import pinned_backend
    if pinned := pinned_backend(agent):
        return pinned
    record = db.sessions.get(session_id)
    pin = getattr(record, "tool_pin", None)
    backend = pin.get("delegation_backend") if isinstance(pin, dict) else None
    return backend if isinstance(backend, str) else ""


def _check_route(route: Mapping[str, Any], backend: str) -> None:
    """The ``<param>=<value>`` words must name a route the chat's delegation backend offers (``backend``, picked as
    ``resolve_task_routes`` picks it): a parameter it declares and, for an enum, one of its values."""
    from agent.subagents import config as delegate_tool_config
    from agent.subagents.routes import _active_provider, _declared_parameters, _param_error, session_routing_config
    config = session_routing_config(delegate_tool_config._load_config(), backend)
    declared = _declared_parameters(_active_provider(config), config)
    for name, value in route.items():
        if name not in declared:
            raise DelegationRouteError(t("role_draft.unknown_param", name=name,
                                         known=", ".join(sorted(declared)) or "-"))
        if error := _param_error(0, name, value, declared[name]):
            raise DelegationRouteError(error.removeprefix("Task 0: "))


def define(session_id: str, name: str, route: Mapping[str, Any], instructions: str,
           toolsets: Optional[list[str]] = None, agent: Any = None) -> RoleDraft:
    """Store ``name`` for this chat bound to ``route`` (a new revision when the content changed); refuses a route
    already bound to another of the chat's drafts."""
    db = _store()
    if db is None:
        raise DelegationRouteError(t("role_draft.no_store"))
    instructions = instructions.strip()
    if not _NAME_RE.match(name) or not instructions or toolsets == []:
        raise DelegationRouteError(t("role_draft.usage"))
    _check_route(route, _chat_backend(db, session_id, agent))
    drafts = _load(db, session_id)
    for other in drafts.values():
        if other.name != name and dict(other.route) == dict(route):
            raise DelegationRouteError(t("role_draft.route_taken", route=_route_label(route), name=other.name))
    previous = drafts.get(name)
    draft = RoleDraft(name, previous.revision if previous else 0, dict(route), instructions,
                      tuple(toolsets) if toolsets else None)
    if previous is not None and previous.as_json() == draft.as_json():
        return previous
    draft = RoleDraft(name, draft.revision + 1, draft.route, draft.instructions, draft.toolsets)
    _save(db, session_id, {**drafts, name: draft})
    return draft


def remove(session_id: str, name: str) -> bool:
    db = _store()
    drafts = _load(db, session_id) if db is not None else {}
    if name not in drafts:
        return False
    _save(db, session_id, {n: d for n, d in drafts.items() if n != name})
    return True


def bound_draft(parent_agent: Any, request: Mapping[str, Any]) -> Optional[RoleDraft]:
    """The draft the delegating chat bound to the route ``request`` selects, for a fresh subagent; None for a
    subagent delegating further, another chat, or a chat whose session has ended (its drafts are dropped)."""
    session_id = str(getattr(parent_agent, "session_id", "") or "")
    if getattr(parent_agent, "_delegate_depth", 0) or not session_id:
        return None
    db = _store()
    if db is None:
        return None
    if _owner_ended(db, session_id):
        return None
    return next((d for d in _load(db, session_id).values() if dict(d.route) == dict(request)), None)


def apply_draft(route: Any, draft: RoleDraft) -> Any:
    """``route`` (a ``TaskRoute``) with the draft's brief appended and its toolsets intersected with the route's."""
    from dataclasses import replace
    from agent.subagents.toolsets import narrow_caps
    if route.profile_home is not None:
        raise DelegationRouteError(t("role_draft.profile_route", name=draft.name))
    caps = narrow_caps(route.toolsets, list(draft.toolsets) if draft.toolsets else None)
    if caps is not None and not caps:
        raise DelegationRouteError(t("role_draft.no_shared_tools", name=draft.name,
                                     toolsets=", ".join(draft.toolsets or ())))
    return replace(route, instructions="\n\n".join(filter(None, (route.instructions, draft.instructions))),
                   toolsets=caps, role=draft.ref)


def _parse_toolsets(value: str) -> list[str]:
    """``toolsets=a,b``: every part a known toolset; an empty or unknown part refuses the whole line, so a typo
    never leaves the role without the cap it asked for."""
    from tools.toolsets import TOOLSETS, validate_toolset
    parts = value.split(",")
    if not all(parts) or not all(validate_toolset(part) for part in parts):
        raise DelegationRouteError(t("role_draft.bad_toolsets", value=value or "-",
                                     known=", ".join(sorted(TOOLSETS))))
    return list(dict.fromkeys(parts))


def _parse(arg: str) -> tuple[str, dict[str, str], Optional[list[str]], str]:
    words = arg.split()
    name, rest = words[0], words[1:]
    route: dict[str, str] = {}
    toolsets: Optional[list[str]] = None
    while rest and (match := _PARAM_RE.match(rest[0])):
        key, value = match.groups()
        if key == "toolsets":
            toolsets = _parse_toolsets(value)
        else:
            route[key] = value
        rest = rest[1:]
    return name, route, toolsets, " ".join(rest)


def _listing(session_id: str) -> str:
    db = _store()
    drafts = _load(db, session_id) if db is not None else {}
    if not drafts:
        return t("role_draft.none")
    return "\n".join(t("role_draft.row", ref=d.ref, route=_route_label(d.route),
                       toolsets=", ".join(d.toolsets) if d.toolsets else t("role_draft.route_tools"))
                     for d in drafts.values())


def dispatch_role_command(session_id: str, arg: str, agent: Any = None) -> str:
    """The ``/role`` command for one chat (CLI, TUI and messaging share it): list, define/revise, or ``off``.
    ``agent`` is the chat's live agent, whose pinned delegation backend the route is checked against."""
    if not session_id:
        return t("role_draft.no_session")
    arg = (arg or "").strip()
    if not arg:
        return _listing(session_id)
    try:
        name, route, toolsets, instructions = _parse(arg)
        if instructions.lower() == "off" and not route and toolsets is None:
            return t("role_draft.removed" if remove(session_id, name) else "role_draft.not_found", name=name)
        draft = define(session_id, name, route, instructions, toolsets, agent)
    except DelegationRouteError as exc:
        return str(exc)
    return t("role_draft.saved", ref=draft.ref, route=_route_label(draft.route))
