"""``@app:<slug>/<alias>``: the user names one hosted account for an app, and the session's connector
calls for that app run under that account only.

The mention is a turn constraint, not a prompt hint. Expanding it records a pin (the account's
``connection_id`` and ``updated_at`` as read from the agent's scoped account directory) for the
session; every connector call for that app then passes ``check_call`` at the execute boundary
(``gateway.bridge.run_remote``), which injects the pinned alias when the model left it out, refuses
any other alias, and refuses when the account was reconnected, retired or removed since it was
picked (the user must pick it again). A composer completion carries ``:<connection_id>.<stamp>`` so
a reconnect between picking and sending is caught before the turn starts.
"""

from __future__ import annotations

import hashlib
import re
import threading
from dataclasses import dataclass
from typing import Any, Callable, Optional

__all__ = ["AppPin", "bind", "carry", "check_call", "clear", "completion_items", "pins_for", "resolve_mention",
           "unpin", "unpin_slug"]

# ``slug/alias`` plus an optional ``:<connection_id>.<stamp>`` the composer completion appends.
_MENTION = re.compile(r"^(?P<slug>[A-Za-z0-9_.-]+)/(?P<alias>[A-Za-z0-9_.-]+)(?::(?P<cid>[^.\s]+)\.(?P<stamp>[0-9a-f]{8}))?$")

@dataclass(frozen=True)
class AppPin:
    slug: str
    alias: str
    connection_id: str
    updated_at: str


_lock = threading.Lock()
# (profile home, session id) -> slug -> pin. One gateway process serves every profile, so a session
# id alone would let one profile's choice reach (or be cleared by) another's.
_pins: dict[tuple[str, str], dict[str, AppPin]] = {}
# ``@app:<slug>/*``: the explicit way to drop a pin and let calls pick any account again.
_UNPIN = re.compile(r"^(?P<slug>[A-Za-z0-9_.-]+)/\*$")


def _profile() -> str:
    from hermes_constants import get_hermes_home

    return str(get_hermes_home().expanduser().resolve())


def unpin_slug(target: str) -> Optional[str]:
    """The app slug when an ``@app:`` value is the explicit unpin form ``<slug>/*``, else ``None``."""
    match = _UNPIN.match(target or "")
    return match["slug"] if match else None


def stamp(updated_at: str) -> str:
    return hashlib.sha256(updated_at.encode("utf-8")).hexdigest()[:8]


def _default_accounts() -> list[dict[str, Any]]:
    from tools.connectors.managed import portal_accounts

    return portal_accounts()


def scoped_accounts(read: Optional[Callable[[], list[dict[str, Any]]]] = None) -> list[dict[str, Any]]:
    """Named, selectable accounts this agent may use: retired accounts and apps the active
    profile turned off are left out."""
    from tools.connectors.gateway.client import agent_off

    off = agent_off()
    return [row for row in (read or _default_accounts)()
            if row.get("alias") and not row.get("disabled") and row.get("connector") not in off]


def _find(rows: list[dict[str, Any]], slug: str, alias: str) -> Optional[dict[str, Any]]:
    return next((r for r in rows if r.get("connector") == slug and r.get("alias") == alias), None)


def resolve_mention(target: str, read: Optional[Callable[[], list[dict[str, Any]]]] = None
                    ) -> tuple[Optional[AppPin], Optional[str]]:
    """``(pin, None)`` or ``(None, refusal)`` for an ``@app:`` value."""
    match = _MENTION.match(target or "")
    if match is None:
        return None, "expected @app:<app>/<account>"
    slug, alias = match["slug"], match["alias"]
    try:
        row = _find(scoped_accounts(read), slug, alias)
    except Exception as exc:  # a failed read must not fall through to an unpinned turn
        return None, f"could not read connected accounts ({exc}); nothing was sent"
    if row is None:
        return None, f"no connected {slug} account named '{alias}' is available to this agent"
    connection_id, updated_at = str(row.get("connectionId") or ""), str(row.get("updatedAt") or "")
    if match["cid"] and (match["cid"] != connection_id or match["stamp"] != stamp(updated_at)):
        return None, (f"the {slug} account '{alias}' was reconnected or replaced after you picked it; "
                      "pick it again to confirm it is the account you mean")
    if row.get("status") != "active":
        return None, f"the {slug} account '{alias}' is {row.get('status')}; reconnect it first"
    return AppPin(slug, alias, connection_id, updated_at), None


def bind(session_id: str, pin: AppPin) -> None:
    with _lock:
        _pins.setdefault((_profile(), session_id), {})[pin.slug] = pin


def unpin(session_id: str, slug: str) -> bool:
    """Drop the session's pin for one app; ``True`` when there was one."""
    with _lock:
        pins = _pins.get((_profile(), session_id))
        dropped = pins.pop(slug, None) if pins else None
        if pins == {}:
            _pins.pop((_profile(), session_id), None)
        return dropped is not None


def pins_for(session_id: Optional[str]) -> dict[str, AppPin]:
    if not session_id:
        return {}
    with _lock:
        return dict(_pins.get((_profile(), session_id), {}))


def _profile_pins_app(slug: str) -> bool:
    profile = _profile()
    with _lock:
        return any(key[0] == profile and slug in pins for key, pins in _pins.items())


def clear(session_id: Optional[str]) -> None:
    """Forget a session's pins (a new conversation starts with none)."""
    if not session_id:
        return
    with _lock:
        _pins.pop((_profile(), session_id), None)


def carry(old_session_id: Optional[str], new_session_id: Optional[str]) -> None:
    """Move pins to the continuation session compression rotated to: same conversation, same choice."""
    if not old_session_id or not new_session_id or old_session_id == new_session_id:
        return
    profile = _profile()
    with _lock:
        moved = _pins.pop((profile, old_session_id), None)
        if moved:
            _pins.setdefault((profile, new_session_id), {}).update(moved)


def current_session_id() -> str:
    from gateway.session_context import get_session_env

    return get_session_env("HERMES_SESSION_ID", "")


def _refusal(plan: Any, code: str, message: str) -> dict[str, Any]:
    return {"index": plan.position, "name": plan.name,
            "error": {"code": code, "connector": plan.connector, "message": message,
                      "hint": "Do not retry with another account. Ask the user to name the account again "
                              "with @app:<app>/<account>."}}


def check_call(plan: Any, session_id: Optional[str] = None,
               read: Optional[Callable[[], list[dict[str, Any]]]] = None) -> tuple[Any, Optional[dict[str, Any]]]:
    """``(plan to send, None)`` or ``(plan, refusal entry)`` for one planned connector call."""
    from dataclasses import replace

    sid = session_id if session_id is not None else current_session_id()
    if not sid and _profile_pins_app(plan.connector):
        # No conversation is bound, so whether the user pinned this app cannot be known: refuse
        # rather than run under whatever account the service picks.
        return plan, _refusal(plan, "ACCOUNT_SCOPE_MISSING",
                              f"This {plan.connector} call is not tied to a conversation, so the account the user "
                              "chose cannot be confirmed; nothing was sent.")
    pin = pins_for(sid).get(plan.connector)
    if pin is None:
        return plan, None
    asked = plan.arguments.get("connector_alias")
    if asked not in (None, "", pin.alias):
        return plan, _refusal(plan, "ACCOUNT_PINNED",
                              f"The user chose the {pin.slug} account '{pin.alias}' for this conversation; "
                              f"'{asked}' is a different account and was not used.")
    try:
        row = next((r for r in scoped_accounts(read) if r.get("connectionId") == pin.connection_id), None)
    except Exception as exc:
        return plan, _refusal(plan, "ACCOUNT_RECONFIRM_REQUIRED",
                              f"Could not confirm the chosen {pin.slug} account ({exc}); nothing was sent.")
    if row is None or row.get("alias") != pin.alias or str(row.get("updatedAt") or "") != pin.updated_at \
            or row.get("status") != "active":
        return plan, _refusal(plan, "ACCOUNT_RECONFIRM_REQUIRED",
                              f"The {pin.slug} account '{pin.alias}' the user chose was reconnected, renamed or "
                              "removed since; it was not used and no other account was substituted.")
    return replace(plan, arguments={**plan.arguments, "connector_alias": pin.alias}), None


def completion_items(query: str, read: Optional[Callable[[], list[dict[str, Any]]]] = None) -> list[dict[str, str]]:
    """``@app:`` composer rows, one per named account, carrying the account's id and stamp."""
    q = (query or "").lower()
    items = []
    for row in scoped_accounts(read):
        handle = f"{row['connector']}/{row['alias']}"
        if q and not handle.lower().startswith(q) and q not in handle.lower():
            continue
        token = f"@app:{handle}:{row['connectionId']}.{stamp(str(row.get('updatedAt') or ''))}"
        items.append({"text": token, "display": f"@app:{handle}",
                      "meta": f"{row.get('label') or row['connector']} ({row.get('status')})"})
    return items
