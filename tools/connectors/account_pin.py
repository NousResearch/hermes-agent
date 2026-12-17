"""``@app:<slug>/<alias>``: the user names one hosted account for an app, and the session's connector
calls for that app run under that account only.

The mention is a turn constraint, not a prompt hint. Expanding it proposes a pin (the account's
``connection_id`` and ``updated_at`` as read from the agent's scoped account directory), which is
committed for the session only once the turn is accepted (a refused turn changes nothing); every
connector call for that app then passes ``check_call`` at the execute boundary
(``gateway.bridge.run_remote``), which injects the pinned alias when the model left it out, refuses
any other alias, and refuses when the account was reconnected, retired or removed since it was
picked (the user must pick it again). A composer completion carries ``:<connection_id>.<stamp>`` so
a reconnect between picking and sending is caught before the turn starts.

Pins are persisted per profile and per session (``<home>/connectors/app_account_pins/``), so they
survive a restart; compression moves them to the continuation id and leaves a forward behind; a
delegated child (:func:`delegated_from`) is held to the choices of the conversation that spawned it.
A new conversation has a new id and starts with none; ``@app:<slug>/*`` drops one explicitly.

A record that exists but cannot be read or validated never counts as "no choice": every reader
refuses (:class:`PinStoreError`) until the record is fixed or deleted, because running unpinned is the
silent account switch this module exists to prevent.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import re
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

from gateway.session_context import get_session_env
from hermes_constants import get_hermes_home, mkdir_under_hermes_home
from tools.connectors.gateway.merge import partition_calls
from utils.files import atomic_json_write

logger = logging.getLogger(__name__)

__all__ = ["AppPin", "PinProposal", "PinStoreError", "carry", "check_call", "clear", "commit", "completion_items", "delegated_from",
           "pin_tool_args", "pins_for", "propose", "resolve_mention", "unpin_slug"]

# ``slug/alias`` plus an optional ``:<connection_id>.<stamp>`` the composer completion appends.
_MENTION = re.compile(r"^(?P<slug>[A-Za-z0-9_.-]+)/(?P<alias>[A-Za-z0-9_.-]+)(?::(?P<cid>[^.\s]+)\.(?P<stamp>[0-9a-f]{8}))?$")

@dataclass(frozen=True)
class AppPin:
    slug: str
    alias: str
    connection_id: str
    updated_at: str


_lock = threading.Lock()
# ``@app:<slug>/*``: the explicit way to drop a pin and let calls pick any account again.
_UNPIN = re.compile(r"^(?P<slug>[A-Za-z0-9_.-]+)/\*$")
_SAFE_ID = re.compile(r"^[A-Za-z0-9_-][A-Za-z0-9_.-]{0,127}$")
# A pin recorded this recently counts as a live conversation for the unbound-call refusal; older
# records still hold their own conversation but no longer refuse calls that carry no session.
_LIVE_SECONDS = 24 * 3600
# Delegated children: (parent profile home, originating session id) per ancestor, outermost first.
# A child converses under its own session id (and maybe another profile), but the account the user
# chose in the conversation that delegated it still binds its calls.
_DELEGATED_FROM: ContextVar[tuple[tuple[str, str], ...]] = ContextVar("app_pin_delegated_from",
                                                                                     default=())
# (profile home, session id) -> number of delegated children in this process still reading that
# conversation's choices. Compression forwards such a conversation even before it has a record, so a
# choice the user makes after the rotation still reaches a child that holds the old id.
_RUNNING: dict[tuple[str, str], int] = {}
# Records that must refuse because carrying a choice into them failed (unreadable source, failed write).
_UNSAFE: set[Path] = set()


class PinStoreError(Exception):
    """A session's account-choice record exists but cannot be read or trusted."""


def _profile() -> str:
    return str(get_hermes_home().expanduser().resolve())


def _store(home: Optional[str] = None) -> Path:
    """One small JSON record per session under the profile's home. Persisted, so a choice survives a
    gateway restart and a compression done by another process; per profile, because one gateway
    process serves every profile and session ids may collide across them."""
    return Path(home or _profile()) / "connectors" / "app_account_pins"


def _record_path(session_id: str, home: Optional[str] = None) -> Path:
    name = session_id if _SAFE_ID.match(session_id) else hashlib.sha256(session_id.encode("utf-8")).hexdigest()
    return _store(home) / f"{name}.json"


def _valid(record: Any) -> bool:
    if not isinstance(record, dict) or "unreadable" in record:
        return False
    if "forward" in record and not (isinstance(record["forward"], str) and record["forward"]):
        return False
    pins = record.get("pins", {})
    return isinstance(pins, dict) and all(
        isinstance(slug, str) and isinstance(row, dict) and all(isinstance(row.get(k), str) and row[k]
                                                                for k in ("alias", "connection_id"))
        and isinstance(row.get("updated_at", ""), str) for slug, row in pins.items())


def _load(path: Path) -> dict[str, Any]:
    """The record at *path*; ``{}`` only when there is none. Raises :class:`PinStoreError` otherwise."""
    if path in _UNSAFE:
        raise PinStoreError(f"the account choices carried into {path.name} could not be saved")
    try:
        text = path.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        return {}
    except OSError as exc:
        raise PinStoreError(f"cannot read {path}: {exc.strerror or exc}") from exc
    try:
        record = json.loads(text)
    except ValueError as exc:
        raise PinStoreError(f"{path} is not valid JSON") from exc
    if not _valid(record):
        raise PinStoreError(f"{path} is not a valid account-choice record")
    return record


def _read(session_id: str, home: Optional[str] = None) -> tuple[str, dict[str, Any]]:
    """``(live session id, record)``, following compression forwards (old id -> continuation id)."""
    if not session_id:
        return session_id, {}
    seen = set()
    while session_id not in seen:
        seen.add(session_id)
        record = _load(_record_path(session_id, home))
        forward = record.get("forward")
        if not forward:
            return session_id, record
        session_id = forward
    raise PinStoreError(f"the account-choice forwards for {session_id} form a loop")


def _write(session_id: str, record: dict[str, Any], home: Optional[str] = None) -> None:
    path = _record_path(session_id, home)
    if not record:
        path.unlink(missing_ok=True)
        return
    mkdir_under_hermes_home(path.parent)
    atomic_json_write(path, record, indent=None)


def _decode(record: dict[str, Any]) -> dict[str, AppPin]:
    pins = record.get("pins")
    if not isinstance(pins, dict):
        return {}
    return {slug: AppPin(slug, row["alias"], row["connection_id"], row.get("updated_at") or "")
            for slug, row in pins.items()}


def unpin_slug(target: str) -> Optional[str]:
    """The app slug when an ``@app:`` value is the explicit unpin form ``<slug>/*``, else ``None``."""
    match = _UNPIN.match(target or "")
    return match["slug"] if match else None


def stamp(updated_at: str) -> str:
    return hashlib.sha256(updated_at.encode("utf-8")).hexdigest()[:8]


def _default_accounts() -> list[dict[str, Any]]:
    from tools.connectors.managed import portal_accounts  # health: allow PLC0415 -- keep hosted clients off compression startup (19–100 ms)

    return portal_accounts()


def scoped_accounts(read: Optional[Callable[[], list[dict[str, Any]]]] = None) -> list[dict[str, Any]]:
    """Named, selectable accounts this agent may use: retired accounts and apps the active
    profile turned off are left out."""
    from tools.connectors.gateway.client import agent_off  # health: allow PLC0415 -- defer gateway and Pydantic until first use (19–100 ms)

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
        logger.warning("could not read connected accounts for @app:%s/%s", slug, alias, exc_info=True)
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


@dataclass(frozen=True)
class PinProposal:
    """One turn's ``@app:`` choices, resolved but not yet applied. ``commit`` applies them only once
    the turn is accepted, so a refused turn leaves the session's pins exactly as they were."""
    profile: str
    session_id: str
    pins: tuple[AppPin, ...]
    unpins: tuple[str, ...]


def propose(session_id: str, targets: list[str],
            read: Optional[Callable[[], list[dict[str, Any]]]] = None) -> tuple[Optional[PinProposal], Optional[str]]:
    """``(proposal, None)`` or ``(None, refusal)`` for a turn's ``@app:`` values; nothing is bound.
    Naming two different accounts for one app, or an account and ``<app>/*``, is refused as a whole:
    which one the user meant cannot be guessed."""
    chosen: dict[str, tuple[str, str, Optional[AppPin]]] = {}  # lowered slug -> (as typed, slug, pin or None=unpin)
    if targets and session_id:
        try:
            _read(session_id)
        except PinStoreError as exc:  # commit could not apply the choice without losing the others
            logger.warning("refusing @app: choices: %s", exc)
            return None, f"this conversation's saved account choices cannot be read ({exc}); nothing was sent"
    for target in targets:
        pin: Optional[AppPin] = None
        if not (slug := unpin_slug(target) or ""):
            pin, refusal = resolve_mention(target, read)
            if pin is None:
                return None, f"@app:{target}: {refusal}"
            slug = pin.slug
        if (prior := chosen.get(slug.lower())) and prior[2] != pin:
            return None, (f"@app:{prior[0]} and @app:{target} make different {slug} account choices in one "
                          "message; name just the one you mean")
        chosen[slug.lower()] = (target, slug, pin)
    return PinProposal(_profile(), session_id, tuple(pin for _, _, pin in chosen.values() if pin),
                       tuple(slug for _, slug, pin in chosen.values() if pin is None)), None


def commit(proposal: Optional[PinProposal]) -> None:
    """Apply a proposal's pins and unpins together, under the profile it was resolved in. Raises
    :class:`PinStoreError` rather than overwrite a record it cannot read."""
    if proposal is None:
        return
    with _lock:
        live, record = _read(proposal.session_id, proposal.profile)
        pins = dict(record.get("pins") or {})
        for slug in proposal.unpins:
            pins.pop(slug.lower(), None)
        for pin in proposal.pins:
            pins[pin.slug.lower()] = {"alias": pin.alias, "connection_id": pin.connection_id, "updated_at": pin.updated_at}
        _write(live, {"pins": pins} if pins else {}, proposal.profile)


def pins_for(session_id: Optional[str]) -> dict[str, AppPin]:
    """The session's own pins, overlaid by every delegating ancestor's (the user's choice in the
    conversation that delegated the work wins over anything the child bound)."""
    pins = _decode(_read(session_id)[1]) if session_id else {}
    for home, sid in reversed(_DELEGATED_FROM.get()):
        if sid:
            pins.update(_decode(_read(sid, home)[1]))
    return pins


def _profile_pins_app(slug: str) -> bool:
    """Whether a recently active conversation in this profile pinned *slug*. A store or recent record
    that cannot be read counts as pinned: what it holds cannot be ruled out."""
    cutoff = time.time() - _LIVE_SECONDS
    try:
        with os.scandir(_store()) as entries:
            paths = [Path(e.path) for e in entries if e.name.endswith(".json") and e.stat().st_mtime >= cutoff]
        return any(slug in (_load(p).get("pins") or {}) for p in paths)
    except FileNotFoundError:
        return False
    except (OSError, PinStoreError):
        logger.warning("could not read the @app: account choices of %s", _store(), exc_info=True)
        return True


def clear(session_id: Optional[str]) -> None:
    """Forget a session's own record (a new conversation starts with none)."""
    if not session_id:
        return
    with _lock:
        path = _record_path(session_id)
        _UNSAFE.discard(path)
        path.unlink(missing_ok=True)


def carry(old_session_id: Optional[str], new_session_id: Optional[str]) -> None:
    """Move pins to the continuation session compression rotated to: same conversation, same choice.
    The old id keeps a forward, so a reader still holding it (a delegated child, another process)
    lands on the continuation. A conversation with no choice yet is forwarded too while a delegated
    child still reads it, so a choice made after the rotation reaches that child.

    Never raises (compression must go on); a choice that cannot be carried makes the continuation
    refuse connector calls instead of running them unpinned."""
    if not old_session_id or not new_session_id or old_session_id == new_session_id:
        return
    home = _profile()
    with _lock:
        try:
            _carry_locked(old_session_id, new_session_id, home)
        except (OSError, PinStoreError) as exc:
            logger.warning("could not carry @app: account choices from %s to %s: %s",
                           old_session_id, new_session_id, exc)
            path = _record_path(new_session_id, home)
            _UNSAFE.add(path)
            with contextlib.suppress(OSError):  # outlive this process when the disk allows it
                mkdir_under_hermes_home(path.parent)
                atomic_json_write(path, {"unreadable": old_session_id}, indent=None)


def _lands_on(session_id: str, live: str, home: str) -> bool:
    try:
        return _read(session_id, home)[0] == live
    except PinStoreError:  # that child already refuses on its own unreadable record
        return False


def _carry_locked(old_session_id: str, new_session_id: str, home: str) -> None:
    live, record = _read(old_session_id, home)
    if live == new_session_id:
        return
    destination, existing = _read(new_session_id, home)
    if destination == live:
        return
    pins = record.get("pins") or {}
    watched = any(h == home and _lands_on(sid, live, home) for h, sid in _RUNNING)
    if not pins and not watched:
        return
    if pins:
        _write(destination, {**existing, "pins": {**pins, **(existing.get("pins") or {})}}, home)
    _write(live, {"forward": destination}, home)


@contextmanager
def delegated_from(parent_ref: Any) -> Iterator[None]:
    """Hold a delegated child's connector calls to the account choices of the conversation that
    delegated it. Entered in the PARENT's profile scope (before the child's), so the parent's store is
    named. Follow the original chat's compression forwards rather than a mutable agent's next chat.
    Re-read its record on every call so an explicit unpin still reaches the running child."""
    parent = parent_ref() if callable(parent_ref) else None
    entered = str(getattr(parent, "session_id", "") or "")
    del parent
    if not entered:
        yield
        return
    key = (_profile(), entered)
    with _lock:
        _RUNNING[key] = _RUNNING.get(key, 0) + 1
    token = _DELEGATED_FROM.set(_DELEGATED_FROM.get() + (key,))
    try:
        yield
    finally:
        _DELEGATED_FROM.reset(token)
        with _lock:
            if _RUNNING[key] > 1:
                _RUNNING[key] -= 1
            else:
                del _RUNNING[key]


def current_session_id() -> str:
    return get_session_env("HERMES_SESSION_ID", "")


def _refusal(plan: Any, code: str, message: str) -> dict[str, Any]:
    return {"index": plan.position, "name": plan.name,
            "error": {"code": code, "connector": plan.connector, "message": message,
                      "hint": "Do not retry with another account. Ask the user to name the account again "
                              "with @app:<app>/<account>."}}


def check_call(plan: Any, session_id: Optional[str] = None,
               read: Optional[Callable[[], list[dict[str, Any]]]] = None,
               confirm: bool = True) -> tuple[Any, Optional[dict[str, Any]]]:
    """``(plan to send, None)`` or ``(plan, refusal entry)`` for one planned connector call.

    A non-empty ``session_id`` names the conversation; only an empty one falls back to the ambient
    session. ``confirm=False`` skips the account-directory read (the pre-hook pass); the wire
    boundary always confirms."""
    slug = str(plan.connector or "").lower()  # app slugs are case-insensitive: ``GoogleDrive`` is the same app
    sid = session_id or current_session_id()
    try:
        pin = pins_for(sid).get(slug)
    except PinStoreError as exc:
        logger.warning("refusing %s call: %s", plan.connector, exc)
        return plan, _refusal(plan, "ACCOUNT_SCOPE_UNREADABLE",
                              f"The account choices saved for this conversation cannot be read ({exc}), so "
                              f"which {plan.connector} account the user chose is unknown; nothing was sent.")
    if pin is None and not sid and _profile_pins_app(slug):
        # No conversation is bound, so whether the user pinned this app cannot be known: refuse
        # rather than run under whatever account the service picks.
        return plan, _refusal(plan, "ACCOUNT_SCOPE_MISSING",
                              f"This {plan.connector} call is not tied to a conversation, so the account the user "
                              "chose cannot be confirmed; nothing was sent.")
    if pin is None:
        return plan, None
    asked = plan.arguments.get("connector_alias")
    if asked not in (None, "", pin.alias):
        return plan, _refusal(plan, "ACCOUNT_PINNED",
                              f"The user chose the {pin.slug} account '{pin.alias}' for this conversation; "
                              f"'{asked}' is a different account and was not used.")
    pinned = replace(plan, arguments={**plan.arguments, "connector_alias": pin.alias}, pin=pin)
    if not confirm:
        return pinned, None
    try:
        row = next((r for r in scoped_accounts(read)
                    if r.get("connectionId") == pin.connection_id and r.get("connector") == pin.slug), None)
    except Exception as exc:  # an unconfirmable account is refused, never sent
        logger.warning("could not confirm the pinned %s account", pin.slug, exc_info=True)
        return plan, _refusal(plan, "ACCOUNT_RECONFIRM_REQUIRED",
                              f"Could not confirm the chosen {pin.slug} account ({exc}); nothing was sent.")
    if row is None or row.get("alias") != pin.alias or str(row.get("updatedAt") or "") != pin.updated_at \
            or row.get("status") != "active":
        return plan, _refusal(plan, "ACCOUNT_RECONFIRM_REQUIRED",
                              f"The {pin.slug} account '{pin.alias}' the user chose was reconnected, renamed or "
                              "removed since; it was not used and no other account was substituted.")
    if sid:  # keeps a conversation that is still using its choice "recent" for the unbound-call refusal
        with contextlib.suppress(OSError, PinStoreError):
            os.utime(_record_path(_read(sid)[0]))
    return pinned, None


def pin_tool_args(function_name: str, arguments: dict[str, Any], session_id: Optional[str] = None
                  ) -> tuple[dict[str, Any], Optional[str]]:
    """``(arguments, None)`` with the pinned alias filled in, or ``(arguments, refusal JSON)``.

    Runs before hooks, middleware and approval prompts so they see (and approve) the account the
    call will actually use. Not the enforcement point: they may still rewrite the arguments, so
    ``run_remote`` checks again at the wire. Any other tool's arguments pass through untouched."""
    if not str(function_name).startswith("connectors__"):
        return arguments, None
    remote = partition_calls([{"name": function_name, "arguments": arguments}]).remote
    if not remote:
        return arguments, None
    plan, refusal = check_call(remote[0], session_id, confirm=False)
    if refusal is not None:
        return arguments, json.dumps({"error": refusal["error"]}, ensure_ascii=False)
    return plan.arguments, None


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
