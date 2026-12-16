"""Call-reminder delivery: ``meeting.call_reminders.subscribe`` and the call-state broadcast filter.

A meeting/calendar plugin reports a call through ``speech.meetings.call_state.publish_call_state``,
which emits ``plugin.<id>.meeting.call_state``. That frame is about the user's calendar, so it is
never a global broadcast: ``server._broadcast_global_event`` hands it to :func:`_call_state_targets`,
which delivers it only to connections that

1. sent ``meeting.call_reminders.subscribe {profile, enabled: true}`` on THAT connection (the
   client-side opt-in; a disconnect forgets it), and
2. subscribed for the profile the payload is stamped with, resolved positively to an existing
   profile home on this host (an unknown or unresolvable profile reaches nobody).

Nothing is delivered by default. The frame itself is rebuilt from an allowlist: ``title`` is always
``null``, and ``call_id`` / ``ical_uid`` / ``join_url`` must already be the adapter's opaque
profile-scoped tokens (:data:`speech.meetings.call_state.TOKEN_RE`); a payload carrying a raw value
(a plugin bypassing the adapter) is dropped, never forwarded.

Under turn isolation the compute-host child has no clients: its one live transport is the pipe to
the parent gateway, which applies this filter when it relays the frame.

Bodies are rebound onto server.py's globals (method_ctx.bind_module) and reference them bare.
"""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any, Optional

from .method_ctx import HandlerRegistry, bind_module

_registry = HandlerRegistry()
method = _registry.method

_SUBSCRIBE_ERR = 4002

# transport -> resolved profile homes it opted in for. Cleared per transport on disconnect.
_reminder_subscriptions: dict[Any, set[Path]] = {}
_reminder_subscriptions_lock = threading.Lock()


def _reminder_profile_home(profile: Any) -> Optional[Path]:
    """The existing home a profile name resolves to on this host, else None (deny). Pure: unlike
    ``_profile_home`` it never activates multi-profile hosting, because nothing runs in that scope."""
    from hermes_cli import profiles as profiles_mod
    name = profile.strip() if isinstance(profile, str) else ""
    if not name:
        return None
    try:
        home = Path(profiles_mod.get_profile_dir(_canonical_profile_request(name)))  # ty: ignore[unresolved-reference]  # rebound from server.py
    except (ValueError, OSError):
        return None
    return home.resolve() if home.is_dir() else None


def _forget_reminder_subscriptions(transport: Any) -> None:
    with _reminder_subscriptions_lock:
        _reminder_subscriptions.pop(transport, None)


def _is_call_state_event(event: str) -> bool:
    from speech.meetings.call_state import EVENT_TYPE_RE
    return bool(EVENT_TYPE_RE.match(event or ""))


def _call_state_targets(event: str, payload: Any, targets: list) -> tuple[list, Optional[dict]]:
    """Which of *targets* may receive this call-state frame, and the allowlisted payload to send.
    ``([], None)`` when the payload is not a tokenized report or nobody subscribed for its profile."""
    from speech.meetings.call_state import sanitize_wire_payload
    safe = sanitize_wire_payload(event, payload)
    if safe is None:
        logger.warning("call-state event dropped: payload is not an adapter-tokenized report type=%s", event)  # ty: ignore[unresolved-reference]  # rebound from server.py
        return [], None
    if os.environ.get("HERMES_COMPUTE_HOST_CHILD") == "1":
        # The only live transport here is the pipe to the parent gateway, which filters on relay.
        return list(targets), safe
    home = _reminder_profile_home(safe.get("profile"))
    if home is None:
        return [], None
    with _reminder_subscriptions_lock:
        allowed = [t for t in targets if home in _reminder_subscriptions.get(t, ())]
    return allowed, (safe if allowed else None)


@method("meeting.call_reminders.subscribe")
def _(rid, params: dict) -> dict:
    """Opt THIS connection in (``enabled: true``) or out for one profile's call-state reports."""
    transport = current_transport()  # ty: ignore[unresolved-reference]  # rebound from server.py
    profile = params.get("profile")
    enabled = params.get("enabled")
    if not isinstance(enabled, bool):
        return _err(rid, _SUBSCRIBE_ERR, "enabled must be true or false")  # ty: ignore[unresolved-reference]
    home = _reminder_profile_home(profile)
    if home is None:
        return _err(rid, _SUBSCRIBE_ERR, "profile must name an existing profile")  # ty: ignore[unresolved-reference]
    if transport is None:
        return _err(rid, _SUBSCRIBE_ERR, "call reminders need a live connection")  # ty: ignore[unresolved-reference]
    with _reminder_subscriptions_lock:
        homes = _reminder_subscriptions.setdefault(transport, set())
        (homes.add if enabled else homes.discard)(home)
        if not homes:
            _reminder_subscriptions.pop(transport, None)
    return _ok(rid, {"profile": str(profile).strip(), "enabled": enabled})  # ty: ignore[unresolved-reference]


def register(server) -> None:
    bind_module(globals(), server, skip=("_",))
