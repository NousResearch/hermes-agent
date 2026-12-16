"""Call-state events: the documented adapter a meeting or calendar plugin uses to say a call is starting.

A plugin backend that knows a call's state (a calendar plugin seeing an event begin, a meeting
plugin seeing the call go live) reports it here; a connected Desktop window that opted in to call
reminders for that profile may then show a local "your call is starting, open Meeting notes?"
prompt::

    from speech.meetings.call_state import publish_call_state

    publish_call_state("my-calendar", call_id="evt-42", state="started", title="Standup",
                       scheduled_start=1765900800, ical_uid="abc@example.com")
    # "plugin.my-calendar.meeting.call_state" reaches ONLY connections subscribed for this profile

Privacy contract (``schema`` 1; field names unchanged for adapter compatibility):

- Nothing identifying leaves this function raw. ``call_id``, ``ical_uid`` and ``join_url`` are sent
  as opaque tokens (``cs1_<32 hex>``): an HMAC under a random key private to the reporting profile,
  so the same call reported by two plugins (a calendar entry and the meeting app) still yields equal
  tokens and ONE reminder, while another profile, a log line or a replay learns nothing. A join URL
  is reduced to host + path before hashing, so its query (passcodes, ``pwd=``), fragment and any
  ``user:password@`` never enter the token. ``title`` is accepted for compatibility but never sent
  (``null`` on the wire).
- Delivery is deny-by-default (``tui_gateway/methods_meeting_reminders.py``): the gateway sends the
  frame only to connections that called ``meeting.call_reminders.subscribe {profile, enabled: true}``
  for the payload's ``profile``, and only when that profile resolves to an existing home. No
  subscriber, no frame. A payload whose identities are not tokens is dropped there too.
- ``state``: ``scheduled`` (known ahead, no reminder by itself), ``starting``/``started`` (reminder
  eligible), ``ended`` (clears a pending reminder). ``scheduled_start``: optional epoch seconds.

Nothing here records, opens a microphone, joins a call, installs anything or contacts a network
service: it only emits a frame to opted-in clients already connected to this process.
"""

from __future__ import annotations

import hashlib
import hmac
import math
import os
import re
import secrets
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlsplit

from hermes_cli.plugin_events import broadcast_plugin_event

SCHEMA_VERSION = 1
EVENT = "meeting.call_state"
EVENT_TYPE_RE = re.compile(r"^plugin\.([a-z0-9_-]{1,64})\.meeting\.call_state$")
STATES = frozenset({"scheduled", "starting", "started", "ended"})
TOKEN_RE = re.compile(r"^cs1_[0-9a-f]{32}$")
_MAX_TEXT = 512
_KEY_FILE = ("meetings", "call_state_token.key")


def _text(value: Optional[str], field: str) -> Optional[str]:
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(f"{field} must be a string")
    value = value.strip()
    if len(value) > _MAX_TEXT:
        raise ValueError(f"{field} is longer than {_MAX_TEXT} characters")
    return value or None


def _active_profile() -> str:
    """The profile whose scope is active for the calling plugin (``default`` for the root home)."""
    from hermes_cli.profiles import current_profile_name
    return current_profile_name("default") or "default"


def _profile_token_key(home: Path) -> bytes:
    """The reporting profile's private token key, created once (0600) under its own home."""
    path = home.joinpath(*_KEY_FILE)
    try:
        return bytes.fromhex(path.read_text(encoding="utf-8-sig").strip())
    except (OSError, ValueError):
        pass
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:  # a concurrent reporter created it first
        return bytes.fromhex(path.read_text(encoding="utf-8-sig").strip())
    key = secrets.token_bytes(32)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(key.hex())
    return key


def _token(key: bytes, kind: str, value: str) -> str:
    digest = hmac.new(key, f"{kind}\0{value}".encode(), hashlib.sha256).hexdigest()
    return f"cs1_{digest[:32]}"


def _join_url_identity(raw: str) -> str:
    """Host + path of a join link: query, fragment and credentials are not part of the identity."""
    parts = urlsplit(raw)
    host = (parts.hostname or "").lower()
    if not host:
        return raw.lower()
    return f"{host}{parts.path.rstrip('/')}"


def build_call_state_payload(plugin_id: str, *, call_id: str, state: str, title: Optional[str] = None,
                             scheduled_start: Optional[float] = None, ical_uid: Optional[str] = None,
                             join_url: Optional[str] = None, profile: Optional[str] = None,
                             home: Optional[Path] = None) -> dict:
    """Validated, tokenized wire payload for one call-state report (raises on a malformed report)."""
    if state not in STATES:
        raise ValueError(f"call state {state!r} is not one of {sorted(STATES)}")
    cid = _text(call_id, "call_id")
    if not cid:
        raise ValueError("call_id is required")
    if scheduled_start is not None:
        if isinstance(scheduled_start, bool) or not isinstance(scheduled_start, (int, float)) \
                or not math.isfinite(scheduled_start):
            raise ValueError("scheduled_start must be finite epoch seconds")
    _text(title, "title")  # validated for the adapter's contract, never sent
    uid, url = _text(ical_uid, "ical_uid"), _text(join_url, "join_url")
    if home is None:
        from hermes_constants import get_hermes_home
        home = get_hermes_home()
    key = _profile_token_key(Path(home))
    return {
        "schema": SCHEMA_VERSION, "source": plugin_id, "state": state, "title": None,
        "call_id": _token(key, f"src:{plugin_id}", cid),
        "scheduled_start": scheduled_start,
        "ical_uid": _token(key, "uid", uid.lower()) if uid else None,
        "join_url": _token(key, "url", _join_url_identity(url)) if url else None,
        "profile": profile or _active_profile(),
    }


def sanitize_wire_payload(event: str, payload: Any) -> Optional[dict]:
    """The allowlisted frame the gateway may deliver for *event*, or None when *payload* is not an
    adapter-built report (a raw identity, a source other than the event's plugin, a bad state)."""
    match = EVENT_TYPE_RE.match(event or "")
    if not match or not isinstance(payload, dict) or payload.get("schema") != SCHEMA_VERSION:
        return None
    start = payload.get("scheduled_start")
    if start is not None and (isinstance(start, bool) or not isinstance(start, (int, float))
                              or not math.isfinite(start)):
        return None
    profile = payload.get("profile")
    if (payload.get("source") != match.group(1) or payload.get("state") not in STATES
            or not isinstance(profile, str) or not profile.strip() or len(profile) > 64):
        return None
    tokens = {name: payload.get(name) for name in ("call_id", "ical_uid", "join_url")}
    if not isinstance(tokens["call_id"], str) or not all(
            value is None or (isinstance(value, str) and TOKEN_RE.match(value)) for value in tokens.values()):
        return None
    return {"schema": SCHEMA_VERSION, "source": match.group(1), "state": payload["state"], "title": None,
            "scheduled_start": start, "profile": profile.strip(), **tokens}


def publish_call_state(plugin_id: str, *, call_id: str, state: str, title: Optional[str] = None,
                       scheduled_start: Optional[float] = None, ical_uid: Optional[str] = None,
                       join_url: Optional[str] = None) -> dict:
    """Report a call's state to opted-in Desktop windows. Returns the tokenized payload offered for
    delivery (the gateway sends it only to connections subscribed for its profile)."""
    payload = build_call_state_payload(plugin_id, call_id=call_id, state=state, title=title,
                                       scheduled_start=scheduled_start, ical_uid=ical_uid,
                                       join_url=join_url)
    broadcast_plugin_event(plugin_id, EVENT, payload)
    return payload


__all__ = ["EVENT", "EVENT_TYPE_RE", "SCHEMA_VERSION", "STATES", "TOKEN_RE", "build_call_state_payload",
           "publish_call_state", "sanitize_wire_payload"]
