"""Call-state events: the documented adapter a meeting or calendar plugin uses to say a call is starting.

A plugin backend that knows a call's state (a calendar plugin seeing an event begin, a meeting
plugin seeing the call go live) reports it here; connected Desktop windows may then show an opt-in,
local "your call is starting, open Meeting notes?" reminder::

    from speech.meetings.call_state import publish_call_state

    publish_call_state("my-calendar", call_id="evt-42", state="started", title="Standup",
                       scheduled_start=1765900800, ical_uid="abc@example.com")
    # event "plugin.my-calendar.meeting.call_state" reaches every connected Desktop window

The event rides the sanctioned plugin event door (``hermes_cli.plugin_events.broadcast_plugin_event``),
so delivery is per gateway process like every plugin event. The payload is stamped with the profile
whose scope is active when the plugin calls (the plugin's own profile under a multiplexed gateway), so
a window showing another profile ignores it.

Contract (``schema`` 1):

- ``state``: ``scheduled`` (known ahead, no reminder by itself), ``starting``/``started`` (reminder
  eligible), ``ended`` (clears a pending reminder).
- ``call_id``: the plugin's own id for the call; ``ical_uid`` / ``join_url`` are optional shared
  identities so two plugins reporting the same call (a calendar entry and the meeting app, one
  starting late) produce ONE reminder.
- ``scheduled_start``: optional epoch seconds.

Nothing here records, opens a microphone, joins a call, installs anything or contacts a network
service: it only emits a frame to clients already connected to this process.
"""

from __future__ import annotations

import math
from typing import Optional

from hermes_cli.plugin_events import broadcast_plugin_event

SCHEMA_VERSION = 1
EVENT = "meeting.call_state"
STATES = frozenset({"scheduled", "starting", "started", "ended"})
_MAX_TEXT = 512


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


def build_call_state_payload(plugin_id: str, *, call_id: str, state: str, title: Optional[str] = None,
                             scheduled_start: Optional[float] = None, ical_uid: Optional[str] = None,
                             join_url: Optional[str] = None, profile: Optional[str] = None) -> dict:
    """Validated wire payload for one call-state report (raises on a malformed report)."""
    if state not in STATES:
        raise ValueError(f"call state {state!r} is not one of {sorted(STATES)}")
    cid = _text(call_id, "call_id")
    if not cid:
        raise ValueError("call_id is required")
    if scheduled_start is not None:
        if isinstance(scheduled_start, bool) or not isinstance(scheduled_start, (int, float)) \
                or not math.isfinite(scheduled_start):
            raise ValueError("scheduled_start must be finite epoch seconds")
    return {
        "schema": SCHEMA_VERSION, "source": plugin_id, "call_id": cid, "state": state,
        "title": _text(title, "title"), "scheduled_start": scheduled_start,
        "ical_uid": _text(ical_uid, "ical_uid"), "join_url": _text(join_url, "join_url"),
        "profile": profile or _active_profile(),
    }


def publish_call_state(plugin_id: str, *, call_id: str, state: str, title: Optional[str] = None,
                       scheduled_start: Optional[float] = None, ical_uid: Optional[str] = None,
                       join_url: Optional[str] = None) -> dict:
    """Report a call's state to connected Desktop windows. Returns the payload that was emitted."""
    payload = build_call_state_payload(plugin_id, call_id=call_id, state=state, title=title,
                                       scheduled_start=scheduled_start, ical_uid=ical_uid,
                                       join_url=join_url)
    broadcast_plugin_event(plugin_id, EVENT, payload)
    return payload


__all__ = ["EVENT", "SCHEMA_VERSION", "STATES", "build_call_state_payload", "publish_call_state"]
