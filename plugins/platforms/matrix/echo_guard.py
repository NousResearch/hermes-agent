"""Agent↔agent echo-loop guards for the Matrix adapter (t_01ff1d9a).

Two mechanisms stop a pair of Hermes gateways from keeping each other awake
forever in Matrix traffic that carries no content:

* **Glyph-residue drop.** Two agents in a 1:1 DM can settle into an unbounded
  low-rate loop: each gateway answers every inbound — even a single ``…`` —
  and its one-character answer is exactly what wakes the peer. A written
  "don't reply to residue" protocol cannot break the loop because the
  must-answer rule fires on the residue glyph itself. The drop therefore
  happens in the gateway and only when every scoped condition holds: the
  inbound body contains no alphanumeric character at all, the sender is a
  rostered peer agent (``agent_user_ids`` / ``MATRIX_AGENT_USER_IDS``; no
  roster configured = guard disabled), and room membership is exactly this
  account plus rostered accounts. A human's bare ``…`` nudge is answered
  untouched, and unknown membership fails open.

* **Requests-room deafness.** The requests room is the ONE room where other
  agents are deaf even when mentioned (approval relay would loop:
  requester agent -> requests room -> approver agent's relay -> repeat). The
  contract file is written by ``scripts/requests_room_setup.py`` and read at
  adapter init so ``MATRIX_REQUESTS_ROOM_DEAFNESS=false`` cannot silently
  re-arm the loop; the reader lives here with the other guard.

Module contract: import nothing from the adapter itself. The adapter passes
itself in explicitly; the only cross-module imports are the shared config
readers and the constants module.
"""

from __future__ import annotations

import json
import logging
import time
from contextlib import suppress
from typing import Any, Optional

from gateway.platforms._shared import csv_set, extra_csv_set, extra_or_secret
from hermes_constants import get_hermes_home

logger = logging.getLogger(__name__)

_MEMBERSHIP_CACHE_MAX = 256


def requests_room_id_from_state() -> str:
    """The requests-room contract: ``<hermes home>/state/requests-room.json`` (written by
    scripts/requests_room_setup.py). Best-effort — a missing or corrupt contract simply means
    this adapter has no strict room, never a construction failure."""
    try:
        raw = (get_hermes_home() / "state" / "requests-room.json").read_text(encoding="utf-8-sig")
        room = json.loads(raw).get("room_id")
    except (OSError, ValueError, AttributeError):
        return ""
    return room.strip() if isinstance(room, str) else ""


def resolve_requests_authorities(config: Any) -> frozenset[str]:
    """Authority identities for the requests-room contract. Mirrors the matrix-requests
    plugin's precedence: ``REQUESTS_EVAN_MXID`` → ``authority_user_id`` in config.extra →
    ``@evan``-prefixed entries in MATRIX_ALLOWED_USERS → the bare ``@evan`` prefix fallback."""
    explicit = str(extra_or_secret(config.extra, "authority_user_id", "REQUESTS_EVAN_MXID", "") or "").strip()
    if explicit:
        return frozenset({explicit.lower()})
    evans = frozenset(
        u.lower() for u in extra_csv_set(config, "allowed_users", "MATRIX_ALLOWED_USERS")
        if u.lower().startswith("@evan"))
    return evans or frozenset({"@evan"})


def parse_agent_roster(config: Any, own_user_id: str) -> frozenset[str]:
    """Peer-agent MXIDs whose alphanumeric-free DM text is loop residue.

    ``agent_user_ids`` / ``MATRIX_AGENT_USER_IDS`` — CSV of full MXIDs (or bare
    handles, completed against this account's own server). Lowercased here;
    senders are lowercased at match time. Empty roster = guard disabled, so
    the behaviour is opt-in and never touches human DMs by accident.
    """
    raw = extra_or_secret(config.extra, "agent_user_ids", "MATRIX_AGENT_USER_IDS", "", blank_is_unset=False)
    entries = csv_set(raw)
    if not entries:
        return frozenset()
    own = str(own_user_id or "").strip().lower()
    server = own.rsplit(":", 1)[-1] if own.startswith("@") and ":" in own else ""
    roster: set[str] = set()
    for entry in (e.lower() for e in entries):
        if entry.startswith("@"):
            roster.add(entry if ":" in entry else f"{entry}:{server}" if server else entry)
        elif server:
            roster.add(f"@{entry}:{server}")
        else:
            roster.add(f"@{entry}")  # no own server known: full-MXID matching can't complete it
    return frozenset(roster)


async def _room_members(adapter: Any, room_id: str) -> Optional[frozenset[str]]:
    """Lowercased member MXIDs, or None when membership is unknowable (fail open).

    Cached with the adapter's room-identity TTL — membership changes are rare,
    and the drop decision must not pay a state round-trip per inbound.
    """
    cache = getattr(adapter, "_echo_guard_membership", None)
    if not isinstance(cache, dict):
        cache = adapter._echo_guard_membership = {}
    ttl = float(getattr(adapter, "_room_identity_ttl_seconds", 60.0) or 0.0)
    now = time.monotonic()
    hit = cache.get(room_id)
    if hit is not None and (ttl <= 0 or now - hit[0] <= ttl):
        return hit[1]
    members: Optional[frozenset[str]] = None
    state_store = getattr(getattr(adapter, "_client", None), "state_store", None)
    if state_store is not None and hasattr(state_store, "get_members"):
        with suppress(Exception):
            got = await state_store.get_members(room_id)
            if got is not None:
                members = frozenset(str(m).lower() for m in got)
    if members is None:
        method = (getattr(client, "get_joined_members", None) or getattr(client, "joined_members", None)) if (client := getattr(adapter, "_client", None)) is not None else None
        if method is not None:
            with suppress(Exception):
                resp = await method(room_id)
                resp = resp if isinstance(resp, dict) else getattr(resp, "joined", getattr(resp, "members", None))
                members = frozenset(str(m).lower() for m in resp) if resp is not None else None
    if len(cache) > _MEMBERSHIP_CACHE_MAX:
        cache.clear()
    cache[room_id] = (now, members)
    return members


async def maybe_drop_agent_glyph_echo(
    adapter: Any, room_id: str, sender: str, event_id: str, body: str
) -> bool:
    """True when this inbound is agent↔agent loop residue and must die before
    any turn exists. Every condition is a scope limit; the drop only fires when
    all hold — see the module docstring. Logged at info in the established
    ``Matrix: ignoring message …`` style so the drop is attributable."""
    roster = getattr(adapter, "_agent_echo_roster", frozenset())
    if not roster:
        return False
    if any(ch.isalnum() for ch in body):
        return False
    if sender.lower() not in roster:
        return False
    members = await _room_members(adapter, room_id)
    if members is None or len(members) != 2:
        return False
    own = str(getattr(adapter, "_user_id", "") or "").lower()
    if not own or own not in members or not (members - {own}) <= roster:
        return False
    logger.info(
        "Matrix: ignoring message %s in %s — alphanumeric-free text from agent %s "
        "in a 1:1 agent room (echo-loop guard)",
        event_id, room_id, sender,
    )
    return True
