"""Version-tolerant shims over the mautrix client surface (t_5c67e78f).

The fleet pins mautrix 0.21.2, where the joined-members call is
``await client.get_joined_members(room_id)`` returning a plain ``dict[UserID, Member]``.
The historical ``joined_members`` name (with its ``resp.members`` payload) exists in NO
mautrix version; behind ``hasattr`` gates it skipped silently and shipped the bare-mention
resolver inert. These helpers resolve the REAL method first and normalize every response
shape seen in the wild, so a missing method degrades (no fetch, cached state kept) but a
present one is never skipped.
"""

from __future__ import annotations

from typing import Any, Callable, Optional


def joined_members_method(client: Any) -> Optional[Callable[[Any], Any]]:
    """Bound joined-members call on *client*, preferring the real mautrix name.

    ``get_joined_members`` (mautrix >= 0.21, the fleet pin) wins; the legacy
    ``joined_members`` name is kept as a compat arm for doubles and older bindings.
    Returns None only when the client exposes neither.
    """
    if client is None:
        return None
    return getattr(client, "get_joined_members", None) or getattr(client, "joined_members", None)


def joined_member_ids(result: Any) -> Optional[list[str]]:
    """MXIDs from a joined-members result, or None when the shape is unknowable.

    Accepts: a plain dict (real mautrix 0.21+ return), an object exposing ``.joined``
    (GetJoinedMembersResp), a legacy ``.members`` mapping, or a plain sequence. A
    successful-but-empty fetch yields ``[]`` — a cacheable answer; only an
    unrecognized shape returns None so callers can keep cached state instead.
    """
    if result is None:
        return None
    mapping: Any = result
    if not isinstance(mapping, dict):
        mapping = getattr(mapping, "joined", getattr(mapping, "members", None))
    if isinstance(mapping, dict):
        return [str(uid) for uid in mapping]
    if isinstance(mapping, (list, tuple, set, frozenset)):
        return [str(uid) for uid in mapping]
    return None
