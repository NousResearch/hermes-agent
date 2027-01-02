"""What a profile rename changes in the group chats one store holds, as pure rules every backend applies inside its write.

A seat keeps its ``member_id`` and ``handle``; its profile, the profile its unfinished turns target, and the homes recorded for it follow the rename. A member's session id is derived from its home, the room owner's home and the profile name (``persistence.authority.bindings``), so after a rename the derivation names a session that does not exist: ``SESSION_PREFIX + <derived id>`` holds ``[session id, principal]`` of the session the member already has.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping
from typing import Any

from persistence.authority.bindings import hosted_creation_id, hosted_owner_subject, local_session_id
from persistence.gateway.hosted_rooms import MemberRename

# The ``state_meta`` key prefixes of room owners, transport bindings, member homes and kept member sessions.
OWNER_PREFIX = "gateway.hosted.owner.v1:"
TRANSPORT_PREFIX = "gateway.hosted.transport.v1:"
MEMBER_HOMES_PREFIX = "gateway.hosted.member_homes.v1:"
SESSION_PREFIX = "gateway.hosted.member_session.v1:"
RENAME_PREFIXES = (OWNER_PREFIX, TRANSPORT_PREFIX, MEMBER_HOMES_PREFIX, SESSION_PREFIX)


def renamed_members(members: list[dict[str, Any]], rename: MemberRename) -> tuple[list[dict[str, Any]], frozenset[str]]:
    """The roster with *rename*'s local seats moved, and the ids of the seats that moved. A seat on another
    gateway never changes."""
    result, moved = [], set()
    for member in members:
        target = member.get("target") or {}
        if member.get("profile") == rename.old and target.get("kind", "local") == "local":
            moved.add(str(member["member_id"]))
            member = {**member, "profile": rename.new,
                      **({"target": {**target, "profile": rename.new}} if target else {})}
        result.append(member)
    return result, frozenset(moved)


def name_taken(members: list[dict[str, Any]], rename: MemberRename) -> bool:
    """Whether another local seat already has the new name: a roster with two seats on one profile stops the
    whole group, so its room stays as it is until that seat is removed."""
    return any(member.get("profile") == rename.new and (member.get("target") or {}).get("kind", "local") == "local"
               for member in members)


def _moved_home(home: str, rename: MemberRename) -> str:
    return rename.new_home if home == rename.old_home else home


def _moved_recorded(raw: str, rename: MemberRename) -> str:
    """A recorded home (one attempt's, stored as is) or a member's JSON list of them."""
    if not raw.startswith("["):
        return _moved_home(raw, rename)
    homes = json.loads(raw)
    moved = list(dict.fromkeys(_moved_home(home, rename) for home in homes))
    return raw if moved == homes else json.dumps(moved)


def _moved_binding(binding: dict[str, Any], rename: MemberRename) -> dict[str, Any]:
    selector = binding["selector"]
    if binding["target_home"] == rename.old_home and selector["profile"] == rename.old:
        selector = {**selector, "profile": rename.new}
    return {**binding, "selector": selector, "source_home": _moved_home(binding["source_home"], rename),
            "target_home": _moved_home(binding["target_home"], rename)}


def _binding_identity(binding: Mapping[str, Any]) -> tuple[str, str]:
    """``(session id, principal)`` derived for a member served from another home than its room."""
    subject = hosted_owner_subject(binding["source_home"], binding["owner"])
    return local_session_id(binding["target_home"], subject, hosted_creation_id(**binding["selector"])), subject


def renamed_meta(rows: Mapping[str, str], rename: MemberRename, *, home: str,
                 seats: Iterable[tuple[str, str]], exists: Callable[[str], bool]) -> dict[str, str | None]:
    """The changes to the ``state_meta`` *rows* under ``RENAME_PREFIXES`` of the store at *home* (None deletes
    a key). *seats* are the ``(room_id, member_id)`` this rename moved in the store's own rooms;
    *exists* tells whether the store has a session: a member that never spoke has none to keep."""
    kept = {key: value for key, value in rows.items() if key.startswith(SESSION_PREFIX)}
    changes: dict[str, str | None] = {}

    def keep_session(was: tuple[str, str], now: tuple[str, str], session_id: str | None = None) -> None:
        """The member found by *was* is found by *now* and stays in the session it has."""
        if was == now:
            return
        saved = kept.pop(SESSION_PREFIX + was[0], None)
        if saved is not None:
            changes[SESSION_PREFIX + was[0]] = None
        held = next((pair for pair in (saved and tuple(json.loads(saved)), (session_id or was[0], was[1]), was)
                     if pair and exists(pair[0])), now)
        if held != now:  # renamed back: the derivation names that session again
            changes[SESSION_PREFIX + now[0]] = kept[SESSION_PREFIX + now[0]] = json.dumps(held)

    for key, raw in rows.items():
        if key.startswith(MEMBER_HOMES_PREFIX) and (moved := _moved_recorded(raw, rename)) != raw:
            changes[key] = moved
        elif key.startswith(TRANSPORT_PREFIX):
            binding = json.loads(raw)
            if (after := _moved_binding(binding, rename)) != binding:
                keep_session(_binding_identity(binding), _binding_identity(after), key[len(TRANSPORT_PREFIX):])
                changes[key] = json.dumps(after, sort_keys=True)
    if home == rename.new_home:  # its own rooms seat the renamed profile in process, under the room's owner
        for room_id, member_id in seats:
            if (owner := rows.get(OWNER_PREFIX + room_id)) is not None:
                was, now = (local_session_id(at, owner, hosted_creation_id(room_id, member_id, name))
                            for at, name in ((rename.old_home, rename.old), (rename.new_home, rename.new)))
                keep_session((was, owner), (now, owner))
    return changes
