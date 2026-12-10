"""A member's label may change; the member may not.

``check_member_edit`` refuses any edit that alters a kept seat, which is the right rule for identity — a
seat's member id, profile, handle and target decide who is sitting there. The name shown for that seat is
presentation, and the room repaints it from ``display_name``; bundling the two meant a rename could only be
stored by dropping the seat and adding a new one, which the same guard refuses too.

These tests pin the exemption and its boundary, and the one way to write it that looks fine and is not: pop
the label from copies, never from the roster being stored.
"""

from __future__ import annotations

import pytest

from gateway import hosted_rooms as rooms
from persistence.gateway.hosted_rooms import RoomMembershipIdentityError
from persistence_assembly import open_persistence, profile_scope

AUTHORITY = "gateway-a"
ROOM = "room-label-edit"
NICO = {"member_id": "m-nico", "profile": "default", "handle": "nico",
        "target": {"kind": "local", "profile": "default"}}
ALUXE = {"member_id": "m-alux", "profile": "helper", "handle": "alux",
         "target": {"kind": "local", "profile": "helper"}}


@pytest.fixture(name="handle")
def handle_fixture(tmp_path):
    handle = open_persistence(profile_scope(home=tmp_path))
    yield handle
    handle.close()


def _create(handle):
    rooms.create_room(handle, placement="profile", room_id=ROOM, name="The Three of Us",
                      members=[dict(NICO), dict(ALUXE)], authority_gateway_id=AUTHORITY)
    return rooms.room_state(handle, placement="profile", room_id=ROOM)


def _edit(handle, room, members, *, event_id="label-edit"):
    return handle.hosted_rooms.replace_members(
        placement="profile", room_id=room["room_id"], event_id=event_id, members=members,
        expected_revision=room["revision"], expected_latest_seq=room["latest_seq"],
        authority_gateway_id=AUTHORITY, authority_epoch=room["authority_epoch"], ready=True)


def _members(handle):
    return rooms.room_state(handle, placement="profile", room_id=ROOM)["members"]


def test_a_label_only_edit_is_stored_on_the_seat(handle):
    room = _create(handle)
    updated = _edit(handle, room, [{**NICO, "display_name": "Nico"}, dict(ALUXE)])

    # The trap: a pop done in place strips the label from the roster being written, so the room silently
    # drops the very name this change exists to allow while believing it just set one.
    stored = {member["member_id"]: member for member in _members(handle)}
    assert stored["m-nico"]["display_name"] == "Nico"
    # The seat itself did not move.
    assert {key: stored["m-nico"][key] for key in NICO} == NICO
    assert updated["revision"] == room["revision"] + 1


def test_a_label_can_be_cleared_again(handle):
    room = _create(handle)
    room = _edit(handle, room, [{**NICO, "display_name": "Nico"}, dict(ALUXE)])
    _edit(handle, room, [dict(NICO), dict(ALUXE)], event_id="label-clear")

    assert "display_name" not in {member["member_id"]: member for member in _members(handle)}["m-nico"]


def test_a_label_bundled_with_a_seat_change_still_refuses(handle):
    room = _create(handle)
    seat_gain = {**NICO, "display_name": "Nico",
                 "target": {"kind": "local", "profile": "default", "extra": "peerish"}}

    # Two changes at once, one of them the sensitive one: ask for two edits.
    with pytest.raises(RoomMembershipIdentityError):
        _edit(handle, room, [seat_gain, dict(ALUXE)])


def test_a_label_change_does_not_let_a_seat_become_someone_else(handle):
    room = _create(handle)
    renamed_identity = {**NICO, "handle": "not-nico", "display_name": "Nico"}

    # The exemption compares everything except the label, so a handle change rides through to the guard.
    with pytest.raises(RoomMembershipIdentityError):
        _edit(handle, room, [renamed_identity, dict(ALUXE)])
