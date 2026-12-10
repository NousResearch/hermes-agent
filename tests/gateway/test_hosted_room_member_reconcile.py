"""A rename reaches rooms that already exist, through the member-edit path the room already trusts.

``profile.yaml`` is written by a CLI process that cannot reach a running room, so the healing happens where
the rooms live: at start, and again before each turn's preparation. These tests drive the service, not the
helper, because the wiring is the half that goes missing — a reconcile nobody calls is a comment with a
docstring.
"""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest

from gateway import hosted_room_discussion as discussion
from gateway import hosted_rooms
from persistence_assembly import open_persistence, profile_scope
from tui_gateway.hosted_room_service import HostedRoomService

ROOM = "room-reconcile"
DIGEST = "a" * 64


@pytest.fixture(name="store")
def store_fixture(tmp_path):
    handle = open_persistence(profile_scope(home=tmp_path))
    yield handle
    handle.close()


def _service(store):
    service = HostedRoomService(
        SimpleNamespace(_methods={}, _sessions={}, _sessions_lock=threading.Lock()),
        store=store, placement="profile")
    service.local_profiles = lambda: ("default", "helper")
    service.runtime = SimpleNamespace(wakeup=lambda: None)
    return service


def _create(service, members=None):
    return service.create_room(
        room_id=ROOM, name="The Three of Us",
        members=members if members is not None else [
            {"member_id": "m-nico", "profile": "default", "handle": "nico"},
            {"member_id": "m-alux", "profile": "helper", "handle": "alux", "display_name": "Alux"},
        ])


def _stored(store):
    room = hosted_rooms.room_state(store, placement="profile", room_id=ROOM)
    return {member["member_id"]: member for member in room["members"]}


def _kinds(store):
    return [event["kind"] for event in
            hosted_rooms.read_events(store, placement="profile", room_id=ROOM)["events"]]


def test_a_room_created_before_the_rename_heals_on_the_next_pass(store, monkeypatch):
    monkeypatch.setattr(discussion, "_profile_title", lambda profile: "")
    service = _service(store)
    _create(service)
    assert "display_name" not in _stored(store)["m-nico"]

    # The rename happened in another process; this is the gateway noticing. Only one profile moved.
    monkeypatch.setattr(discussion, "_profile_title",
                        lambda profile: {"default": "Vega", "helper": "Alux"}[profile])
    assert service.reconcile_member_labels() == [ROOM]
    assert _stored(store)["m-nico"]["display_name"] == "Vega"
    # A profile that already agreed keeps its own label exactly as stored.
    assert _stored(store)["m-alux"]["display_name"] == "Alux"
    assert _kinds(store) == ["room.members_changed"]


def test_a_pass_that_finds_nothing_to_do_logs_nothing(store, monkeypatch):
    monkeypatch.setattr(discussion, "_profile_title",
                        lambda profile: {"default": "Nico", "helper": "Alux"}[profile])
    service = _service(store)
    _create(service)
    monkeypatch.setattr(discussion, "_profile_title",
                        lambda profile: {"default": "Vega", "helper": "Alux"}[profile])
    assert service.reconcile_member_labels() == [ROOM]

    # A clean start must be silent: no event, no seq move, nothing for a reader to react to.
    assert service.reconcile_member_labels() == []
    assert _kinds(store) == ["room.members_changed"]


def test_an_untitled_profile_never_relabels_its_members_to_nothing(store, monkeypatch):
    monkeypatch.setattr(discussion, "_profile_title", lambda profile: "")
    service = _service(store)
    _create(service, members=[
        {"member_id": "m-nico", "profile": "default", "handle": "nico", "display_name": "Nico"},
        {"member_id": "m-alux", "profile": "helper", "handle": "alux"},
    ])

    # "No title" is not "an empty title": healing to "" would erase a label the client supplied.
    assert service.reconcile_member_labels() == []
    assert _stored(store)["m-nico"]["display_name"] == "Nico"
    assert _kinds(store) == []
