"""A hosted room record that does not decode is the room store's ``HostedRoomError``, never a JSON error (#177224)."""

from __future__ import annotations

import pytest

from persistence.gateway.hosted_rooms import HostedRoomError
from persistence.sqlite.gateway.hosted_rooms import MEMBER_HOMES_PREFIX


def _set_meta(store, key: str, value: str) -> None:
    store.holder()._execute_write(lambda conn: conn.execute(
        "INSERT OR REPLACE INTO state_meta(key,value) VALUES(?,?)", (key, value)))


def test_unreadable_member_homes_are_refused(backend, scope_a):
    store = backend.open(scope_a)
    _set_meta(store, MEMBER_HOMES_PREFIX + '["room","m1"]', "{bad")

    with pytest.raises(HostedRoomError, match="member homes"):
        store.hosted_rooms.member_homes(room_id="room", member_id="m1")
    with pytest.raises(HostedRoomError, match="member homes"):
        store.hosted_rooms.record_member_home(room_id="room", member_id="m1", home="/homes/a")


def test_an_unreadable_attempt_home_key_is_refused(backend, scope_a):
    store = backend.open(scope_a)
    _set_meta(store, MEMBER_HOMES_PREFIX + '["room","m1",bad', "/homes/a")

    with pytest.raises(HostedRoomError, match="member home key"):
        store.hosted_rooms.record_attempt_home(room_id="room", member_id="m1", task_id="t", generation=1, home="/homes/a")
