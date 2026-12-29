"""Corruption of a SQLite hosted-room policy checkpoint must surface as a projection error."""

import sqlite3
from contextlib import closing

import pytest

from persistence.gateway.hosted_rooms import PolicyProjectionError
from tests.persistence_sqlite.hosted.conftest import NOW


@pytest.fixture(params=["profile", "shared"])
def discussion(backend, scopes, request):
    placement = request.param
    store = backend.open(scopes["a"])
    rooms, policy = store.hosted_rooms, store.hosted_room_policy
    rooms.create_room(placement=placement, room_id="room", name="Room", members=[], authority_gateway_id="gw", now=NOW)
    event = rooms.append_event(
        placement=placement, room_id="room", event_id="u1", kind="message.user", actor={"kind": "user", "id": "u"},
        payload={"thread_id": "t1", "text": "hello"}, authority_gateway_id="gw", authority_epoch=1, now=NOW)
    assert policy.snapshot(placement=placement, room_id="room", latest_seq=event["seq"]).events == (event,)
    return rooms, policy, placement


@pytest.mark.parametrize("damage", [
    "event_json='{bad'",
    "event_json=''",
    "event_json='null'",
    "event_json=CAST(X'FF' AS TEXT)",
    "event_json=X'FF'",
    "event_json=json_set(event_json, '$.seq', 2, '$.event_id', 'absent')",
    "event_json=json_set(event_json, '$.seq', json('true'))",
    "event_json=json_set(event_json, '$.payload.text', 'altered')",
    "event_json=json_set(event_json, '$.kind', 'turn.settled', '$.payload', json('[]'))",
    "event_json=json_remove(json_set(event_json, '$.kind', 'turn.deferred'), '$.payload')",
    "thread_id='other'",
    "seq=2",
])
def test_corrupt_active_event_refuses_both_discussion_reads(discussion, damage):
    rooms, policy, placement = discussion
    with closing(sqlite3.connect(rooms._files.path(placement))) as conn, conn:
        conn.execute(f"UPDATE hosted_room_policy_events SET {damage} WHERE discussion_event_id='u1'")

    with pytest.raises(PolicyProjectionError):
        policy.snapshot(placement=placement, room_id="room", latest_seq=1)
    with pytest.raises(PolicyProjectionError):
        policy.events_for_task(placement=placement, room_id="room", source_event_seq=1)


def test_deferred_receipts_have_their_own_bound(discussion):
    rooms, policy, placement = discussion

    def defer(n):
        rooms.append_event(
            placement=placement, room_id="room", event_id=f"retry-{n}", kind="turn.deferred",
            actor={"kind": "gateway", "id": "gw"}, payload={"thread_id": "t1", "discussion_event_id": "u1"},
            authority_gateway_id="gw", authority_epoch=1, now=NOW)

    for n in range(64):
        defer(n)
    # One user message plus the full retry budget still fits.
    assert len(policy.snapshot(placement=placement, room_id="room", latest_seq=65).events) == 65
    defer(64)
    with pytest.raises(PolicyProjectionError, match="exceeded its bound"):
        policy.snapshot(placement=placement, room_id="room", latest_seq=66)
