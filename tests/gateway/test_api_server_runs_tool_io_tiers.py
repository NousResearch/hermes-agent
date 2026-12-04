"""Full tool i/o on /v1/runs/{id}/events is dispatch-tier data; run backlogs stay byte-bounded."""
import asyncio
import json
import time

import pytest
from aiohttp.test_utils import TestClient, TestServer

from gateway import hosted_rooms
from gateway.hosted_room_peer import decode_room_grant, issue_room_grant
from gateway.platforms.api_server_runs import _RunStream, room_run_scope
from hermes_constants import get_hermes_home
from tests.gateway.fixtures.storage_handles import storage_handle
from tests.gateway.test_api_server_runs import _create_runs_app, _make_adapter

RUN_ID = "run_tool_io_tiers"
TOOL_STARTED = {"event": "tool.started", "run_id": RUN_ID, "timestamp": 1.0, "tool": "terminal",
                "preview": "echo hi", "args": {"command": "echo hi && cat notes.txt"}}
TOOL_COMPLETED = {"event": "tool.completed", "run_id": RUN_ID, "timestamp": 2.0, "tool": "terminal",
                  "preview": "hi", "result": '{"output": "hi\\nsynthetic file body"}'}


def _grant(adapter, grant_id, permissions):
    now = time.time()
    token = issue_room_grant(
        adapter._room_grant_secret(), grant_id=grant_id, room_id="room-1", home_install_id="install-home",
        authority_gateway_id="install-home", authority_epoch=1, member_id="member-peer",
        target_install_id=hosted_rooms.local_authority_gateway_id(), target_profile="default",
        permissions=permissions, issued_at=now, ttl_seconds=300, status_expires_at=now + 600)
    claims = decode_room_grant(adapter._room_grant_secret(), token, permission="status")
    hosted_rooms.reserve_peer_room(storage_handle(get_hermes_home()), placement="shared",
                                   claims=claims, expires_at=now + 600, now=now)
    return token, claims


async def _read_events(cli, headers):
    resp = await cli.get(f"/v1/runs/{RUN_ID}/events", headers=headers)
    assert resp.status == 200
    body = (await asyncio.wait_for(resp.content.read(), timeout=5.0)).decode()
    return [json.loads(line[6:]) for line in body.splitlines() if line.startswith("data: ")]


@pytest.mark.asyncio
@pytest.mark.parametrize("auth", ["api_key", "dispatch", "status"])
async def test_tool_io_on_event_stream_follows_grant_tier(auth):
    adapter = _make_adapter(api_key="sk-secret")
    status_token, claims = _grant(adapter, "grant-status", ("status",))
    dispatch_token, _ = _grant(adapter, "grant-dispatch", ("dispatch", "status"))
    headers = {"api_key": {"Authorization": "Bearer sk-secret"},
               "dispatch": {"Authorization": f"HermesRoom {dispatch_token}"},
               "status": {"Authorization": f"HermesRoom {status_token}"}}[auth]
    adapter._request_owns_run = lambda request, run_id: True
    adapter._run_owners[RUN_ID] = room_run_scope(claims)
    stream = adapter._run_streams[RUN_ID] = _RunStream()
    adapter._run_streams_created[RUN_ID] = time.time()
    for event in (TOOL_STARTED, TOOL_COMPLETED, None):
        stream.put_nowait(event)
    async with TestClient(TestServer(_create_runs_app(adapter))) as cli:
        started, completed = await _read_events(cli, headers)

    assert (started["preview"], completed["preview"]) == ("echo hi", "hi")
    if auth == "status":
        assert "args" not in started and "result" not in completed
    else:
        assert started["args"] == TOOL_STARTED["args"]
        assert completed["result"] == TOOL_COMPLETED["result"]
    # The shared backlog dicts are never mutated for other subscribers.
    assert stream.backlog[0][1]["args"] == TOOL_STARTED["args"]
    assert stream.backlog[1][1]["result"] == TOOL_COMPLETED["result"]


def _big_event(i):
    return {"event": "tool.completed", "run_id": RUN_ID, "timestamp": 0.0, "tool": "read_file",
            "preview": "x", "result": "x" * 100_000, "i": i}


def test_backlog_retained_chars_stay_bounded_under_large_tool_events():
    stream = _RunStream()
    for i in range(1000):
        stream.put_nowait(_big_event(i))
        retained = sum(len(json.dumps(e)) for _, e in stream.backlog if e is not None)
        assert retained == stream.backlog_chars <= _RunStream.BACKLOG_CHAR_LIMIT
    seqs = [seq for seq, _ in stream.backlog]
    assert seqs == list(range(seqs[0], 1000))  # contiguous, newest kept
    assert len(seqs) < 50
    stream.put_nowait(None)
    assert stream.backlog[-1] == (1000, None)
    _, replay = stream.attach(-1)
    assert replay[0][0] > 0  # oldest evicted -> client gets replay.truncated


def test_single_oversized_event_is_still_retained():
    stream = _RunStream()
    stream.BACKLOG_CHAR_LIMIT = 10
    stream.put_nowait(_big_event(0))
    assert [seq for seq, _ in stream.backlog] == [0]


def test_small_event_runs_keep_count_bound():
    stream = _RunStream()
    for i in range(1500):
        stream.put_nowait({"event": "message.delta", "delta": str(i)})
    assert len(stream.backlog) == _RunStream.BACKLOG_LIMIT
    assert stream.backlog[0][0] == 500
    assert stream.backlog_chars == sum(len(json.dumps(e)) for _, e in stream.backlog)
