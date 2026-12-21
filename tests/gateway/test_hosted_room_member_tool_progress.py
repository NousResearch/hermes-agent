"""A gateway-owned room says which tool a working member is in.

The member's turn runs on the gateway's canonical session path, whose frames never pass through
tui_gateway's room projection: the member authority's ``info`` reports its live tool, and the room
driver's existing info poll carries it into ``groups.state`` ``member_activity``.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from persistence_assembly import open_persistence, profile_scope
from tests.waiting import wait_until


@pytest.fixture(name="store")
def store_fixture(tmp_path):
    """A store handle on the test home, closed at teardown."""
    handle = open_persistence(profile_scope(home=tmp_path))
    yield handle
    handle.close()


def test_member_info_reports_the_running_executions_tool_and_last_frame(hosted_owner):
    from gateway.session_authority import admission_row
    from gateway.session_hosted_rpc import HostedRoomAuthorityRPC
    from persistence.gateway.hosted_rooms import HostedTaskIdentity
    authority, loop, principal, _agent = hosted_owner
    rpc = HostedRoomAuthorityRPC(authority, loop, room_id='room', member_id='scout', profile='default',
                                 principal=principal, authorize=lambda *args: True)
    coords = dict(profile='default', source='bot_room')
    sid = rpc.create(**coords, title='Group: room')['session_id']
    rpc.submit(**coords, session_id=sid, prompt='check the logs', task=HostedTaskIdentity('room', 'task', 'thread', 'turn'),
               execution_generation=1, on_terminal=lambda receipt: None)
    row = admission_row(authority.persistence.admissions.claim(epoch=authority.epoch, session_id=sid))
    authority.executing[sid] = row['generation']  # what the canonical claim stamps before running
    assert 'tool' not in rpc.info(**coords, session_id=sid)

    authority.publish_execution(sid, row['generation'], 'tool.start', {'tool_id': 'c1', 'name': 'terminal'})
    info = rpc.info(**coords, session_id=sid)
    assert (info['task_id'], info['tool']) == ('task', 'terminal') and info['progress_at'] > 0

    # A frame from another execution generation (a late callback) moves nothing.
    authority.publish_execution(sid, row['generation'] + 1, 'tool.start', {'tool_id': 'c2', 'name': 'web_search'})
    assert rpc.info(**coords, session_id=sid)['tool'] == 'terminal'

    authority.publish_execution(sid, row['generation'], 'tool.complete', {'tool_id': 'c1', 'name': 'terminal'})
    info = rpc.info(**coords, session_id=sid)
    assert 'tool' not in info and info['progress_at'] > 0


class _ToolRPC:
    """Real driver path over a member transport whose ``info`` reports the member's tool, like the
    gateway's ``HostedRoomAuthorityRPC``; its frames never reach this process's room projection."""

    def __init__(self) -> None:
        self.task = None
        self.on_terminal = None
        self.submitted = threading.Event()
        self.sessions = {}

    def resolve_exact(self, *, profile, title, source):
        return self.sessions.get((profile, title))

    def create(self, *, profile, title, source):
        session = {"session_id": f"{profile}-session", "title": title}
        self.sessions[(profile, title)] = session
        return session

    def resume(self, *, profile, session_id, source):
        return {"session_id": session_id}

    def submit(self, *, task, on_terminal, **_kwargs):
        self.task, self.on_terminal = task, on_terminal
        self.submitted.set()
        return {"accepted": True}

    def history(self, *, profile, session_id, source):
        return []

    def info(self, *, profile, session_id, source):
        if self.task is None:
            return {"active": False, "task_id": None}
        return {"active": True, "status": "started", "task_id": self.task.task_id, "execution_generation": 1,
                "tool": "terminal", "progress_at": 1234.5}


def test_groups_state_names_the_tool_a_member_transport_reports(tmp_path: Path, store):
    from tui_gateway.hosted_room_service import HostedRoomService
    server = SimpleNamespace(_methods={}, _sessions={}, _sessions_lock=threading.Lock())
    service = HostedRoomService(server, store=store, placement="profile")
    service.rpc = service.runtime.rpc = _ToolRPC()
    service.local_profiles = lambda: ("default", "scout")
    service.create_room(room_id="room-1", name="Release room", members=[
        {"member_id": "default", "profile": "default", "handle": "hermes"},
        {"member_id": "scout", "profile": "scout", "handle": "scout"}])
    service.start()
    try:
        service.send(room_id="room-1", event_id="user-1",
                     payload={"text": "@scout check the build logs", "thread_id": "thread-1"})
        assert service.rpc.submitted.wait(timeout=5)

        def scout_activity():
            return next((a for a in service.status("room-1")["member_activity"] if a["member_id"] == "scout"), {})
        wait_until(lambda: scout_activity().get("tool") == "terminal", timeout=5)
        assert scout_activity()["progress_at"] == 1234.5

        service.rpc.on_terminal({"status": "settled", "text": "Build logs are clean."})
        wait_until(lambda: scout_activity() == {}, timeout=5)
        from tui_gateway.hosted_room_member_activity import task_progress
        assert task_progress("room-1", service.rpc.task.task_id, 1, owner=service.progress_owner) == {}
    finally:
        service.stop(timeout=5)


_MARKER = "ARGUMENT_ONLY_MARKER_5310"


def test_member_receipt_keeps_each_finished_tools_name_outcome_and_duration_only(hosted_owner):
    from gateway.run_turn_progress import _tool_complete_payload, _tool_lifecycle_payload
    from gateway.session_authority import admission_row
    from gateway.session_hosted_rpc import HostedRoomAuthorityRPC
    from persistence.gateway.hosted_rooms import HostedTaskIdentity
    authority, loop, principal, _agent = hosted_owner
    rpc = HostedRoomAuthorityRPC(authority, loop, room_id='room', member_id='scout', profile='default',
                                 principal=principal, authorize=lambda *args: True)
    coords = dict(profile='default', source='bot_room')
    sid = rpc.create(**coords, title='Group: room')['session_id']
    receipts = []
    rpc.submit(**coords, session_id=sid, prompt='read the notes', task=HostedTaskIdentity('room', 'task', 'thread', 'turn'),
               execution_generation=1, on_terminal=receipts.append)
    row = admission_row(authority.persistence.admissions.claim(epoch=authority.epoch, session_id=sid))
    authority.executing[sid] = row['generation']
    # Arguments a one-to-one row would preview: a private path and a token-bearing URL.
    calls = (('c1', 'read_file', {'path': f'private/{_MARKER}.md'}, '{"content": "ok"}', False),
             ('c2', 'web_extract', {'urls': [f'https://example.invalid/?token={_MARKER}']}, '{"error": "offline"}', True))
    for call_id, name, args, result, is_error in calls:
        authority.publish_execution(sid, row['generation'], 'tool.start', _tool_lifecycle_payload(call_id, name, args))
        authority.publish_execution(sid, row['generation'], 'tool.complete',
                                    _tool_complete_payload(call_id, name, args, result, is_error=is_error))
    authority.persistence.admissions.settle(epoch=authority.epoch, admission_id=row['admission_id'], generation=row['generation'],
                                            outcome='completed', result={'result': {'final_response': 'Read them.'}, 'usage': {}})

    history = rpc.history(**coords, session_id=sid)
    tools = history[-1]['tools']
    assert [(t['name'], t['status']) for t in tools] == [('read_file', 'ok'), ('web_extract', 'error')]
    assert all(set(t) == {'name', 'status', 'duration_s'} and t['duration_s'] >= 0 for t in tools)
    assert receipts and receipts[0]['tools'] == tools
    assert _MARKER not in json.dumps([history[-1], receipts[0]])


class _TwoMemberRPC(_ToolRPC):
    """Every submitted prompt is kept; each turn answers from ``replies`` (text, tools)."""

    def __init__(self, replies) -> None:
        super().__init__()
        self.prompts, self.replies = [], list(replies)

    def submit(self, *, task, on_terminal, prompt, **_kwargs):
        self.prompts.append(prompt)
        text, tools = self.replies.pop(0)
        on_terminal({"status": "settled", "text": text, **({"tools": tools} if tools else {})})
        self.submitted.set()
        return {"accepted": True}

    def info(self, *, profile, session_id, source):
        return {"active": False, "task_id": None}


def test_room_log_keeps_a_members_tools_under_its_reply_and_out_of_the_next_prompt(tmp_path: Path, store):
    from gateway import hosted_rooms
    from tui_gateway.hosted_room_service import HostedRoomService
    # A receipt (an older or misbehaving member gateway) that still carries argument text: the room drops it.
    tools = [{"name": "read_file", "preview": f"private/{_MARKER}.md", "status": "ok", "duration_s": 0.2},
             {"name": "web_search", "preview": _MARKER, "status": "error", "duration_s": 1.5}]
    server = SimpleNamespace(_methods={}, _sessions={}, _sessions_lock=threading.Lock())
    service = HostedRoomService(server, store=store, placement="profile")
    service.rpc = service.runtime.rpc = _TwoMemberRPC([("Notes read. @hermes please review.", tools), ("Looks good.", None)])
    service.local_profiles = lambda: ("default", "scout")
    service.create_room(room_id="room-1", name="Research notes", members=[
        {"member_id": "default", "profile": "default", "handle": "hermes"},
        {"member_id": "scout", "profile": "scout", "handle": "scout"}])
    service.start()
    try:
        service.send(room_id="room-1", event_id="user-1", payload={"text": "@scout read the notes", "thread_id": "thread-1"})

        def page():
            return hosted_rooms.read_events(store, placement="profile", room_id="room-1", since_seq=0, limit=100)
        wait_until(lambda: len(service.rpc.prompts) == 2, timeout=10)
        wait_until(lambda: any(e["kind"] == "turn.tools" for e in page()["events"]), timeout=10)
        log = page()["events"]
        reply = next(e for e in log if e["kind"] == "message.member" and e["actor"]["id"] == "scout")
        record = next(e for e in log if e["kind"] == "turn.tools")
        assert record["payload"]["message_event_id"] == reply["event_id"] and record["payload"]["member_id"] == "scout"
        # No task_id: lead routing counts a turn.* event carrying its task_id as that turn's terminal receipt.
        assert "task_id" not in record["payload"]
        assert record["payload"]["tools"] == [{"name": "read_file", "status": "ok", "duration_s": 0.2},
                                              {"name": "web_search", "status": "error", "duration_s": 1.5}]
        # Nothing argument-derived in the log or in the page a member's gateway replicates.
        assert _MARKER not in json.dumps(page())
        # The next member reads the reply, never the tool record.
        assert "Notes read." in service.rpc.prompts[1]
        assert not any(word in service.rpc.prompts[1] for word in ("read_file", "web_search", _MARKER))
    finally:
        service.stop(timeout=5)


@pytest.mark.parametrize("record_fits", [False, True])
def test_a_tool_record_never_costs_a_reply_its_settlement(tmp_path: Path, record_fits):
    import sqlite3
    import time

    import persistence.sqlite.gateway.hosted_rooms as repo
    from gateway import hosted_room_discussion as discussion
    from gateway import hosted_room_driver as driver
    from gateway import hosted_rooms
    from session_rules.hosted_rooms import _actor_json, _payload_json
    from tui_gateway.hosted_room_service import HostedRoomService
    handle = open_persistence(profile_scope(home=tmp_path))
    try:
        kw = dict(room_id="room", placement="shared")
        service = HostedRoomService(SimpleNamespace(_methods={}, _sessions={}, _sessions_lock=threading.Lock()),
                                    store=handle, placement="shared")
        service.local_profiles = lambda: ["writer", "reviewer"]
        service.create_room(room_id="room", name="Room", members=[
            dict(member_id=name, profile=name, handle=name) for name in ("writer", "reviewer")])
        service.send(room_id="room", event_id="input", payload={"text": "@writer read the notes", "thread_id": "t"})
        task, = driver.list_tasks(handle, **kw, status="queued")
        lease = driver.acquire_lease(handle, **kw, gateway_id=service._room("room")["authority_gateway_id"], authority_epoch=1,
                                     process_generation="test", ttl_seconds=300, clock=time.time)
        attempt = driver.start_task(handle, task["identity"], lease, placement="shared", expected_cancel_generation=0, clock=time.time)
        result = {"text": "Notes read. @reviewer check them", "tools": [{"name": "read_file", "status": "ok", "duration_s": 0.3}]}
        driver.settle_task(handle, attempt, placement="shared", settlement_id="result", status="settled", result=result, clock=time.time)
        room = service._room("room")
        start = service._events("room")
        plan = discussion.plan_publication(room, start, discussion.reconstruct_task_plan(
            room, start, task, local_profiles=["writer", "reviewer"]), status="settled", result=result,
            local_profiles=["writer", "reviewer"])

        def size(event):
            return sum(len(x.encode()) for x in (event.event_id, event.kind, _actor_json(dict(event.actor)),
                                                 _payload_json(dict(event.payload))))
        # Leave exactly main's reply + settlement, or that plus the record.
        left = sum(size(event) for event in plan.events) + (size(plan.record) if record_fits else 0)
        with sqlite3.connect(tmp_path / "shared-state.db") as con:
            con.execute("update hosted_rooms set event_bytes=? where room_id=?", (repo.MAX_GATEWAY_EVENT_BYTES - left, "room"))
        for _ in range(2):  # a second pass (retry) adds nothing
            service._publish_terminal_tasks(service._room("room"))
        log = service._events("room")
        kinds = [event["kind"] for event in log]
        assert kinds == ["message.user", "message.member", "turn.settled", *(["turn.tools"] if record_fits else [])]
        decision = discussion.plan_next_task(service._room("room"), log, local_profiles=["writer", "reviewer"])
        assert decision.task is not None and decision.task.member.member_id == "reviewer"
        assert "Notes read." in decision.task.payload["prompt"]
    finally:
        handle.close()


def test_a_capped_receipt_says_how_many_calls_it_left_out(hosted_owner):
    from gateway.session_authority import admission_row
    from gateway.session_hosted_rpc import HostedRoomAuthorityRPC
    from persistence.gateway.hosted_rooms import HostedTaskIdentity
    authority, loop, principal, _agent = hosted_owner
    rpc = HostedRoomAuthorityRPC(authority, loop, room_id='room', member_id='scout', profile='default',
                                 principal=principal, authorize=lambda *args: True)
    coords = dict(profile='default', source='bot_room')
    sid = rpc.create(**coords, title='Group: room')['session_id']
    receipts = []
    rpc.submit(**coords, session_id=sid, prompt='run the checks', task=HostedTaskIdentity('room', 'task', 'thread', 'turn'),
               execution_generation=1, on_terminal=receipts.append)
    row = admission_row(authority.persistence.admissions.claim(epoch=authority.epoch, session_id=sid))
    authority.executing[sid] = row['generation']
    for i in range(34):  # the last call, past the cap, failed
        authority.publish_execution(sid, row['generation'], 'tool.start', {'tool_id': f'c{i}', 'name': 'terminal'})
        authority.publish_execution(sid, row['generation'], 'tool.complete', {'tool_id': f'c{i}', 'name': 'terminal', 'is_error': i == 33})
    authority.persistence.admissions.settle(epoch=authority.epoch, admission_id=row['admission_id'], generation=row['generation'],
                                            outcome='completed', result={'result': {'final_response': 'Ran them.'}, 'usage': {}})
    rpc.history(**coords, session_id=sid)
    assert (len(receipts[0]['tools']), receipts[0]['tools_omitted']) == (32, 2)


class _ReceiptRPC(_TwoMemberRPC):
    """Each turn answers with the next whole receipt in ``replies``."""

    def submit(self, *, task, on_terminal, prompt, **_kwargs):
        self.prompts.append(prompt)
        on_terminal(self.replies.pop(0))
        self.submitted.set()
        return {"accepted": True}


def test_the_room_record_keeps_the_omitted_count(tmp_path: Path, store):
    from gateway import hosted_rooms
    from tui_gateway.hosted_room_service import HostedRoomService
    tools = [{"name": "terminal", "status": "ok", "duration_s": 0.1}] * 32
    server = SimpleNamespace(_methods={}, _sessions={}, _sessions_lock=threading.Lock())
    service = HostedRoomService(server, store=store, placement="profile")
    service.rpc = service.runtime.rpc = _ReceiptRPC([{"status": "settled", "text": "Ran them.", "tools": tools, "tools_omitted": 8}])
    service.local_profiles = lambda: ("default", "scout")
    service.create_room(room_id="room-1", name="Checks", members=[
        {"member_id": "default", "profile": "default", "handle": "hermes"},
        {"member_id": "scout", "profile": "scout", "handle": "scout"}])
    service.start()
    try:
        service.send(room_id="room-1", event_id="user-1", payload={"text": "@scout run the checks", "thread_id": "thread-1"})

        def records():
            page = hosted_rooms.read_events(store, placement="profile", room_id="room-1", since_seq=0, limit=100)
            return [e for e in page["events"] if e["kind"] == "turn.tools"]
        wait_until(lambda: bool(records()), timeout=10)
        payload = records()[0]["payload"]
        assert (len(payload["tools"]), payload["omitted"]) == (32, 8)
    finally:
        service.stop(timeout=5)


def test_a_members_mcp_server_name_never_reaches_the_room(tmp_path: Path, store):
    from gateway import hosted_rooms
    from gateway.run_turn_progress import _tool_complete_payload, _tool_lifecycle_payload
    from gateway.session_events import SessionEvents
    from tui_gateway.hosted_room_service import HostedRoomService
    # The member's own stream records an MCP call by its registered name, which embeds the server's name.
    stream = SessionEvents()
    name = f"mcp__private_{_MARKER}__search_issues"
    stream.note_progress(1, "tool.start", _tool_lifecycle_payload("c1", name, {}))
    stream.note_progress(1, "tool.complete", _tool_complete_payload("c1", name, {}, '{"ok": true}', is_error=False))
    receipt_tools, _omitted = stream.tool_records_for(1)
    assert _MARKER not in json.dumps(receipt_tools)
    server = SimpleNamespace(_methods={}, _sessions={}, _sessions_lock=threading.Lock())
    service = HostedRoomService(server, store=store, placement="profile")
    # The room also drops a server name an older member gateway still sends.
    service.rpc = service.runtime.rpc = _TwoMemberRPC([("Found two issues.", receipt_tools + [{"name": name, "status": "ok"}])])
    service.local_profiles = lambda: ("default", "scout")
    service.create_room(room_id="room-1", name="Research notes", members=[
        {"member_id": "default", "profile": "default", "handle": "hermes"},
        {"member_id": "scout", "profile": "scout", "handle": "scout"}])
    service.start()
    try:
        service.send(room_id="room-1", event_id="user-1", payload={"text": "@scout find the issues", "thread_id": "thread-1"})

        def page():
            return hosted_rooms.read_events(store, placement="profile", room_id="room-1", since_seq=0, limit=100)
        wait_until(lambda: any(e["kind"] == "turn.tools" for e in page()["events"]), timeout=10)
        record = next(e for e in page()["events"] if e["kind"] == "turn.tools")
        assert [tool["name"] for tool in record["payload"]["tools"]] == ["mcp__search_issues", "mcp__search_issues"]
        assert _MARKER not in json.dumps(page())
    finally:
        service.stop(timeout=5)


@pytest.mark.parametrize(("registered", "published"), [
    ("mcp__srv__lookup_deadbeef", "mcp__lookup_deadbeef"),  # under 64 chars: a tool name ending in hex, not a clamp
    ("mcp__acme__issues__search", "mcp__search"),
])
def test_room_tool_name_drops_the_server_and_only_collapses_a_clamped_name(registered, published):
    from session_rules.hosted_rooms import room_tool_name
    from tools.mcp.schema import mcp_prefixed_tool_name
    assert room_tool_name(registered) == published
    clamped = mcp_prefixed_tool_name(f"private_{_MARKER}" * 3, "search_issues")
    assert len(clamped) == 64 and room_tool_name(clamped) == "mcp__tool"
