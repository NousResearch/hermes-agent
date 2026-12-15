"""A scoped activity read serves no transcript, even for a completed API run. It cannot resolve a run."""

import json
from types import SimpleNamespace

import pytest
from gateway.platforms import api_server_authority_runs, room_runs
from gateway.room_delegations import checked_children


@pytest.mark.asyncio
@pytest.mark.parametrize("report_parent", [False, True])
async def test_live_and_report_parent_read_metadata_only_and_refuse_wrong_scope(
    monkeypatch, report_parent
):
    dispatch = {
        "thread_id": "thread",
        "turn_id": "turn",
        "room_id": "room",
        "member_id": "seat",
        "task_id": "task",
        "execution_generation": 2,
    }
    if report_parent:
        dispatch["room_followup"] = {"task_id": "prior"}
    store = SimpleNamespace(
        coordination=SimpleNamespace(
            room_child_rows=lambda **kw: (
                [("deleg_a", 0, "running", 12.0, None)]
                if kw == {"session_id": "hidden", "admission_id": "exact"}
                else []
            )
        )
    )
    row = {
        "principal_id": "api",
        "status": "started" if not report_parent else "terminal",
        "target_session_id": "hidden",
        "admission_id": "exact",
        "payload": {
            "text": "private goal",
            "api_turn_v1": {"settings": {"room_dispatch": dispatch}},
        },
    }
    monkeypatch.setattr(
        api_server_authority_runs,
        "run_admission",
        lambda adapter, rid: (SimpleNamespace(persistence=store), row),
    )
    request = SimpleNamespace(
        headers={
            "X-Hermes-Room-Task": "task",
            "X-Hermes-Room-Thread": "thread",
            "X-Hermes-Room-Turn": "turn",
            "X-Hermes-Room-Generation": "2",
        },
        match_info={"run_id": "run"},
    )
    adapter = SimpleNamespace(
        _room_grant_token=lambda req: "scoped",
        _check_run_auth=lambda req, permission: None,
        _request_owns_run=lambda req, rid: rid == "run",
    )
    async def read():
        return await room_runs.handle_room_children(adapter, request)

    value = json.loads((await read()).text)
    assert set(value) == {"run_id", "children"} and value["run_id"] == "run"
    (child,) = value["children"]
    assert set(child) == {"id", "started_at", "status"} and checked_children(
        [child]
    ) == [child]
    assert child["status"] == "running"
    for key in tuple(request.headers):
        saved = request.headers[key]
        request.headers[key] = "wrong"
        assert (await read()).status == 404
        request.headers[key] = saved
    adapter._request_owns_run = lambda *_: False
    assert (await read()).status == 404
    adapter._request_owns_run = lambda *_: True
    adapter._room_grant_token = lambda *_: None
    assert (await read()).status == 404


def test_incompatible_peer_response_cannot_smuggle_private_fields_or_unknown_states_into_activity():
    child = {"id": "child-" + "a" * 24, "status": "unknown"}
    assert checked_children([child]) == [child]
    for change in (
        {"prompt": "private"},
        {"id": "private name"},
        {"started_at": float("nan")},
        {"status": "private result"},
    ):
        assert checked_children([{**child, **change}]) is None


def test_local_producer_reads_only_its_own_member_attempt_and_thread(hosted_owner):
    from dataclasses import asdict
    from gateway.session_hosted_rpc import HostedRoomAuthorityRPC
    from persistence.authority.completion_ownership import AdmissionCompletion
    from persistence.authority.coordination import OwnerStamp
    from persistence.gateway.hosted_rooms import HostedTaskIdentity

    authority, loop, principal, _ = hosted_owner
    rpc = HostedRoomAuthorityRPC(
        authority,
        loop,
        room_id="r",
        member_id="one",
        profile="default",
        principal=principal,
        authorize=lambda *_: True,
    )
    sid = rpc.create(profile="default", source="bot_room", title="Group: r")[
        "session_id"
    ]
    store = authority.persistence
    task = HostedTaskIdentity("r", "task", "thread", "turn")
    req = "hosted:" + json.dumps(
        [asdict(task), 1], sort_keys=True, separators=(",", ":")
    )
    store.admissions.admit(
        epoch=authority.epoch,
        principal_id=principal.subject,
        session_id=sid,
        request_id=req,
        payload={"text": "private"},
    )
    row = store.admissions.claim(epoch=authority.epoch, session_id=sid)
    store.coordination.record_delegation_dispatch(
        delegation_id="local-child",
        origin_session="room",
        origin_ui_session_id="",
        parent_session_id=sid,
        dispatched_at=10.0,
        owner=OwnerStamp(pid=1111, started_at=2.0),
        task={"goal": "private"},
        completion_owner=AdmissionCompletion(sid, row.admission_id, row.generation),
    )
    query = {
        "task_id": "task",
        "execution_generation": 1,
        "thread_id": "thread",
        "turn_id": "turn",
    }
    assert [a["status"] for a in rpc.room_children(**query)] == ["queued"]
    for field in query:
        assert (
            rpc.room_children(
                **{**query, field: 2 if field == "execution_generation" else "wrong"}
            )
            is None
        )
    other = HostedRoomAuthorityRPC(
        authority,
        loop,
        room_id="other-room",
        member_id="two",
        profile="default",
        principal=principal,
        authorize=lambda *_: True,
    )
    other.create(profile="default", source="bot_room", title="Group: other-room")
    assert other.room_children(**query) is None


def test_readiness_for_a_cold_member_is_exact_and_keeps_the_owner_loop_responsive(hosted_owner, monkeypatch):
    import asyncio
    from concurrent.futures import ThreadPoolExecutor
    from dataclasses import replace
    from threading import Event

    from gateway.session_hosted_rpc import HostedRoomAuthorityRPC
    from persistence.authority.completion_ownership import AdmissionCompletion
    from persistence.authority.coordination import OwnerStamp
    from persistence.core.errors import AuthorityRefusal
    from persistence.gateway.hosted_rooms import HostedTaskIdentity

    authority, loop, principal, _ = hosted_owner
    store = authority.persistence
    kwargs = dict(room_id="room", member_id="seat", profile="default", authorize=lambda *_: True)
    rpc = HostedRoomAuthorityRPC(authority, loop, principal=principal, **kwargs)
    sid = rpc.create(profile="default", source="bot_room", title="Group: room")["session_id"]
    rpc.submit(profile="default", session_id=sid, source="bot_room", prompt="start work",
               task=HostedTaskIdentity("room", "task", "thread", "turn"),
               execution_generation=2, on_terminal=lambda _: None)
    row = store.admissions.claim(epoch=authority.epoch, session_id=sid)
    store.coordination.record_delegation_dispatch(
        delegation_id="deleg-reader", origin_session="", origin_ui_session_id="",
        parent_session_id=sid, dispatched_at=10.0, owner=OwnerStamp(pid=1111, started_at=2.0),
        task={"goal": "private"}, completion_owner=AdmissionCompletion(sid, row.admission_id, row.generation))
    store.admissions.settle(epoch=authority.epoch, admission_id=row.admission_id,
                            generation=row.generation, outcome="completed")

    async def evict():
        authority.sessions.pop(sid)

    asyncio.run_coroutine_threadsafe(evict(), loop).result(timeout=5)
    ref = dict(task_id="task", thread_id="thread", turn_id="turn",
               execution_generation=2, delegation_ids=["deleg-reader"])
    for change in (dict(thread_id="other"), dict(turn_id="other"), dict(execution_generation=1),
                   dict(delegation_ids=["deleg-other"])):
        with pytest.raises(AuthorityRefusal, match="permission_denied"):
            rpc.room_followup_status(**{**ref, **change})
    no_read = HostedRoomAuthorityRPC(authority, loop, principal=replace(principal, capabilities=frozenset()), **kwargs)
    with pytest.raises(AuthorityRefusal, match="permission_denied"):
        no_read.room_followup_status(**ref)

    entered, release, tick = Event(), Event(), Event()
    repo = type(store.coordination)
    original = repo.room_delegations

    def blocked_read(self, **params):
        entered.set()
        assert release.wait(15)
        return original(self, **params)

    monkeypatch.setattr(repo, "room_delegations", blocked_read)
    with ThreadPoolExecutor(max_workers=1) as executor:
        pending = executor.submit(rpc.room_followup_status, **ref)
        try:
            assert entered.wait(5)
            loop.call_soon_threadsafe(tick.set)
            assert tick.wait(5)
        finally:
            release.set()
        assert pending.result(timeout=5) is None
    store.coordination.record_delegation_completion(
        delegation_id="deleg-reader", state="completed", completed_at=11.0,
        event={"summary": "private result"}, result={"summary": "private result"})
    assert rpc.room_followup_status(**ref) is True
    assert sid not in authority.sessions


def test_peer_reads_scoped_receipt_without_recovery_or_output_fallback(monkeypatch):
    from tui_gateway.hosted_room_peer_http import PeerRunsHTTPClient, PeerRunsHTTPError

    client = PeerRunsHTTPClient(base_url="http://127.0.0.1:8765", api_key="")
    scope = {
        "room_id": "r",
        "home_install_id": "host",
        "authority_gateway_id": "owner",
        "authority_epoch": 1,
        "member_id": "seat",
        "target_install_id": "remote",
        "target_profile": "interactive",
    }
    client.bind_room_scope(**scope)
    client._runs[("a", 2)] = {
        **scope,
        "task_id": "a",
        "execution_generation": 2,
        "run_id": "run_scoped",
        "session_id": "private",
    }
    args = dict(task_id="a", execution_generation=2, thread_id="t", turn_id="turn", grant="narrow")
    calls = []
    result = [{"id": "child-" + "0" * 24, "status": "unknown"}]

    def read(path, *, room_grant, headers):
        calls.append(path)
        assert path == "/v1/runs/run_scoped/room-children" and room_grant == "narrow"
        assert (
            headers["X-Hermes-Room-Generation"] == "2"
            and headers["X-Hermes-Room-Thread"] == "t"
            and headers["X-Hermes-Room-Turn"] == "turn"
        )
        return {"run_id": "run_scoped", "children": result}

    monkeypatch.setattr(client, "_request", read)
    assert client.room_children(**args) == result
    assert client.room_children(**{**args, "execution_generation": 1}) is None

    def old(path, **_kw):
        calls.append(path)
        raise PeerRunsHTTPError("not found", status_code=404)

    monkeypatch.setattr(client, "_request", old)
    assert client.room_children(**args) is None
    assert calls == ["/v1/runs/run_scoped/room-children"] * 2


@pytest.mark.asyncio
async def test_native_worker_reports_real_start_and_completion_for_its_exact_room_admission():
    import asyncio
    from dataclasses import asdict
    from threading import Event
    from agent.subagents import background
    from gateway.config import Platform
    from gateway.room_delegations import admission_scope, child_activity
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_session

    started, release = Event(), Event()

    def work():
        started.set()
        assert release.wait(10)
        return {"status": "completed", "summary": "private member-only output"}

    background._reset_for_tests()
    try:
        with open_persistence(profile_scope()) as store:
            sid = seed_session(store, "room-child-test", "bot_room")
            epoch = store.runtime.begin_epoch(instance_id="target")
            store.admissions.admit(
                epoch=epoch,
                principal_id="owner",
                session_id=sid,
                request_id='hosted:[{"room_id":"room","task_id":"task","thread_id":"thread","turn_id":"turn"},1]',
                payload={"text": "private job"},
            )
            row = store.admissions.claim(epoch=epoch, session_id=sid)
            origin = dict(session_id=sid, admission_id=row.admission_id)
            authority = SimpleNamespace(
                persistence=store,
                sessions={sid: SimpleNamespace(source=SimpleNamespace(platform=Platform.LOCAL))})
            with admission_scope(authority, SimpleNamespace(session_id=sid), asdict(row)):
                result = await asyncio.to_thread(
                    background.dispatch_async_delegation,
                    goal="private goal",
                    context=None,
                    toolsets=None,
                    role="leaf",
                    model=None,
                    session_key=sid,
                    parent_session_id=sid,
                    runner=work,
                )
            assert result["status"] == "dispatched" and await asyncio.to_thread(
                started.wait, 5
            )
            [live] = child_activity(store, **origin)
            assert live["status"] == "running" and live["started_at"] > 0
            release.set()
            await asyncio.to_thread(background._executor.shutdown, wait=True)
            [ended] = child_activity(store, **origin)
            assert (
                ended["id"] == live["id"]
                and ended["status"] == "completed"
                and ended["completed_at"] >= live["started_at"]
            )
    finally:
        release.set()
        if background._executor is not None:
            background._executor.shutdown(wait=True)
        background._reset_for_tests()
