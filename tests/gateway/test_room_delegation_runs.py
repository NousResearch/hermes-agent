"""Scoped RoomLink run observations, local room_observe, and recipient-local follow-up input."""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
import hashlib
import json
from threading import Event
from types import SimpleNamespace

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
import pytest

from agent.subagents import background
from gateway.config import Platform
from gateway.hosted_room_peer import PROTOCOL_VERSION
from gateway.platforms import api_server, api_server_authority_runs, api_server_runs, room_runs
from gateway.room_delegations import admission_scope, checked_children, child_activity
from gateway.session_hosted_rpc import HostedRoomAuthorityRPC
from persistence import AuthorityRefusal
from persistence.authority.completion_ownership import AdmissionCompletion
from persistence.authority.coordination import OwnerStamp
from persistence.gateway.hosted_rooms import HostedTaskIdentity
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_session
from tests.gateway.test_api_server_runs import _create_runs_app, _make_adapter, _use_idempotency_db
from tui_gateway.hosted_room_peer_http import PeerRunsHTTPClient, PeerRunsHTTPError


@pytest.fixture
def original(monkeypatch):
    dispatch = {"room_id": "room", "member_id": "member", "thread_id": "thread", "turn_id": "original-turn",
                "authority_gateway_id": "home", "authority_epoch": 1, "home_install_id": "home",
                "target_install_id": "lender", "target_profile": "reviewer",
                "task_id": "original", "execution_generation": 2}
    cohort = [("deleg-a", False, "private child detail")]
    children = [("deleg_a", 0, "running", 12.0, None)]

    def room_delegations(*, session_id, admission_id, results=False):
        assert (session_id, admission_id) == ("hidden-session", "admission")
        return list(cohort) if results else [(key, ready) for key, ready, _ in cohort]

    def room_child_rows(*, session_id, admission_id):
        return list(children) if (session_id, admission_id) == ("hidden-session", "admission") else []

    store = SimpleNamespace(
        coordination=SimpleNamespace(room_delegations=room_delegations, room_child_rows=room_child_rows),
        lineage=SimpleNamespace(tip=lambda session: "tip" if session == "hidden-session" else session))
    row = {"target_session_id": "hidden-session", "admission_id": "admission",
           "principal_id": "api", "status": "terminal", "outcome": "completed",
           "payload": {"text": "private goal", "api_turn_v1": {"settings": {"room_dispatch": dispatch}}}}
    monkeypatch.setattr(api_server_authority_runs, "run_admission", lambda _adapter, run_id:
                        (SimpleNamespace(persistence=store), row) if run_id == "parent-run" else None)
    ref = {"task_id": "original", "thread_id": "thread", "turn_id": "original-turn",
           "execution_generation": 2, "delegation_ids": ["deleg-a"]}
    request = SimpleNamespace(headers={"X-Hermes-Room-Parent-Run": "parent-run",
                                       "X-Hermes-Room-Followup-Status": "1"},
                              match_info={"run_id": "parent-run"})
    adapter = SimpleNamespace(_room_grant_token=lambda _request: "scoped-grant",
                              _check_run_auth=lambda req, permission: None,
                              _request_owns_run=lambda req, rid: req is request and rid == "parent-run")
    return SimpleNamespace(adapter=adapter, original=dispatch, row=row, request=request, cohort=cohort,
                           child={**dispatch, "task_id": "publish", "turn_id": "report-turn",
                                  "execution_generation": 1, "room_followup": ref})


@pytest.mark.asyncio
async def test_scoped_status_and_recipient_local_result(original, monkeypatch):
    f = original
    ordinary = {"status": "completed", "output": "parent ended"}
    monkeypatch.setattr(api_server_runs, "_load_owned_run", lambda *_a, **_kw: ("parent-run", ordinary, None, None, None))

    async def poll():
        return json.loads((await api_server_runs._handle_get_run(f.adapter, f.request, _api_server=api_server)).text)

    assert await poll() == {**ordinary, "room_followup": {"delegation_ids": ["deleg-a"], "ready": False}}
    with pytest.raises(AuthorityRefusal):
        room_runs.followup_context(f.adapter, f.request, f.child, session_id="hidden-session")
    f.cohort[0] = ("deleg-a", True, "private child detail")
    assert await poll() == {**ordinary, "room_followup": {"delegation_ids": ["deleg-a"], "ready": True}}
    assert "private child detail" in room_runs.followup_context(f.adapter, f.request, f.child, session_id="hidden-session")
    assert "private child detail" in room_runs.followup_context(f.adapter, f.request, f.child, session_id="tip")
    f.request.headers.pop("X-Hermes-Room-Followup-Status")
    assert await poll() == ordinary
    f.request.headers["X-Hermes-Room-Followup-Status"] = "1"
    f.adapter._room_grant_token = lambda _request: ""
    assert await poll() == ordinary


@pytest.mark.asyncio
@pytest.mark.parametrize("report_parent", [False, True])
async def test_exact_observation_checks_grant_and_attempt_without_hydrating_status(original, monkeypatch, report_parent):
    f = original
    if report_parent:
        f.original["room_followup"] = {"task_id": "prior"}
    else:
        f.row.update(status="started", outcome=None)
    monkeypatch.setattr(api_server_runs, "_load_owned_run",
                        lambda *a, **kw: pytest.fail("exact observation loaded mutable run status"))
    identity = {"X-Hermes-Room-Task": "original", "X-Hermes-Room-Thread": "thread",
                "X-Hermes-Room-Turn": "original-turn", "X-Hermes-Room-Generation": "2"}
    f.request.headers.update(identity, **{"X-Hermes-Room-Followup-Status": "exact"})

    async def poll():
        return await api_server_runs._handle_get_run(f.adapter, f.request, _api_server=api_server)

    value = json.loads((await poll()).text)
    expected_keys = {"run_id", "children", "room_followup"} if report_parent else {"run_id", "children"}
    assert set(value) == expected_keys and value["run_id"] == "parent-run"
    (child,) = value["children"]
    assert set(child) == {"id", "started_at", "status"} and checked_children([child]) == [child] and child["status"] == "running"
    if report_parent:
        assert value["room_followup"] == {"delegation_ids": ["deleg-a"], "ready": False}
    for key, saved in identity.items():
        f.request.headers[key] = "wrong"
        assert (await poll()).status == 404
        f.request.headers[key] = saved
    f.adapter._request_owns_run = lambda *_: False
    assert (await poll()).status == 404
    f.adapter._request_owns_run = lambda req, rid: req is f.request and rid == "parent-run"
    f.adapter._check_run_auth = lambda req, permission: web.Response(status=401)
    assert (await poll()).status == 401
    f.adapter._room_grant_token = lambda *_: ""
    assert (await poll()).status == 404


def test_incompatible_peer_response_cannot_smuggle_private_fields_or_unknown_states_into_activity():
    child = {"id": "child-" + "a" * 24, "status": "unknown"}
    assert checked_children([child]) == [child]
    for change in ({"prompt": "private"}, {"id": "private name"}, {"started_at": float("nan")}, {"status": "private result"}):
        assert checked_children([{**child, **change}]) is None


def test_local_room_observe_is_scoped_handles_cold_members_off_loop_and_enforces_read_capability(hosted_owner, monkeypatch):
    authority, loop, principal, _ = hosted_owner
    store = authority.persistence
    kwargs = dict(room_id="room", member_id="seat", profile="default", authorize=lambda *_: True)
    rpc = HostedRoomAuthorityRPC(authority, loop, principal=principal, **kwargs)
    sid = rpc.create(profile="default", source="bot_room", title="Group: room")["session_id"]
    rpc.submit(profile="default", session_id=sid, source="bot_room", prompt="start work",
               task=HostedTaskIdentity("room", "task", "thread", "turn"), execution_generation=2, on_terminal=lambda _: None)
    row = store.admissions.claim(epoch=authority.epoch, session_id=sid)
    store.coordination.record_delegation_dispatch(
        delegation_id="deleg-reader", origin_session="", origin_ui_session_id="", parent_session_id=sid,
        dispatched_at=10.0, owner=OwnerStamp(pid=1111, started_at=2.0), task={"goal": "private"},
        completion_owner=AdmissionCompletion(sid, row.admission_id, row.generation))
    query = dict(task_id="task", execution_generation=2, thread_id="thread", turn_id="turn")
    live = rpc.room_observe(**query)
    assert set(live) == {"children"} and [a["status"] for a in live["children"]] == ["queued"]
    for field in query:
        assert rpc.room_observe(**{**query, field: 1 if field == "execution_generation" else "wrong"}) is None
    other = HostedRoomAuthorityRPC(authority, loop, room_id="other-room", member_id="two", profile="default",
                                   principal=principal, authorize=lambda *_: True)
    other.create(profile="default", source="bot_room", title="Group: other-room")
    assert other.room_observe(**query) is None

    store.admissions.settle(epoch=authority.epoch, admission_id=row.admission_id, generation=row.generation, outcome="completed")

    async def evict():
        authority.sessions.pop(sid)

    asyncio.run_coroutine_threadsafe(evict(), loop).result(timeout=5)
    no_read = HostedRoomAuthorityRPC(authority, loop, principal=replace(principal, capabilities=frozenset()), **kwargs)
    with pytest.raises(AuthorityRefusal, match="permission_denied"):
        no_read.room_observe(**query)
    entered, release, tick = Event(), Event(), Event()
    repo = type(store.coordination)
    orig_delegations = repo.room_delegations

    def blocked_read(self, **params):
        entered.set()
        assert release.wait(15)
        return orig_delegations(self, **params)

    monkeypatch.setattr(repo, "room_delegations", blocked_read)
    with ThreadPoolExecutor(max_workers=1) as executor:
        pending = executor.submit(rpc.room_observe, **query)
        try:
            assert entered.wait(5)
            loop.call_soon_threadsafe(tick.set)
            assert tick.wait(5)
        finally:
            release.set()
        cold = pending.result(timeout=5)
    assert cold["room_followup"] == {"delegation_ids": ["deleg-reader"], "ready": False}
    assert [a["status"] for a in cold["children"]] == ["queued"]
    store.coordination.record_delegation_completion(
        delegation_id="deleg-reader", state="completed", completed_at=11.0,
        event={"summary": "private result"}, result={"summary": "private result"})
    done = rpc.room_observe(**query)
    assert done["room_followup"] == {"delegation_ids": ["deleg-reader"], "ready": True}
    assert [a["status"] for a in done["children"]] == ["completed"]
    assert sid not in authority.sessions


def test_peer_reads_scoped_receipt_without_recovery_or_output_fallback(monkeypatch):
    client = PeerRunsHTTPClient(base_url="http://127.0.0.1:8765", api_key="")
    scope = {"room_id": "r", "home_install_id": "host", "authority_gateway_id": "owner", "authority_epoch": 1,
             "member_id": "seat", "target_install_id": "remote", "target_profile": "interactive"}
    client.bind_room_scope(**scope)
    client._runs[("a", 2)] = {**scope, "task_id": "a", "execution_generation": 2, "run_id": "run_scoped", "session_id": "private"}
    args = dict(task_id="a", execution_generation=2, thread_id="t", turn_id="turn", grant="narrow")
    calls, children = [], [{"id": "child-" + "0" * 24, "status": "unknown"}]
    cohort = {"delegation_ids": ["deleg-a"], "ready": True}

    def read(path, *, room_grant, headers):
        calls.append(path)
        assert path == "/v1/runs/run_scoped" and room_grant == "narrow"
        assert (headers["X-Hermes-Room-Task"], headers["X-Hermes-Room-Generation"], headers["X-Hermes-Room-Thread"],
                headers["X-Hermes-Room-Turn"], headers["X-Hermes-Room-Followup-Status"]) == ("a", "2", "t", "turn", "exact")
        return {"run_id": "run_scoped", "children": children, "room_followup": cohort}

    monkeypatch.setattr(client, "_request", read)
    assert client.room_observe(**args) == {"children": children, "room_followup": cohort}
    assert client.room_observe(**{**args, "execution_generation": 1}) is None

    def missing(path, **_kw):
        calls.append(path)
        raise PeerRunsHTTPError("not found", status_code=404)

    monkeypatch.setattr(client, "_request", missing)
    with pytest.raises(PeerRunsHTTPError) as caught:
        client.room_observe(**args)
    assert caught.value.status_code == 404
    assert calls == ["/v1/runs/run_scoped"] * 2


@pytest.mark.asyncio
async def test_native_worker_reports_real_start_and_completion_for_its_exact_room_admission():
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
                epoch=epoch, principal_id="owner", session_id=sid,
                request_id='hosted:[{"room_id":"room","task_id":"task","thread_id":"thread","turn_id":"turn"},1]',
                payload={"text": "private job"})
            row = store.admissions.claim(epoch=epoch, session_id=sid)
            origin = dict(session_id=sid, admission_id=row.admission_id)
            authority = SimpleNamespace(persistence=store,
                                        sessions={sid: SimpleNamespace(source=SimpleNamespace(platform=Platform.LOCAL))})
            with admission_scope(authority, SimpleNamespace(session_id=sid), asdict(row)):
                result = await asyncio.to_thread(
                    background.dispatch_async_delegation, goal="private goal", context=None, toolsets=None,
                    role="leaf", model=None, session_key=sid, parent_session_id=sid, runner=work)
            assert result["status"] == "dispatched" and await asyncio.to_thread(started.wait, 5)
            [live] = child_activity(store, **origin)
            assert live["status"] == "running" and live["started_at"] > 0
            release.set()
            await asyncio.to_thread(background._executor.shutdown, wait=True)
            [ended] = child_activity(store, **origin)
            assert ended["id"] == live["id"] and ended["status"] == "completed" and ended["completed_at"] >= live["started_at"]
    finally:
        release.set()
        if background._executor is not None:
            background._executor.shutdown(wait=True)
        background._reset_for_tests()


def _point_to_ancestor(f):
    f.original["room_followup"] = {**f.child["room_followup"], "task_id": "earlier", "execution_generation": 1}
    f.child["room_followup"]["task_id"] = "earlier"


@pytest.mark.parametrize(("change", "session"), [
    pytest.param(lambda f: f.request.headers.update({"X-Hermes-Room-Parent-Run": "other-run"}), "hidden-session", id="run"),
    pytest.param(lambda f: f.child.update(thread_id="other-thread"), "hidden-session", id="thread"),
    pytest.param(lambda f: f.child.update(member_id="other-member"), "hidden-session", id="member"),
    pytest.param(lambda f: None, "other-session", id="session"),
    pytest.param(lambda f: f.child["room_followup"]["delegation_ids"].append("deleg-other"), "hidden-session", id="cohort"),
    pytest.param(lambda f: f.child["room_followup"].update(task_id="other-task"), "hidden-session", id="task"),
    pytest.param(lambda f: f.child["room_followup"].update(thread_id="other-thread"), "hidden-session", id="parent-thread"),
    pytest.param(lambda f: f.child["room_followup"].update(turn_id="other-turn"), "hidden-session", id="parent-turn"),
    pytest.param(lambda f: f.child["room_followup"].update(execution_generation=3), "hidden-session", id="generation"),
    pytest.param(_point_to_ancestor, "hidden-session", id="ancestor"),
    pytest.param(lambda f: f.original.pop("thread_id"), "hidden-session", id="unscoped"),
])
def test_followup_cannot_read_an_unrelated_or_unnegotiated_result(original, change, session):
    original.cohort[0] = ("deleg-a", True, "private child detail")
    change(original)
    with pytest.raises(AuthorityRefusal):
        room_runs.followup_context(original.adapter, original.request, original.child, session_id=session)


@pytest.mark.asyncio
async def test_exact_followup_post_replays_after_retirement_and_rejects_a_different_parent(original, monkeypatch, tmp_path):
    adapter = _make_adapter(api_key="sk-secret")
    _use_idempotency_db(adapter, tmp_path / "run-ids.db")
    receipt, launched, started = ["private child detail"], [], asyncio.Event()

    def context(*args, **kwargs):
        if not receipt:
            raise AuthorityRefusal("not_found")
        return receipt[0]

    async def execute(_adapter, run, **kwargs):
        launched.append(run.user_message)
        started.set()

    monkeypatch.setattr(room_runs, "followup_context", context)
    monkeypatch.setattr(api_server_runs, "_execute_run", execute)
    keys = ("room_id", "home_install_id", "authority_gateway_id", "authority_epoch", "member_id")
    async with TestClient(TestServer(_create_runs_app(adapter))) as client:
        invitation = await client.post("/v1/room-members/invitations", json={key: original.child[key] for key in keys},
                                       headers={"Authorization": "Bearer sk-secret"})
        assert invitation.status == 201, await invitation.text()
        invited = await invitation.json()
        catalog, prompt = invited["catalog"], "Report completion."
        dispatch = {
            **original.child, "protocol_version": PROTOCOL_VERSION, "target_profile": "default",
            "target_install_id": catalog["installation_id"], "capability_digest": catalog["catalog_digest"],
            "execution_policy_digest": catalog["execution_policy"]["policy_digest"], "source_event_seq": 1,
            "cancellation_scope_id": "cancel-scope", "trace_id": "trace", "prompt": prompt,
            "prompt_digest": hashlib.sha256(prompt.encode()).hexdigest(),
        }
        body = {"input": prompt, "hosted_room_dispatch": dispatch}
        headers = {"Authorization": "HermesRoom " + invited["grant"], "Idempotency-Key": "room:publish:1",
                   "X-Hermes-Room-Parent-Run": "parent-run"}
        first = await client.post("/v1/runs", json=body, headers=headers)
        assert first.status == 202, await first.text()
        accepted = await first.json()
        await asyncio.wait_for(started.wait(), timeout=5)
        receipt.clear()
        monkeypatch.setattr(adapter, "_concurrency_limited_response", lambda: web.Response(status=429))
        replay = await client.post("/v1/runs", json=body, headers=headers)
        assert replay.status == 202
        replayed = await replay.json()
        assert replayed["run_id"] == accepted["run_id"] and replayed["replayed"] is True
        conflict = await client.post("/v1/runs", json=body, headers={**headers, "X-Hermes-Room-Parent-Run": "different-parent"})
        assert conflict.status == 409 and (await conflict.json())["error"]["code"] == "idempotency_key_conflict"
        fresh = {"input": prompt, "hosted_room_dispatch": {**dispatch, "task_id": "fresh-report"}}
        fresh_headers = {**headers, "Idempotency-Key": "room:fresh-report:1"}
        denied = await client.post("/v1/runs", json=fresh, headers=fresh_headers)
        assert denied.status == 409 and (await denied.json())["error"]["code"] == "not_found"
        receipt.append("private child detail")
        assert (await client.post("/v1/runs", json=fresh, headers=fresh_headers)).status == 429
        assert launched == [prompt + "\n\nprivate child detail"]
