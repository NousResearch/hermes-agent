"""A room grant may publish only the complete delegation cohort of its own parent turn."""
from __future__ import annotations

import asyncio
import hashlib
import json
from types import SimpleNamespace

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.hosted_room_peer import PROTOCOL_VERSION
from gateway.platforms import api_server, api_server_authority_runs, api_server_runs, room_runs
from persistence import AuthorityRefusal
from tests.gateway.test_api_server_runs import _create_runs_app, _make_adapter, _use_idempotency_db


@pytest.fixture
def original(monkeypatch):
    dispatch = {"room_id": "room", "member_id": "member", "thread_id": "thread", "turn_id": "original-turn",
                "authority_gateway_id": "home", "authority_epoch": 1, "home_install_id": "home",
                "target_install_id": "lender", "target_profile": "reviewer",
                "task_id": "original", "execution_generation": 2}
    cohort = [("deleg-a", False, "private child detail")]
    def room_delegations(*, session_id, admission_id, results=False):
        assert (session_id, admission_id) == ("hidden-session", "admission")
        return list(cohort) if results else [(key, ready) for key, ready, _ in cohort]
    store = SimpleNamespace(coordination=SimpleNamespace(room_delegations=room_delegations),
                            lineage=SimpleNamespace(tip=lambda session: "tip" if session == "hidden-session" else session))
    row = {"target_session_id": "hidden-session", "admission_id": "admission",
           "principal_id": "api", "status": "terminal", "outcome": "completed",
           "payload": {"api_turn_v1": {"settings": {"room_dispatch": dispatch}}}}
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
    return SimpleNamespace(adapter=adapter, original=dispatch, request=request, cohort=cohort,
                           child={**dispatch, "task_id": "publish", "turn_id": "report-turn",
                                  "execution_generation": 1, "room_followup": ref})


@pytest.mark.asyncio
async def test_scoped_status_and_recipient_local_result(original, monkeypatch):
    f = original
    ordinary = {"status": "completed", "output": "parent ended"}
    monkeypatch.setattr(api_server_runs, "_load_owned_run", lambda *_a, **_kw: ("parent-run", ordinary, None, None, None))
    async def poll():
        result = await api_server_runs._handle_get_run(f.adapter, f.request, _api_server=api_server)
        return json.loads(result.text)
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
async def test_exact_cohort_status_checks_grant_and_attempt_without_hydrating_status(original, monkeypatch):
    f = original
    monkeypatch.setattr(api_server_runs, "_load_owned_run",
                        lambda *a, **kw: pytest.fail("exact observation loaded mutable run status"))
    identity = {"X-Hermes-Room-Task": "original", "X-Hermes-Room-Thread": "thread",
                "X-Hermes-Room-Turn": "original-turn", "X-Hermes-Room-Generation": "2"}
    f.request.headers.update(identity, **{"X-Hermes-Room-Followup-Status": "exact"})

    async def poll():
        return await api_server_runs._handle_get_run(f.adapter, f.request, _api_server=api_server)

    assert json.loads((await poll()).text) == {
        "run_id": "parent-run", "room_followup": {"delegation_ids": ["deleg-a"], "ready": False}}
    for key, value in identity.items():
        f.request.headers[key] = "wrong"
        assert (await poll()).status == 404
        f.request.headers[key] = value
    f.adapter._request_owns_run = lambda *_: False
    assert (await poll()).status == 404
    f.adapter._check_run_auth = lambda req, permission: web.Response(status=401)
    assert (await poll()).status == 401
    f.adapter._room_grant_token = lambda *_: ""
    assert (await poll()).status == 404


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
    receipt, launched = ["private child detail"], []
    started = asyncio.Event()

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
        invitation = await client.post(
            "/v1/room-members/invitations", json={key: original.child[key] for key in keys},
            headers={"Authorization": "Bearer sk-secret"})
        assert invitation.status == 201, await invitation.text()
        invited = await invitation.json()
        catalog = invited["catalog"]
        prompt = "Report completion."
        dispatch = {
            **original.child, "protocol_version": PROTOCOL_VERSION,
            "target_profile": "default", "target_install_id": catalog["installation_id"],
            "capability_digest": catalog["catalog_digest"],
            "execution_policy_digest": catalog["execution_policy"]["policy_digest"],
            "source_event_seq": 1, "cancellation_scope_id": "cancel-scope", "trace_id": "trace",
            "prompt": prompt, "prompt_digest": hashlib.sha256(prompt.encode()).hexdigest(),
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
        conflict = await client.post("/v1/runs", json=body,
                                     headers={**headers, "X-Hermes-Room-Parent-Run": "different-parent"})
        assert conflict.status == 409
        assert (await conflict.json())["error"]["code"] == "idempotency_key_conflict"
        fresh = {"input": prompt, "hosted_room_dispatch": {**dispatch, "task_id": "fresh-report"}}
        fresh_headers = {**headers, "Idempotency-Key": "room:fresh-report:1"}
        denied = await client.post("/v1/runs", json=fresh, headers=fresh_headers)
        assert denied.status == 409
        assert (await denied.json())["error"]["code"] == "not_found"
        receipt.append("private child detail")
        limited = await client.post("/v1/runs", json=fresh, headers=fresh_headers)
        assert limited.status == 429
        assert launched == [prompt + "\n\nprivate child detail"]
