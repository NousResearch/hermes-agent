"""A room grant may publish only the complete delegation cohort of its own parent turn."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from gateway.platforms import api_server_authority_runs, api_server_room_dispatch as room, api_server_runs
from persistence import AuthorityRefusal


@pytest.fixture
def original(monkeypatch):
    dispatch = {"room_id": "room", "member_id": "member", "thread_id": "thread",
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
           "status": "terminal", "outcome": "completed",
           "payload": {"api_turn_v1": {"settings": {"room_dispatch": dispatch}}}}
    monkeypatch.setattr(api_server_authority_runs, "run_admission", lambda _adapter, run_id:
                        (SimpleNamespace(persistence=store), row) if run_id == "parent-run" else None)
    ref = {"task_id": "original", "execution_generation": 2, "delegation_ids": ["deleg-a"]}
    request = SimpleNamespace(headers={"X-Hermes-Room-Parent-Run": "parent-run",
                                       "X-Hermes-Room-Followup-Status": "1"})
    adapter = SimpleNamespace(_room_grant_token=lambda _request: "scoped-grant",
                              _request_owns_run=lambda req, rid: req is request and rid == "parent-run")
    return SimpleNamespace(adapter=adapter, original=dispatch, request=request, cohort=cohort,
                           child={**dispatch, "task_id": "publish", "execution_generation": 1, "room_followup": ref})


@pytest.mark.asyncio
async def test_scoped_status_and_recipient_local_result(original, monkeypatch):
    f = original
    ordinary = {"status": "completed", "output": "parent ended"}
    monkeypatch.setattr(api_server_runs, "_load_owned_run", lambda *_a, **_kw: ("parent-run", ordinary, None, None, None))
    async def poll():
        result = await api_server_runs._handle_get_run(f.adapter, f.request, _api_server=None)
        return json.loads(result.text)
    assert await poll() == {**ordinary, "room_followup": {"delegation_ids": ["deleg-a"], "ready": False}}
    with pytest.raises(AuthorityRefusal):
        room.followup_context(f.adapter, f.request, f.child, session_id="hidden-session")
    f.cohort[0] = ("deleg-a", True, "private child detail")
    assert await poll() == {**ordinary, "room_followup": {"delegation_ids": ["deleg-a"], "ready": True}}
    assert "private child detail" in room.followup_context(f.adapter, f.request, f.child, session_id="hidden-session")
    assert "private child detail" in room.followup_context(f.adapter, f.request, f.child, session_id="tip")
    f.request.headers.pop("X-Hermes-Room-Followup-Status")
    assert await poll() == ordinary
    f.request.headers["X-Hermes-Room-Followup-Status"] = "1"
    f.adapter._room_grant_token = lambda _request: ""
    assert await poll() == ordinary


@pytest.mark.parametrize("wrong", ["thread", "member", "run", "task", "generation", "session", "cohort", "ancestor", "legacy"])
def test_followup_cannot_read_an_unrelated_or_unnegotiated_result(original, wrong):
    f = original
    f.cohort[0] = ("deleg-a", True, "private child detail")
    session = "hidden-session"
    if wrong == "run":
        f.request.headers["X-Hermes-Room-Parent-Run"] = "other-run"
    elif wrong == "thread":
        f.child["thread_id"] = "other-thread"
    elif wrong == "member":
        f.child["member_id"] = "other-member"
    elif wrong == "session":
        session = "other-session"
    elif wrong == "cohort":
        f.child["room_followup"]["delegation_ids"].append("deleg-other")
    elif wrong == "task":
        f.child["room_followup"]["task_id"] = "other-task"
    elif wrong == "generation":
        f.child["room_followup"]["execution_generation"] += 1
    elif wrong == "ancestor":
        f.original["room_followup"] = {"task_id": "earlier", "execution_generation": 1, "delegation_ids": ["deleg-a"]}
        f.child["room_followup"]["task_id"] = "earlier"  # an ancestor cannot stand in for the actual parent
    elif wrong == "legacy":
        del f.original["thread_id"]
    with pytest.raises(AuthorityRefusal):
        room.followup_context(f.adapter, f.request, f.child, session_id=session)


@pytest.mark.asyncio
async def test_accepted_followup_replay_survives_retired_completion(original, monkeypatch):
    f = original
    f.cohort.clear()  # replay after retention; the old result is no longer readable
    accepted = object()
    monkeypatch.setattr(api_server_runs, "_replay_or_conflict", lambda *_args: accepted)
    f.adapter._run_idempotency_store = SimpleNamespace(lookup=lambda *_args, **_kw: ("reused", {"run_id": "child"}))
    message, response = await api_server_runs._replay_or_prepare_room_input(
        f.adapter, {}, "Report completion.", room_dispatch=f.child, session_id="hidden-session",
        idempotency_key="room:publish:1", idempotency_scope="scope", idempotency_fingerprint="f",
        gateway_session_key=None, _openai_error=None)
    assert message is None and response is accepted
