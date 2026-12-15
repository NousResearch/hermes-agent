"""A running room parent can observe a subset of child results without leaking its task or losing siblings."""

from persistence.authority.coordination import OwnerStamp
from persistence.authority.completion_ownership import AdmissionCompletion
from persistence.conversation.sessions import NewSession
from gateway.room_delegations import child_activity


def test_child_activity_follows_exact_admission_and_survives_partial_completion_restart_and_prune(
    backend, scope_a, monkeypatch
):
    monkeypatch.setattr("time.time", lambda: 10.0)
    store = backend.open(scope_a)
    sid = "member-session"
    store.sessions.create(NewSession(session_id=sid, source="bot_room"))
    epoch = store.runtime.begin_epoch(instance_id="target")
    store.admissions.admit(
        epoch=epoch,
        principal_id="member",
        session_id=sid,
        request_id="report-parent",
        payload={"text": "private prompt"},
    )
    row = store.admissions.claim(epoch=epoch, session_id=sid)
    origin = {"session_id": sid, "admission_id": row.admission_id}
    coord = store.coordination
    did = "deleg_00000000"
    coord.record_delegation_dispatch(
        delegation_id=did,
        origin_session="room",
        origin_ui_session_id="",
        parent_session_id=sid,
        dispatched_at=10.0,
        owner=OwnerStamp(pid=1234, started_at=5.0),
        task={
            "is_batch": True,
            "goals": ["unrelated", "private goal 1", "private goal 2"],
            "task_indexes": [1, 2],
        },
        completion_owner=AdmissionCompletion(sid, row.admission_id, row.generation),
    )
    queued = child_activity(store, **origin)
    assert len(queued) == 2 and len({x["id"] for x in queued}) == 2
    assert all(set(x) == {"id", "status"} and x["status"] == "queued" for x in queued)
    coord.record_unit_child_started(delegation_id=did, task_index=1, at=11.0)
    active = child_activity(store, **origin)
    assert active == [{**queued[0], "status": "running", "started_at": 11.0}, queued[1]]
    coord.record_unit_child(
        delegation_id=did,
        entry={
            "task_index": 1,
            "status": "error",
            "error": "private result",
            "goal": "private goal",
        },
    )
    mid = child_activity(store, **origin)
    assert mid[0]["status"] == "failed" and mid[1] == queued[1]
    assert set(mid[0]) == {"id", "status", "started_at", "completed_at"}
    coord.record_unit_child_started(delegation_id=did, task_index=1, at=20.0)
    coord.record_delegation_completion(
        delegation_id=did,
        state="unknown",
        completed_at=30.0,
        event={"status": "unknown", "summary": "private member result"},
        result={
            "results": [
                {"task_index": 1, "status": "completed", "summary": "late reply"}
            ]
        },
    )
    final = child_activity(store, **origin)
    assert final == [mid[0], {**queued[1], "status": "unknown", "completed_at": 30.0}]
    from persistence.authority.coordination import DELEGATION_RETENTION_SECONDS

    monkeypatch.setattr("time.time", lambda: 31.0 + DELEGATION_RETENTION_SECONDS)
    coord.prune_delegation_ledger()
    assert coord.get_delegation(delegation_id=did) is None
    assert child_activity(backend.open(scope_a), **origin) == final
    assert (
        child_activity(store, session_id="other-member", admission_id=row.admission_id)
        == []
    )
    assert child_activity(store, session_id=sid, admission_id="other-parent") == []
