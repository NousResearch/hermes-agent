"""A blocking forwarded send whose job outlives the reply window stays owner-backed.

P1 regression: the owner accepted the turn, so a reply-window timeout must not record FAILED —
the work is still live in the owner's admission ledger and its later result must still land.
"""
import gateway.session_a2a as session_a2a
from gateway.config import PlatformConfig
from plugins.platforms.a2a import protocol
from plugins.platforms.a2a.adapter import A2AAdapter


def _adapter():
    adapter = A2AAdapter(PlatformConfig(enabled=True, extra={"agents": {
        "dev": {"profile": "dev", "tenant": "dev"},
    }}))
    return adapter, adapter._agents["dev"]


def _send(context_id="ctx-reply-window"):
    msg = protocol.text_message(protocol.ROLE_USER, "a long job", context_id=context_id)
    return {"tenant": "dev", "message": msg}


def test_blocking_forward_timeout_parks_owner_backed_not_failed(monkeypatch):
    async def forward(*args, **kwargs):
        raise TimeoutError()  # owner accepted; the job outlived this request's reply window

    monkeypatch.setattr(session_a2a, "forward_to_owner", forward)
    adapter, agent = _adapter()

    task, pending = adapter._prepare_task(_send(), "peer-x", agent=agent)

    assert pending is None  # ended on this request thread
    assert task is not None
    assert task["status"]["state"] == protocol.STATE_WORKING
    task_id = task["id"]
    # The identity that addresses the owner's admission survives the request, and the task stays
    # active so the short orphan sweep cannot fail work whose deadline lives in the owner's ledger.
    identity = protocol.load_task_identity(task_id)
    assert identity is not None and identity.get("input_id")
    assert task_id in adapter._active_tasks
    assert task_id not in adapter._parked  # owner-backed, not locally parked
    try:
        rec = adapter.tasks.get(task_id)
        assert rec is not None
        assert rec["state"] == protocol.STATE_WORKING
    finally:
        protocol.drop_task_identity(task_id)


def test_owner_later_result_reaches_the_timed_out_forward(monkeypatch):
    async def forward(*args, **kwargs):
        raise TimeoutError()

    async def status(*args, **kwargs):
        return {"status": "terminal", "outcome": "completed",
                "result": {"final_response": "owner finished the long job"}}

    monkeypatch.setattr(session_a2a, "forward_to_owner", forward)
    monkeypatch.setattr(session_a2a, "status_from_owner", status)
    adapter, agent = _adapter()

    task, _ = adapter._prepare_task(_send("ctx-owner-later"), "peer-x", agent=agent)
    assert task is not None
    task_id = task["id"]
    assert task["status"]["state"] == protocol.STATE_WORKING

    rec = adapter.tasks.get(task_id)
    assert rec is not None
    updated = adapter._refresh_forwarded_state(rec, agent)
    assert updated is not None

    assert updated["state"] == protocol.STATE_COMPLETED
    assert "owner finished the long job" in updated["reply"]
    # Terminal ledger refresh also drops the stale active exclusion and the on-disk identity.
    assert task_id not in adapter._active_tasks
    assert protocol.load_task_identity(task_id) is None


def test_live_local_turn_survives_the_job_budget_sweep(monkeypatch):
    """P2 check: a turn a live request still owns is exempt from both sweeps, however old."""
    import time
    from plugins.platforms.a2a import adapter as adapter_mod
    adapter, _ = _adapter()
    adapter.tasks.create("t-live", "ctx-live", "peer")
    adapter.tasks.set_state("t-live", protocol.STATE_WORKING)
    adapter.tasks._tasks["t-live"]["created_at"] = time.time() - (adapter_mod._job_timeout() + 60)
    future = adapter._add_pending("t-live", "ctx-live")  # registers it as live/active

    assert adapter._fail_orphans_once() == []
    stored = adapter.tasks.get("t-live")
    assert stored is not None and stored["state"] == protocol.STATE_WORKING
    assert not future.done()
    assert "t-live" in adapter._active_tasks
