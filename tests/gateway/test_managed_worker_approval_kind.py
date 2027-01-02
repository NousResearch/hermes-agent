"""A schedule approval keeps its card kind across a managed worker: the worker's frame and the
gateway's frame check carry ``kind``, so the owner sees a schedule card, not a command card."""
from types import SimpleNamespace

from agent.managed_worker import WorkerControls
from gateway.session_managed_worker import _prompt_frame


def test_schedule_kind_crosses_the_worker_frame():
    sent = []
    controls = WorkerControls.__new__(WorkerControls)  # no reader thread: only the outbound frame is under test
    controls.channel = SimpleNamespace(send=lambda kind, data=None, **kw: sent.append({"type": kind, "data": data}))
    controls.route = "agent:main:local:dm:x"
    controls.approval({"request_id": "r1", "command": "<cronjob_manage>", "description": "Schedule water",
                       "allow_session": True, "allow_permanent": True, "kind": "schedule"})
    assert sent[0]["data"]["kind"] == "schedule"

    registered = []
    live = SimpleNamespace(controls=SimpleNamespace(remote_responders={}, pending={}), route="r")
    authority = SimpleNamespace(sessions={"s": live},
                                register_approval=lambda sid, gen, route, data: registered.append(data))
    assert _prompt_frame(authority, SimpleNamespace(session_id="s"), {"generation": 1},
                         SimpleNamespace(respond=None), sent[0])
    assert registered[0]["kind"] == "schedule"


import threading

import pytest

from agent.managed_worker import UNWATCHED_WITHDRAW
from gateway.config import Platform

_BOT_ROW = {"generation": 1, "request_id": "r-bot", "payload": {"text": "hi", "local_automation_v1": {"kind": "bot"}}}
_VIEWER_ROW = {"generation": 1, "request_id": "r-me", "payload": {"text": "I fly Thursday"}}


def _owner(platform=Platform.LOCAL, approvers=()):
    registered, controls = [], []
    subscribers = {f"c{i}": SimpleNamespace(capabilities=caps) for i, caps in enumerate(approvers)}
    live = SimpleNamespace(controls=SimpleNamespace(remote_responders={}, pending={}), route="r",
                           source=SimpleNamespace(platform=platform), subscribers=subscribers,
                           event_stream=SimpleNamespace(lock=threading.Lock()))
    authority = SimpleNamespace(sessions={"s": live}, register_approval=lambda sid, gen, route, data: registered.append(data))
    worker = SimpleNamespace(respond=lambda *a: None, control=controls.append)
    return authority, live, worker, registered, controls


def _frame(kind="schedule"):
    return {"type": "approval", "data": {"request_id": "p1", "command": "<cronjob_manage>", "description": "Pack",
                                         "kind": kind}}


@pytest.mark.parametrize("kind", ["schedule", "spend"])
def test_an_unwatched_workers_job_card_is_withdrawn_by_the_owner_at_receipt(kind):
    """Review gap on e1e6ee1f: a worker cannot see admission, so a teammate-bot turn's job card parked for the
    approval timeout. The owner withdraws it at once: never an allow, never a user deny, never a card."""
    authority, live, worker, registered, controls = _owner()
    assert _prompt_frame(authority, SimpleNamespace(session_id="s"), _BOT_ROW, worker, _frame(kind))
    assert registered == [] and live.controls.remote_responders == {}
    assert controls == [{"type": "approval", "prompt_id": "p1", "value": UNWATCHED_WITHDRAW}]


@pytest.mark.parametrize("row, platform, approvers, kind", [
    (_VIEWER_ROW, Platform.LOCAL, (), "schedule"),                       # the viewer sent it: they are there
    (_BOT_ROW, Platform.LOCAL, ({"session:approve"},), "schedule"),        # someone attached can answer
    (_BOT_ROW, Platform.TELEGRAM, (), "schedule"),                       # a messaging chat: its own rules
    (_BOT_ROW, Platform.LOCAL, (), "command"),                           # not a job card: unchanged
])
def test_a_watched_or_non_job_card_still_reaches_the_owner(row, platform, approvers, kind):
    authority, live, worker, registered, controls = _owner(platform, approvers)
    assert _prompt_frame(authority, SimpleNamespace(session_id="s"), row, worker, _frame(kind))
    assert controls == [] and len(registered) == 1 and "p1" in live.controls.remote_responders


def test_the_worker_settles_a_withdrawn_card_as_nobody_answered(monkeypatch):
    """The worker side of the withdrawal: the gate entry is cancelled (no allow, no deny by the user)."""
    from approval import gate
    from agent.managed_worker import WorkerControls
    seen = []
    monkeypatch.setattr(gate, "withdraw_gateway_approval", lambda route, pid, cause: seen.append((route, pid, cause)) or 1)
    monkeypatch.setattr(gate, "resolve_gateway_approval", lambda *a, **k: pytest.fail("a withdrawal is no answer"))
    controls = WorkerControls.__new__(WorkerControls)
    controls.route = "agent:main:local:dm:x"
    import io
    from agent.managed_worker import encode_frame
    stream = io.BytesIO(encode_frame({"type": "approval", "prompt_id": "p1", "value": UNWATCHED_WITHDRAW})
                        + encode_frame({"type": "finish"}))
    controls.finish = threading.Event()
    controls._read_controls(stream)
    assert seen == [("agent:main:local:dm:x", "p1", "nobody is in this chat to answer it")]


def test_a_selection_that_fits_no_card_keeps_the_worker_reader_alive(monkeypatch):
    """greptile on e1e6ee1f: the gate now refuses a selection that does not fit its card (ValueError); in
    the worker that must settle nothing and leave the control reader running, not kill it."""
    import io
    from approval import gate
    from agent.managed_worker import WorkerControls, encode_frame

    def refuse(*_a, **_k):
        raise ValueError("does not fit")
    monkeypatch.setattr(gate, "resolve_gateway_approval", refuse)
    controls = WorkerControls.__new__(WorkerControls)
    controls.route, controls.finish = "agent:main:local:dm:x", threading.Event()
    stream = io.BytesIO(encode_frame({"type": "approval", "prompt_id": "p1", "value": "once", "include": [9]})
                        + encode_frame({"type": "finish"}))
    controls._read_controls(stream)  # returns at "finish": the bad selection did not end the reader
    assert controls.finish.is_set()


@pytest.mark.asyncio
@pytest.mark.parametrize("once_only", [False, True])  # True: an offered job that can act beyond the chat
@pytest.mark.parametrize("typed", ["before the card", "after the card"])
async def test_a_persons_message_withdraws_a_workers_suggestion_and_never_a_required_card(
        tmp_path, monkeypatch, typed, once_only):
    """The wait lives in the worker's own gate, not the owner's: the owner has to send the withdrawal over
    the control pipe, whichever came first. A job that acts outward stays open on both sides."""
    import asyncio
    import io
    from agent.managed_worker import encode_frame
    from approval import gate
    from approval.gateway_wait import _ApprovalEntry
    from approval.schedule_card import DISMISSED_BY_INPUT
    from gateway.session_managed_worker import ManagedWorker
    from tests.gateway.test_session_authority_cancel_settlement import REF, _authority, _submit
    db, authority = _authority(tmp_path, monkeypatch)
    monkeypatch.setattr(authority, "_schedule", lambda ref: None)
    live, worker = authority.sessions["s"], ManagedWorker(SimpleNamespace())
    cards = {pid: {"request_id": pid, "command": "<cronjob_manage>", "description": "Pack", "kind": "schedule",
                   "allow_session": optional, "allow_permanent": optional}
             for pid, optional in (("outward", False), ("jobs", True))}
    if once_only:
        cards["jobs"].update(allow_session=False, allow_permanent=False, optional=True)
    with db:
        if typed == "before the card":
            await _submit(authority, "typed", "and book a taxi too")
        authority.executing["s"] = 1
        for data in cards.values():
            with live.event_stream.lock:  # as ``_pump`` holds it
                assert _prompt_frame(authority, REF, _VIEWER_ROW, worker, {"type": "approval", "data": data})
        if typed == "after the card":
            await _submit(authority, "typed", "and book a taxi too")
        sent = await asyncio.to_thread(worker.commands.get, timeout=10)
        assert [row.status for row in authority.persistence.admissions.list(session_id="s")] == ["queued"]
        # The card's own queue check and the message's arrival can both see the message, so the same
        # withdrawal may be sent twice. The required card must never be withdrawn.
        repeats = [worker.commands.get_nowait() for _ in range(worker.commands.qsize())]
        assert sent["prompt_id"] == "jobs" and all(again == sent for again in repeats), repeats

    # The worker's side: its gate withdraws the suggestion, and refuses to for a required card.
    jobs = _ApprovalEntry({**cards["jobs"], "pattern_key": "cron_create"})
    outward = _ApprovalEntry({**cards["outward"], "pattern_key": "cron_create_outward"})
    gate._gateway_queues["worker-route"] = [outward, jobs]
    controls = WorkerControls.__new__(WorkerControls)
    controls.route, controls.finish = "worker-route", threading.Event()
    try:
        controls._read_controls(io.BytesIO(encode_frame(sent) * 2 + encode_frame({**sent, "prompt_id": "outward"})
                                           + encode_frame({"type": "finish"})))
        assert jobs.cancelled == DISMISSED_BY_INPUT and jobs.result is None
        assert not outward.event.is_set() and gate.list_gateway_approvals("worker-route") == [outward.data]
    finally:
        gate._gateway_queues.pop("worker-route", None)
