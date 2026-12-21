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


def test_an_unwatched_workers_job_card_is_withdrawn_by_the_owner_at_receipt():
    """Review gap on e1e6ee1f: a worker cannot see admission, so a teammate-bot turn's job card parked for the
    approval timeout. The owner withdraws it at once: never an allow, never a user deny, never a card."""
    authority, live, worker, registered, controls = _owner()
    assert _prompt_frame(authority, SimpleNamespace(session_id="s"), _BOT_ROW, worker, _frame())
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
