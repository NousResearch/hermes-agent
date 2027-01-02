"""An approval that timed out leaves every attached app at once, so the next request is the card in front.

The card used to stay until the turn ended. A foreground ``computer_use`` click asked for after an unanswered
one waited behind the expired card ("1 / 2") and timed out unseen, while the log called both prompts sent (#178501).
The tool, the shared gate, its wait and the session owner are the real ones.
"""
from __future__ import annotations

import asyncio
import contextvars
import json
import logging
import threading
from types import SimpleNamespace

import pytest

from approval import context as approval_context, gate
from tests.gateway import test_prompt_restore_across_restart as restart
from tests.waiting import async_wait_until

ACTOR, owner = restart.ACTOR, restart.owner
FOREGROUND = {"action": "click", "coordinate": [10, 20], "delivery_mode": "foreground"}


@pytest.mark.asyncio
async def test_a_timed_out_card_closes_before_the_next_request_opens(owner, monkeypatch, caplog):
    from tools.computer_use.tool import _request_approval
    for name in ("HERMES_INTERACTIVE", "HERMES_EXEC_ASK", "HERMES_CRON_SESSION", "HERMES_YOLO_MODE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HERMES_GATEWAY_SESSION", "1")
    monkeypatch.setenv("HERMES_SESSION_PLATFORM", "desktop")
    window = {"seconds": 2}
    monkeypatch.setattr(approval_context, "_get_approval_timeout", lambda: window["seconds"])
    _runner, authority, ref = await owner()
    generation, live = await restart._running_turn(authority, ref), authority.sessions[ref.session_id]
    frames: list = []

    def viewer(frame):
        frames.append(frame["params"])

    def notify(data):
        authority.register_approval(ref.session_id, generation, live.route, data, timeout_s=window["seconds"])
        # Attached after the first card and before its wait starts, so a busy loop cannot miss how it ends.
        with live.event_stream.lock:
            live.event_stream.observers.add(viewer)

    gate.register_gateway_notify(live.route, notify)
    gate.approve_session(live.route, "cua:click:background")
    results: list = []

    def turn():
        approval_context.set_current_session_key(live.route)
        results.append(_request_approval("click", FOREGROUND))
        window["seconds"] = 60
        results.append(_request_approval("click", {**FOREGROUND, "coordinate": [30, 40]}))

    worker = threading.Thread(target=contextvars.copy_context().run, args=(turn,), daemon=True)
    try:
        with caplog.at_level(logging.INFO, logger="gateway.session_pending_controls"):
            worker.start()
            opened = await async_wait_until(
                lambda: next((f for f in frames if f["type"] == "approval.request"), None), what="the second card")
        first = next(f for f in frames if f["type"].startswith("approval."))
        assert first["type"] == "approval.settled", "the expired card is still in front of the new request"
        assert first["payload"]["reason"] == "timeout", "an app cannot say why the card went away"
        assert list(live.controls.pending) == [opened["payload"]["prompt_id"]]

        await authority.attach(ACTOR, ref, history=False)
        answer = await authority.respond(ACTOR, ref, generation, opened["payload"]["prompt_id"], {"choice": "once"})
        assert answer["status"] == "resolved"
        await asyncio.to_thread(worker.join, 10)
    finally:
        gate.unregister_gateway_notify(live.route)
    refused, allowed = results
    assert "timed out" in json.loads(refused)["error"] and "did not run" in json.loads(refused)["user_summary"]
    assert allowed is None and not gate.is_approved(live.route, "cua:click:foreground"), "Allow once stays once"
    # Nobody was attached for the first card: the log says so instead of calling it sent.
    # By logger: the wait logs each prompt too, and is heard once an earlier file left the root logger at INFO.
    levels = [r.levelno for r in caplog.records if r.name == "gateway.session_pending_controls"]
    assert levels == [logging.WARNING, logging.INFO]


@pytest.mark.parametrize("owner_asks", [True, False], ids=["this owner", "an owner or a worker without it"])
def test_a_managed_workers_timeout_says_so_when_its_card_closes(monkeypatch, owner_asks):
    """The wait runs in the worker, whose request carries no deadline: only the worker knows it timed out."""
    from agent.managed_worker import WorkerControls
    from gateway.session_managed_worker import _prompt_frame
    from tests.gateway.test_approval_card_shell_text import _controls
    sent, ended, published = [], [], []
    worker = WorkerControls.__new__(WorkerControls)  # no reader thread: only the outbound frames are under test
    worker.channel, worker.route = SimpleNamespace(send=lambda kind, **kw: sent.append({"type": kind, **kw})), "r"
    if owner_asks:
        worker.tells_timeout = True
    monkeypatch.setattr(gate, "observe_gateway_settle", lambda _route, _id, observer: ended.append(observer) or True)
    controls = _controls()
    monkeypatch.setattr(controls.events, "publish", lambda _sid, payload, event_type: published.append((event_type, payload)))
    live = SimpleNamespace(controls=controls, route="r")
    authority = SimpleNamespace(sessions={"s": live}, register_approval=lambda sid, gen, route, card:
                                controls.register(sid, route, gen, card))
    monkeypatch.setattr("gateway.session_prompt_restore.settle_prompt", lambda *_a: None)
    for prompt_id, reason in (("late", "timeout"), ("answered", "resolved")):
        worker.approval({"request_id": prompt_id, "command": "x", "description": "d"})
        ended[-1](reason)
    for frame in sent:
        assert _prompt_frame(authority, SimpleNamespace(session_id="s"), {"generation": 1},
                             SimpleNamespace(respond=None), frame)
    settled = {payload["prompt_id"]: payload.get("reason") for kind, payload in published if kind == "approval.settled"}
    assert settled == {"late": "timeout" if owner_asks else None, "answered": None}
    assert not controls.pending
