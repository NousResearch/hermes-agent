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
    gate.register_gateway_notify(live.route, lambda data: authority.register_approval(
        ref.session_id, generation, live.route, data, timeout_s=window["seconds"]))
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
            await async_wait_until(lambda: len(live.controls.pending) == 1, what="the first card")
            frames: list = []
            live.event_stream.observers.add(lambda frame: frames.append(frame["params"]))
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
    levels = [r.levelno for r in caplog.records if r.message.startswith("Approval prompt ")]
    assert levels == [logging.WARNING, logging.INFO]
