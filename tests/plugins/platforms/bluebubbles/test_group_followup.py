"""End-to-end inbound group routing with the real runner, queue and session store."""
import asyncio
from unittest.mock import AsyncMock

import pytest

from gateway import session_finite
from gateway.config import GatewayConfig, Platform
from gateway.platforms.base import SendResult
from gateway.platforms.event import MessageEvent
from gateway.run import GatewayRunner
from gateway.session_authority import initialize_session_authority
from gateway.session_ingress_context import native_callback
from gateway.session_results import execution_result
from hermes_constants import get_hermes_home
from persistence.authority.vocabulary import ADMISSION_QUEUE_MAX
from tests.gateway.bluebubbles_test_support import _FakeBlueBubblesRequest, _make_adapter
from tests.waiting import async_wait_until


async def _check_full_queue(monkeypatch, runner, bb, authority, team, alice, bob, post, followup, release):
    sid, = authority.sessions
    source = bb.build_source(chat_id=team, chat_type="group", user_id=alice)
    source.shared_session = True
    executed = []

    async def execute(auth, ref, row):
        executed.append(row["request_id"])

    monkeypatch.setattr(session_finite, "execute_finite_admission", execute)
    for i in range(ADMISSION_QUEUE_MAX):
        event = MessageEvent(text=str(i), message_id=str(i), source=source)
        with native_callback(runner, event, get_hermes_home()):
            await authority.admit_native(event)
    await asyncio.wait_for(post("follow", bob, "Hermes " + followup, status=503), 10)
    rows = authority.persistence.admissions.list(session_id=sid, pending_only=False)
    assert "follow" not in [row.request_id for row in rows]
    release.set()
    await async_wait_until(lambda: not bb._background_tasks and not bb._active_sessions
                           and len(executed) == ADMISSION_QUEUE_MAX, timeout=15, what="queue drain")
    await post("follow", bob, "Hermes " + followup, "updated-message")
    await async_wait_until(lambda: "follow" in executed and not bb._background_tasks,
                           timeout=10, what="retry")
    assert executed.count("follow") == 1


@pytest.mark.parametrize("followup, full", [
    ("two", False), ("/status", False), ("two", True), ("/status", True), ("/mute", True), ("/queue overflow", True),
])
@pytest.mark.asyncio
async def test_second_speaker_while_first_turn_runs(tmp_path, monkeypatch, followup, full):
    alice, bob = "alice@example.test", "bob@example.test"
    team = "any;+;team"
    monkeypatch.setenv("BLUEBUBBLES_ALLOWED_USERS", f"{alice},{bob}")
    runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / "sessions", group_sessions_per_user=True))
    bb = _make_adapter(monkeypatch, require_mention=True, send_read_receipts=False,
                       group_sessions_per_user=False)
    bb.gateway_runner = runner
    bb.send = AsyncMock(return_value=SendResult(success=True, message_id="ok"))
    bb.send_typing = bb.stop_typing = AsyncMock()
    runner.adapters[Platform.BLUEBUBBLES] = bb
    authority = await initialize_session_authority(runner, profile_id="default", instance_id="followup")
    runner._wire_adapter_handlers(bb, busy_text_mode="queue")
    runner._busy_input_mode = runner._busy_text_mode = "queue"
    started, release = asyncio.Event(), asyncio.Event()
    turns = []

    async def turn(event, source, quick_key, run_generation):
        turns.append((source.user_id, source.chat_id, quick_key, event.text))
        started.set()
        await release.wait()
        execution_result.get()["result"] = {"final_response": "ok", "messages": []}
        return "ok"

    async def rewrite(name, **kwargs):
        if name == "pre_gateway_dispatch" and kwargs["event"].message_id == "follow":
            return [{"action": "rewrite", "text": "two"}]
        return []

    async def post(mid, sender, text, kind="new-message", status=200):
        data = {"guid": mid, "text": text, "handle": {"address": sender}, "chats": [{"guid": team, "style": 43}]}
        response = await bb._handle_webhook(_FakeBlueBubblesRequest({"type": kind, "data": data}))
        assert response.status == status

    monkeypatch.setattr(runner, "_handle_message_with_agent", turn)
    if followup.startswith("/"):
        monkeypatch.setattr("hermes_cli.lifecycle.ainvoke_hook", rewrite)
    try:
        await asyncio.wait_for(post("first", alice, "@Hermes one"), 10)
        await asyncio.wait_for(started.wait(), 10)
        await post("quiet", bob, "for the humans")
        if full:
            await _check_full_queue(monkeypatch, runner, bb, authority, team, alice, bob, post, followup, release)
            return
        await asyncio.wait_for(post("follow", bob, "Hermes " + followup), 5)
        await post("follow", bob, "Hermes " + followup, "updated-message")
        sid, = authority.sessions
        rows = authority.persistence.admissions.list(session_id=sid, pending_only=False)
        assert [row.request_id for row in rows] == ["first", "follow"]
        assert len(turns) == 1
        release.set()
        await async_wait_until(lambda: not bb._background_tasks and not bb._active_sessions,
                               timeout=10, what="both group replies")
        assert [t[:2] for t in turns] == [(alice, team), (bob, team)]
        assert turns[0][2] == turns[1][2]
        assert [t[3] for t in turns] == ["one", "two"]
        assert [c.kwargs.get("chat_id") or c.args[0] for c in bb.send.await_args_list] == [team, team]
    finally:
        release.set()
        await bb.cancel_background_tasks()
        authority.persistence.close()
