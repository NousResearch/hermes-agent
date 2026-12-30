"""A full native FIFO must not consume the provider's retry identity."""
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
from hermes_constants import get_hermes_home
from persistence.authority.vocabulary import ADMISSION_QUEUE_MAX
from tests.gateway.bluebubbles_test_support import Request, adapter, settle


@pytest.mark.asyncio
@pytest.mark.parametrize("text", ["overflow", "/queue overflow", "/steer overflow", "/status"])
async def test_idle_queue_refusal_leaves_same_guid_retryable(tmp_path, monkeypatch, text):
    sender = "sender@example.test"
    monkeypatch.setenv("BLUEBUBBLES_ALLOWED_USERS", sender)
    runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / "sessions"))
    bb = adapter()
    bb.gateway_runner = runner
    bb.send = AsyncMock(return_value=SendResult(success=True, message_id="ok"))
    bb.send_typing = bb.stop_typing = AsyncMock()
    runner.adapters[Platform.BLUEBUBBLES] = bb
    authority = await initialize_session_authority(runner, profile_id="default", instance_id="full")
    runner._wire_adapter_handlers(bb)
    source = bb.build_source(chat_id=sender, chat_type="dm", user_id=sender)
    executed = []

    async def execute(auth, ref, row):
        executed.append(row["request_id"])

    async def rewrite(name, **kwargs):
        return [{"action": "rewrite", "text": "overflow"}] if name == "pre_gateway_dispatch" else []

    async def drain(sid):
        await settle(bb)
        if task := authority.sessions[sid].task:
            await asyncio.wait_for(task, 10)

    monkeypatch.setattr(session_finite, "execute_finite_admission", execute)
    try:
        # A recovered FIFO can be full before the adapter has a local busy guard.
        with monkeypatch.context() as m:
            m.setattr(authority, "_schedule", lambda ref: None)
            for i in range(ADMISSION_QUEUE_MAX):
                event = MessageEvent(text=str(i), message_id=str(i), source=source)
                with native_callback(runner, event, get_hermes_home()):
                    receipt = await authority.admit_native(event)
        sid = receipt.ref.session_id
        if text == "/status":
            monkeypatch.setattr("hermes_cli.lifecycle.ainvoke_hook", rewrite)
        assert not bb._active_sessions
        assert (await bb._handle_webhook(Request(text=text))).status == 503
        await drain(sid)
        assert "Too many messages" in str(bb.send.await_args_list)
        assert executed == [str(i) for i in range(ADMISSION_QUEUE_MAX)]
        for _ in range(2):
            retry = Request(text=text, event="updated-message")
            assert (await bb._handle_webhook(retry)).status == 200
            await drain(sid)
        assert executed.count("same-message") == 1
    finally:
        authority.persistence.close()
