import asyncio
import sys
import threading
import types

import pytest

from gateway.config import Platform
from gateway.platforms.base import SendResult
from gateway.session import SessionSource
from tests.gateway.test_run_progress_topics import (
    FakeAgent,
    MetadataEditProgressCaptureAdapter,
    _make_runner,
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "show_reasoning, scheduled_heartbeat, mode",
    [
        (True, False, "live"),
        (True, False, "fast"),
        (True, False, "rejected"),
        (False, False, "off"),
        (True, True, "off"),
    ],
)
async def test_telegram_reasoning_delivery(monkeypatch, show_reasoning, scheduled_heartbeat, mode):
    from gateway import run as gateway_run

    sent = asyncio.Event()
    finish_turn = threading.Event()

    class Adapter(MetadataEditProgressCaptureAdapter):
        async def send_or_update_status(self, chat_id, status_key, content, metadata=None):
            if self.sent and mode != "rejected":
                return await self.edit_message(chat_id, "reasoning-1", content, metadata=metadata)
            return await self.send(chat_id, content, metadata=metadata)

        async def send(self, chat_id, content, reply_to=None, metadata=None):
            await super().send(chat_id, content, reply_to=reply_to, metadata=metadata)
            sent.set()
            if mode == "rejected":
                return SendResult(success=False, error="test transport failure")
            return SendResult(success=True, message_id="reasoning-1")

    class Agent(FakeAgent):
        def run_conversation(self, *args, **kwargs):
            if self.reasoning_callback is not None:
                self.reasoning_callback("Checking the ")
                if mode == "live":
                    finish_turn.wait(timeout=10)
                self.reasoning_callback("details.")
            return {
                "final_response": "The answer.",
                "last_reasoning": "Checking the details.",
                "messages": [],
                "api_calls": 1,
            }

    fake_run_agent = types.ModuleType("run_agent")
    fake_run_agent.AIAgent = Agent
    monkeypatch.setitem(sys.modules, "run_agent", fake_run_agent)
    monkeypatch.setattr(gateway_run, "_resolve_runtime_agent_kwargs", lambda: {"api_key": "***"})
    monkeypatch.setattr(gateway_run, "_load_gateway_config", lambda: {
        "display": {"show_reasoning": show_reasoning, "tool_progress": "off"},
    })
    adapter = Adapter()
    runner = _make_runner(adapter)
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="-10042", chat_type="group", thread_id="73")

    async def run_turn():
        return await runner._run_agent(
            message="hello", context_prompt="", history=[], source=source,
            session_id="s1", session_key="agent:main:telegram:group:-10042:73",
            event_message_id="200", scheduled_heartbeat=scheduled_heartbeat,
        )

    if mode == "live":
        turn = asyncio.create_task(run_turn())
        try:
            await asyncio.wait_for(sent.wait(), timeout=8)
            assert not turn.done()
            assert "Checking the" in adapter.sent[0]["content"]
            assert "details." not in adapter.sent[0]["content"]
        finally:
            finish_turn.set()
            result = await turn
    else:
        result = await run_turn()

    response = runner._hmwa_prepend_reasoning(result, result["final_response"], source, False)
    if mode in {"live", "fast"}:
        assert len(adapter.sent) == 1
        assert adapter.sent[0]["metadata"]["thread_id"] == "73"
        assert response == "The answer."
        if mode == "live":
            assert adapter.edits[-1]["message_id"] == "reasoning-1"
            assert "Checking the details." in adapter.edits[-1]["content"]
        else:
            last_frame = (adapter.edits or adapter.sent)[-1]["content"]
            assert "Checking the details." in last_frame
    else:
        assert bool(adapter.sent) is (mode == "rejected")
        assert ("Checking the details." in response) is show_reasoning
        assert response.endswith("The answer.")
