"""Regression for #176036 on the gateway's live path: the real runner, session authority, queue and AIAgent against a loopback model. A turn that
starts while /stop or /new is still sending its reply is answered, and the turn that command ended calls the model no more."""
import asyncio
import json
import threading

import pytest

from gateway.config import GatewayConfig, Platform, StreamingConfig
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner
from gateway.session_authority import initialize_session_authority
from tests.fakes.fake_llm_provider import FakeLLMServer, Text, ToolCall, write_hermes_home
from tests.gateway.test_shared_busy_receive_loop import Adapter
from tests.waiting import async_wait_until

FIRST, NEXT = "plan my trip", "book the flight to Rome"
CONFIG = "platform_toolsets: {telegram: [todo]}\napprovals: {destructive_slash_confirm: false}\n"


class _Chat(Adapter):
    """The command's reply goes out once the gateway's interrupt monitor has looked at this chat during the next turn's model call."""

    def __init__(self):
        super().__init__()
        self.first_calls, self.command_sent = 0, False
        self.first_call, self.replying, self.next_call, self.looked, self.reply_out = (threading.Event() for _ in range(5))

    def model(self, record):  # on the loopback server's threads
        newest = str([m for m in record["body"]["messages"] if m["role"] == "user"][-1]["content"])
        if NEXT in newest:
            self.next_call.set()
            self.reply_out.wait(30)
            return Text("booked")
        self.first_calls += 1
        self.first_call.set()
        self.replying.wait(30)
        return ToolCall("todo_list", {})  # a turn nobody ended goes on with the tool's result

    def has_pending_interrupt(self, *args, **kwargs):  # what the monitor asks every 0.2 s
        if self.next_call.is_set():
            self.looked.set()
        return super().has_pending_interrupt(*args, **kwargs)

    async def send(self, chat_id, content, reply_to=None, metadata=None):
        if self.command_sent and not self.replying.is_set():
            self.replying.set()
            await asyncio.to_thread(self.looked.wait, 30)  # stays unset when the turn is interrupted before its model call
        return await super().send(chat_id, content, reply_to=reply_to, metadata=metadata)


@pytest.mark.asyncio
@pytest.mark.parametrize(("command", "waiting"), [("/stop", "message"), ("/new", "message"), ("/stop", "notice")])
async def test_a_turn_that_starts_while_the_command_replies_is_answered(tmp_path, monkeypatch, command, waiting):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("gateway.run._hermes_home", tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-fake-e2e")
    monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", "fixture-user")
    chat = _Chat()
    with FakeLLMServer(chat.model) as server:
        write_hermes_home(tmp_path, server.base_url, extra_config=CONFIG)
        runner = chat.gateway_runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / "sessions", streaming=StreamingConfig()))
        runner._running, runner._gateway_loop, runner.adapters = True, asyncio.get_running_loop(), {Platform.TELEGRAM: chat}
        authority = await initialize_session_authority(runner, profile_id=str(tmp_path), instance_id="fixture")
        runner._wire_adapter_handlers(chat)
        source = chat.build_source(chat_id="4711", chat_type="dm", user_id="fixture-user")

        def say(text, kind=MessageType.TEXT):  # each in a task of its own, as a chat platform delivers them
            return asyncio.create_task(chat.handle_message(MessageEvent(text=text, source=source, message_id=text, message_type=kind)))

        said = [say(FIRST)]
        assert await asyncio.to_thread(chat.first_call.wait, 60)
        if waiting == "notice":  # a finished background job's: /stop cancels queued messages and keeps this
            key = runner._session_key_for_source(source)
            owner = {"gateway_session_key": key, "gateway_session_id": runner.session_store.peek_session_id(key)}
            notice = MessageEvent(text=NEXT, source=source, message_id=None, internal=True, metadata=owner)
            await authority.admit_automation(chat, notice, json.dumps(["plugin", "fixture", key, "job-7"]))
        chat.command_sent = True
        said.append(say(command, MessageType.COMMAND))
        assert await asyncio.to_thread(chat.replying.wait, 30)
        if waiting == "message":
            said.append(say(NEXT))
        await asyncio.wait_for(asyncio.gather(*said), 60)
        chat.reply_out.set()
        await async_wait_until(lambda: "booked" in chat.sent and not chat._background_tasks, what="the next turn's answer")
    assert chat.first_calls == 1
