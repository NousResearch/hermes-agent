"""Without message editing, every tool line of a fast burst is delivered.

The progress loop throttles bubble updates to one per 1.5 s edit interval and absorbs events that
arrive inside the window. With an editable bubble the absorbed lines ride the next edit; without
editing (``tool_progress_grouping: separate``, or an adapter that refuses edits) only the newest
line used to be sent, so tools started in quick succession silently lost their lines. Drives the
real ``GatewayRunner._run_agent`` progress loop; only the agent and the transport are fakes.
"""

import importlib
import sys
import time
import types
from types import SimpleNamespace

import pytest

from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import BasePlatformAdapter, SendResult
from gateway.session import SessionSource

TOOLS = ("web_search", "read_file", "terminal", "write_file")


class NonEditableAdapter(BasePlatformAdapter):
    """Sends land; every edit is refused permanently (the platform cannot edit messages)."""

    def __init__(self, platform=Platform.TELEGRAM):
        super().__init__(PlatformConfig(enabled=True, token="***"), platform)
        self.sent, self.edits = [], []

    async def connect(self, *, is_reconnect: bool = False) -> bool:
        return True

    async def disconnect(self) -> None:
        return None

    async def send(self, chat_id, content, reply_to=None, metadata=None) -> SendResult:
        self.sent.append(content)
        return SendResult(success=True, message_id=f"m{len(self.sent)}")

    async def edit_message(self, chat_id, message_id, content) -> SendResult:
        self.edits.append(content)
        return SendResult(success=False, error="Not supported")

    async def send_typing(self, chat_id, metadata=None) -> None:
        return None

    async def get_chat_info(self, chat_id: str):
        return {"id": chat_id}


class EditableAdapter(NonEditableAdapter):
    async def edit_message(self, chat_id, message_id, content) -> SendResult:
        self.edits.append(content)
        return SendResult(success=True, message_id=message_id)


def _burst_agent(tail_seconds: float):
    class BurstAgent:
        """Starts every tool 0.1 s apart (well inside the 1.5 s throttle), then keeps working."""

        def __init__(self, **kwargs):
            self.tool_progress_callback = kwargs.get("tool_progress_callback")
            self.tools = []

        @property
        def is_interrupted(self) -> bool:
            return False

        def run_conversation(self, message, conversation_history=None, task_id=None):
            for name in TOOLS:
                self.tool_progress_callback("tool.started", name, None, {})
                time.sleep(0.1)  # health: allow HX013 -- the burst must land inside the loop's real throttle window
            time.sleep(tail_seconds)  # health: allow HX013 -- lets the real idle tick (not the cancel drain) deliver
            return {"final_response": "done", "messages": [], "api_calls": 1}

    return BurstAgent


async def _run(monkeypatch, tmp_path, adapter, *, grouping="accumulate", tail_seconds=0.0):
    monkeypatch.setenv("HERMES_TOOL_PROGRESS_MODE", "all")
    (tmp_path / "config.yaml").write_text(
        f"display:\n  tool_progress_grouping: {grouping}\n", encoding="utf-8")
    fake_run_agent = types.ModuleType("run_agent")
    fake_run_agent.AIAgent = _burst_agent(tail_seconds)
    monkeypatch.setitem(sys.modules, "run_agent", fake_run_agent)
    gateway_run = importlib.import_module("gateway.run")
    monkeypatch.setattr(gateway_run, "_hermes_home", tmp_path)
    monkeypatch.setattr(gateway_run, "_resolve_runtime_agent_kwargs", lambda: {"api_key": "fake"})
    runner = object.__new__(gateway_run.GatewayRunner)
    runner.adapters = {adapter.platform: adapter}
    runner._voice_mode, runner._prefill_messages, runner._running_agents = {}, [], {}
    runner._ephemeral_system_prompt, runner._reasoning_config, runner._fallback_model = "", None, None
    runner._provider_routing, runner._session_db = {}, None
    runner.hooks = SimpleNamespace(loaded_hooks=False)
    runner.config = SimpleNamespace(thread_sessions_per_user=False, group_sessions_per_user=False, stt_enabled=False)
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="-1001", chat_type="group")
    result = await runner._run_agent(
        message="hi", context_prompt="", history=[], source=source, session_id="s-burst",
        session_key="agent:main:telegram:group:-1001")
    assert result["final_response"] == "done"
    return [line for text in adapter.sent for line in text.splitlines()]


def _assert_one_line_per_tool(lines):
    from agent.display import get_tool_emoji

    assert len(lines) == len(TOOLS), lines
    for line, name in zip(lines, TOOLS):
        assert line.startswith(get_tool_emoji(name, default="⚙️")), (line, name)


@pytest.mark.asyncio
@pytest.mark.parametrize("tail_seconds", [0.0, 2.0], ids=["turn-ends-in-window", "idle-tick"])
async def test_fast_tools_on_non_editable_adapter_deliver_one_line_each(monkeypatch, tmp_path, tail_seconds):
    adapter = NonEditableAdapter()
    lines = await _run(monkeypatch, tmp_path, adapter, tail_seconds=tail_seconds)

    _assert_one_line_per_tool(lines)
    assert len(adapter.edits) == 1  # the refused edit is not retried: the lane falls back to sends


@pytest.mark.asyncio
@pytest.mark.parametrize("tail_seconds", [0.0, 2.0], ids=["turn-ends-in-window", "idle-tick"])
async def test_separate_grouping_sends_one_message_per_tool(monkeypatch, tmp_path, tail_seconds):
    adapter = EditableAdapter()
    lines = await _run(monkeypatch, tmp_path, adapter, grouping="separate", tail_seconds=tail_seconds)

    _assert_one_line_per_tool(lines)
    assert len(adapter.sent) == len(TOOLS), adapter.sent
    assert adapter.edits == []


@pytest.mark.asyncio
async def test_editable_bubble_still_accumulates_the_burst(monkeypatch, tmp_path):
    adapter = EditableAdapter()
    await _run(monkeypatch, tmp_path, adapter, tail_seconds=2.0)

    assert len(adapter.sent) == 1, adapter.sent
    assert adapter.edits and len(adapter.edits[-1].splitlines()) == len(TOOLS), adapter.edits
