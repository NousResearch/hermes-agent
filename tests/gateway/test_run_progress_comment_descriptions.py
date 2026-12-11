"""Exercise loaded configuration through the gateway's actual turn/send path."""

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from agent.display import build_tool_preview
from tests.gateway.test_run_progress_topics import ProgressCaptureAdapter, _run_with_agent, _ACTIVE_ADAPTER
from tests.gateway.test_telegram_split_send_flood import _adapter
from tests.waiting import wait_until


class CodeAdapter(ProgressCaptureAdapter):
    supports_code_blocks = True


@pytest.mark.asyncio
@pytest.mark.parametrize("mode,grouping", [("all", "accumulate"), ("new", "separate")])
@pytest.mark.parametrize("tool,key,verb", [("terminal", "command", "Running"), ("execute_code", "code", "Running code")])
@pytest.mark.parametrize("comment_kind", ["plain", "secret", "split-specials", "split-tags", "split-reserved"])
async def test_real_gateway_uses_comment_with_exact_arguments(monkeypatch, tmp_path, mode, grouping, tool, key, verb, comment_kind):
    from agent import redact

    monkeypatch.setattr(redact, "_redact_enabled", lambda: False)
    secret = "ghp_" + "Ab12Cd34Ef"
    splitters = {"split-specials": "\ufff0", "split-tags": "\U000e0000",
                 "split-reserved": "\ufff8\U000e0080\U000e0fff"}
    hidden = secret[:9] + splitters.get(comment_kind, "") + secret[9:]
    comment, expected = {
        "plain": ("Check branch and status", "Check branch and status"),
        "secret": (secret, "Redacted"),
        "split-specials": (hidden, "Redacted"),
        "split-tags": (hidden, "Redacted"),
        "split-reserved": ("Check " + hidden, "Check"),
    }[comment_kind]
    args = {key: f"# {comment} #\nprint('actual code')"}
    original = deepcopy(args)
    send = AsyncMock(return_value=SimpleNamespace(message_id=7))
    telegram = _adapter(send)

    class ProviderAdapter(CodeAdapter):
        async def send(self, chat_id, content, reply_to=None, metadata=None):
            await super().send(chat_id, content, reply_to=reply_to, metadata=metadata)
            return await telegram.send(chat_id, content, reply_to=reply_to, metadata=metadata)

    class Agent:
        def __init__(self, **kwargs):
            self.tool_progress_callback = kwargs.get("tool_progress_callback")
            self.tools = []

        def run_conversation(self, *unused, **kwargs):
            self.tool_progress_callback("tool.started", tool, build_tool_preview(tool, args), args)
            wait_until(lambda: _ACTIVE_ADAPTER["adapter"].sent, what="progress send")
            return {"final_response": "done", "messages": [], "api_calls": 1}

    adapter, result = await _run_with_agent(
        monkeypatch, tmp_path, Agent, session_id="comment-turn", adapter_cls=ProviderAdapter,
        config_data={"display": {"tool_progress": mode, "tool_progress_grouping": grouping, "tool_preview_length": 200,
                                 "platforms": {"telegram": {"tool_progress_comment_descriptions": True}}}},
    )
    text = "\n".join(c["content"] for c in adapter.sent + adapter.edits)
    assert args == original
    assert send.await_args_list
    for call in send.await_args_list:
        assert secret not in call.kwargs["text"]
        assert "Ab12Cd34Ef" not in "".join(c for c in call.kwargs["text"] if c.isalnum())
        assert call.kwargs["text"].endswith(f"{verb}: {expected}")
    assert secret not in text
    assert f"{verb}: {expected}" in text
    assert "```" not in text and "actual code" not in text
    assert args == original and result["final_response"] == "done"
    assert adapter.sent[0]["metadata"]["thread_id"] == "17585"


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["all", "verbose"])
@pytest.mark.parametrize("tool,key", [("terminal", "command"), ("execute_code", "code")])
async def test_disabled_and_diagnostic_modes_preserve_native_payloads(monkeypatch, tmp_path, mode, tool, key):
    args = {key: "# Check branch and status #\nprint(123)"}
    original = deepcopy(args)

    class Agent:
        def __init__(self, **kwargs):
            self.tool_progress_callback = kwargs.get("tool_progress_callback")
            self.tools = []

        def run_conversation(self, *unused, **kwargs):
            self.tool_progress_callback("tool.started", tool, build_tool_preview(tool, args), args)
            wait_until(lambda: _ACTIVE_ADAPTER["adapter"].sent, what="progress send")
            return {"final_response": "done", "messages": [], "api_calls": 1}

    adapter, _ = await _run_with_agent(
        monkeypatch, tmp_path, Agent, session_id="diagnostic-turn", adapter_cls=CodeAdapter,
        config_data={"display": {"tool_progress": mode, "tool_preview_length": 0,
                                 "tool_progress_comment_descriptions": mode != "all"}},
    )
    text = "\n".join(c["content"] for c in adapter.sent + adapter.edits)
    assert "Running: Check" not in text
    assert args == original
    if mode == "verbose":
        assert "```" in text
        assert args[key] in text
    elif tool == "terminal":
        assert "```" in text and "# Check branch and status #" in text
    else:
        assert "Running code # Check branch and status #" in text
