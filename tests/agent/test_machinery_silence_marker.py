"""A machinery-turn reply that opens with the silence marker is not delivered.

A background-process wake is answered ``[SILENT]`` when there is nothing to report, often with a
short note after the marker (``[SILENT] nothing new``). Chat turns honour only the exact marker,
so the note was delivered. A degenerate run, ``[SILENT]buffer\\n[SILENT]buffer\\n[SILENT]``, was
delivered too and persisted verbatim; every later wake replayed it as an example and the run grew
until the provider's repeated-chunk guard killed the stream. On a machinery turn both now return
the bare marker: the note stays in the transcript, the degenerate run is stored as the bare marker.

A turn owed a reply (a human message that needs an answer) can open with the marker too:
``[SILENT]Blocked? No — waiting for CI`` answering "ok". The marker is not for the reader, so the
note after it is delivered and stored without it.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from gateway.response_filters import (
    is_autonomous_silence_response,
    is_degenerate_silence_response,
    opens_with_silence_sentinel,
    strip_opening_silence_sentinel,
)
from gateway.stream_consumer import GatewayStreamConsumer, StreamConsumerConfig

DEGENERATE = "[SILENT]buffer\n[SILENT]buffer\n[SILENT]"
STATUS_NOTE = "[SILENT]完成 22:50 patrol 巡檢：b240 線上，無異常"


@pytest.mark.parametrize("text", [
    "[SILENT]", DEGENERATE, "[SILENT] nothing new", STATUS_NOTE, "[silent] nothing new", "`[SILENT]` nothing new",
    "\u200b[SILENT]buffer", "  [ SILENT ]buffer", "[静默] 无变化", "[沉默]",
])
def test_opens_with_sentinel(text):
    assert opens_with_silence_sentinel(text) is True


@pytest.mark.parametrize("text", [
    "", None, "Report line\n[SILENT]", "Done. [SILENT]", "Cron replies [SILENT] when idle.", "SILENT buffer",
    "NO_REPLY nothing new", "[审核] 发现问题", "[审核]buffer", "[URGENT] disk full",
])
def test_does_not_open_with_sentinel(text):
    assert opens_with_silence_sentinel(text) is False


@pytest.mark.parametrize("text", [
    DEGENERATE, "[SILENT]buffer", "[SILENT]\n\n[SILENT]", "\u200b[SILENT]buffer", "  [ SILENT ]buffer\n[SILENT]",
    "[静默]buffer\n[静默]", "[SILENT].", "[silent]Buffer_2",
])
def test_degenerate_run(text):
    assert is_degenerate_silence_response(text) is True


@pytest.mark.parametrize("text", [
    "", None, "[SILENT] nothing new", STATUS_NOTE, "[SILENT]buffer\nBuild finished: 3 tests failed.",
    "Report line\n[SILENT]", "Done. [SILENT]", "SILENT buffer", "[审核]buffer", "[审核] 发现问题",
    "`[SILENT]`buffer", "[URGENT]buffer", "[SILENT]averyveryverylongtoken",
])
def test_not_degenerate(text):
    assert is_degenerate_silence_response(text) is False


@pytest.mark.parametrize(("text", "expected"), [
    ("[SILENT]Blocked? No — waiting for CI", "Blocked? No — waiting for CI"),
    ("[SILENT] nothing new", "nothing new"), ("[silent]  nothing new", "nothing new"),
    ("`[SILENT]` nothing new", "nothing new"), ("  [ SILENT ]\nline one\nline two", "line one\nline two"),
    ("\u200b[SILENT] \u5b8c\u6210 \U0001f468\u200d\U0001f469\u200d\U0001f467", "\u5b8c\u6210 \U0001f468\u200d\U0001f469\u200d\U0001f467"),
    ("[\u200bSILENT]note", "note"), ("[静默] 无变化", "无变化"),
    ("[SILENT]", "[SILENT]"), ("Report line\n[SILENT]", "Report line\n[SILENT]"), ("[审核] 发现问题", "[审核] 发现问题"),
    ("Cron replies [SILENT] when idle.", "Cron replies [SILENT] when idle."), (None, None),
])
def test_strip_opening_sentinel(text, expected):
    assert strip_opening_silence_sentinel(text) == expected


@pytest.mark.parametrize(("text", "expected"), [
    ("[SILENT] No changes detected", True), ("Report line\n[SILENT]", True), ("All good, shipping.", False),
])
def test_autonomous_rule_unchanged(text, expected):
    assert is_autonomous_silence_response(text) is expected


def _adapter():
    adapter = MagicMock()
    adapter.REQUIRES_EDIT_FINALIZE = False
    adapter.MAX_MESSAGE_LENGTH = 4096
    adapter.send = AsyncMock(return_value=SimpleNamespace(success=True, message_id="preview_1"))
    adapter.edit_message = AsyncMock(return_value=SimpleNamespace(success=True, message_id="preview_1"))
    adapter.delete_message = AsyncMock(return_value=True)
    return adapter


@pytest.mark.asyncio
@pytest.mark.parametrize("text", [DEGENERATE, STATUS_NOTE, "[SILENT] nothing new"])
async def test_stream_opening_with_marker_is_retracted(text):
    adapter = _adapter()
    consumer = GatewayStreamConsumer(adapter, "chat_1", StreamConsumerConfig(edit_interval=0.01, buffer_threshold=1))
    consumer._message_id = "preview_1"
    consumer._preview_message_ids = {"preview_1"}
    consumer._already_sent = True
    consumer.on_delta(text)
    consumer.finish()
    await consumer.run()

    adapter.delete_message.assert_awaited_once_with("chat_1", "preview_1")
    assert consumer.already_sent is False
    assert consumer.final_content_delivered is False


@pytest.mark.asyncio
@pytest.mark.parametrize("text", ["Cron replies [SILENT] when idle.", "All good, shipping."])
async def test_stream_of_prose_is_delivered(text):
    adapter = _adapter()
    consumer = GatewayStreamConsumer(adapter, "chat_1", StreamConsumerConfig(edit_interval=0.01, buffer_threshold=1))
    consumer.on_delta(text)
    consumer.finish()
    await consumer.run()

    texts = [c.kwargs.get("content", "") for c in adapter.send.call_args_list + adapter.edit_message.call_args_list]
    assert any(text in t for t in texts)
    adapter.delete_message.assert_not_awaited()
    assert consumer.already_sent is True


def _text_response(text):
    message = SimpleNamespace(content=text, tool_calls=None, reasoning=None, reasoning_content=None,
                              reasoning_details=None)
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")],
                           model="test/model", usage=None)


@pytest.fixture
def loop_agent(monkeypatch):
    from run_agent import AIAgent

    with (
        patch("tools.schemas.get_tool_definitions", return_value=[]),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        agent = AIAgent(api_key="test-key-1234567890", base_url="https://openrouter.ai/api/v1",
                        model="test/model", quiet_mode=True, skip_context_files=True, skip_memory=True)
    agent.client = MagicMock()
    agent._cached_system_prompt = "You are helpful."
    agent._use_prompt_caching = False
    agent.tool_delay = 0
    agent.compression_enabled = False
    agent.save_trajectories = False
    monkeypatch.setattr(agent, "_persist_session", MagicMock())
    monkeypatch.setattr(agent, "_save_trajectory", MagicMock())
    monkeypatch.setattr(agent, "_cleanup_task_resources", MagicMock())
    return agent


def _run(agent, reply, display_kind, *, needs_reply=False):
    agent.client.chat.completions.create.side_effect = lambda **_kw: _text_response(reply)
    agent._silence_marker_needs_reply = needs_reply
    result = agent.run_conversation("[process completed] Background task finished.",
                                    conversation_history=[], persist_user_display_kind=display_kind)
    assistant_rows = [m for m in result["messages"] if m.get("role") == "assistant"]
    assert len(assistant_rows) == 1
    return result["final_response"], assistant_rows[0]["content"]


@pytest.mark.parametrize("display_kind", ["process_complete", "internal_notification", "async_delegation_complete"])
def test_machinery_degenerate_run_stores_bare_marker(loop_agent, display_kind):
    final, stored = _run(loop_agent, DEGENERATE, display_kind)
    assert final == "[SILENT]"
    assert stored == "[SILENT]"


@pytest.mark.parametrize("display_kind", ["process_complete", "internal_notification", "async_delegation_complete"])
@pytest.mark.parametrize("reply", [STATUS_NOTE, "[SILENT] nothing new", "`[SILENT]` nothing new"])
def test_machinery_silence_note_is_not_delivered_but_kept(loop_agent, display_kind, reply):
    final, stored = _run(loop_agent, reply, display_kind)
    assert final == "[SILENT]"
    assert stored == reply


@pytest.mark.parametrize("reply", ["Build finished: 3 tests failed.", "Report line\n[SILENT]", "[审核] 发现问题"])
def test_machinery_turn_real_reply_is_untouched(loop_agent, reply):
    final, stored = _run(loop_agent, reply, "process_complete")
    assert final == reply
    assert stored == reply


@pytest.mark.parametrize(("reply", "note"), [
    ("[SILENT]Blocked? No — waiting for CI", "Blocked? No — waiting for CI"),
    (STATUS_NOTE, STATUS_NOTE[len("[SILENT]"):]), ("`[SILENT]` nothing new", "nothing new"),
])
def test_owed_reply_delivers_and_stores_the_note(loop_agent, reply, note):
    final, stored = _run(loop_agent, reply, None, needs_reply=True)
    assert final == note
    assert stored == note


def test_owed_reply_degenerate_run_is_the_bare_marker(loop_agent):
    final, stored = _run(loop_agent, DEGENERATE, None, needs_reply=True)
    assert final == "[SILENT]"
    assert stored == "[SILENT]"


@pytest.mark.parametrize("reply", ["All good, shipping.", "Report line\n[SILENT]", "[审核] 发现问题"])
def test_owed_reply_real_reply_is_untouched(loop_agent, reply):
    final, stored = _run(loop_agent, reply, None, needs_reply=True)
    assert final == reply
    assert stored == reply


@pytest.mark.parametrize("reply", [DEGENERATE, STATUS_NOTE])
def test_turn_not_owed_a_reply_is_untouched(loop_agent, reply):
    # Cron, CLI and unaddressed turns: the host did not ask for a reply, and cron has its own rule.
    final, stored = _run(loop_agent, reply, None)
    assert final == reply
    assert stored == reply
