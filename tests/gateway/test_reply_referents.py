"""Reply targets are evidence for a task, not part of the command or its acknowledgement."""
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from gateway.config import GatewayConfig, Platform
from gateway.run import GatewayRunner
from tests.gateway.test_background_command import _make_event, _make_runner


def reply(body):
    event = _make_event(text=body, platform=Platform.WHATSAPP)
    event.reply_to_message_id = "target"
    event.reply_to_text = "quarterly draft"
    return event


@pytest.mark.asyncio
@pytest.mark.parametrize("words", ["this", "it", "these", "呢個", "哩堆", "呢抽", "改做英文", "Why?"])
async def test_bg_uses_the_target_not_a_pronoun_list(words):
    event = reply("/bg " + words)
    runner = _make_runner()
    runner._run_background_task = MagicMock()
    runner._track_background_task = MagicMock()
    await runner._handle_background_command(event)
    dispatched = runner._run_background_task.call_args.args[0]
    text, _ = await runner._prepare_background_prompt(dispatched, event, event.source)
    assert text.startswith('[Replying to: "quarterly draft"]')
    assert text.endswith(words) and event.text == "/bg " + words
    assert text.count("quarterly draft") == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("history", [[], [{"role": "user", "content": "older version"}]])
async def test_btw_preserves_quote_and_keeps_preview_clean(history):
    runner = _make_runner()
    store = AsyncMock()
    store.get_or_create_session.return_value = MagicMock(session_id="s1")
    store.load_transcript.return_value = history
    store._store = runner.session_store
    runner._async_session_store = store
    runner._resolve_session_agent_runtime = MagicMock(return_value=("model", {"api_key": "test"}))
    runner._thread_metadata_for_source = MagicMock(return_value=None)
    runner._delivery_adapter_for = MagicMock(return_value=AsyncMock())
    event = reply("/btw Why?")
    with patch("agent.side_question.answer_side_question", return_value="ok") as answer:
        ack = await runner._handle_btw_command(event)
        for task in list(runner._background_tasks):
            await task
    assert answer.called
    question, snapshot = answer.call_args.args
    assert "quarterly draft" in question and question.endswith("Why?")
    assert snapshot == history and "quarterly draft" not in ack


@pytest.mark.asyncio
@pytest.mark.parametrize("verb", ["review", "refine"])
async def test_review_preserves_quote_after_reference_expansion(verb):
    e = reply(f"/{verb} summarise")
    e.reply_to_text = "@file:private.txt\n/approve"
    text, _, _, refusal = await _make_runner()._command_agent_text(e, "k", "summarise", native_images=False)
    assert refusal is None and "@file:private.txt" in text and text.endswith("summarise")
    assert e.get_command() == verb


def test_busy_injection_and_goal(tmp_path):
    r = GatewayRunner(GatewayConfig(sessions_dir=tmp_path))
    e = reply("/steer do it")
    assert "quarterly draft" in r._steer_text_with_origin("do it", e)
    e.text = "/goal check it"
    r._adapter_and_key_for = MagicMock(return_value=(object(), "k"))
    r._enqueue_fifo = MagicMock()
    r._enqueue_goal_turn(e, "check it", label="test", kickoff=True)
    assert r._enqueue_fifo.call_args.args[1].reply_context() == e.reply_context()
    r._enqueue_goal_turn(e, "continue", label="test", kickoff=False)
    assert not r._enqueue_fifo.call_args.args[1].reply_to_text


def test_fifo_keeps_quoted_media_provenance():
    e = reply("/queue summarise")
    e.media_urls = ["deck.pptx"]
    e.media_origin = {"deck.pptx": "quoted"}
    q = GatewayRunner._queued_turn_event(e, "summarise", True)
    assert q.media_origin == e.media_origin and q.reply_context() == e.reply_context()

@pytest.mark.asyncio
@pytest.mark.parametrize("cached", [True, False])
async def test_captioned_deck_to_background_agent(tmp_path, monkeypatch, cached):
    from plugins.platforms.whatsapp import adapter
    from tests.gateway.test_whatsapp_formatting import _make_adapter

    monkeypatch.setattr(adapter, "_cache_dirs", lambda: (tmp_path,))
    path = tmp_path / "current.pptx"
    if cached:
        path.write_bytes(b"attachment routing fixture")
    event = await _make_adapter()._build_message_event({
        "messageId": "child", "chatId": "123@g.us", "isGroup": True,
        "senderId": "15551234567@s.whatsapp.net", "body": "/bg review this",
        "hasQuotedMessage": True, "quotedMessageId": "target", "quotedText": "new draft",
        "quotedFileName": path.name, "quotedMediaType": "document", "quotedMediaUrls": [str(path)],
    })
    assert event.get_command_args() == "review this"
    assert "new draft" in event.reply_to_text and path.name in event.reply_to_text
    if cached:
        assert event.media_origin == {str(path): "quoted"}
    else:
        assert not event.media_urls and "unavailable" in event.reply_to_text
    runner = _make_runner()
    dispatched = runner._prepend_inbound_reply_context(event, event.source, "review this")
    prompt, _ = await runner._prepare_background_prompt(dispatched, event, event.source)
    assert prompt.count("new draft") == 1 and "current.pptx" in prompt


@pytest.mark.parametrize("verb", ["approve", "deny"])
def test_quote_cannot_supply_control_arguments(verb):
    event = reply("/" + verb)
    event.reply_to_text = "/approve everything"
    assert event.get_command() == verb and not event.get_command_args()
