"""Text a chat gets outside the normal turn delivery (/bg, /btw, /compress, automatic compaction) carries
no credential from the provider error or the reply it quotes."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agent.compaction.context_compressor import ContextCompressor
from gateway.config import Platform
from gateway.platforms.base import BasePlatformAdapter
from gateway.session import SessionSource
from gateway.slash_commands_session import _manual_compression_reply_lines
from hermes_constants import get_hermes_home
from tests.gateway.test_background_command import _make_event, _make_runner

KEY = "sk-" + "proj-" + "Ab3dE6fG9h" * 4
JWT = ".".join(["eyJhbGciOiJIUzI1NiJ9", "eyJ1cmwiOiJhL2IucG5nIn0", "Ab3dE6fG9h" * 3])


@pytest.fixture(autouse=True)
def _redaction_switched_off(monkeypatch):
    """A chat is a remote reader: the scrub holds with ``security.redact_secrets`` off."""
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", False)


@pytest.fixture(autouse=True)
def image_fetch(monkeypatch):
    """Stands in for the download of a linked image. An ordinary link must reach the adapter without one."""
    fetch = AsyncMock(return_value="/cache/img_1.jpg")
    monkeypatch.setattr("gateway.run_background.cache_image_from_url", fetch)
    return fetch


async def _bg_adapter(result: dict | Exception, platform=Platform.TELEGRAM, prompt="say hello"):
    runner, adapter = _make_runner(), AsyncMock()
    adapter.extract_media = BasePlatformAdapter.extract_media
    adapter.extract_images = BasePlatformAdapter.extract_images
    runner.adapters[platform] = adapter
    runner._delivery_adapter_for = lambda _source: adapter
    source = SessionSource(platform=platform, user_id="12345", chat_id="67890")
    agent = MagicMock()
    agent.run_conversation.side_effect = [result if isinstance(result, Exception) else {"messages": [], **result}]
    with patch("gateway.run._resolve_runtime_agent_kwargs", return_value={"api_key": "test-key"}), \
            patch("gateway.run._load_gateway_config", return_value={}), patch("run_agent.AIAgent", return_value=agent):
        await runner._run_background_task(prompt, source, "bg_test")
    assert agent.run_conversation.call_args.kwargs["user_message"] == prompt
    return adapter


async def _bg_text(result: dict, platform=Platform.TELEGRAM) -> str:
    adapter = await _bg_adapter(result, platform)
    adapter.send.assert_called_once()
    return adapter.send.call_args.kwargs["content"]


@pytest.mark.asyncio
@pytest.mark.parametrize("result, visible", [
    ({"final_response": f"The key in the file is {KEY}."}, "The key in the file is"),
    ({"final_response": "", "error": f"could not start: {KEY}"}, "could not start"),
])
async def test_background_result_is_scrubbed(result, visible):
    text = await _bg_text(result)
    assert visible in text and KEY not in text, text


@pytest.mark.asyncio
async def test_background_provider_error_becomes_the_category_reply():
    text = await _bg_text({"final_response": "", "error": f"HTTP 401: Incorrect API key provided: {KEY} (host llm.internal.test)"})
    assert "llm.internal.test" not in text and "HTTP 401" not in text and KEY not in text, text


@pytest.mark.asyncio
async def test_background_attachments_survive_a_replaced_text():
    file = get_hermes_home() / "cache" / "documents" / "page.pdf"
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_bytes(b"%PDF-1.4 page")
    adapter = await _bg_adapter({
        "failed": True, "final_response": f"HTTP 401: refused ![shot {KEY}](https://example.test/a.png)\nMEDIA:{file}"})
    assert "HTTP 401" not in adapter.send.call_args.kwargs["content"]
    assert adapter.send_document.call_args.kwargs["file_path"] == str(file)
    image = adapter.send_image.call_args.kwargs
    assert image["image_url"] == "https://example.test/a.png" and "shot" in image["caption"] and KEY not in image["caption"]


@pytest.mark.asyncio
@pytest.mark.parametrize("reply, text, caption", [
    ("![HTTP 404 page screenshot](https://example.test/a.png)", None, "HTTP 404 page screenshot"),
    ("![](https://example.test/a.png)HTTP 200 check output attached", "HTTP 200 check output attached", ""),
    ("HTTP 404 on /about, the other pages load ![](https://example.test/a.png)", "HTTP 404 on /about, the other pages load", ""),
])
async def test_background_answer_that_starts_with_an_http_status_is_kept(reply, text, caption):
    adapter = await _bg_adapter({"final_response": reply})
    assert adapter.send_image.call_args.kwargs["caption"] == caption
    if text is None:
        adapter.send.assert_not_called()
    else:
        assert text in adapter.send.call_args.kwargs["content"]


@pytest.mark.asyncio
@pytest.mark.parametrize("tag", ["![shot]({})", '<img src="{}">'], ids=["markdown", "html"])
async def test_background_image_link_is_scrubbed(tag, image_fetch):
    image_fetch.side_effect = ValueError("no image there")
    url = f"https://example.test/a.png?w=9&api_key={KEY}"
    reply = {"final_response": tag.format(url)}
    sent = (await _bg_adapter(reply)).send_image.call_args.kwargs["image_url"]
    assert sent.startswith("https://example.test/a.png?w=9&api_key=") and KEY not in sent, sent
    assert (await _bg_adapter(reply, Platform.WEBHOOK)).send_image.call_args.kwargs["image_url"] == url


@pytest.mark.asyncio
@pytest.mark.parametrize("query", [f"token={JWT}", "X-Amz-Credential=AKIAIOSFODNN7EXAMPLE%2Fs3&X-Amz-Signature=ab12", "offset=+1000000000"],
                         ids=["jwt", "s3", "digits"])
async def test_background_image_whose_link_the_scrub_changes_is_still_shown(query, image_fetch):
    url = f"https://example.test/a.png?{query}"
    adapter = await _bg_adapter({"final_response": f"![shot {KEY}]({url})"})
    image_fetch.assert_awaited_once_with(url)
    adapter.send_image.assert_not_called()
    sent = adapter.send_image_file.call_args.kwargs
    assert sent["image_path"] == "/cache/img_1.jpg" and "shot" in sent["caption"] and KEY not in sent["caption"]


# A key that is whole within the 60 characters a notice quotes, and one the cut goes through.
QUOTED_KEYS = [(f"use {KEY} please", KEY[:20]), ("x" * 41 + " AKIAIOSFODNN7EXAMPLE to list the buckets", "AKIAIOSFODNN7EXAM")]


@pytest.mark.asyncio
@pytest.mark.parametrize("prompt, leak", QUOTED_KEYS, ids=["whole", "cut"])
@pytest.mark.parametrize("result", [{"final_response": "Done."}, {"final_response": ""}, RuntimeError("boom")],
                         ids=["answer", "no-response", "failed"])
async def test_background_notices_mask_a_key_in_the_quoted_prompt(result, prompt, leak):
    async def notice(platform):
        adapter = await _bg_adapter(result, platform, prompt)
        return adapter.emit_warning.call_args.args[1] if isinstance(result, Exception) else adapter.send.call_args.kwargs["content"]
    text = await notice(Platform.TELEGRAM)
    assert prompt[:4] in text and leak not in text, text
    assert leak in await notice(Platform.WEBHOOK)


@pytest.mark.asyncio
@pytest.mark.parametrize("prompt, leak", QUOTED_KEYS, ids=["whole", "cut"])
async def test_background_start_notice_masks_a_key_in_the_quoted_prompt(prompt, leak):
    async def notice(platform):
        runner = _make_runner()
        runner._run_background_task = AsyncMock()
        runner._session_key_for_source = lambda _source: "k"
        runner._reply_anchor_for_event = lambda _event: None
        text = await runner._handle_background_command(_make_event(text=f"/bg {prompt}", platform=platform))
        assert runner._run_background_task.call_args.args[0] == prompt
        return text
    text = await notice(Platform.TELEGRAM)
    assert prompt[:4] in text and leak not in text, text
    assert leak in await notice(Platform.WEBHOOK)


@pytest.mark.asyncio
async def test_background_result_for_a_program_stays_raw():
    text = await _bg_text({"final_response": f"The key is {KEY}."}, Platform.WEBHOOK)
    assert KEY in text


async def _btw_texts(question: str, platform=Platform.TELEGRAM, **answer) -> tuple[str, str]:
    """The start notice and the reply of one /btw."""
    runner, adapter = _make_runner(), AsyncMock()
    store = AsyncMock()
    store.get_or_create_session.return_value = MagicMock(session_id="s1")
    store.load_transcript.return_value = [{"role": "user", "content": "read .env"}, {"role": "assistant", "content": "done"}]
    store._store = runner.session_store
    runner._async_session_store = store
    runner._resolve_session_agent_runtime = MagicMock(return_value=(
        "m", {"api_key": "k", "provider": "p", "base_url": "u", "api_mode": "chat_completions"}))
    runner._reply_anchor_for_event = MagicMock(return_value=None)
    runner._thread_metadata_for_source = MagicMock(return_value=None)
    runner._delivery_adapter_for = MagicMock(return_value=adapter)
    with patch("agent.side_question.answer_side_question", **answer) as ask:
        started = await runner._handle_btw_command(_make_event(text=f"/btw {question}", platform=platform))
        for task in list(runner._background_tasks):
            await task
    assert ask.call_args.args[0] == question
    return started, adapter.send.call_args.args[1]


async def _btw_text(question: str = "which key?", platform=Platform.TELEGRAM, **answer) -> str:
    return (await _btw_texts(question, platform, **answer))[1]


@pytest.mark.asyncio
@pytest.mark.parametrize("question, leak", QUOTED_KEYS, ids=["whole", "cut"])
@pytest.mark.parametrize("answer", [{"return_value": "yes"}, {"side_effect": RuntimeError("boom")}], ids=["answer", "error"])
async def test_side_question_notices_mask_a_key_in_the_quoted_question(answer, question, leak):
    for text in await _btw_texts(question, **answer):
        assert question[:4] in text and leak not in text, text
    for text in await _btw_texts(question, Platform.WEBHOOK, **answer):
        assert leak in text, text


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", [{"return_value": f"it was {KEY}"}, {"side_effect": RuntimeError(f"refused {KEY}")}],
                         ids=["answer", "error"])
async def test_side_question_reply_is_scrubbed(answer):
    text = await _btw_text(f"is it {KEY}?", **answer)
    assert ("it was" in text or "refused" in text) and KEY not in text, text


@pytest.mark.asyncio
async def test_side_question_provider_error_becomes_the_category_reply():
    error = RuntimeError(f"HTTP 401: Unauthorized for {KEY} (host llm.internal.test)")
    text = await _btw_text(side_effect=error)
    assert "which key?" in text and "/login" in text and "HTTP 401" not in text and "llm.internal.test" not in text, text
    assert str(error) in await _btw_text(side_effect=error, platform=Platform.WEBHOOK)


@pytest.mark.asyncio
async def test_side_question_answer_that_starts_with_an_http_status_is_kept():
    assert "HTTP 502 from the proxy" in await _btw_text("which status?", return_value="HTTP 502 from the proxy")


def _engine_with_aux_failure() -> ContextCompressor:
    engine = ContextCompressor(model="gpt-4o", config_context_length=128_000, quiet_mode=True)
    engine._last_aux_model_failure_model = "aux-model"
    engine._last_aux_model_failure_error = f"HTTP 401: Incorrect API key provided: {KEY}"
    return engine


def test_manual_compression_reply_masks_the_compression_model_error():
    lines = _manual_compression_reply_lines(
        {"headline": "Compressed", "token_line": "100 -> 60", "note": ""}, _engine_with_aux_failure(), None)
    assert "aux-model" in lines[-1] and "HTTP 401" in lines[-1] and KEY not in lines[-1], lines


@pytest.mark.asyncio
async def test_automatic_compaction_notice_masks_the_compression_model_error():
    runner, sent = _make_runner(), []
    runner._hmwa_hygiene_adopt_transcript = AsyncMock(return_value=(False, True, 1, 1))
    runner._hmwa_hygiene_notify = AsyncMock(side_effect=lambda _source, _meta, text, _what: sent.append(text))
    attempt = SimpleNamespace(agent=SimpleNamespace(context_compressor=_engine_with_aux_failure()), meta={},
                              commit_fence=SimpleNamespace(is_cancelled=False))
    with patch("gateway.run._reset_hygiene_failure_streak"):
        await runner._hmwa_hygiene_apply_result(
            attempt, None, [], [], SimpleNamespace(msg_count=9, approx_tokens=9), session_entry=None,
            session_key="k", source=None, _quick_key="k", run_generation=1)
    assert len(sent) == 1 and "aux-model" in sent[0] and KEY not in sent[0], sent


@pytest.mark.asyncio
async def test_failed_compress_command_masks_the_exception():
    runner = _make_runner()
    entry = MagicMock(session_id="s1")
    store = AsyncMock()
    store.get_or_create_session.return_value = entry
    store.load_transcript.return_value = [{"role": "user", "content": str(i)} for i in range(8)]
    store._store = runner.session_store
    runner._async_session_store = store
    runner._run_manual_compression = AsyncMock(side_effect=RuntimeError(f"rejected {KEY}"))
    text = str(await runner._handle_compress_command(_make_event(text="/compress")))
    assert "rejected" in text and KEY not in text, text


@pytest.mark.asyncio
async def test_failed_codex_compress_masks_the_exception():
    from gateway.slash_commands_session import _compress_codex_app_server_outcome as compress
    agent = MagicMock(context_compressor=_engine_with_aux_failure())
    agent._compress_context.side_effect = RuntimeError(f"rejected {KEY}")

    async def run(fn):
        return fn()
    runner = SimpleNamespace(_cached_agent_for=lambda *_a, **_k: agent, _run_in_executor_with_context=run)
    outcome = await compress(runner, "k", "s1")
    assert KEY not in outcome.text and "rejected" in outcome.text, outcome
