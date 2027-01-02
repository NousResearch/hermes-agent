"""Text a chat gets outside the normal turn delivery (/bg, /btw, /compress, automatic compaction) carries
no credential from the provider error or the reply it quotes."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agent.compaction.context_compressor import ContextCompressor
from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import BasePlatformAdapter, SendResult, cache_image_from_bytes
from gateway.run import _sanitize_gateway_final_response
from gateway.session import SessionSource
from gateway.slash_commands_session import _manual_compression_reply_lines
from hermes_constants import get_hermes_home
from tests.gateway.test_background_command import _make_event, _make_runner

KEY = "sk-" + "proj-" + "Ab3dE6fG9h" * 4
JWT = ".".join(["eyJhbGciOiJIUzI1NiJ9", "eyJ1cmwiOiJhL2IucG5nIn0", "Ab3dE6fG9h" * 3])

PNG = b"\x89PNG\r\n\x1a\n" + b"\0" * 16


@pytest.fixture(autouse=True)
def _redaction_switched_off(monkeypatch):
    """A chat is a remote reader: the scrub holds with ``security.redact_secrets`` off."""
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", False)


@pytest.fixture(autouse=True)
def image_fetch(monkeypatch):
    """Stands in for the download of a linked image. An ordinary link must reach the adapter without one."""
    fetch = AsyncMock(side_effect=lambda _url: cache_image_from_bytes(PNG))
    monkeypatch.setattr("gateway.run_background.cache_image_from_url", fetch)
    return fetch


async def _bg_adapter(result: dict | Exception, platform=Platform.TELEGRAM, prompt="say hello", adapter=None):
    runner = _make_runner()
    if adapter is None:
        adapter = AsyncMock()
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
    sent = (await _bg_adapter(reply)).send.call_args.kwargs["content"]
    assert sent.startswith("shot\n") == tag.startswith("!"), sent
    sent = sent.removeprefix("shot\n")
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
    assert "shot" in sent["caption"] and KEY not in sent["caption"]
    # Adapters declare the image type by the file name.
    assert Path(sent["image_path"]).suffix == ".png" and Path(sent["image_path"]).read_bytes() == PNG
    adapter.send.assert_not_called()


KEYED_IMAGE = {"final_response": f"![shot](https://example.test/a.png?w=9&api_key={KEY})"}


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome, shown", [
    (SendResult(success=True), None),
    (SendResult(success=False, error="Missing Permissions"), "shot\nhttps://example.test/a.png?w=9&api_key="),
    (RuntimeError("connection lost"), "shot\nhttps://example.test/a.png?w=9&api_key="),
    (SendResult(success=False, raw_response={"failure_notice_sent": False}), "shot\nhttps://example.test/a.png?w=9&api_key="),
    (SendResult(success=False, raw_response={"caption_sent": True}), "https://example.test/a.png?w=9&api_key="),
    (SendResult(success=False, raw_response={"failure_notice_sent": True}), None),
    (SendResult(success=False, raw_response={"delivery_uncertain": True}), None),
    (SendResult(success=False, raw_response={"ambiguous": True}), None),
    (SendResult(success=False, error="slack egress declined: target is not an approved destination"), None),
], ids=["delivered", "rejected", "raised", "notice-failed", "caption-shown", "notice-shown", "uncertain", "ambiguous", "refused-chat"])
async def test_background_image_file_that_does_not_arrive_leaves_its_masked_link(outcome, shown):
    adapter = AsyncMock(send_image_file=AsyncMock(side_effect=[outcome]))
    adapter.extract_media = BasePlatformAdapter.extract_media
    adapter.extract_images = BasePlatformAdapter.extract_images
    await _bg_adapter(KEYED_IMAGE, adapter=adapter)
    adapter.send_image_file.assert_awaited_once()
    if shown is None:
        adapter.send.assert_not_called()
    else:
        text = adapter.send.call_args.kwargs["content"]
        assert adapter.send.await_count == 1 and text.startswith(shown) and KEY not in text, text


def _warnings(monkeypatch, on: bool) -> None:
    monkeypatch.setattr("gateway.warning_notifications.warning_notifications_enabled", lambda *_a, **_k: on)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure, warnings_on, shown", [
    ("refused", True, ["shot\nhttps://"]),
    ("too-large", True, [" MB"]),
    ("too-large", False, ["shot", "https://"]),
    ("dropped", True, ["shot", "https://"]),
])
async def test_discord_upload_failure_says_everything_once(failure, warnings_on, shown, monkeypatch):
    from tests.gateway.test_discord_send import DiscordAdapter
    _warnings(monkeypatch, warnings_on)
    texts = []

    async def post(content=None, files=None, **_kwargs):
        if files and failure == "refused":
            raise RuntimeError("403 Forbidden: Missing Permissions")
        texts.append(content)
        return SimpleNamespace(id=1, attachments=[])

    discord = DiscordAdapter(PlatformConfig(enabled=True, token="***"))
    channel = SimpleNamespace(id=67890, send=post)
    discord._client = SimpleNamespace(get_channel=lambda _id: channel, fetch_channel=AsyncMock(return_value=channel))
    if failure == "too-large":
        monkeypatch.setattr(discord, "_discord_upload_limit_bytes", lambda _channel: 1)
    await _bg_adapter(KEYED_IMAGE, Platform.DISCORD, adapter=discord)
    assert len(texts) == len(shown) and all(want in text for want, text in zip(shown, texts)), texts
    assert KEY not in "".join(texts) and "".join(texts).count("shot") <= 1, texts


@pytest.mark.asyncio
@pytest.mark.parametrize("warnings_on, notice_lands, shown", [
    (True, True, ["/setup-files"]), (False, True, ["shot", "https://"]), (True, False, ["shot\nhttps://"]),
])
async def test_google_chat_upload_failure_says_everything_once(warnings_on, notice_lands, shown, monkeypatch):
    from tests.gateway.test_google_chat import GoogleChatAdapter, _base_config
    _warnings(monkeypatch, warnings_on)
    texts = []

    async def create(_chat_id, body):
        if "/setup-files" in body["text"] and not notice_lands:
            raise RuntimeError("503")
        texts.append(body["text"])
        return SendResult(success=True, message_id="m1")

    chat = GoogleChatAdapter(_base_config())
    monkeypatch.setattr(chat, "_acquire_user_chat_api", AsyncMock(return_value=(None, None)))
    monkeypatch.setattr(chat, "_create_message", create)
    await _bg_adapter(KEYED_IMAGE, chat.platform, adapter=chat)
    assert len(texts) == len(shown) and all(want in text for want, text in zip(shown, texts)), texts
    assert KEY not in "".join(texts) and "".join(texts).count("shot") <= 1, texts


@pytest.mark.asyncio
async def test_adapter_without_file_sending_does_not_repeat_the_caption_when_warnings_are_off(monkeypatch):
    from tests.gateway.test_google_chat import GoogleChatAdapter, _base_config
    _warnings(monkeypatch, False)
    chat = GoogleChatAdapter(_base_config())
    send = AsyncMock(return_value=SendResult(success=True))
    monkeypatch.setattr(chat, "send", send)
    monkeypatch.setattr(chat, "send_image_file", lambda **kw: BasePlatformAdapter.send_image_file(chat, **kw))
    await _bg_adapter(KEYED_IMAGE, chat.platform, adapter=chat)
    texts = [call.kwargs.get("content") or call.args[1] for call in send.await_args_list]
    assert texts[0] == "shot" and texts[1].startswith("https://") and len(texts) == 2, texts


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


def _status_error(status: int, message: str, /, **fields) -> RuntimeError:
    """Worded as the OpenAI and Anthropic SDKs word a refused request."""
    return RuntimeError(f"Error code: {status} - " + str({"error": {"message": message, **fields}, "user_id": "user_TEST4411"}))


OPENAI_QUOTA = "You exceeded your current quota, please check your plan and billing details."


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [
    _status_error(402, "Insufficient credits. Add more using https://openrouter.ai/settings/credits", code=402),
    _status_error(402, "This request requires more credits, or fewer max_tokens.", code=402),
    _status_error(402, "Insufficient Balance", type="unknown_error", code="invalid_request_error"),
    _status_error(400, "Your credit balance is too low to access the Anthropic API. Please go to Plans & Billing.",
                  type="invalid_request_error"),
    _status_error(429, OPENAI_QUOTA, code="insufficient_quota"),
    _status_error(403, "Workspace monthly budget of $30.00 exceeded. Contact your org admin.", code=403),
    _status_error(429, "Request refused", code="terminal_quota_exhausted"),
    _status_error(429, "Add credits and try again", code="credit_balance_exhausted"),
    _status_error(429, "Request refused", code="project_spend_limit_exceeded"),
    _status_error(429, "Request refused", code="organization_spend_limit_exceeded"),
    _status_error(429, "Request refused", code="organization_usage_limit_exceeded"),
    _status_error(429, "Request refused", code="insufficient_credits"),
    _status_error(403, "You have run out of credits", type="permission_error", code="personal-team-blocked:spending-limit"),
    _status_error(403, "Budget limit exceeded (monthly limit)", type="permission_error", code="insufficient_quota"),
    _status_error(402, "Request refused", type="permission_error", code="insufficient_credits"),
], ids=["openrouter", "openrouter-max-tokens", "deepseek", "anthropic", "openai", "openrouter-budget", "code-terminal-quota",
        "code-credit-balance", "code-project-spend", "code-org-spend", "code-org-usage", "code-credits", "xai",
        "permission-budget", "permission-402"])
async def test_side_question_says_that_the_balance_is_used_up(error):
    text = await _btw_text(side_effect=error)
    assert "balance or quota is used up" in text and "/model" in text, text
    assert "Error code" not in text and "user_TEST4411" not in text and "http" not in text, text
    # A normal turn that ends in the same raw error.
    turn = _sanitize_gateway_final_response(Platform.TELEGRAM, str(error))
    assert turn.startswith("⚠️ Your AI model service balance") and turn in text, turn
    assert str(error) in await _btw_text(side_effect=error, platform=Platform.WEBHOOK)


@pytest.mark.parametrize("error, reply", [
    (_status_error(429, f"{OPENAI_QUOTA} Please retry in 34s."), "rate-limiting"),
    (_status_error(402, "Usage limit reached, try again in 5 minutes"), "resets in"),
    (_status_error(402, "Usage limit reached", resets_in_seconds=3600), "resets in ~1h"),
    (_status_error(429, OPENAI_QUOTA, resets_in_seconds=3600), "resets in ~1h"),
    (_status_error(429, "Insufficient balance, please retry later"), "rate-limiting"),
    (_status_error(402, "Too many running requests", metadata={"reason": "in_flight_budget_exhausted"}), "kept failing"),
    (_status_error(400, "The prompt is 402 tokens too long"), "kept failing"),
    (_status_error(401, "Your account is deactivated"), "/login"),
    (_status_error(402, "Workspace refused", code="deactivated_workspace"), "kept failing"),
    (_status_error(402, "Your plan does not include this model"), "kept failing"),
    (_status_error(402, "Request refused", code="model_not_supported_on_free_tier"), "kept failing"),
    (_status_error(402, "This model is not supported on the free tier"), "kept failing"),
    (_status_error(402, "You're out of extra usage"), "kept failing"),
    (_status_error(403, 'Combo "a" is not allowed for this API key', type="permission_error", code="insufficient_quota"), "rate-limiting"),
    (_status_error(403, "Not allowed for this API key", type="permission_denied", code="payment_required"), "kept failing"),
    (_status_error(429, OPENAI_QUOTA, reset_at=1999999999), "rate-limiting"),
    (_status_error(429, OPENAI_QUOTA, resets_at="2033-05-18T03:33:19Z"), "rate-limiting"),
    (_status_error(429, f"{OPENAI_QUOTA} TPM exhausted"), "rate-limiting"),
    (_status_error(402, "Spending limit reached, try again in 5 minutes"), "resets in ~5 min"),
    (_status_error(403, "Workspace monthly budget exceeded", resets_in_seconds=7200), "resets in ~2h"),
    (_status_error(403, "Refused", code="organization_spend_limit_exceeded", resets_in_seconds=7200), "resets in ~2h"),
    (_status_error(403, "Refused", code="member_spend_cap_exceeded", resets_in_seconds=7200), "resets in ~2h"),
    (_status_error(403, "Workspace monthly budget exceeded", type="permission_error", resets_in_seconds=7200), "resets in ~2h"),
    (_status_error(402, "Usage limit reached. Please try again later."), "rate-limiting"),
    (_status_error(429, OPENAI_QUOTA, status="RESOURCE_EXHAUSTED"), "rate-limiting"),
    (_status_error(429, OPENAI_QUOTA, details=[{"retryDelay": "34s"}]), "rate-limiting"),
    (_status_error(429, OPENAI_QUOTA, retry_after=3600), "rate-limiting"),
    (_status_error(429, OPENAI_QUOTA, reset_at="Wed, 18 May 2033 03:33:19 GMT"), "rate-limiting"),
    (_status_error(429, OPENAI_QUOTA, reset_at=1999999999, type="quota"), "rate-limiting"),
    (_status_error(402, "Usage limit reached, try again in a few minutes"), "rate-limiting"),
    (_status_error(429, "Insufficient balance, try again in a few minutes"), "rate-limiting"),
    (_status_error(402, "Daily quota exceeded, your budget reopens. Try again tomorrow."), "rate-limiting"),
    (_status_error(402, "Quota exceeded, please try again"), "rate-limiting"),
    (_status_error(402, "Usage limit reached for the current 5-hour window"), "rate-limiting"),
    (_status_error(402, "Usage limit reached for the current 5h window"), "rate-limiting"),
    (_status_error(429, f"{OPENAI_QUOTA} Insufficient balance. Wait until midnight UTC."), "rate-limiting"),
    (_status_error(402, "Daily limit reached. Try again tomorrow."), "rate-limiting"),
    (_status_error(402, "Requests per min exceeded."), "rate-limiting"),
    (f"API call failed: 429 RESOURCE_EXHAUSTED. {OPENAI_QUOTA}", "rate-limiting"),
    (_status_error(402, "Quota exceeded, 3 requests remaining"), "rate-limiting"),
    (_status_error(400, "You have reached your specified API usage limits. You will regain access on 2033-09-01 at 00:00 UTC."),
     "rate-limiting"),
    (_status_error(429, "You have reached your API usage limits. You will regain access on 2033-09-01.",
                   details={"error_code": "enforced_spend_limit_reached"}), "rate-limiting"),
    (_status_error(429, f"Rate limit reached for requests per min (RPM). {OPENAI_QUOTA}"), "rate-limiting"),
    (_status_error(402, "Usage limit reached, resets 3pm (Asia/Tokyo)"), "rate-limiting"),
    (_status_error(402, "Usage limit reached, resets 23:52"), "rate-limiting"),
    (_status_error(429, "Refused, resets Nov 20, 3pm", code="organization_spend_limit_exceeded"), "rate-limiting"),
    (_status_error(429, "Refused, resets 3:30pm", code="organization_spend_limit_exceeded"), "rate-limiting"),
    (_status_error(429, "Refused. Your limit resets on November 20.", code="organization_spend_limit_exceeded"), "rate-limiting"),
    (_status_error(429, "Refused. Your limit resets on 2033-01-01.", code="organization_spend_limit_exceeded"), "rate-limiting"),
], ids=["retry-named", "window-named", "window-field", "window-field-429", "429-retry", "credit-on-hold", "402-tokens", "deactivated",
        "deactivated-workspace", "plan-without-model", "free-tier", "free-tier-prose", "extra-usage", "permission-quota-code", "permission-denied",
        "reset-at", "resets-at", "minute-window", "spending-limit-window", "monthly-budget-window",
        "spend-code-window", "spend-cap-window", "permission-budget-window", "later",
        "google-exhausted", "google-delay", "retry-after-field", "http-date", "reset-at-first", "few-minutes", "429-few-minutes", "tomorrow", "bare-try-again",
        "named-window", "short-window", "wait-until", "daily-limit", "402-per-min", "google-text", "requests-left", "anthropic-date", "anthropic-cap-date", "per-min",
        "clock", "clock-24h", "calendar-date", "clock-minutes", "on-date", "iso-date"])
def test_an_error_that_is_not_about_a_spent_balance_keeps_its_reply(error, reply):
    text = _sanitize_gateway_final_response(Platform.TELEGRAM, str(error))
    assert reply in text and "balance" not in text, text


@pytest.mark.parametrize("error", [
    _status_error(402, "Insufficient credits. Add more and try again."),
    _status_error(402, "Insufficient credits, 0 requests remaining"),
    _status_error(402, "Budget limit exceeded. Add credits and try again."),
    _status_error(429, "Insufficient credits. Top up and retry.", code=429),
    _status_error(429, "Request refused. Do not wait.", code="credit_balance_exhausted"),
    _status_error(429, "Request refused", code="insufficient_credits", resets_at=None),
    _status_error(429, "Insufficient credits, 0 requests remaining"),
    _status_error(429, "Insufficient credits for this context window", request_id="req_wait123"),
    _status_error(429, "Insufficient balance. Awaiting payment for periodic billing."),
    _status_error(429, "Insufficient balance, please try again"),
    _status_error(429, "Insufficient balance", reset_at=0),
    _status_error(429, "Insufficient balance", resets_at="2020-01-01T00:00:00Z", retry_after=0),
    _status_error(429, OPENAI_QUOTA, code="insufficient_quota", retry_after=20),
    _status_error(429, "You have reached your API usage limits.", type="rate_limit_error",
                  details={"error_code": "enforced_spend_limit_reached"}),
    _status_error(429, "Your project has exceeded its monthly spending cap.", status="RESOURCE_EXHAUSTED"),
    _status_error(429, "Your project has exceeded its monthly spending cap. Please try again later.", retry_after=30),
    _status_error(429, "Out of funds", status="RESOURCE_EXHAUSTED"),
    _status_error(429, "Payment required. Please update your payment method and try again."),
    _status_error(429, "Hard billing limit reached for this key. Increase your limit and retry."),
    _status_error(429, "Billing hard limit reached. Increase it and try again."),
    _status_error(429, "Your project has exceeded its monthly spending cap. Please retry in 33.6s.", status="RESOURCE_EXHAUSTED"),
    _status_error(429, "Insufficient balance. Details are available in your billing dashboard."),
    _status_error(429, "Insufficient credits for this context-window"),
    _status_error(429, "Insufficient credits for this billing window"),
    _status_error(429, "Insufficient balance. The limit resets after payment."),
    _status_error(402, "Usage limit reached. Do not retry."),
    _status_error(402, "Usage limit reached. You will regain access once you add a card."),
    _status_error(402, "Usage limit reached. Purchase a subscription and retry."),
], ids=["credits", "no-requests-left", "budget-limit", "429", "billing-code", "empty-reset-field", "429-no-requests-left",
        "context-window", "awaiting-payment", "429-try-again", "zero-reset", "past-reset", "code-and-short-wait",
        "anthropic-cap", "google-cap", "google-cap-retry", "exhausted-funds", "payment", "hard-billing-limit", "billing-hard-limit",
        "google-cap-delay", "dashboard", "context-window-hyphen", "billing-window", "after-payment", "do-not-retry",
        "regain-once-paid", "purchase"])
def test_advice_to_retry_after_paying_is_not_a_reset(error):
    assert "balance or quota is used up" in _sanitize_gateway_final_response(Platform.TELEGRAM, str(error))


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


def _compress_runner():
    runner, store = _make_runner(), AsyncMock()
    store.get_or_create_session.return_value = MagicMock(session_id="s1", session_key="k")
    store.load_transcript.return_value = [{"role": "user", "content": str(i)} for i in range(8)]
    store._store = runner.session_store
    runner._async_session_store = store
    return runner


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", ["", "--preview "], ids=["run", "preview"])
async def test_compress_reply_masks_a_key_in_the_focus(flag):
    async def reply(platform):
        runner = _compress_runner()
        runner._resolve_session_agent_runtime = MagicMock(return_value=("m", {"api_key": "k"}))
        runner._resolve_session_reasoning_config = MagicMock(return_value=None)
        agent = MagicMock(session_id="s1", context_compressor=ContextCompressor(
            model="gpt-4o", config_context_length=128_000, quiet_mode=True))
        runner._build_manual_compression_agent = AsyncMock(return_value=agent)
        runner._persist_manual_compression = AsyncMock(return_value=False)
        runner._cleanup_agent_resources_off_loop = AsyncMock()
        summary = {"headline": "Compressed", "token_line": "100 -> 60", "note": ""}
        result = SimpleNamespace(status="compressed", summary=summary, committed=True, after_messages=[])
        with patch("agent.compaction.modes.manual.compress_now", return_value=result) as compress:
            text = str(await runner._handle_compress_command(
                _make_event(text=f"/compress {flag}deploy with {KEY}", platform=platform)))
        # The summariser gets the focus as typed.
        assert flag or compress.call_args.args[2].focus_topic == f"deploy with {KEY}"
        return text
    text = await reply(Platform.TELEGRAM)
    assert "deploy with" in text and KEY not in text, text
    assert KEY in await reply(Platform.WEBHOOK)


@pytest.mark.asyncio
async def test_failed_compress_command_masks_the_exception():
    runner = _compress_runner()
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
