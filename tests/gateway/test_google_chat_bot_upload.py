"""Files are uploaded as the bot when the asker has no usable user grant; every refusal ends in the notice."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from tests.gateway.test_google_chat import _FakeHttpError, _base_config, _gc_mod


@pytest.fixture()
def bot(tmp_path):
    adapter = _gc_mod.GoogleChatAdapter(_base_config())
    adapter._chat_api = MagicMock()
    adapter._thread_count_store = _gc_mod._ThreadCountStore(tmp_path / "counts.json")
    return adapter


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [None, 403, 413], ids=["accepted", "refused", "too-large"])
async def test_file_without_a_user_grant_is_uploaded_as_the_bot(bot, tmp_path, status):
    """Google Chat accepts app-authenticated uploads since 2026-12-15; a refusal still posts the notice."""
    report = tmp_path / "report.pdf"
    report.write_bytes(b"%PDF")
    bot._user_chat_api = None
    bot._new_authed_http = MagicMock(return_value="bot-http")
    bot._post_attachment_fallback = AsyncMock(return_value=_gc_mod.SendResult(success=False, error="notice"))
    upload = bot._chat_api.media.return_value.upload.return_value.execute
    create = bot._chat_api.spaces.return_value.messages.return_value.create
    create.return_value.execute.return_value = {"name": "spaces/S/messages/M"}
    upload.return_value = {"attachmentDataRef": {"resourceName": "ref"}}
    upload.side_effect = _FakeHttpError(status=status, reason="refused") if status else None
    result = await bot._send_file("spaces/S", str(report), None, mime_hint="application/pdf")
    upload.assert_called_once_with(http="bot-http")
    if status:
        bot._post_attachment_fallback.assert_awaited_once()
        create.assert_not_called()
    else:
        assert result.success
        assert create.call_args.kwargs["body"]["attachment"] == [{"attachmentDataRef": {"resourceName": "ref"}}]


@pytest.mark.asyncio
async def test_refused_user_grant_hands_the_upload_to_the_bot(bot, tmp_path):
    """The bot's own client then creates the message, and only the refused user's credentials are dropped."""
    report = tmp_path / "report.pdf"
    report.write_bytes(b"%PDF")
    user_api = MagicMock()
    user_api.media.return_value.upload.return_value.execute.side_effect = _FakeHttpError(status=403)
    bot._acquire_user_chat_api = AsyncMock(return_value=(user_api, "alice@example.com"))
    bot._user_chat_api_by_email = {"alice@example.com": user_api, "bob@example.com": MagicMock()}
    bot._new_authed_http = MagicMock(return_value="bot-http")
    bot._chat_api.media.return_value.upload.return_value.execute.return_value = {
        "attachmentDataRef": {"resourceName": "ref"}}
    create = bot._chat_api.spaces.return_value.messages.return_value.create.return_value.execute
    create.return_value = {"name": "spaces/S/messages/M"}
    assert (await bot._send_file("spaces/S", str(report), None, mime_hint="application/pdf")).success
    create.assert_called_once_with(http="bot-http")
    user_api.spaces.assert_not_called()
    assert list(bot._user_chat_api_by_email) == ["bob@example.com"]
