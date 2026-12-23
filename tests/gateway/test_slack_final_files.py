"""Final turn delivery through the native Slack adapter to the SDK boundary."""
import builtins
import os
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway.config import Platform, PlatformConfig
from gateway.platforms.event import MessageEvent
from gateway.session import SessionSource
from gateway.session_ingress import deliver_response
from plugins.platforms.slack.adapter import SlackAdapter


@pytest.fixture
def reply(tmp_path):
    async def deliver(text, *names, thread_id=None, reject=None, settled=False, stream=False,
                      sdk=None, expected=True, **extra):
        config = {"reply_in_thread": False, "markdown_blocks": True, "rich_blocks": True, **extra}
        slack = SlackAdapter(PlatformConfig(enabled=True, extra=config))
        client = sdk or AsyncMock()
        client.chat_postMessage.return_value = {"ok": True, "ts": "4.0"}
        if sdk is None:
            client.files_upload_v2.return_value = {"ok": True, "files": [{"id": "F1"}]}
        if reject:
            if isinstance(reject, Exception):
                reject.response = SimpleNamespace(data={"ok": False, "error": "invalid_arguments"})
            client.files_upload_v2.side_effect = [reject, {"ok": True}]
        slack._app = SimpleNamespace(client=client)
        slack._start_typing_refresh = lambda *a: None
        slack._run_processing_hook = AsyncMock()
        source = SessionSource(platform=Platform.SLACK, chat_id="C1", chat_type="channel", thread_id=thread_id)
        event = MessageEvent(text="show me", source=source, message_id="2.0")
        if stream:
            client.chat_startStream.return_value = {"ok": True, "ts": "3.0"}
            client.chat_stopStream.return_value = {"ok": True}
            draft = await slack.send_draft("C1", 7, text, metadata={"thread_id": thread_id})
            assert draft.success
        for name in names:
            path = tmp_path / name
            path.write_bytes(b"data")
            text += f"\nMEDIA:{path}"
        if settled:
            assert await deliver_response(slack, event, "session", text) is expected
        else:
            slack._message_handler = AsyncMock(return_value=text)
            await slack._process_message_background(event, "session")
        return client
    return deliver


@pytest.mark.asyncio
@pytest.mark.parametrize("files,thread,expected", [
    (("chart.png",), "2.0", None),  # synthetic thread: reply flat
    (("report.pdf",), "1.0", "1.0"),
    (("chart.png", "report.pdf"), None, None),
])
async def test_reply_shares_one_upload(reply, files, thread, expected):
    client = await reply("Here is the report.", *files, thread_id=thread)
    client.chat_postMessage.assert_not_awaited()
    client.files_upload_v2.assert_awaited_once()
    upload = client.files_upload_v2.await_args.kwargs
    assert upload["initial_comment"] == "Here is the report."
    assert upload.get("thread_ts") == expected
    assert [f["filename"] for f in upload.get("file_uploads", [upload])] == list(files)


@pytest.mark.asyncio
@pytest.mark.parametrize("text,extra,field", [
    ("# Results", {}, "blocks"),
    ("# Results", {"markdown_blocks": False}, "blocks"),
    ("Results", {"feedback_buttons": True}, "blocks"),
    ("Results", {"unfurl_links": False}, "unfurl_links"),
    ("Results", {"unfurl_media": True}, "unfurl_media"),
    ("Results", {"reply_broadcast": True}, "reply_broadcast"),
    ("x" * 4001, {"markdown_blocks": False, "rich_blocks": False}, "text"),
])
async def test_preserve_text_post_options(reply, text, extra, field):
    client = await reply(text, "report.pdf", thread_id="1.0", **extra)
    client.chat_postMessage.assert_awaited_once()
    post = client.chat_postMessage.await_args.kwargs
    assert post["thread_ts"] == "1.0" and post["text"]
    if field in extra:
        assert post[field] == extra[field]
    else:
        assert post[field]
    assert client.files_upload_v2.await_args.kwargs["initial_comment"] == ""


@pytest.mark.asyncio
@pytest.mark.parametrize("reject", [RuntimeError("rejected"), {"ok": False, "error": "invalid_arguments"}])
async def test_rejected_upload_retries_without_the_caption(reply, reject):
    client = await reply("**Report**", "report.pdf", reject=reject, markdown_blocks=False, rich_blocks=False)
    assert [call.kwargs["initial_comment"] for call in client.files_upload_v2.await_args_list] == ["*Report*", ""]
    client.chat_postMessage.assert_awaited_once()
    assert client.chat_postMessage.await_args.kwargs["text"] == "*Report*"


@pytest.mark.asyncio
async def test_settled_turn_includes_bare_file_in_reply(reply, tmp_path):
    path = tmp_path / "report.pdf"
    path.write_bytes(b"data")
    client = await reply(f"Report\n{path}", settled=True)
    client.chat_postMessage.assert_not_awaited()
    assert client.files_upload_v2.await_args.kwargs["initial_comment"] == "Report"


@pytest.mark.asyncio
async def test_active_stream_remains_the_final(reply):
    client = await reply("Report", "report.pdf", thread_id="1.0", stream=True,
                         markdown_blocks=False, rich_blocks=False)
    client.chat_stopStream.assert_awaited_once()
    client.chat_postMessage.assert_not_awaited()
    client.files_upload_v2.assert_awaited_once()
    assert client.files_upload_v2.await_args.kwargs["initial_comment"] == ""


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["none", "once", "persistent"])
async def test_local_read_preserves_answer_before_sdk_upload(reply, tmp_path, monkeypatch, failure):
    # Exercise the real v2 file preparation and sharing sequence, without HTTP.
    sdk = pytest.importorskip("slack_sdk.web.async_client")
    client = sdk.AsyncWebClient(token="fixture")
    client.chat_postMessage = AsyncMock()
    client.files_info = AsyncMock()
    client.files_getUploadURLExternal = AsyncMock(return_value={
        "ok": True, "file_id": "F1", "upload_url": "https://example.invalid/",
    })
    client._upload_file = AsyncMock(return_value=SimpleNamespace(status=200))
    client.files_completeUploadExternal = AsyncMock(return_value=sdk.AsyncSlackResponse(
        client=client, http_verb="POST", api_url="https://example.invalid/", req_args={},
        data={"ok": True, "files": [{"id": "F1"}]}, headers={}, status_code=200,
    ))
    original_open = builtins.open
    reads = 0

    def read_report(path, mode="r", *args, **kwargs):
        nonlocal reads
        if mode == "rb" and not isinstance(path, int) and os.fsdecode(path) == str(tmp_path / "report.pdf"):
            reads += 1
            if failure == "persistent" or (failure == "once" and reads == 1):
                raise OSError("local read failed")
        return original_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", read_report)
    await reply("Answer", "report.pdf", sdk=client)
    posts = [call.kwargs["text"] for call in client.chat_postMessage.await_args_list]
    captions = [call.kwargs["initial_comment"] for call in client.files_completeUploadExternal.await_args_list]
    client.files_info.assert_not_awaited()
    if failure == "persistent":
        assert len(posts) == 2 and posts[0] == "Answer" and "report.pdf" in posts[1]
        client.files_getUploadURLExternal.assert_not_awaited()
        client._upload_file.assert_not_awaited()
        assert captions == []
    else:
        assert (posts, captions) == ((["Answer"], [""]) if failure == "once" else ([], ["Answer"]))
        client.files_getUploadURLExternal.assert_awaited_once()
        client._upload_file.assert_awaited_once()
        assert client._upload_file.await_args.kwargs["data"] == b"data"
        assert reads == (2 if failure == "once" else 1)


@pytest.mark.asyncio
async def test_opaque_upload_timeout_without_ids_must_not_replay(reply):
    client = AsyncMock()
    client.files_upload_v2.side_effect = TimeoutError("lost acknowledgement")
    await reply("Answer", "report.pdf", sdk=client, settled=True, expected=False)
    client.files_upload_v2.assert_awaited_once()
    assert client.files_upload_v2.await_args.kwargs["initial_comment"] == "Answer"
    client.chat_postMessage.assert_not_awaited()


class UploadClient:
    """SDK stand-in with a separate share step. Only completion can post a caption."""

    def __init__(self, *info, early=False):
        self.files_info = AsyncMock(side_effect=info)
        self.files_completeUploadExternal = AsyncMock(side_effect=[TimeoutError(), {"ok": True}])
        self.files_getUploadURLExternal = AsyncMock(side_effect=[
            TimeoutError() if early else {"file_id": "F1"}, {"file_id": "F2"}])
        self.chat_postMessage = AsyncMock(return_value={"ok": True, "ts": "4.0"})

    async def files_upload_v2(self, *, channel, initial_comment, thread_ts, **kwargs):
        files = []
        for item in kwargs.get("file_uploads", [kwargs]):
            result = await self.files_getUploadURLExternal(filename=item["filename"], length=4)
            files.append({"id": result["file_id"]})
        return await self.files_completeUploadExternal(
            files=files, initial_comment=initial_comment, channel_id=channel, thread_ts=thread_ts)


@pytest.mark.asyncio
async def test_failure_before_share_can_fall_back(reply):
    client = UploadClient(early=True)
    client.files_completeUploadExternal.side_effect = [{"ok": True}]
    await reply("Answer", "chart.png", sdk=client)
    client.files_info.assert_not_awaited()
    client.chat_postMessage.assert_awaited_once()
    assert client.chat_postMessage.await_args.kwargs["text"] == "Answer"
    client.files_completeUploadExternal.assert_awaited_once()
    assert client.files_completeUploadExternal.await_args.kwargs["initial_comment"] == ""


@pytest.mark.asyncio
@pytest.mark.parametrize("thread,info,expected", [
    (None, {"ok": True, "file": {"id": "F1", "shares": {"public": {"C1": [{"ts": "4.0"}]}}}}, True),
    ("1.0", {"ok": True, "file": {"id": "F1", "shares": {"private": {"C1": [{"thread_ts": "1.0"}]}}}}, True),
    (None, {"ok": True, "file": {"id": "F1"}}, False),
    ("1.0", {"ok": True, "file": {"id": "F1", "shares": {"private": {"C1": [{"ts": "4.0"}]}}}}, False),
    (None, {"ok": False, "error": "missing_scope"}, False),
    (None, TimeoutError(), False),
])
async def test_unknown_completion_reconciles_without_replaying(reply, thread, info, expected, monkeypatch):
    from gateway import delivery_ledger as ledger
    from tests.gateway.test_delivery_ledger import _row

    monkeypatch.setattr(ledger, "ledger_enabled", lambda: True)
    client = UploadClient(info)
    await reply("Answer", "chart.png", thread_id=thread, sdk=client, settled=True, expected=expected)
    client.files_info.assert_awaited_once_with(file="F1")
    client.files_completeUploadExternal.assert_awaited_once()
    assert client.files_completeUploadExternal.await_args.kwargs["initial_comment"] == "Answer"
    client.chat_postMessage.assert_not_awaited()
    row = _row(ledger.compute_obligation_id("session", "2.0", "Answer"))
    assert row["state"] == ("delivered" if expected else "abandoned")
    if not expected:
        assert "F1" in row["last_error"]
    monkeypatch.setattr(ledger, "_owner_alive", lambda *a: False)
    assert ledger.sweep_recoverable() == []


@pytest.mark.asyncio
@pytest.mark.parametrize("info", [
    {"ok": True, "file": {"id": "F1", "shares": {}}},
    {"ok": False, "error": "file_not_found"},
    {"ok": True, "file": {"id": "F1", "shares": {"private": {"C1": [{"thread_ts": "7.0"}]}}}},
    {"ok": True, "file": {"id": "F1", "shares": {"public": {"C2": [{"ts": "4.0"}]}}}},
])
async def test_unshared_after_timeout_falls_back_once(reply, info):
    client = UploadClient(info)
    await reply("Answer", "report.pdf", thread_id="1.0", sdk=client)
    client.files_info.assert_awaited_once_with(file="F1")
    assert [c.kwargs["initial_comment"] for c in client.files_completeUploadExternal.await_args_list] == ["Answer", ""]
    client.chat_postMessage.assert_awaited_once()
    assert client.chat_postMessage.await_args.kwargs["text"] == "Answer"


@pytest.mark.asyncio
async def test_mixed_batch_does_not_replay_any_file_or_text(reply):
    client = UploadClient({"ok": False, "error": "file_not_found"},
                          {"ok": True, "file": {"id": "F2", "shares": {"public": {"C1": [{"ts": "4.0"}]}}}})
    await reply("Answer", "chart.png", "report.pdf", sdk=client, settled=True, expected=False)
    assert [c.kwargs["file"] for c in client.files_info.await_args_list] == ["F1", "F2"]
    client.files_completeUploadExternal.assert_awaited_once()
    client.chat_postMessage.assert_not_awaited()
