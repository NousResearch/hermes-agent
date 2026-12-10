"""A MEDIA attachment the gateway cannot deliver is named in the reply, not only in the log (#167655)."""

import pytest

from gateway.config import Platform, PlatformConfig
from gateway.media_drop_notice import append_media_drop_notice
from gateway.platforms.base import BasePlatformAdapter, SendResult
from gateway.platforms.event import MessageEvent, MessageType, SessionSource


class _Adapter(BasePlatformAdapter):
    def __init__(self):
        super().__init__(PlatformConfig(enabled=True, token="***"), Platform.TELEGRAM)

    async def connect(self, *, is_reconnect: bool = False) -> bool:
        return True

    async def disconnect(self) -> None:
        return None

    async def send(self, chat_id, content, reply_to=None, metadata=None) -> SendResult:
        return SendResult(success=True, message_id="m1")

    async def get_chat_info(self, chat_id):
        return {"name": "c", "type": "dm"}


def _event():
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="42", chat_type="dm")
    return MessageEvent(text="hi", message_type=MessageType.TEXT, source=source, message_id="1")


@pytest.mark.asyncio
async def test_missing_attachment_is_named_in_the_reply(tmp_path, monkeypatch):
    good = tmp_path / "good.png"
    good.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 64)
    missing = tmp_path / "missing.png"
    monkeypatch.setattr(
        "gateway.platforms.base.validate_media_delivery_path",
        lambda raw, session_key="": raw if raw == str(good) else None,
    )
    monkeypatch.setattr("gateway.media_fetch.fetch_remote_media", lambda raw: None)

    extracted = await _Adapter()._extract_response_content(
        f"Here are the charts.\nMEDIA:{good}\nMEDIA:{missing}", _event(), "k", is_ephemeral_response=False
    )

    assert [p for p, _ in extracted.media_files] == [str(good)]
    assert extracted.text_content.startswith("Here are the charts.")
    assert "Could not attach: missing.png (not found on this host)" in extracted.text_content
    assert str(tmp_path) not in extracted.text_content  # file name only, never the host path


@pytest.mark.asyncio
async def test_all_attachments_delivered_adds_no_notice(tmp_path, monkeypatch):
    good = tmp_path / "good.png"
    good.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 64)
    monkeypatch.setattr("gateway.platforms.base.validate_media_delivery_path", lambda raw, session_key="": raw)

    extracted = await _Adapter()._extract_response_content(
        f"Here it is.\nMEDIA:{good}", _event(), "k", is_ephemeral_response=False
    )

    assert extracted.text_content == "Here it is."


def test_notice_sanitizes_names_and_caps_the_list():
    dropped = [{"path": f"/srv/x/we ird;`rm`{i}.png", "reason": "denied by the delivery policy"} for i in range(7)]
    out = append_media_drop_notice("Done.", dropped)
    assert out.startswith("Done.\n\n⚠️ Could not attach: ")
    assert "/srv" not in out and ";" not in out and "`" not in out
    assert out.endswith("and 2 more")
    assert append_media_drop_notice("", [{"path": "/a/b.png", "reason": "x"}]) == "⚠️ Could not attach: b.png (x)"
    assert append_media_drop_notice("Done.", []) == "Done."
