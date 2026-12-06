"""A reply that names a home credential store in prose must neither upload it nor lose the name (#154893)."""

import pytest

from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import BasePlatformAdapter, SendResult, validate_media_delivery_path
from gateway.platforms.event import MessageEvent
from gateway.session import SessionSource

_HOME_STORES = (".claude/settings.json", ".claude/.credentials.json", ".claude.json", ".codex/auth.json",
                ".netrc", ".git-credentials", ".npmrc")


class _Adapter(BasePlatformAdapter):
    def __init__(self):
        super().__init__(PlatformConfig(enabled=True, token="t"), Platform.DISCORD)

    async def connect(self, *, is_reconnect=False):
        return True

    async def disconnect(self):
        return None

    async def send(self, chat_id, content, reply_to=None, metadata=None):
        return SendResult(success=True, message_id="m")

    async def get_chat_info(self, chat_id):
        return {"id": chat_id}


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    for rel in (*_HOME_STORES, "report.pdf"):
        (home / rel).parent.mkdir(parents=True, exist_ok=True)
        (home / rel).write_text("AUTH_TOKEN=placeholder", encoding="utf-8")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("TERMINAL_SANDBOX_DIR", str(tmp_path / "sandboxes"))
    monkeypatch.setattr("gateway.media_policy.media_delivery_strict", lambda: False)
    return home


@pytest.mark.parametrize("rel", _HOME_STORES)
def test_home_credential_stores_are_never_deliverable(home, rel):
    # The host home and a persistent Docker sandbox home (where MEDIA:/root/... translates) alike.
    sandbox_copy = home.parent / "sandboxes" / "docker" / "default" / "home" / rel
    sandbox_copy.parent.mkdir(parents=True, exist_ok=True)
    sandbox_copy.write_text("AUTH_TOKEN=placeholder", encoding="utf-8")
    assert validate_media_delivery_path(str(home / rel)) is None
    assert validate_media_delivery_path(str(sandbox_copy)) is None
    assert validate_media_delivery_path(str(home / "report.pdf")) == str((home / "report.pdf").resolve())


@pytest.mark.asyncio
async def test_refused_bare_path_stays_in_reply_text(home):
    text = "Token config (【~/.claude/settings.json】, mode 600). State: 【~/.claude.json】.\nReport: ~/report.pdf"
    event = MessageEvent(text="x", source=SessionSource(platform=Platform.DISCORD, chat_id="c"))
    out = await _Adapter()._extract_response_content(text, event, "", is_ephemeral_response=False)
    assert out.local_files == [str((home / "report.pdf").resolve())]
    assert "【~/.claude/settings.json】" in out.text_content and "【~/.claude.json】" in out.text_content
    assert "~/report.pdf" not in out.text_content
