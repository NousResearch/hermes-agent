"""Unit tests for Telegram profile identity sync."""
from __future__ import annotations

from pathlib import Path
import pytest

from plugins.platforms.telegram.identity_sync import sync_telegram_profile_identity


class DummyTelegramBot:
    def __init__(self, *, fail_name: bool = False, fail_photo: bool = False) -> None:
        self.fail_name = fail_name
        self.fail_photo = fail_photo
        self.names: list[str] = []
        self.photos: list[bytes] = []

    async def set_my_name(self, *, name: str) -> bool:
        if self.fail_name:
            raise RuntimeError("telegram name error")
        self.names.append(name)
        return True

    async def set_my_profile_photo(self, *, photo: object) -> bool:
        if self.fail_photo:
            raise RuntimeError("telegram photo error")
        data = photo.read()  # type: ignore[attr-defined]
        self.photos.append(data)
        return True


@pytest.mark.asyncio
async def test_telegram_sync_disabled_by_default(tmp_path: Path) -> None:
    (tmp_path / "assets").mkdir(parents=True)
    (tmp_path / "assets" / "avatar.png").write_bytes(b"img")
    bot = DummyTelegramBot()

    result = await sync_telegram_profile_identity(
        bot,
        tmp_path,
        metadata={"display_name": "Test Bot"},
    )
    assert result["enabled"] is False
    assert result["display_name_synced"] is False
    assert result["avatar_synced"] is False
    assert bot.names == []
    assert bot.photos == []


@pytest.mark.asyncio
async def test_telegram_sync_pushes_once_and_skips_unchanged(tmp_path: Path) -> None:
    (tmp_path / "assets").mkdir(parents=True)
    (tmp_path / "assets" / "avatar.png").write_bytes(b"img-v1")
    bot = DummyTelegramBot()

    first = await sync_telegram_profile_identity(
        bot,
        tmp_path,
        enabled=True,
        metadata={"display_name": "Bot One"},
    )
    assert first["display_name_synced"] is True
    assert first["avatar_synced"] is True
    assert bot.names == ["Bot One"]
    assert bot.photos == [b"img-v1"]

    second = await sync_telegram_profile_identity(
        bot,
        tmp_path,
        enabled=True,
        metadata={"display_name": "Bot One"},
    )
    assert second["display_name_synced"] is False
    assert second["avatar_synced"] is False
    assert bot.names == ["Bot One"]
    assert bot.photos == [b"img-v1"]


@pytest.mark.asyncio
async def test_telegram_sync_isolates_errors_without_raising(tmp_path: Path) -> None:
    (tmp_path / "assets").mkdir(parents=True)
    (tmp_path / "assets" / "avatar.png").write_bytes(b"img-v1")
    bot = DummyTelegramBot(fail_name=True, fail_photo=False)

    result = await sync_telegram_profile_identity(
        bot,
        tmp_path,
        enabled=True,
        metadata={"display_name": "Broken Name"},
    )
    assert result["display_name_synced"] is False
    assert result["avatar_synced"] is True
    assert "display_name:RuntimeError" in result["errors"]
    assert bot.photos == [b"img-v1"]
