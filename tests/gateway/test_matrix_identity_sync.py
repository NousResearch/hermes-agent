"""Unit tests for Matrix account-level profile identity sync."""
from __future__ import annotations

from pathlib import Path
import pytest

from plugins.platforms.matrix.identity_sync import sync_matrix_profile_identity


class DummyMatrixClient:
    def __init__(self, *, fail_avatar: bool = False) -> None:
        self.mxid = "@bot:example.org"
        self.fail_avatar = fail_avatar
        self.display_names: list[str] = []
        self.uploaded_blobs: list[tuple[bytes, str]] = []
        self.avatar_urls: list[str] = []
        self.room_avatar_calls: list[tuple[str, str]] = []

    async def set_displayname(self, displayname: str) -> None:
        self.display_names.append(displayname)

    async def upload_media(self, data: bytes, mime_type: str = "image/png", filename: str = "") -> str:
        if self.fail_avatar:
            raise RuntimeError("upload failed")
        self.uploaded_blobs.append((data, mime_type))
        return "mxc://example.org/avatar123"

    async def set_avatar_url(self, avatar_url: str) -> None:
        self.avatar_urls.append(avatar_url)

    async def set_room_avatar(self, room_id: str, avatar_url: str) -> None:
        self.room_avatar_calls.append((room_id, avatar_url))


@pytest.mark.asyncio
async def test_matrix_sync_updates_account_profile_and_skips_room_avatars(tmp_path: Path) -> None:
    (tmp_path / "assets").mkdir(parents=True)
    (tmp_path / "assets" / "avatar.png").write_bytes(b"matrix-avatar-bytes")
    client = DummyMatrixClient()

    result = await sync_matrix_profile_identity(
        client,
        tmp_path,
        enabled=True,
        metadata={"display_name": "Matrix Bot"},
    )
    assert result["display_name_synced"] is True
    assert result["avatar_synced"] is True
    assert client.display_names == ["Matrix Bot"]
    assert client.uploaded_blobs == [(b"matrix-avatar-bytes", "image/png")]
    assert client.avatar_urls == ["mxc://example.org/avatar123"]
    assert client.room_avatar_calls == []


@pytest.mark.asyncio
async def test_matrix_sync_disabled_by_default_and_isolates_errors(tmp_path: Path) -> None:
    (tmp_path / "assets").mkdir(parents=True)
    (tmp_path / "assets" / "avatar.png").write_bytes(b"matrix-avatar-bytes")
    client = DummyMatrixClient(fail_avatar=True)

    disabled = await sync_matrix_profile_identity(
        client,
        tmp_path,
        metadata={"display_name": "Matrix Bot"},
    )
    assert disabled["enabled"] is False
    assert client.display_names == []

    enabled = await sync_matrix_profile_identity(
        client,
        tmp_path,
        enabled=True,
        metadata={"display_name": "Matrix Bot"},
    )
    assert enabled["display_name_synced"] is True
    assert enabled["avatar_synced"] is False
    assert "avatar:RuntimeError" in enabled["errors"]
