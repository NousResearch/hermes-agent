"""Regression: the WhatsApp inbound-media path validator follows the active
profile override.

The bridge writes inbound media into the active profile's cache (resolved via
get_image_cache_dir() etc.). _is_allowed_bridge_path() validates those paths.
It previously checked against IMAGE_CACHE_DIR / AUDIO_CACHE_DIR module
constants value-imported at import time, so under a profile override the
validator rejected media the bridge had legitimately written into the override
profile's cache. The validator must resolve the cache roots per-call.
"""
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from hermes_constants import reset_hermes_home_override, set_hermes_home_override


def _make_profile(root: Path) -> Path:
    for sub in ("cache/images", "cache/audio", "cache/videos", "cache/documents"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    return root


def test_validator_follows_override_switch(tmp_path):
    """A path under profile A is rejected while the override is profile B."""
    from plugins.platforms.whatsapp.adapter import _is_allowed_bridge_path

    prof_a = _make_profile(tmp_path / "profA")
    prof_b = _make_profile(tmp_path / "profB")
    a_media = prof_a / "cache" / "images" / "img_a.jpg"
    a_media.write_bytes(b"\xff\xd8\xff\x00")

    # Under B, B's own media validates...
    b_media = prof_b / "cache" / "images" / "img_b.jpg"
    b_media.write_bytes(b"\xff\xd8\xff\x00")
    token = set_hermes_home_override(str(prof_b))
    try:
        assert _is_allowed_bridge_path(str(b_media)) is True
        # ...and a path from a *different* profile is not in B's cache roots.
        assert _is_allowed_bridge_path(str(a_media)) is False
    finally:
        reset_hermes_home_override(token)


async def _event_for(monkeypatch, media_type, urls, **extra):
    from tests.gateway.test_whatsapp_formatting import _make_adapter

    monkeypatch.setenv("WHATSAPP_ALLOW_ALL_USERS", "true")
    return await _make_adapter()._build_message_event({
        "messageId": "m1", "chatId": "15551234567@s.whatsapp.net", "senderId": "15551234567@s.whatsapp.net",
        "senderName": "Ananya", "isGroup": False, "body": "hi", "hasMedia": True,
        "mediaUrls": urls, "mediaType": media_type, **extra,
    })


@pytest.mark.parametrize("media_type, mime", [("image", "image/jpeg"), ("document", "text/plain"), ("sticker", "unknown")])
@pytest.mark.asyncio
async def test_only_files_in_the_cache_are_taken_from_the_bridge(tmp_path, monkeypatch, media_type, mime):
    """A relative name was read from the gateway's working folder, and a sticker's path was not checked at all."""
    home = _make_profile(tmp_path / "home")
    monkeypatch.setenv("HERMES_HOME", str(home))
    cached = home / "cache" / "images" / "cached.txt"
    outside = tmp_path / "private.txt"
    for path in (cached, outside):
        path.write_text(path.stem, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    (home / "cache" / "images" / "sub").mkdir()
    (tmp_path / "link").symlink_to(home / "cache" / "images" / "sub", target_is_directory=True)
    through_link = f"{tmp_path}/link/../private.txt"  # in the cache when links are followed first, else the outside file

    event = await _event_for(monkeypatch, media_type, ["private.txt", str(outside), through_link, str(cached)],
                             hasQuotedMessage=True, quotedMediaType="image", quotedMediaUrls=["private.txt", through_link])

    assert (event.media_urls, event.media_types) == ([str(cached)], [mime])
    assert "private" not in event.text


@pytest.mark.parametrize("media_type", ["image", "video", "document", "sticker"])
@pytest.mark.asyncio
async def test_relative_home_keeps_the_bridges_own_files(tmp_path, monkeypatch, media_type):
    """The bridge builds its paths from the cache dirs we hand it, so a relative home makes them relative,
    and admission takes a relative path for a failed download."""
    from gateway.config import GatewayConfig, Platform
    from gateway.platforms.base import get_image_cache_dir
    from gateway.run import GatewayRunner
    from gateway.session_authority import initialize_session_authority
    from gateway.session_envelope import prepare_native
    from persistence_assembly import close_stores_under
    from tests.gateway.test_whatsapp_formatting import _make_adapter

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HERMES_HOME", "data")
    _make_profile(Path("data"))
    cache = get_image_cache_dir()
    assert not cache.is_absolute()
    direct, quoted = cache / "direct.bin", cache / "quoted.bin"
    for path in (direct, quoted, Path("private.bin")):
        path.write_bytes(b"x")
    escape = str(cache / ".." / ".." / ".." / "private.bin")

    event = await _event_for(monkeypatch, media_type, [str(direct), escape], hasQuotedMessage=True, quotedMediaType="image",
                             quotedMediaUrls=[str(quoted), escape])

    assert event.media_urls == [str(tmp_path / direct), str(tmp_path / quoted)]
    runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / "sessions"))
    runner.adapters = {Platform.WHATSAPP: _make_adapter()}
    authority = await initialize_session_authority(runner, profile_id="default", instance_id="relative-home")
    try:
        payload = await prepare_native(runner, event)
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)
    assert [Path(media["path"]).name for media in payload["native_text_v1"]["media"]] == [direct.name, quoted.name]
    assert "could not be retrieved" not in payload["text"]


@pytest.mark.asyncio
async def test_relative_home_makes_a_downloaded_link_absolute(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("plugins.platforms.whatsapp.adapter.cache_image_from_url",
                        AsyncMock(return_value="data/cache/images/img_1.jpg"))

    event = await _event_for(monkeypatch, "image", ["https://media.example.com/photo.jpg"])

    assert event.media_urls == [str(tmp_path / "data/cache/images/img_1.jpg")]


@pytest.mark.asyncio
async def test_failed_download_keeps_the_url_out_of_the_log(monkeypatch, capsys):
    url = "https://media.example.com/photo.jpg?signature=fixture-secret"
    monkeypatch.setattr("plugins.platforms.whatsapp.adapter.cache_image_from_url",
                        AsyncMock(side_effect=ValueError(f"could not fetch {url}")))

    event = await _event_for(monkeypatch, "image", [url])

    assert event.media_urls == [url]
    out = capsys.readouterr().out
    assert "Failed to cache image: ValueError" in out and "fixture-secret" not in out
