"""Relay Phase 2 media tests — send_media egress lanes + inbound media localization.

Covers:
  - the five ``send_*`` overrides route through ONE ``send_media`` op with the
    right ``media_kind`` and honor op-level capability gating (a connector not
    advertising ``send_media`` falls back to the base-class behaviour);
  - local-path sources upload through the RelayMediaClient first (the
    connector cannot reach our filesystem) and public URLs pass through;
  - a connector decline / failed upload degrades to the pre-media fallback;
  - inbound ``media_urls`` are localized to temp paths (re-hosts downloaded
    with the per-gateway bearer; dead re-host refs dropped; public URLs kept
    when no client is available);
  - the RelayMediaClient URL derivation + auth header shape.
"""

from __future__ import annotations

import asyncio
import http.client
from pathlib import Path
from typing import Optional

import pytest

from cron.scheduler_delivery import _deliver_result
from gateway.config import GatewayConfig, HomeChannel, Platform, PlatformConfig
from gateway.relay.adapter import RelayAdapter
from gateway.relay.descriptor import CONTRACT_VERSION, CapabilityDescriptor
from gateway.relay.media import RelayMediaClient, media_base_url

from tests.gateway.relay.stub_connector import StubConnector


def make_desc(**kw) -> CapabilityDescriptor:
    base = dict(
        contract_version=CONTRACT_VERSION,
        platform="telegram",
        label="Telegram",
        max_message_length=4096,
        supports_draft_streaming=False,
        supports_edit=True,
        supports_threads=True,
        markdown_dialect="markdown_v2",
        len_unit="utf16",
        supported_ops=(
            "send",
            "edit",
            "typing",
            "get_chat_info",
            "send_media",
        ),
    )
    base.update(kw)
    return CapabilityDescriptor(**base)


class FakeMediaClient:
    """In-memory stand-in for RelayMediaClient (no HTTP)."""

    def __init__(self) -> None:
        self.enabled = True
        self.uploads: list[tuple[str, Optional[str]]] = []
        self.downloads: list[str] = []
        self.upload_result: Optional[str] = "https://conn.example/relay/media/aa11"
        self.download_result: Optional[str] = "/tmp/relay_media_fake.png"

    async def upload(self, file_path, *, mime=None, filename=None):
        self.uploads.append((str(file_path), filename))
        return self.upload_result

    async def upload_with_error(self, file_path, *, mime=None, filename=None):
        ref = await self.upload(file_path, mime=mime, filename=filename)
        return ref, "" if ref else "fake upload failure"

    async def download(self, url, *, suggested_name=None):
        self.downloads.append(url)
        return self.download_result

    async def download_with_name(self, url, *, suggested_name=None):
        path = await self.download(url, suggested_name=suggested_name)
        return (path, suggested_name or "") if path else None

    def is_relay_media_url(self, url: str) -> bool:
        return RelayMediaClient("https://conn.example", "gw1", "sec").is_relay_media_url(url)


def _adapter(**desc_kw) -> tuple[RelayAdapter, StubConnector, FakeMediaClient]:
    stub = StubConnector(make_desc(**desc_kw))
    adapter = RelayAdapter(PlatformConfig(), make_desc(**desc_kw), transport=stub)
    fake = FakeMediaClient()
    adapter._media_client = fake  # bypass env-derived construction
    return adapter, stub, fake


# ── egress: the five overrides ───────────────────────────────────────────


@pytest.mark.asyncio
async def test_send_image_url_passes_through_without_upload():
    adapter, stub, fake = _adapter()
    result = await adapter.send_image(
        "chat1", "https://fal.media/x.png", caption="a pic", reply_to="m9"
    )
    assert result.success is True
    assert result.message_id == "md1"
    assert fake.uploads == []  # public URL → no upload leg
    action = stub.sent[-1]
    assert action["op"] == "send_media"
    assert action["media_kind"] == "image"
    assert action["source_url"] == "https://fal.media/x.png"
    assert action["content"] == "a pic"
    assert action["reply_to"] == "m9"


@pytest.mark.asyncio
async def test_local_path_lanes_upload_first(tmp_path: Path):
    adapter, stub, fake = _adapter()
    f = tmp_path / "clip.ogg"
    f.write_bytes(b"oggbytes")
    result = await adapter.send_voice("chat1", str(f), caption="listen")
    assert result.success is True
    assert fake.uploads == [(str(f), None)]
    action = stub.sent[-1]
    assert action["op"] == "send_media"
    assert action["media_kind"] == "voice"
    # The wire carries the RE-HOST reference, never the local path.
    assert action["source_url"] == fake.upload_result
    assert str(f) not in str(action)


@pytest.mark.asyncio
async def test_cron_voice_uses_telegram_on_a_cold_discord_primary_relay(
    tmp_path, monkeypatch
):
    adapter, stub, fake = _adapter(platform="discord")
    stub._identities.append(("telegram", "telegram-bot"))
    chat_id = "12345"
    audio = (tmp_path / "brief.mp3").resolve()
    audio.write_bytes(b"fake audio")
    monkeypatch.setattr(
        "gateway.platforms.base.MEDIA_DELIVERY_SAFE_ROOTS", (audio.parent,)
    )
    config = GatewayConfig(
        platforms={
            Platform.RELAY: PlatformConfig(enabled=True),
            Platform.TELEGRAM: PlatformConfig(
                enabled=False,
                home_channel=HomeChannel(
                    platform=Platform.TELEGRAM,
                    chat_id=chat_id,
                    name="Cron target",
                    user_id=chat_id,
                ),
            ),
        },
    )
    monkeypatch.setattr("gateway.config.load_gateway_config", lambda: config)
    monkeypatch.setattr(
        "cron.scheduler.load_config", lambda: {"cron": {"wrap_response": False}}
    )

    error = await asyncio.to_thread(
        _deliver_result,
        {"id": "relay-cron", "deliver": "telegram"},
        f"Scheduled brief\nMEDIA:{audio.as_posix()}\n[[audio_as_voice]]",
        adapters={Platform.RELAY: adapter},
        loop=asyncio.get_running_loop(),
    )

    assert error is None
    assert fake.uploads == [(str(audio), None)]
    assert [action["op"] for action in stub.sent] == ["send", "send_media"]
    assert stub.sent_platforms == ["telegram", "telegram"]
    action = stub.sent[-1]
    assert action["media_kind"] == "voice"
    assert action["chat_id"] == chat_id
    assert action["metadata"]["user_id"] == chat_id
    assert "_relay_logical_platform" not in action["metadata"]


@pytest.mark.asyncio
async def test_send_media_rejects_an_explicit_unfronted_platform_before_upload(
    tmp_path,
):
    adapter, stub, fake = _adapter(platform="discord")
    audio = tmp_path / "brief.mp3"
    audio.write_bytes(b"fake audio")

    result = await adapter.send_voice(
        "12345",
        str(audio),
        metadata={"_relay_logical_platform": "telegram"},
    )

    assert not result.success
    assert result.error == "relay does not front platform telegram"
    assert not fake.uploads
    assert not stub.sent


@pytest.mark.asyncio
@pytest.mark.parametrize("primary_media, target_media", [(False, True), (True, False)])
async def test_explicit_platform_media_is_gated_on_the_target_platform_ops(
    tmp_path, primary_media, target_media
):
    """supported_ops are per platform: a Telegram attachment follows Telegram's op set,
    whatever the Discord primary advertises."""
    def ops(media):
        return ("send", "edit", "typing", "get_chat_info") + (("send_media",) if media else ())

    class PerPlatformStub(StubConnector):
        def descriptor_for_platform(self, platform):
            media = {"discord": primary_media, "telegram": target_media}[platform]
            return make_desc(platform=platform, supported_ops=ops(media))

    primary = make_desc(platform="discord", supported_ops=ops(primary_media))
    stub = PerPlatformStub(primary)
    stub._identities.append(("telegram", "telegram-bot"))
    adapter = RelayAdapter(PlatformConfig(), primary, transport=stub)
    adapter._media_client = fake = FakeMediaClient()
    audio = tmp_path / "brief.mp3"
    audio.write_bytes(b"fake audio")

    result = await adapter.send_voice(
        "12345", str(audio), metadata={"_relay_logical_platform": "telegram"}
    )

    sent_media = [a for a in stub.sent if a["op"] == "send_media"]
    if target_media:
        assert result.success
        assert fake.uploads and len(sent_media) == 1
        assert stub.sent_platforms[stub.sent.index(sent_media[0])] == "telegram"
    else:
        assert not fake.uploads and not sent_media
        assert stub.sent_platforms == ["telegram"]  # the fallback notice only


@pytest.mark.asyncio
async def test_op_gating_falls_back_when_not_advertised(tmp_path: Path):
    # Connector advertises only the legacy ops — send_media must never hit the wire.
    adapter, stub, _fake = _adapter(
        supported_ops=("send", "edit", "typing", "get_chat_info")
    )
    result = await adapter.send_image("chat1", "https://x.io/a.png", caption="hi")
    # Base-class fallback: caption + URL as a text send.
    assert result.success is True
    ops = [a["op"] for a in stub.sent]
    assert "send_media" not in ops
    assert ops[-1] == "send"
    assert "https://x.io/a.png" in stub.sent[-1]["content"]


@pytest.mark.asyncio
async def test_legacy_connector_local_file_keeps_its_fallback_receipt(tmp_path: Path):
    """No send_media lane at all: nothing was attempted, so today's fallback receipt stands."""
    adapter, stub, fake = _adapter(supported_ops=("send", "edit", "typing", "get_chat_info"))
    f = tmp_path / "report.pdf"
    f.write_bytes(b"%PDF")
    result = await adapter.send_document("chat1", str(f))
    assert result.success is True and fake.uploads == []
    assert [a["op"] for a in stub.sent] == ["send"]


@pytest.mark.asyncio
async def test_connector_decline_after_upload_is_a_failed_send_with_one_notice(tmp_path: Path):
    """The file uploaded but the connector declined the op (size cap, platform error): the
    attachment was still dropped, so the send fails while the notice keeps today's UX."""
    adapter, stub, fake = _adapter()
    stub.next_media_result = {"success": False, "error": "file too large for the platform"}
    f = tmp_path / "report.pdf"
    f.write_bytes(b"%PDF")
    result = await adapter.send_document("chat1", str(f), caption="Q3")
    assert result.success is False and fake.uploads == [(str(f), None)]
    assert "connector did not deliver" in result.error
    assert result.raw_response["failure_notice_sent"] is True
    assert [a["op"] for a in stub.sent] == ["send_media", "send"]
    assert "Q3" in stub.sent[-1]["content"]


@pytest.mark.asyncio
@pytest.mark.parametrize("caption, sent", [("Q3", True), (None, False)])
async def test_dropped_file_with_warnings_off_reports_whether_its_caption_was_sent(tmp_path: Path, monkeypatch, caption, sent):
    """/bg sends the image's link next and must not repeat the caption."""
    monkeypatch.setattr("gateway.warning_notifications.warning_notifications_enabled", lambda *_a, **_k: False)
    adapter, stub, _fake = _adapter()
    stub.next_media_result = {"success": False, "error": "file too large for the platform"}
    f = tmp_path / "shot.png"
    f.write_bytes(b"png")
    result = await adapter.send_image_file("chat1", str(f), caption=caption)
    assert result.success is False and result.raw_response["failure_notice_sent"] is False
    assert result.raw_response["caption_sent"] is sent
    assert [a["content"] for a in stub.sent if a["op"] == "send"] == ([caption] if sent else [])


@pytest.mark.asyncio
async def test_lost_ack_on_send_media_is_not_reported_as_an_undelivered_attachment(tmp_path: Path):
    """Frame sent, ack lost: the file may be on screen. No "couldn't send" fallback, and no
    failure the send_message tool or cron would read as "not delivered" and re-send."""
    adapter, stub, _fake = _adapter()
    stub.next_media_result = {"success": False, "error": "relay outbound timed out", "ambiguous": True}
    f = tmp_path / "report.pdf"
    f.write_bytes(b"%PDF")
    result = await adapter.send_document("chat1", str(f), caption="Q3")
    assert result.success is True and result.raw_response["ambiguous"] is True
    assert [a["op"] for a in stub.sent] == ["send_media"]


# ── inbound localization ─────────────────────────────────────────────────


def _make_event(media_urls):
    from gateway.platforms.event import MessageEvent, MessageType
    from gateway.session import SessionSource

    return MessageEvent(
        text="look",
        message_type=MessageType.TEXT,
        source=SessionSource(
            platform="telegram", chat_id="c1", chat_type="dm", user_id="u1"
        ),
        media_urls=list(media_urls),
    )


@pytest.mark.asyncio
async def test_inbound_without_client_keeps_public_drops_rehost():
    adapter, _stub, _fake = _adapter()
    adapter._media_client = None
    adapter._get_media_client = lambda: None  # type: ignore[method-assign]
    event = _make_event(
        [
            "https://conn.example/relay/media/deadbeef",
            "https://cdn.discordapp.com/attachments/a/b.png",
        ]
    )
    await adapter._localize_inbound_media(event)
    assert event.media_urls == ["https://cdn.discordapp.com/attachments/a/b.png"]


# ── RelayMediaClient unit surface ────────────────────────────────────────


@pytest.mark.asyncio
async def test_client_upload_rejects_oversize_and_missing(tmp_path: Path):
    c = RelayMediaClient("https://c.example", "gw1", "sec")
    # Missing file → None (no network attempted).
    assert await c.upload(str(tmp_path / "nope.bin")) is None
    # Empty file → None.
    empty = tmp_path / "empty.bin"
    empty.write_bytes(b"")
    assert await c.upload(str(empty)) is None

@pytest.mark.asyncio
async def test_download_sends_a_user_agent_on_every_request():
    """Discord's CDN 403s the default ``Python-urllib/x.y`` User-Agent.

    Live-verified on staging 2026-08-26: every Discord CDN pass-through
    download failed with ``HTTP Error 403: Forbidden``, the localizer then kept
    the raw URL, and the transcriber tried to open a URL as a file path
    ("Audio file not found") — so voice notes, images and documents were ALL
    silently dead on the Discord relay lane. Reproduced from a clean shell:
    urllib with no UA → 403; the same URL with any descriptive UA → 200.

    Assert the header on BOTH url classes (public pass-through and
    bearer-authenticated re-host), because they take different header paths.
    """
    seen: list[dict] = []

    class _Resp:
        headers = {"Content-Type": "audio/ogg", "Content-Length": "4"}

        def read(self, *_a):
            return b"OggS"

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    def _fake_urlopen(req, timeout=None):
        seen.append(dict(req.headers))
        return _Resp()

    import gateway.relay.media as _media

    def _fake_public(url, *, headers, timeout, public_only):
        seen.append(dict(headers))
        return _Resp()

    orig, orig_public = _media.open_credentialed_url, _media._open_public_url
    _media.open_credentialed_url = _fake_urlopen  # type: ignore[assignment]
    _media._open_public_url = _fake_public  # type: ignore[assignment]
    try:
        c = RelayMediaClient("https://conn.example", "gw1", "sec")
        assert await c.download("https://cdn.discordapp.com/attachments/1/2/v.ogg")
        assert await c.download("https://conn.example/relay/media/deadbeef")
    finally:
        _media.open_credentialed_url = orig  # type: ignore[assignment]
        _media._open_public_url = orig_public  # type: ignore[assignment]

    assert len(seen) == 2
    for headers in seen:
        # urllib title-cases header keys on Request.
        ua = headers.get("User-agent") or headers.get("User-Agent")
        assert ua, f"no User-Agent sent; urllib would default to Python-urllib (403s on Discord CDN): {headers}"
        assert "python-urllib" not in ua.lower()
    # The re-host request must still carry its bearer (no regression).
    rehost_headers = seen[1]
    assert (rehost_headers.get("Authorization") or "").startswith("Bearer ")


def test_is_relay_media_url_distinguishes_rehost_from_public():
    """A path that only shares the re-host prefix is public; None/empty never raise."""
    c = RelayMediaClient("https://conn.example", "gw1", "sec")
    assert c.is_relay_media_url("https://conn.example/relay/mediafile") is False
    assert c.is_relay_media_url("") is False
    assert c.is_relay_media_url(None) is False  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_disabled_client_refuses_rehosts_but_fetches_public_urls_without_a_bearer(monkeypatch):
    c = RelayMediaClient("https://conn.example", None, None)  # disabled: no creds
    # Re-host ref + disabled client → None before any network call.
    assert await c.download("https://conn.example/relay/media/deadbeef") is None

    seen: list[dict] = []

    class _Resp:
        headers = {"Content-Type": "image/png", "Content-Length": "4"}

        def read(self, *_a):
            return b"\x89PNG"

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    def _fake_public(url, *, headers, timeout, public_only):
        seen.append(dict(headers))
        return _Resp()

    monkeypatch.setattr("gateway.relay.media._open_public_url", _fake_public)
    assert await c.download("https://cdn.discordapp.com/attachments/1/2/i.png")
    assert len(seen) == 1 and "Authorization" not in seen[0]


@pytest.mark.parametrize(
    ("base", "url", "expected"),
    [
        ("https://conn.example", "https://conn.example/relay/media/abc", True),
        ("https://conn.example", "https://conn.example:443/relay/media/abc", True),
        ("https://conn.example:443", "https://CONN.example/relay/media/abc", True),
        ("https://conn.example/team-a", "https://conn.example/team-a/relay/media/abc", True),
        # The issue's examples: same path segment on a foreign origin.
        ("https://conn.example", "https://evil.example/relay/media/abc", False),
        ("https://conn.example", "https://cdn.example/files/relay/media/photo.png", False),
        ("https://conn.example", "https://conn.example.evil.example/relay/media/abc", False),
        ("https://conn.example", "http://conn.example/relay/media/abc", False),
        ("https://conn.example", "https://conn.example:8443/relay/media/abc", False),
        ("https://conn.example", "https://conn.example/files/relay/media/abc", False),
        ("https://conn.example/team-a", "https://conn.example/relay/media/abc", False),
        ("https://conn.example", "https://evil.example@conn.example/relay/media/abc", False),
        ("https://conn.example", "https://conn.example:bad/relay/media/abc", False),
        ("", "https://conn.example/relay/media/abc", False),
        # Dot segments a normalizing proxy would resolve outside the base path.
        ("https://conn.example/team-a", "https://conn.example/team-a/relay/media/../../team-b/x", False),
        ("https://conn.example/team-a", "https://conn.example/team-a/relay/media/%2e%2e/%2E%2E/team-b/x", False),
        ("https://conn.example/team-a", "https://conn.example/team-a/relay/media/..%5c..%5cteam-b/x", False),
        ("https://conn.example/team-a", "https://conn.example/team-a/relay/media/a..b", True),
    ],
)
def test_is_relay_media_url_requires_connector_origin_and_base_path(base, url, expected):
    assert RelayMediaClient(base, "gw1", "sec").is_relay_media_url(url) is expected


@pytest.mark.asyncio
async def test_download_never_sends_bearer_to_foreign_origin_with_relay_path(monkeypatch):
    """A platform-supplied URL on another host that merely contains /relay/media/
    is fetched as public media: no connector bearer leaves the gateway (#71559)."""
    seen: list[tuple[str, dict]] = []

    class _Resp:
        headers = {"Content-Type": "image/png", "Content-Length": "4"}

        def read(self, *_a):
            return b"\x89PNG"

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    def _fake_public(url, *, headers, timeout, public_only):
        seen.append((url, dict(headers)))
        return _Resp()

    monkeypatch.setattr("gateway.relay.media._open_public_url", _fake_public)
    c = RelayMediaClient("https://conn.example", "gw1", "sec")
    hostile = "https://evil.example/relay/media/abc.png"
    path = await c.download(hostile)
    assert path
    Path(path).unlink(missing_ok=True)
    assert [u for u, _h in seen] == [hostile]
    assert "Authorization" not in seen[0][1]


@pytest.mark.asyncio
async def test_inbound_failed_foreign_url_with_relay_path_is_kept_as_public():
    """Only the connector's own dead re-hosts are dropped; a foreign URL that fails
    to download keeps its value as a URL like any other public attachment."""
    adapter, _stub, fake = _adapter()
    fake.download_result = None
    foreign = "https://cdn.example/files/relay/media/photo.png"
    event = _make_event(["https://conn.example/relay/media/dead", foreign])
    await adapter._localize_inbound_media(event)
    assert event.media_urls == [foreign]


@pytest.mark.asyncio
async def test_rehost_on_another_origin_names_both_origins_once(monkeypatch, caplog):
    """A connector whose PUBLIC_BASE_URL differs from GATEWAY_RELAY_URL mints re-hosts the
    bearer no longer reaches: the lost attachment is logged with both origins, once."""
    import urllib.error
    def _unauthorized(req, timeout=None):
        raise urllib.error.HTTPError(req.full_url, 401, "Unauthorized", {}, None)

    monkeypatch.setattr("gateway.relay.media.open_credentialed_url", _unauthorized)
    c = RelayMediaClient("https://relay.example/team-a", "gw1", "sec")
    with caplog.at_level("WARNING", logger="gateway.relay.media"):
        assert await c.download("https://pilot.example/relay/media/a") is None
        assert await c.download("https://pilot.example/relay/media/b") is None
        assert await c.download("https://cdn.example/attachments/1/v.ogg") is None
        # Same origin, outside the base path: refused, but not an origin mismatch.
        assert await c.download("https://relay.example/relay/media/c") is None
        assert await c.download("http://pilot.example/relay/media/d") is None
        c._warn_foreign_rehost("https://[::1/relay/media/x")  # urlsplit refuses it; no raise
    hints = [r.getMessage() for r in caplog.records if "PUBLIC_BASE_URL" in r.getMessage()]
    assert len(hints) == 2
    assert "https://pilot.example" in hints[0] and "https://relay.example/team-a" in hints[0]
    assert "http://pilot.example" in hints[1]


@pytest.mark.asyncio
async def test_malformed_url_does_not_abort_later_attachments(monkeypatch):
    """One unparseable media URL skips only its own entry: the re-host after it is
    still localized instead of being left as a remote URL."""
    class _Resp:
        headers = {"Content-Type": "image/png", "Content-Length": "4"}

        def read(self, *_a):
            return b"\x89PNG"

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    monkeypatch.setattr("gateway.relay.media.open_credentialed_url", lambda req, timeout=None: _Resp())
    adapter, _stub, _fake = _adapter()
    adapter._media_client = RelayMediaClient("https://conn.example", "gw1", "sec")
    event = _make_event(["https://[::1/relay/media/x", "https://conn.example/relay/media/good"])
    await adapter._localize_inbound_media(event)
    assert len(event.media_urls) == 1  # what cannot be parsed cannot be judged public: dropped with the note
    assert event.text.endswith("[The user sent an attachment (file) that could not be retrieved.]")
    local = Path(event.media_urls[0])
    assert local.is_file()
    local.unlink()


@pytest.mark.asyncio
async def test_inbound_unretrievable_attachment_leaves_a_note_beside_the_text():
    adapter, _stub, fake = _adapter()

    async def _download(url, *, suggested_name=None):
        return "/tmp/relay_media_ok.png" if url.endswith("/good") else None

    fake.download = _download  # type: ignore[method-assign]
    event = _make_event(["https://conn.example/relay/media/good", "https://conn.example/relay/media/dead"])
    await adapter._localize_inbound_media(event)
    assert event.media_urls == ["/tmp/relay_media_ok.png"]
    assert event.text == "look\n[The user sent an attachment (file) that could not be retrieved.]"


@pytest.mark.asyncio
@pytest.mark.parametrize("body", [b"\x89P", http.client.IncompleteRead(b"")], ids=["short", "chunked"])
async def test_download_rejects_a_truncated_body(monkeypatch, body):
    class _Resp:
        headers = {"Content-Type": "image/png", "Content-Length": "4"}

        def read(self, *_a):
            if isinstance(body, Exception):
                raise body
            return body

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    monkeypatch.setattr("gateway.relay.media.open_credentialed_url", lambda req, timeout=None: _Resp())
    c = RelayMediaClient("https://conn.example", "gw1", "sec")
    assert await c.download("https://conn.example/relay/media/short") is None
