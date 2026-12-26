"""Cron deliveries must convert markdown image URLs into native photo sends.

The chat and background-task paths extract ``![alt](url)`` and send each URL via
``adapter.send_image`` (gateway/platforms/base.py, gateway/run.py). The cron delivery lane never
did: a scheduled artwork message arrived with the image markdown as literal text and no picture
(field report 2026-12-24: a daily artwork job showed raw markdown, and the gateway log had no
photo-send attempt at all).

Pinned behaviours:

Live-adapter lane, mixed text + images
  1. the image markdown is stripped from the delivered text;
  2. images go out via ``adapter.send_multiple_images`` (so GIFs ride ``send_animation`` and
     batching adapters bundle) with attachment routing;
  3. a failed photo batch sends exactly one plain link (never two: the adapter's own
     ``link_fallback`` suppresses ours), and the failure surfaces in the returned error;
  4. an image never changes the text's delivered status.

Live-adapter lane, image-only payloads
  5. counted as deliverable content (no standalone raw-markdown fallback while the live lane can
     send them); the target is delivered only if an image or its link fallback landed.

Routing and failure accounting
  6. images use the same metadata as attachments, including the relay's logical platform and
     home-channel owner;
  7. named Telegram DM topics: images carry the thread id resolved by
     ``_resolve_named_dm_topic``; an unresolved topic drops the images instead of sending them
     to General;
  8. a text-confirmation timeout skips the images and reports the loss;
  9. an image-send timeout or ambiguous result records the target unverified and sends no link
     (it may already have been delivered);
  10. the standalone lane keeps the original markdown in its text.
"""

import asyncio
from concurrent.futures import Future
from unittest.mock import MagicMock, patch

import pytest

from cron.scheduler import _deliver_result
from gateway.config import GatewayConfig, HomeChannel, Platform, PlatformConfig
from gateway.platforms.base import BasePlatformAdapter, SendResult

IMAGE_URL = (
    "https://upload.wikimedia.org/wikipedia/commons/4/43/"
    "Bradshaw_rock_paintings.jpg"
)
SECOND_IMAGE_URL = "https://upload.wikimedia.org/wikipedia/commons/1/12/second.jpg"
GIF_URL = "https://upload.wikimedia.org/wikipedia/commons/2/2a/anim.gif"
CHAT = "1234567890"
TARGET = f"telegram:{CHAT}"


class RecordingAdapter(BasePlatformAdapter):
    """Minimal real adapter: the base send_multiple_images/send_image/send_animation run, so GIF
    routing and the link_fallback contract are exercised for real."""

    def __init__(self, image_result=None, *, text_success=True, multiple_images_result=None,
                 send_exc=None):
        super().__init__(PlatformConfig(enabled=True), Platform.TELEGRAM)
        self.image_result = image_result if image_result is not None else SendResult(success=True)
        self.text_success = text_success
        # A bundling adapter's override (Signal-style): its aggregate SendResult is what the
        # delivery helper sees, including raw_response flags the base loop would flatten.
        self.multiple_images_result = multiple_images_result
        # Raised by send() itself: the plain-link fallback lane (e.g. a TimeoutError from a
        # confirmation that never arrives).
        self.send_exc = send_exc
        self.texts = []   # every adapter.send(): {"content", "metadata"}
        self.sends = []   # ("image"|"animation", url, caption, metadata)

    async def send_multiple_images(self, chat_id, images, metadata=None, human_delay=0.0):
        if self.multiple_images_result is not None:
            return self.multiple_images_result
        return await super().send_multiple_images(
            chat_id, images, metadata=metadata, human_delay=human_delay)

    @property
    def name(self):
        return "recording"

    async def connect(self, *, is_reconnect: bool = False) -> bool:
        return True

    async def disconnect(self) -> None:
        pass

    async def get_chat_info(self, chat_id: str) -> dict:
        return {"name": "fake"}

    async def send(self, chat_id, content, reply_to=None, metadata=None, **kwargs):
        if self.send_exc is not None:
            raise self.send_exc
        self.texts.append({"content": content, "metadata": metadata})
        return SendResult(success=self.text_success)

    async def send_image(self, chat_id, image_url, caption=None, reply_to=None, metadata=None):
        self.sends.append(("image", image_url, caption, metadata))
        return self.image_result

    async def send_animation(self, chat_id, animation_url, caption=None, reply_to=None, metadata=None):
        self.sends.append(("animation", animation_url, caption, metadata))
        return self.image_result


class FakeDeliveryRouter:
    calls = []

    def __init__(self, *args, **kwargs):
        pass

    async def _deliver_to_platform(self, target, content, metadata, **kwargs):
        type(self).calls.append(
            {"chat_id": target.chat_id, "content": content, "metadata": metadata}
        )
        return {"success": True, "message_id": "m1"}


def _fake_run_coro(coro, _loop):
    """Run the coroutine inline; mirrors the harness in test_scheduler.py."""
    future = Future()
    try:
        future.set_result(asyncio.run(coro))
    except BaseException as exc:
        future.set_exception(exc)
    return future


class _TimeoutFuture:
    """A scheduled send whose confirmation never arrives (the coroutine stays in flight)."""

    def result(self, timeout=None):
        raise TimeoutError()

    def cancel(self):
        pass


def _hermes_home(monkeypatch, tmp_path):
    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    try:
        from gateway import config as gwconfig

        for attr in ("_config_cache", "_CONFIG_CACHE", "_cached_config"):
            if hasattr(gwconfig, attr):
                monkeypatch.setattr(gwconfig, attr, None)
    except Exception:
        pass


def _live_env(monkeypatch, tmp_path, *, relay=False, home_channel=False):
    """Live telegram transport + patched routing; returns (adapter, router_cls, transport)."""
    _hermes_home(monkeypatch, tmp_path)
    platforms = {Platform.TELEGRAM: PlatformConfig(enabled=True)}
    if relay and home_channel:
        platforms[Platform.TELEGRAM] = PlatformConfig(
            enabled=False,
            home_channel=HomeChannel(
                platform=Platform.TELEGRAM, chat_id=CHAT, name="Owner DM",
                user_id="u1", scope_id="s1",
            ),
        )
    config = GatewayConfig(platforms=platforms)
    loop = MagicMock()
    loop.is_running.return_value = True

    adapter = RecordingAdapter()
    transport = MagicMock()
    transport.adapter = adapter
    transport.config = PlatformConfig(enabled=True)
    transport.is_relay = relay

    class Router(FakeDeliveryRouter):
        pass

    Router.calls = []

    monkeypatch.setattr(
        "gateway.delivery.resolve_delivery_transport", lambda *a, **k: transport
    )
    monkeypatch.setattr("gateway.delivery.DeliveryRouter", Router)
    monkeypatch.setattr(
        "gateway.config.load_gateway_config", lambda *a, **k: config
    )
    monkeypatch.setattr(
        "cron.scheduler.load_config", lambda *a, **k: {"cron": {"wrap_response": False}}
    )
    monkeypatch.setattr("asyncio.run_coroutine_threadsafe", _fake_run_coro)
    return adapter, Router


def _telegram_job():
    return {
        "id": "job-artwork-1",
        "name": "Daily famous artwork",
        "deliver": TARGET,
    }


def _deliver(monkeypatch, tmp_path, content, **env_kwargs):
    adapter, router = _live_env(monkeypatch, tmp_path, **env_kwargs)
    result = _deliver_result(
        _telegram_job(), content,
        adapters={Platform.TELEGRAM: adapter} if not env_kwargs.get("relay") else {Platform.RELAY: adapter},
        loop=MagicMock(),
    )
    return adapter, router, result


def _patch_standalone(monkeypatch):
    """Patch the standalone lane and return its mock — every 'was it resent?' assertion rides
    on whether the live lane's outcome let a fallback resend happen."""
    standalone = MagicMock(return_value=({"success": True}, None))
    monkeypatch.setattr("cron.scheduler_delivery._standalone_send", standalone)
    return standalone


class TestLiveLaneMixedTextAndImages:
    def test_image_sent_as_photo_and_stripped_from_text(self, monkeypatch, tmp_path):
        adapter, _router, result = _deliver(
            monkeypatch, tmp_path,
            f"Artwork of the Day — *Gwion Gwion rock paintings*.\n\n"
            f"![Gwion Gwion rock paintings]({IMAGE_URL})\n",
        )

        assert result is None
        assert len(_router.calls) == 1
        delivered_text = _router.calls[0]["content"]
        assert "Artwork of the Day" in delivered_text
        assert "![Gwion Gwion" not in delivered_text
        assert IMAGE_URL not in delivered_text
        assert adapter.sends == [("image", IMAGE_URL, "Gwion Gwion rock paintings", adapter.sends[0][3])]
        metadata = adapter.sends[0][3]
        # Attachment parity: the same media metadata the MEDIA: lane rides (notify + thread keys),
        # not the text's route metadata.
        assert metadata.get("notify") is True

    def test_gif_url_sent_as_animation(self, monkeypatch, tmp_path):
        adapter, _router, result = _deliver(
            monkeypatch, tmp_path, f"Text.\n\n![anim]({GIF_URL})\n",
        )

        assert result is None
        assert [kind for kind, _url, _c, _m in adapter.sends] == ["animation"]
        assert adapter.sends[0][1] == GIF_URL

    def test_multiple_images_all_sent(self, monkeypatch, tmp_path):
        adapter, router, result = _deliver(
            monkeypatch, tmp_path,
            f"Text.\n\n![one]({IMAGE_URL})\n\n![two]({SECOND_IMAGE_URL})\n",
        )

        assert result is None
        assert [url for _kind, url, _c, _m in adapter.sends] == [IMAGE_URL, SECOND_IMAGE_URL]
        # Both images, one stripped text send: no per-image text duplication.
        assert len(router.calls) == 1

    def test_failed_image_send_sends_one_link_and_reports_the_failure(self, monkeypatch, tmp_path):
        adapter = RecordingAdapter(image_result=SendResult(success=False, error="refused"))
        _hermes_home(monkeypatch, tmp_path)
        standalone = _patch_standalone(monkeypatch)
        config = GatewayConfig(platforms={Platform.TELEGRAM: PlatformConfig(enabled=True)})
        loop = MagicMock()
        loop.is_running.return_value = True
        transport = MagicMock()
        transport.adapter = adapter
        transport.config = PlatformConfig(enabled=True)
        transport.is_relay = False

        class Router(FakeDeliveryRouter):
            calls = []

        monkeypatch.setattr(
            "gateway.delivery.resolve_delivery_transport", lambda *a, **k: transport)
        monkeypatch.setattr("gateway.delivery.DeliveryRouter", Router)
        monkeypatch.setattr(
            "gateway.config.load_gateway_config", lambda *a, **k: config)
        monkeypatch.setattr(
            "cron.scheduler.load_config", lambda *a, **k: {"cron": {"wrap_response": False}})
        monkeypatch.setattr("asyncio.run_coroutine_threadsafe", _fake_run_coro)

        result = _deliver_result(
            _telegram_job(),
            f"Text.\n\n![pic]({IMAGE_URL})\n",
            adapters={Platform.TELEGRAM: adapter}, loop=loop,
        )

        # The text landed; exactly one plain link went out instead of the photo; the failure
        # surfaces in the run status (returned error), not silently. The text is never resent.
        assert len(Router.calls) == 1
        assert [t["content"] for t in adapter.texts] == [f"Image: {IMAGE_URL}"]
        assert standalone.call_count == 0
        assert result is not None
        assert "not delivered" in result
        assert "a plain link was sent instead" in result

    def test_adapter_link_fallback_suppresses_our_link(self, monkeypatch, tmp_path):
        # The adapter posts the URL as text itself and flags failure_notice_sent: the base
        # send_multiple_images reports link_fallback=True — we must not send a second link.
        adapter = RecordingAdapter(image_result=SendResult(
            success=False, error="refused", raw_response={"failure_notice_sent": True}))
        _hermes_home(monkeypatch, tmp_path)
        standalone = _patch_standalone(monkeypatch)
        config = GatewayConfig(platforms={Platform.TELEGRAM: PlatformConfig(enabled=True)})
        transport = MagicMock()
        transport.adapter = adapter
        transport.config = PlatformConfig(enabled=True)
        transport.is_relay = False

        class Router(FakeDeliveryRouter):
            calls = []

        monkeypatch.setattr(
            "gateway.delivery.resolve_delivery_transport", lambda *a, **k: transport)
        monkeypatch.setattr("gateway.delivery.DeliveryRouter", Router)
        monkeypatch.setattr(
            "gateway.config.load_gateway_config", lambda *a, **k: config)
        monkeypatch.setattr(
            "cron.scheduler.load_config", lambda *a, **k: {"cron": {"wrap_response": False}})
        monkeypatch.setattr("asyncio.run_coroutine_threadsafe", _fake_run_coro)

        result = _deliver_result(
            _telegram_job(),
            f"Text.\n\n![pic]({IMAGE_URL})\n",
            adapters={Platform.TELEGRAM: adapter}, loop=MagicMock(),
        )

        assert [t["content"] for t in adapter.texts] == []
        assert standalone.call_count == 0
        assert result is not None
        assert "plain-link fallback reached the chat" in result

    def test_text_timeout_skips_images_and_reports_the_loss(self, monkeypatch, tmp_path):
        adapter, _router = _live_env(monkeypatch, tmp_path)
        standalone = _patch_standalone(monkeypatch)
        monkeypatch.setattr(
            "cron.scheduler_delivery._live_send_text",
            lambda *a, **k: (True, True, None))
        result = _deliver_result(
            _telegram_job(), f"Text.\n\n![pic]({IMAGE_URL})\n",
            adapters={Platform.TELEGRAM: adapter}, loop=MagicMock(),
        )

        assert adapter.sends == []
        assert standalone.call_count == 0
        assert result is not None
        assert "image(s) not delivered" in result
        assert "confirmation timed out" in result
        assert IMAGE_URL in result  # stripped from the text, so the error must carry it

    def test_text_landed_image_failed_link_fallback_times_out(self, monkeypatch, tmp_path):
        # The link fallback's confirmation never arrives: it may still go out in flight, so the
        # target is recorded unverified and the already-landed text is NOT resent standalone.
        adapter = RecordingAdapter(image_result=SendResult(success=False, error="refused"),
                                   send_exc=TimeoutError())
        standalone = _patch_standalone(monkeypatch)
        _hermes_home(monkeypatch, tmp_path)
        config = GatewayConfig(platforms={Platform.TELEGRAM: PlatformConfig(enabled=True)})
        transport = MagicMock()
        transport.adapter = adapter
        transport.config = PlatformConfig(enabled=True)
        transport.is_relay = False

        class Router(FakeDeliveryRouter):
            calls = []

        monkeypatch.setattr(
            "gateway.delivery.resolve_delivery_transport", lambda *a, **k: transport)
        monkeypatch.setattr("gateway.delivery.DeliveryRouter", Router)
        monkeypatch.setattr(
            "gateway.config.load_gateway_config", lambda *a, **k: config)
        monkeypatch.setattr(
            "cron.scheduler.load_config", lambda *a, **k: {"cron": {"wrap_response": False}})
        monkeypatch.setattr("asyncio.run_coroutine_threadsafe", _fake_run_coro)

        job = _telegram_job()
        result = _deliver_result(
            job, f"Text landed.\n\n![pic]({IMAGE_URL})\n",
            adapters={Platform.TELEGRAM: adapter}, loop=MagicMock(),
        )

        assert standalone.call_count == 0
        assert job.get("last_delivery_unverified") == [TARGET]
        assert result is not None
        assert "plain-link fallback unverified" in result


    @pytest.mark.parametrize("failure", ["raises", "no_loop", "none_result"])
    def test_failed_batch_falls_back_to_one_link_per_url(self, monkeypatch, tmp_path, failure):
        # No usable result from the adapter: every URL still reaches the chat, in one message, and
        # the text that already landed is not resent.
        adapter, router = _live_env(monkeypatch, tmp_path)
        standalone = _patch_standalone(monkeypatch)

        async def broken_batch(chat_id, images, metadata=None, human_delay=0.0):
            if failure == "raises":
                raise RuntimeError("upload exploded")

        monkeypatch.setattr(adapter, "send_multiple_images", broken_batch)

        def fake_schedule(coro, loop):
            if failure == "no_loop" and coro.__name__ == "broken_batch":
                coro.close()
                return None
            return _fake_run_coro(coro, loop)

        monkeypatch.setattr("agent.async_utils.safe_schedule_threadsafe", fake_schedule)

        result = _deliver_result(
            _telegram_job(),
            f"Text.\n\n![one]({IMAGE_URL})\n\n![two]({SECOND_IMAGE_URL})\n",
            adapters={Platform.TELEGRAM: adapter}, loop=MagicMock(),
        )

        assert len(router.calls) == 1
        assert [t["content"] for t in adapter.texts] == [
            f"Image: {IMAGE_URL}\nImage: {SECOND_IMAGE_URL}"]
        assert standalone.call_count == 0
        assert result is not None
        assert "a plain link was sent instead" in result


class TestImageOnlyPayloads:
    def test_image_only_delivered_via_live_adapter(self, monkeypatch, tmp_path):
        adapter, router, result = _deliver(
            monkeypatch, tmp_path, f"![Gwion Gwion rock paintings]({IMAGE_URL})\n",
        )

        # No text send at all; the images carried the payload.
        assert router.calls == []
        assert [url for _k, url, _c, _m in adapter.sends] == [IMAGE_URL]
        assert result is None

    def test_image_only_multiple_images(self, monkeypatch, tmp_path):
        adapter, router, result = _deliver(
            monkeypatch, tmp_path,
            f"![one]({IMAGE_URL})\n\n![two]({SECOND_IMAGE_URL})\n",
        )

        assert router.calls == []
        assert len(adapter.sends) == 2
        assert result is None

    def test_image_only_definite_failure_link_also_fails_standalone_called(
            self, monkeypatch, tmp_path):
        # Native images fail, the adapter sends no link of its own, and our link fallback also
        # fails: nothing landed, so the standalone lane carries the original markdown once.
        adapter = RecordingAdapter(image_result=SendResult(success=False, error="refused"))
        adapter.text_success = False
        standalone = _patch_standalone(monkeypatch)
        _hermes_home(monkeypatch, tmp_path)
        config = GatewayConfig(platforms={Platform.TELEGRAM: PlatformConfig(enabled=True)})
        transport = MagicMock()
        transport.adapter = adapter
        transport.config = PlatformConfig(enabled=True)
        transport.is_relay = False

        class Router(FakeDeliveryRouter):
            calls = []

        monkeypatch.setattr(
            "gateway.delivery.resolve_delivery_transport", lambda *a, **k: transport)
        monkeypatch.setattr("gateway.delivery.DeliveryRouter", Router)
        monkeypatch.setattr(
            "gateway.config.load_gateway_config", lambda *a, **k: config)
        monkeypatch.setattr(
            "cron.scheduler.load_config", lambda *a, **k: {"cron": {"wrap_response": False}})
        monkeypatch.setattr("asyncio.run_coroutine_threadsafe", _fake_run_coro)

        result = _deliver_result(
            _telegram_job(), f"![pic]({IMAGE_URL})\n",
            adapters={Platform.TELEGRAM: adapter}, loop=MagicMock(),
        )

        assert result is not None
        assert "plain-link fallback failed" in result
        assert standalone.call_count == 1

    def test_image_only_link_fallback_times_out_standalone_not_called(
            self, monkeypatch, tmp_path):
        # Definite native failure, but the link fallback's confirmation never arrives: the link
        # may still go out in flight, so the payload is never resent standalone.
        adapter = RecordingAdapter(image_result=SendResult(success=False, error="refused"),
                                   send_exc=TimeoutError())
        standalone = _patch_standalone(monkeypatch)
        _hermes_home(monkeypatch, tmp_path)
        config = GatewayConfig(platforms={Platform.TELEGRAM: PlatformConfig(enabled=True)})
        transport = MagicMock()
        transport.adapter = adapter
        transport.config = PlatformConfig(enabled=True)
        transport.is_relay = False

        class Router(FakeDeliveryRouter):
            calls = []

        monkeypatch.setattr(
            "gateway.delivery.resolve_delivery_transport", lambda *a, **k: transport)
        monkeypatch.setattr("gateway.delivery.DeliveryRouter", Router)
        monkeypatch.setattr(
            "gateway.config.load_gateway_config", lambda *a, **k: config)
        monkeypatch.setattr(
            "cron.scheduler.load_config", lambda *a, **k: {"cron": {"wrap_response": False}})
        monkeypatch.setattr("asyncio.run_coroutine_threadsafe", _fake_run_coro)

        job = _telegram_job()
        result = _deliver_result(
            job, f"![pic]({IMAGE_URL})\n",
            adapters={Platform.TELEGRAM: adapter}, loop=MagicMock(),
        )

        assert standalone.call_count == 0
        assert job.get("last_delivery_unverified") == [TARGET]
        assert result is not None
        assert "plain-link fallback unverified" in result


class TestRouting:
    def test_relay_image_metadata_carries_logical_platform_and_owner(self, monkeypatch, tmp_path):
        adapter, _router, result = _deliver(
            monkeypatch, tmp_path, f"![pic]({IMAGE_URL})\n",
            relay=True, home_channel=True,
        )

        assert result is None
        assert len(adapter.sends) == 1
        metadata = adapter.sends[0][3]
        assert metadata["_relay_logical_platform"] == "telegram"
        assert metadata["user_id"] == "u1"
        assert metadata["scope_id"] == "s1"

    def test_named_dm_topic_image_uses_resolved_thread_id(self, monkeypatch, tmp_path):
        adapter, _router = _live_env(monkeypatch, tmp_path)

        async def fake_ensure(adapter_, chat_id, topic_name, refresh=False):
            return "777"

        monkeypatch.setattr("gateway.delivery._ensure_named_dm_topic", fake_ensure)

        result = _deliver_result(
            {"id": "job-artwork-1", "name": "Daily famous artwork",
             "deliver": f"telegram:{CHAT}:Design reviews"},
            f"Text.\n\n![pic]({IMAGE_URL})\n",
            adapters={Platform.TELEGRAM: adapter}, loop=MagicMock(),
        )

        assert result is None
        assert len(adapter.sends) == 1
        metadata = adapter.sends[0][3]
        assert metadata.get("thread_id") == "777"

    def test_unresolved_named_topic_drops_images_never_general(self, monkeypatch, tmp_path):
        adapter, _router = _live_env(monkeypatch, tmp_path)

        async def fake_ensure(adapter_, chat_id, topic_name, refresh=False):
            raise RuntimeError("topic unresolved")

        monkeypatch.setattr("gateway.delivery._ensure_named_dm_topic", fake_ensure)

        result = _deliver_result(
            {"id": "job-artwork-1", "name": "Daily famous artwork",
             "deliver": f"telegram:{CHAT}:Design reviews"},
            f"Text.\n\n![pic]({IMAGE_URL})\n",
            adapters={Platform.TELEGRAM: adapter}, loop=MagicMock(),
        )

        assert adapter.sends == []
        assert result is not None
        assert "named DM topic unresolved" in result
        assert IMAGE_URL in result  # stripped from the text, so the error must carry it


class TestTimeoutsAndUnverified:
    def test_image_send_timeout_unverified_no_link(self, monkeypatch, tmp_path):
        adapter, _router = _live_env(monkeypatch, tmp_path)
        calls = {"n": 0}

        def fake_schedule(coro, loop):
            calls["n"] += 1
            if calls["n"] == 1:
                return _fake_run_coro(coro, loop)  # the text send succeeds
            coro.close()  # the image send: dispatched, confirmation never arrives
            return _TimeoutFuture()

        monkeypatch.setattr("agent.async_utils.safe_schedule_threadsafe", fake_schedule)

        job = _telegram_job()
        result = _deliver_result(
            job, f"Text.\n\n![pic]({IMAGE_URL})\n",
            adapters={Platform.TELEGRAM: adapter}, loop=MagicMock(),
        )

        # No duplicate link, the target is recorded unverified, the loss is reported.
        assert adapter.texts == []
        assert job.get("last_delivery_unverified") == [TARGET]
        assert result is not None
        assert "unverified" in result

    def test_image_only_send_timeout_unverified_no_link(self, monkeypatch, tmp_path):
        adapter, _router = _live_env(monkeypatch, tmp_path)
        standalone = _patch_standalone(monkeypatch)

        def fake_schedule(coro, loop):
            coro.close()
            return _TimeoutFuture()

        monkeypatch.setattr("agent.async_utils.safe_schedule_threadsafe", fake_schedule)

        job = _telegram_job()
        result = _deliver_result(
            job, f"![pic]({IMAGE_URL})\n",
            adapters={Platform.TELEGRAM: adapter}, loop=MagicMock(),
        )

        assert adapter.texts == []
        assert standalone.call_count == 0
        assert job.get("last_delivery_unverified") == [TARGET]
        assert result is not None
        assert "unverified" in result

    def test_ambiguous_result_unverified_no_link(self, monkeypatch, tmp_path):
        # Image-only ambiguous: the send may have landed, so the payload is never resent.
        adapter = RecordingAdapter(multiple_images_result=SendResult(
            success=False, error="unknown", raw_response={"ambiguous": True}))
        standalone = _patch_standalone(monkeypatch)
        _hermes_home(monkeypatch, tmp_path)
        config = GatewayConfig(platforms={Platform.TELEGRAM: PlatformConfig(enabled=True)})
        transport = MagicMock()
        transport.adapter = adapter
        transport.config = PlatformConfig(enabled=True)
        transport.is_relay = False

        class Router(FakeDeliveryRouter):
            calls = []

        monkeypatch.setattr(
            "gateway.delivery.resolve_delivery_transport", lambda *a, **k: transport)
        monkeypatch.setattr("gateway.delivery.DeliveryRouter", Router)
        monkeypatch.setattr(
            "gateway.config.load_gateway_config", lambda *a, **k: config)
        monkeypatch.setattr(
            "cron.scheduler.load_config", lambda *a, **k: {"cron": {"wrap_response": False}})
        monkeypatch.setattr("asyncio.run_coroutine_threadsafe", _fake_run_coro)

        job = _telegram_job()
        result = _deliver_result(
            job, f"![pic]({IMAGE_URL})\n",
            adapters={Platform.TELEGRAM: adapter}, loop=MagicMock(),
        )

        assert adapter.texts == []
        assert standalone.call_count == 0
        assert job.get("last_delivery_unverified") == [TARGET]
        assert result is not None
        assert "ambiguous" in result


class TestMediaPlusImageResendGuards:
    def test_media_plus_image_no_text_image_failure_does_not_resend_media(
            self, monkeypatch, tmp_path):
        # MEDIA file + image URL and no text: once the media send has been attempted on the
        # live lane, an image failure must not trigger a standalone resend of the media. The
        # image failure still appears in the returned errors.
        media_file = tmp_path / "artwork.png"
        media_file.write_bytes(b"png")
        adapter = RecordingAdapter(image_result=SendResult(success=False, error="refused"))
        adapter.text_success = False  # our link fallback also fails: worst case
        standalone = _patch_standalone(monkeypatch)
        _hermes_home(monkeypatch, tmp_path)
        config = GatewayConfig(platforms={Platform.TELEGRAM: PlatformConfig(enabled=True)})
        transport = MagicMock()
        transport.adapter = adapter
        transport.config = PlatformConfig(enabled=True)
        transport.is_relay = False

        media_send = MagicMock(return_value=[])

        class Router(FakeDeliveryRouter):
            calls = []

        monkeypatch.setattr(
            "gateway.delivery.resolve_delivery_transport", lambda *a, **k: transport)
        monkeypatch.setattr("gateway.delivery.DeliveryRouter", Router)
        monkeypatch.setattr(
            "gateway.config.load_gateway_config", lambda *a, **k: config)
        monkeypatch.setattr(
            "cron.scheduler.load_config", lambda *a, **k: {"cron": {"wrap_response": False}})
        monkeypatch.setattr("asyncio.run_coroutine_threadsafe", _fake_run_coro)
        monkeypatch.setattr(
            "cron.scheduler_delivery._send_media_via_adapter", media_send)
        monkeypatch.setattr(
            "gateway.platforms.base.BasePlatformAdapter.filter_media_delivery_paths",
            staticmethod(lambda media: media))

        result = _deliver_result(
            _telegram_job(), f"MEDIA:{media_file}\n![pic]({IMAGE_URL})\n",
            adapters={Platform.TELEGRAM: adapter}, loop=MagicMock(),
        )

        # The media went out on the live lane; the image failure is recorded; no resend.
        assert media_send.call_count == 1
        assert standalone.call_count == 0
        assert result is not None
        assert "not delivered" in result


class TestBaseAdapterAmbiguityPropagation:
    def test_relay_success_with_ambiguous_receipt_is_unverified(self, monkeypatch, tmp_path):
        # Through the REAL base send_multiple_images: a per-send success=True with
        # raw_response["ambiguous"] (the relay's lost receipt) must surface in the aggregate, so
        # the target is recorded unverified and nothing is sent again.
        adapter, _router = _live_env(monkeypatch, tmp_path, relay=True, home_channel=True)
        adapter.image_result = SendResult(success=True, raw_response={"ambiguous": True})
        standalone = _patch_standalone(monkeypatch)

        job = _telegram_job()
        result = _deliver_result(
            job, f"![pic]({IMAGE_URL})\n",
            adapters={Platform.RELAY: adapter}, loop=MagicMock(),
        )

        # The base aggregate propagated the ambiguity; no link was sent on top of it.
        assert len(adapter.sends) == 1
        assert adapter.texts == []
        assert standalone.call_count == 0
        assert job.get("last_delivery_unverified") == [TARGET]
        assert result is not None
        assert "ambiguous" in result


class TestStandaloneLaneKeepsMarkdown:
    def test_standalone_text_keeps_image_markdown(self, monkeypatch, tmp_path):
        _live_env(monkeypatch, tmp_path)
        standalone_send = MagicMock(return_value=({"success": True}, None))

        with patch(
            "cron.scheduler_delivery._standalone_send", new=standalone_send
        ):
            result = _deliver_result(
                _telegram_job(),
                f"![Gwion Gwion rock paintings]({IMAGE_URL})\n",
                adapters=None,
                loop=None,
            )

        assert result is None
        assert standalone_send.call_count == 1
        message = standalone_send.call_args.args[1]
        assert f"![Gwion Gwion rock paintings]({IMAGE_URL})" in message
